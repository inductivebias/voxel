"""Software-timed laser readbacks stored beside an acquisition's image data."""

import asyncio
import datetime
import json
import logging
import math
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TextIO

from cloudpathlib import S3Path
from vxlib.asyncio import settle

from rigup import DeviceHandle, DeviceInterface

logger = logging.getLogger(__name__)
LASER_POWER_INTERVAL_S = 1.0
_FIELDS = (
    "source_power_mw",
    "source_power_setpoint_mw",
    "output_level_percent",
    "is_source_enabled",
    "is_output_enabled",
    "modulation_mode",
    "wavelength",
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


class LaserPowerRecorder:
    """Best-effort fresh readbacks; never enable sources or gate image acquisition.

    Local files are flushed after every sample batch. S3 targets are spooled locally and
    uploaded on normal completion, cancellation or failure. Failed uploads retain the spool.
    The timestamps bracket software RPC reads, not exposure edges or photodiode integration.
    """

    def __init__(
        self,
        target: Path | S3Path,
        lasers: Mapping[str, DeviceHandle],
        interfaces: Mapping[str, DeviceInterface],
        *,
        acquisition_id: str,
        context: Callable[[], dict[str, Any]],
        interval_s: float = LASER_POWER_INTERVAL_S,
    ) -> None:
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("Laser telemetry interval must be positive and finite")
        self.target = target
        self._lasers = dict(lasers)
        self._interfaces = interfaces
        self._acquisition_id = acquisition_id
        self._context = context
        self._interval_s = interval_s
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._file: TextIO | None = None
        self._spool: Path | None = None
        self._started = 0.0
        self._started_at_utc = ""
        self._batches = 0
        self._status = "unknown"

    async def start(self) -> None:
        """Start independent sampling; I/O failure disables telemetry, not imaging."""
        self._started_at_utc = _utc_now()
        self._started = time.monotonic()
        try:
            await asyncio.to_thread(self._open)
        except Exception:
            if self._file is not None:
                self._file.close()
            logger.exception("Could not create laser telemetry file %s", self.target)
            return
        self._task = asyncio.create_task(self._run(), name="laser-power-telemetry")

    def _open(self) -> None:
        if isinstance(self.target, S3Path):
            with tempfile.NamedTemporaryFile(suffix="-laser_power.jsonl", delete=False) as spool:
                self._spool = Path(spool.name)
            self._file = self._spool.open("w", encoding="utf-8")
        else:
            self.target.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.target.open("x", encoding="utf-8")
        self._write(
            [
                {
                    "type": "header",
                    "schema_version": 1,
                    "acquisition_id": self._acquisition_id,
                    "started_at_utc": self._started_at_utc,
                    "nominal_interval_s": self._interval_s,
                    "timing": "host software read intervals; not synchronized to the DAQ or camera exposure clock",
                    "power": "source-reported power in mW; not calibrated sample-plane or per-exposure power",
                    "setpoint": "source_power_setpoint_mw is the reference at 100% output_level_percent",
                    "lasers": {
                        uid: {
                            "is_fallback": self._interfaces[uid].is_fallback,
                            "fields": [field for field in _FIELDS if field in self._interfaces[uid].properties],
                        }
                        for uid in self._lasers
                    },
                }
            ]
        )

    def _write(self, rows: list[dict[str, Any]]) -> None:
        if self._file is None:
            raise RuntimeError("Laser telemetry file is not open")
        self._file.write("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
        self._file.flush()

    async def _read(self, uid: str, handle: DeviceHandle) -> dict[str, Any]:
        interface = self._interfaces[uid]
        fields = [field for field in _FIELDS if field in interface.properties]
        row: dict[str, Any] = {
            "type": "sample",
            "sample_index": self._batches,
            "laser_id": uid,
            "is_fallback": interface.is_fallback,
            "read_started_elapsed_s": time.monotonic() - self._started,
            "context": self._context(),
            "values": dict.fromkeys(fields),
            "errors": {},
        }
        try:
            async with asyncio.timeout(5.0):
                result = await handle.props.get(*fields)
            for field in fields:
                value = result.results.get(field)
                if value is None:
                    row["errors"][field] = "property missing from response"
                elif value.is_ok:
                    reading = value.unwrap().value
                    if isinstance(reading, float) and not math.isfinite(reading):
                        row["errors"][field] = "nonfinite readback"
                    else:
                        row["values"][field] = reading
                else:
                    row["errors"][field] = value.model_dump(mode="json")
        except Exception as error:
            row["errors"]["read"] = f"{type(error).__name__}: {error}"
        row["read_completed_elapsed_s"] = time.monotonic() - self._started
        row["read_completed_at_utc"] = _utc_now()
        return row

    async def _run(self) -> None:
        try:
            while True:
                deadline = time.monotonic() + self._interval_s
                rows = await asyncio.gather(*(self._read(uid, handle) for uid, handle in self._lasers.items()))
                await asyncio.to_thread(self._write, rows)
                self._batches += 1
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=max(0.001, deadline - time.monotonic()))
                except TimeoutError:
                    continue
                break
        except Exception:
            logger.exception("Laser telemetry stopped early for %s", self._acquisition_id)
            self._status = "telemetry_failed"

    async def stop(self, *, status: str) -> None:
        """Flush telemetry before releasing acquisition ownership, including after cancellation."""
        if self._task is None:
            return
        self._stop.set()
        await settle(self._task)
        self._task = None
        try:
            await asyncio.to_thread(self._finish, status)
        except Exception:
            logger.exception("Could not finalize laser telemetry %s; local spool: %s", self.target, self._spool)

    def _finish(self, status: str) -> None:
        if self._file is None:
            raise RuntimeError("Laser telemetry file is not open")
        try:
            self._write(
                [
                    {
                        "type": "footer",
                        "acquisition_status": status,
                        "telemetry_status": "complete" if self._status != "telemetry_failed" else self._status,
                        "completed_at_utc": _utc_now(),
                        "elapsed_s": time.monotonic() - self._started,
                        "sample_batches": self._batches,
                    }
                ]
            )
        finally:
            self._file.close()
        if isinstance(self.target, S3Path):
            if self._spool is None:
                raise RuntimeError("Laser telemetry spool is missing")
            self.target.upload_from(self._spool)
            self._spool.unlink()
