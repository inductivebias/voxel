"""``vxl scout``: thin CLI wrapper around ``Instrument.run_scout``."""

import asyncio
import contextlib
import datetime
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from vxl_records import SQLiteRecords

from vxl.instrument import Instrument
from vxl.instrument.roi_planner import ScoutSample, detect_tissue_samples
from vxl.instrument.scout import ScoutConfig
from vxl.system import StationConfig

_DEFAULT_STATION_HOME = Path.home() / ".voxel"


def resolve_instrument_home(target: str) -> Path:
    """Resolve either a path to a ``.voxel`` directory or an instrument name under ``~/.voxel/instruments``."""
    candidate = Path(target).expanduser()
    if candidate.exists():
        return candidate.resolve()
    name = target if target.endswith(".voxel") else f"{target}.voxel"
    in_station = _DEFAULT_STATION_HOME / "instruments" / name
    if in_station.exists():
        return in_station.resolve()
    raise FileNotFoundError(f"Instrument not found: {target!r} (checked {candidate} and {in_station})")


def _resolve_overview_target(overview_out: Path | None) -> Path:
    stamp = datetime.datetime.now(tz=datetime.UTC).strftime("%Y%m%d-%H%M%S")
    if overview_out is not None:
        return (
            overview_out / f"scout-{stamp}.ome.zarr"
            if (overview_out.is_dir() and not overview_out.name.endswith(".ome.zarr"))
            else overview_out
        )
    store_root = _DEFAULT_STATION_HOME / "store"
    if (_DEFAULT_STATION_HOME / "station.yaml").is_file():
        with contextlib.suppress(Exception):
            if (cfg := StationConfig.load()).store is not None:
                store_root = Path(cfg.store)
    return store_root / "scouts" / f"scout-{stamp}.ome.zarr"


async def _run_scout_async(
    home: Path,
    *,
    profile_id: str | None,
    cfg: ScoutConfig,
    save_plan: bool,
    task_id: str,
    spacing_um: float,
    dwell_time_ms: float,
    overview_out: Path | None,
    stdout: TextIO,
) -> int:
    records = SQLiteRecords(_DEFAULT_STATION_HOME / "records.sqlite3", resolve_root=lambda spec: Path(spec.path))
    inst = Instrument.from_path(home, records=records)
    await inst.open()
    try:
        out_path = _resolve_overview_target(overview_out)
        t_start = time.monotonic()
        x_lo, x_hi = cfg.x_range_um
        x_span, bar_w = max(x_hi - x_lo, 1.0), 36

        def _on_row(idx: int, total: int, y_um: float, z_um: float, row_samples: list[ScoutSample]) -> None:
            mm, ss = divmod(int(time.monotonic() - t_start), 60)
            hits = detect_tissue_samples(
                row_samples, snr_threshold=cfg.snr_threshold, min_delta=cfg.min_delta, min_run_length=cfg.min_run_length
            )
            if hits:
                i0 = max(0, min(bar_w - 1, int((min(s.x_um for s in hits) - x_lo) / x_span * bar_w)))
                i1 = max(i0 + 1, min(bar_w, math.ceil((max(s.x_um for s in hits) - x_lo) / x_span * bar_w)))
                bar = "." * i0 + "#" * (i1 - i0) + "." * (bar_w - i1)
            else:
                bar = "." * bar_w
            stdout.write(f"  [{mm:02d}:{ss:02d}] {idx:2d}/{total} y={y_um / 1e3:4.1f} z={z_um / 1e3:4.1f} | {bar}\n")
            stdout.flush()

        stdout.write(
            f"Scouting {home.name} (x={cfg.x_range_um}, y={cfg.y_range_um} "
            f"step={cfg.y_step_um}, z={cfg.z_positions_um})...\n"
        )
        stdout.flush()
        samples, envelope, planned_task = await inst.run_scout(
            cfg,
            overview_path=out_path,
            profile_id=profile_id,
            save_plan=save_plan,
            task_id=task_id,
            spacing_um=spacing_um,
            dwell_time_ms=dwell_time_ms,
            on_row=_on_row,
        )
        stdout.write(f"Collected {len(samples)} samples.\n")
        if envelope is None:
            raise RuntimeError("No tissue envelope detected during scout sweep.")
        stdout.write(f"Wrote Neuroglancer overview OME-Zarr: {out_path}\n")
        if planned_task is not None and planned_task.scan is not None:
            stdout.write(f"Saved {len(planned_task.scan.strips or ())} ScanStrips as task {task_id!r}\n")
        return 0
    finally:
        await inst.close()


def run_scout(
    instrument: str,
    *,
    profile_id: str | None = None,
    x_range: tuple[float, float] = (20000.0, 130000.0),
    y_range: tuple[float, float] = (20000.0, 82000.0),
    y_step: float = 4000.0,
    coarse_y_step: float = 6000.0,
    edge_band: float = 5000.0,
    z_positions: Sequence[float] = (16000.0, 16620.4),
    speed: float = 15000.0,
    acceleration: float = 10000.0,
    snr: float = 8.0,
    min_delta: float = 5.0,
    min_run: int = 3,
    save_plan: bool = True,
    task_id: str = "scout-roi",
    spacing: float = 4.0,
    dwell_ms: float = 2.5,
    overview_out: Path | None = None,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Execute ``vxl scout`` synchronously from the CLI."""
    try:
        cfg = ScoutConfig(
            x_range_um=x_range,
            y_range_um=y_range,
            y_step_um=y_step,
            coarse_y_step_um=coarse_y_step,
            edge_band_um=edge_band,
            z_positions_um=tuple(z_positions),
            speed_um_s=speed,
            acceleration_um_s2=acceleration,
            snr_threshold=snr,
            min_delta=min_delta,
            min_run_length=min_run,
        )
        return asyncio.run(
            _run_scout_async(
                resolve_instrument_home(instrument),
                profile_id=profile_id,
                cfg=cfg,
                save_plan=save_plan,
                task_id=task_id,
                spacing_um=spacing,
                dwell_time_ms=dwell_ms,
                overview_out=overview_out,
                stdout=stdout,
            )
        )
    except Exception as error:
        stderr.write(f"vxl scout failed: {error}\n")
        return 1
