import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from rigup import PropertyModel, PropResults, Result
from vxl.instrument import laser_telemetry
from vxl.instrument.laser_telemetry import LaserPowerRecorder


def recorder(target, get, *, interval_s=0.005):
    fields = {"source_power_mw": None, "source_power_setpoint_mw": None}
    return LaserPowerRecorder(
        target,
        cast("Any", {"laser_488": SimpleNamespace(props=SimpleNamespace(get=get))}),
        cast("Any", {"laser_488": SimpleNamespace(properties=fields, is_fallback=False)}),
        acquisition_id="run-123",
        context=lambda: {"volume_index": 0, "profile": "gfp", "phase": "capturing"},
        interval_s=interval_s,
    )


def readback():
    return PropResults(
        results={
            "source_power_mw": Result.ok(PropertyModel(kind="float", value=4.2)),
            "source_power_setpoint_mw": Result.err("serial read timed out"),
        }
    )


async def test_fresh_samples_preserve_unchanged_values_errors_and_timing(tmp_path):
    second_read = asyncio.Event()
    calls = 0

    async def get(*_fields):
        nonlocal calls
        calls += 1
        if calls >= 2:
            second_read.set()
        return readback()

    target = tmp_path / "run/laser_power.jsonl"
    telemetry = recorder(target, get)
    await telemetry.start()
    await asyncio.wait_for(second_read.wait(), timeout=2)
    await telemetry.stop(status="completed")
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert rows[0]["schema_version"] == 1
    assert rows[0]["acquisition_id"] == "run-123"
    samples = rows[1:-1]
    assert len(samples) >= 2
    assert [row["sample_index"] for row in samples] == list(range(len(samples)))
    for row in samples:
        assert row["values"]["source_power_mw"] == 4.2
        assert row["values"]["source_power_setpoint_mw"] is None
        assert "serial read timed out" in str(row["errors"])
        assert row["read_started_elapsed_s"] <= row["read_completed_elapsed_s"]
        assert row["read_completed_at_utc"]
        assert row["context"]["volume_index"] == 0
    assert rows[-1]["sample_batches"] == len(samples)
    assert rows[-1]["acquisition_status"] == "completed"


@pytest.mark.parametrize("status", ["cancelled", "failed"])
async def test_read_failure_is_recorded_and_file_finalizes(tmp_path, status):
    get = AsyncMock(side_effect=ConnectionError("laser unplugged"))
    target = tmp_path / "laser_power.jsonl"
    telemetry = recorder(target, get)
    await telemetry.start()
    await telemetry.stop(status=status)
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    assert rows[1]["values"]["source_power_mw"] is None
    assert "laser unplugged" in rows[1]["errors"]["read"]
    assert rows[-1]["acquisition_status"] == status


async def test_telemetry_never_overwrites_existing_data(tmp_path, caplog):
    target = tmp_path / "laser_power.jsonl"
    target.write_text("original telemetry\n")
    get = AsyncMock()
    telemetry = recorder(target, get)
    await telemetry.start()
    await telemetry.stop(status="completed")
    get.assert_not_called()
    assert target.read_text() == "original telemetry\n"
    assert "Could not create laser telemetry" in caplog.text


@pytest.mark.parametrize("upload_fails", [False, True])
async def test_remote_telemetry_upload_and_failed_upload_spool_retention(tmp_path, monkeypatch, caplog, upload_fails):
    destination = tmp_path / "uploaded.jsonl"

    class RemoteTarget:
        def upload_from(self, path):
            if upload_fails:
                raise OSError("object store unavailable")
            destination.write_text(path.read_text())

    monkeypatch.setattr(laser_telemetry, "S3Path", RemoteTarget)
    telemetry = recorder(RemoteTarget(), AsyncMock(return_value=readback()))
    await telemetry.start()
    await telemetry.stop(status="completed")
    spool = telemetry._spool
    assert spool is not None
    if upload_fails:
        assert spool.is_file()
        assert "object store unavailable" in caplog.text
        spool.unlink()
    else:
        assert not spool.exists()
        rows = [json.loads(line) for line in destination.read_text().splitlines()]
        assert rows[-1]["acquisition_status"] == "completed"
