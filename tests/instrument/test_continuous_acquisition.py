import asyncio
import hashlib
import io
import json
import math
import re
import time
from dataclasses import replace
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import numpy as np
import pytest
from ome_zarr_writer import Compression, OMEZarrWriter, ScaleLevel, WriterConfig, WriterSettings
from ome_zarr_writer.array.base import ArrayWriter
from ome_zarr_writer.array.ts import TSArrayReader
from ome_zarr_writer.resample import _OverviewAccumulator, _reverse_pass_positions, _write_overview_outputs
from ome_zarr_writer.resample_gpu import gpu_resample_available
from ome_zarr_writer.storage import Local
from vxl_records import (
    AcquisitionStatus,
    CameraSamplingYZ,
    DatasetStatus,
    LineScan,
    LocalLocation,
    LocationRole,
    LocationStatus,
    SQLiteRecords,
    StorageSpec,
    VolumeStatus,
    default_camera_sampling_yz,
)
from vxl_records.models.acquisition import YScanRows, ZScanPlanes
from vxl_records.tform import ACQUISITION_RECORD, CALIBRATION_RECORD, SOURCE_ACQUISITION_RECORD
from vxl_records.tform.calibration import calibration_record_from_optics
from vxlib.dtype import Dtype
from vxlib.vector import UIVec3D, UVec3D, Vec3D

from vxl.cli.resample import resample_pass
from vxl.devices.camera import CaptureState, FrameNumbers
from vxl.devices.camera.base import TriggerMode
from vxl.devices.camera.live_resample import LiveResampleResult, PictureMeta
from vxl.devices.daq.clocked import EdgeDivision, GenerationCountDiscrepancy, Signals
from vxl.devices.daq.recording import FreeRunArm, FreeRunTracker
from vxl.devices.daq.recording.base import RecordedPass
from vxl.instrument import (
    AcquisitionPhase,
    AcquisitionRequest,
    AcquisitionTask,
    CaptureActivity,
    Instrument,
    InstrumentConfig,
    OperationRejectedError,
    Point2D,
    StartupError,
    XYDefinition,
    XYMode,
    ZRange,
)
from vxl.instrument.config import TaskKind, TaskPatch, WriterPatch
from vxl.instrument.core import _nominal_calibration, _warn_frame_shortfalls
from vxl.instrument.direct_resample import build_live_resample_plan, write_direct_resample_records
from vxl.instrument.free_run import FreeRunOutputs
from vxl.instrument.scanning import FreeRunPlan

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vxl_records import AcquisitionManifest, PlannedVolume

    from vxl.devices.axes import ContinuousAxisHandle
    from vxl.devices.camera import CameraHandle
    from vxl.instrument.core import Channel
    from vxl.instrument.scanning import ContinuousPass

STORAGE = StorageSpec(path=PurePosixPath("run"))
# The simulated recorder's free-run camera period and stage TTL delay after each boundary.
FRAME_PERIOD_S = 0.01
TTL_DELAY_S = 0.0002


@pytest.fixture
def scan_options(request: pytest.FixtureRequest) -> dict[str, Any]:
    return getattr(request, "param", {})


@pytest.fixture
def instrument_config(instrument_config: InstrumentConfig, scan_options: dict[str, Any]) -> InstrumentConfig:
    """simulated-local with z scanned continuously: 20 um encoder edges, planes 80 um apart at 1 mm/s."""
    options = scan_options
    config = instrument_config.model_dump(mode="json")
    devices = config["hal"]["devices"]
    devices["daq"]["init"]["edge_source"] = "pfi1"
    axis = options.get("axis", "z")
    for axis_name in ("x_axis", "y_axis", "z_axis"):
        if axis_name in devices:
            # Fast non-scan moves (pre-move/return/Y/Z positioning); prepare() still applies the planned scan speed.
            devices[axis_name]["init"]["speed"] = 100_000.0
    devices[f"{axis}_axis"]["init"]["scan_edge_spacing"] = 20.0
    devices[f"{axis}_axis"]["init"].setdefault("scan_max_speed", 5000.0)
    devices["scan_recorder"] = {
        "target": "vxl.devices.daq.SimulatedPositionRecorder",
        "init": {
            "markers": options.get("markers", {"camera_1": "pfi4"}),
            "missing_frames": options.get("missing_frames"),
        },
    }
    config["hal"]["continuous_scan"] = {
        "generator": "daq",
        "recorder": "scan_recorder",
        "axis": axis,
        "mode": options.get("mode", "triggered"),
    }
    if (free_run := options.get("free_run")) is not None:
        config["hal"]["continuous_scan"].update(mode="free_run", ttl_line="port0/line0", **free_run)
        devices["scan_recorder"]["init"].update(
            clock_lines=["port0/line0"], frame_period_s={"camera_1": FRAME_PERIOD_S}, ttl_delay_s=TTL_DELAY_S
        )
    if (camera := options.get("camera")) is not None:
        # For tests that keep the simulated camera and its writer: no start or stop delay, and a sensor to crop.
        devices["camera_1"]["init"].update(start_delay_s=0, stop_delay_s=0)
        devices["camera_1"]["init"]["frame_source"]["sensor_size_px"] = camera["sensor_size_px"]
    for profile in config["default"]["imaging"]["profiles"].values():
        profile["z_step"] = options.get("z_step", 80.0)
        profile["sync"]["daq"].update(duration="65 ms", rest_time="15 ms")
        if camera is not None:
            profile["rois"] = {"camera_1": camera["roi"]}
        if axis != "z":
            profile["sync"]["daq"]["waveforms"].pop("z_axis", None)
        if options.get("camera_only"):
            profile["sync"]["daq"]["waveforms"].pop("laser_488", None)
    return InstrumentConfig.model_validate(config)


class _Writer:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._closing = False
        self.batches: list[int] = []
        self.opened_kwargs: list[dict[str, object]] = []

    async def check_writable(self, _storage: StorageSpec) -> None:
        return

    async def open_stack(self, *, storage: StorageSpec, subpath: PurePosixPath, **_kwargs: object) -> LocalLocation:
        self._closing = False
        self.opened_kwargs.append(_kwargs)
        target = self._root / storage.path.as_posix() / f"{subpath.as_posix()}.ome.zarr"
        return LocalLocation(role=LocationRole.DESTINATION, status=LocationStatus.WRITING, host="h", path=str(target))

    async def begin_batch(self, num_frames: int) -> None:
        self.batches.append(num_frames)

    async def capture_state(self) -> CaptureState:
        return CaptureState.CLOSED if self._closing else CaptureState.DONE

    async def close_stack(self) -> None:
        self._closing = True

    async def release_writer(self) -> None:
        return


@pytest.fixture
async def writer(opened_instrument: Instrument, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Writer:
    writer = _Writer(tmp_path / "data")
    camera = opened_instrument._hal.cameras["camera_1"]
    for name in ("check_writable", "open_stack", "begin_batch", "capture_state", "close_stack", "release_writer"):
        monkeypatch.setattr(camera, name, getattr(writer, name))
    return writer


async def add_task(instrument: Instrument, *, start: float = 1000.0, end: float = 1080.0) -> None:
    await instrument.add_task(
        AcquisitionTask(
            id="task",
            xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0, y=0)]),
            profiles=["single_gfp"],
            z=ZRange(start=start, end=end),
        )
    )


def record_paced_starts(instrument: Instrument, monkeypatch: pytest.MonkeyPatch) -> list[EdgeDivision]:
    generator = instrument._hal.signal_generators["daq"]
    original = generator.start_paced
    divisions: list[EdgeDivision] = []

    async def start_paced(division: EdgeDivision) -> dict[str, float | int | str]:
        divisions.append(division)
        return await original(division)

    monkeypatch.setattr(generator, "start_paced", start_paced)
    return divisions


@pytest.mark.parametrize(
    "scan_options",
    [
        {},
        {"markers": {"camera_1": "pfi4", "camera_2": "pfi0"}, "missing_frames": {"camera_2": [0, 1]}},
        {"mode": "free_run"},
    ],
    ids=["triggered", "missing-camera-2-frames", "legacy-z-on-free-run-instrument"],
    indirect=True,
)
async def test_continuous_acquisition_captures_one_paced_pass_and_records_every_frame_position(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    divisions = record_paced_starts(instrument, monkeypatch)
    await add_task(instrument)

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED
    assert manifest.volumes[0].datasets["gfp"].status is DatasetStatus.COMPLETED
    assert writer.batches == [2], "the whole pass streams as one batch, never re-arming mid-motion"
    assert divisions == [EdgeDivision(cycles=2, divider=4, initial_delay=4)]
    scan = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert scan["plan"]["start"] == pytest.approx(940.0), "three edges of lead-in before the first plane"
    assert scan["plan"]["end"] == pytest.approx(1260.0)
    positions = [frame["position"] for frame in scan["recorded"]["frames"]["camera_1"]]
    assert positions == pytest.approx([1010.0, 1090.0])
    z_axis = instrument._hal.stage.scanning_axis
    assert await z_axis.props.get_value("scan_mode") == "IDLE"
    assert await z_axis.get_position() == pytest.approx(1260.0)


@pytest.mark.parametrize("scan_options", [{"z_step": 70.0}], indirect=True)
async def test_start_acquisition_refuses_spacing_that_is_not_whole_encoder_edges_before_moving(
    opened_instrument: Instrument, records: SQLiteRecords, writer: _Writer
) -> None:
    instrument = opened_instrument
    await add_task(instrument, end=1070.0)
    before = await instrument._hal.stage.scanning_axis.get_position()

    with pytest.raises(OperationRejectedError, match=r"profile 'single_gfp': z_step 70 is not a whole number.*use 80"):
        await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))

    assert await records.acquisitions.list_manifests() == []
    assert await instrument._hal.stage.scanning_axis.get_position() == before
    assert writer.batches == []


@pytest.mark.parametrize("scan_options", [{"missing_frames": {"camera_1": [1]}}], indirect=True)
async def test_continuous_acquisition_with_a_missing_exposure_fails_and_restores_the_scan_axis(
    opened_instrument: Instrument, records: SQLiteRecords, writer: _Writer
) -> None:
    instrument = opened_instrument
    await add_task(instrument)

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.FAILED
    assert manifest.volumes[0].status is VolumeStatus.FAILED
    assert manifest.volumes[0].datasets["gfp"].status is DatasetStatus.PARTIAL
    assert await instrument._hal.stage.scanning_axis.props.get_value("scan_mode") == "IDLE"
    assert await instrument._hal.recorders["scan_recorder"].get_state() == "idle"
    assert await instrument._hal.signal_generators["daq"].get_state() != "running"
    laser = instrument._hal.lasers["laser_488"]
    assert not (await laser.props.get("is_output_enabled")).ok["is_output_enabled"].value
    assert writer.batches == [2]


async def test_preview_on_a_continuous_scan_instrument_runs_the_periodic_cycle(
    opened_instrument: Instrument, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = opened_instrument
    divisions = record_paced_starts(instrument, monkeypatch)

    await instrument.start_preview()
    try:
        assert await instrument._hal.signal_generators["daq"].get_state() == "running"
    finally:
        await instrument.stop_preview()

    assert divisions == [], "preview never waits for encoder edges"


@pytest.mark.parametrize("scan_options", [{"markers": {"camera_2": "pfi0"}}], indirect=True)
async def test_open_refuses_a_continuous_scan_whose_recorder_does_not_mark_every_camera(
    instrument: Instrument,
) -> None:
    with pytest.raises(StartupError, match="images camera_1 without a recorder marker"):
        await instrument.open()


async def test_stopping_a_continuous_acquisition_mid_pass_halts_and_restores_the_scan_axis(
    opened_instrument: Instrument, records: SQLiteRecords, writer: _Writer
) -> None:
    instrument = opened_instrument
    await add_task(instrument, end=5000.0)  # a 4.3 mm pass at 1 mm/s
    z_axis = instrument._hal.stage.scanning_axis
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))

    async def scanning() -> None:
        while True:
            if await z_axis.props.get_value("scan_mode") == "CONTINUOUS" and await z_axis.is_moving():
                return
            await asyncio.sleep(0.02)

    await asyncio.wait_for(scanning(), timeout=10)
    await instrument.stop_acquisition()

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.CANCELLED
    assert manifest.volumes[0].datasets["gfp"].status is DatasetStatus.PARTIAL
    assert await z_axis.props.get_value("scan_mode") == "IDLE"
    assert not await z_axis.is_moving()
    assert await z_axis.get_position() < 5000.0, "the pass halts instead of running to its end"
    assert writer.batches == [51]


async def add_line(instrument: Instrument, *, axis: str = "x", y: float = 0, z: float = 0) -> None:
    await instrument.add_task(
        AcquisitionTask(
            id="line",
            xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0, y=y)]),
            z=ZRange(start=z, end=z),
            profiles=["single_gfp"],
            scan=LineScan.model_validate(
                {"camera_rate_fraction": None, "axis": axis, "start": 1000, "end": 1160, "spacing": 80, "runway_s": 0.1}
            ),
        )
    )


@pytest.mark.parametrize("scan_options", [{"axis": "x", "camera_only": True}], indirect=True)
@pytest.mark.parametrize(
    "evidence",
    ["complete", "missing_ttl", "extra_ttl", "unfinished", "truncated", "absent", "missing_fire", "write_failure"],
)
async def test_ao_one_cycle_shortfall_requires_complete_independent_capture(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
) -> None:
    instrument = opened_instrument
    await add_line(instrument)
    generator = instrument._hal.signal_generators["daq"]
    recorder = instrument._hal.recorders["scan_recorder"]
    original_finish = recorder.finish

    async def count_mismatch(timeout_s, *, reconcile_count=False):
        assert timeout_s > 0
        assert reconcile_count
        return GenerationCountDiscrepancy(generated=10, expected=20, samples_per_cycle=10)

    async def finish(timeout_s):
        recorded = await original_finish(timeout_s)
        events = [{"sample": 0, "level": 0, "initial": True}]
        for frame in recorded.frames["camera_1"]:
            events.extend([{"sample": frame.sample - 1, "level": 1}, {"sample": frame.sample + 1, "level": 0}])
        if evidence == "missing_ttl":
            events = events[:-2]
        elif evidence == "extra_ttl":
            events.extend(
                [{"sample": events[-1]["sample"] + 1, "level": 1}, {"sample": events[-1]["sample"] + 2, "level": 0}]
            )
        elif evidence == "unfinished":
            events = events[:-1]
        readback = {
            **recorded.readback,
            "clock_lines": ["/Dev1/port0/line0"],
            "digital_events": {"/Dev1/port0/line0": events},
        }
        if evidence == "truncated":
            readback["digital_events_truncated"] = True
        elif evidence == "absent":
            readback.pop("digital_events")
        updates = {"readback": readback}
        if evidence == "missing_fire":
            updates["frames"] = {"camera_1": recorded.frames["camera_1"][:-1]}
        return recorded.model_copy(update=updates)

    if evidence == "write_failure":

        async def close_failure():
            raise RuntimeError("writer failed to flush")

        monkeypatch.setattr(instrument._hal.cameras["camera_1"], "close_stack", close_failure)
    monkeypatch.setattr(generator, "wait_until_done", count_mismatch)
    monkeypatch.setattr(recorder, "finish", finish)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    scan = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert scan["generation_count"] == {"generated": 10, "expected": 20, "samples_per_cycle": 10}
    assert writer.batches == [2]
    if evidence == "complete":
        assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
        assert manifest.volumes[0].status is VolumeStatus.COMPLETED
        assert len(manifest.volumes[0].warnings) == 1
        assert "electrical TTL/FIRE records verified" in manifest.volumes[0].warnings[0]
        assert scan["recorded"]["warnings"] == manifest.volumes[0].warnings
    else:
        assert manifest.status is AcquisitionStatus.FAILED
        assert manifest.volumes[0].status is VolumeStatus.FAILED


@pytest.mark.parametrize("scan_options", [{"axis": "x", "camera_only": True}], indirect=True)
async def test_ao_count_reconciliation_accepts_unused_wired_clock_lines(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single-camera pass on a dual-camera rig must reconcile when the second loopback stays LOW."""
    instrument = opened_instrument
    await add_line(instrument)
    generator = instrument._hal.signal_generators["daq"]
    recorder = instrument._hal.recorders["scan_recorder"]
    original_finish = recorder.finish

    async def count_mismatch(_timeout_s, *, reconcile_count=False):
        assert reconcile_count
        return GenerationCountDiscrepancy(generated=10, expected=20, samples_per_cycle=10)

    async def finish(timeout_s):
        recorded = await original_finish(timeout_s)
        events = [{"sample": 0, "level": 0, "initial": True}]
        for frame in recorded.frames["camera_1"]:
            events.extend([{"sample": frame.sample - 1, "level": 1}, {"sample": frame.sample + 1, "level": 0}])
        readback = {
            **recorded.readback,
            "clock_lines": ["/Dev1/port0/line0", "/Dev1/port0/line1"],
            "digital_events": {
                "/Dev1/port0/line0": events,
                "/Dev1/port0/line1": [{"sample": 0, "level": 0, "initial": True}],
            },
        }
        return recorded.model_copy(update={"readback": readback})

    monkeypatch.setattr(generator, "wait_until_done", count_mismatch)
    monkeypatch.setattr(recorder, "finish", finish)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    assert manifest.volumes[0].status is VolumeStatus.COMPLETED
    assert len(manifest.volumes[0].warnings) == 1
    assert "electrical TTL/FIRE records verified" in manifest.volumes[0].warnings[0]


@pytest.mark.parametrize("scan_options", [{"axis": "x", "camera_only": True}], indirect=True)
async def test_explicit_target_frame_rate_rejects_slower_camera_readout_limit(
    opened_instrument: Instrument, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = opened_instrument
    await instrument.add_task(
        AcquisitionTask(
            id="fast-scan",
            xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0.0, y=0.0)]),
            profiles=["single_gfp"],
            z=ZRange(start=0.0, end=0.0),
            scan=LineScan.model_validate(
                {
                    "axis": "x",
                    "start": 1000.0,
                    "end": 1160.0,
                    "spacing": 80.0,
                    "runway_s": 0.1,
                    "target_frame_rate_hz": 150.0,
                    "camera_rate_fraction": None,
                }
            ),
        )
    )

    async def get_value(name: str):
        if name == "acquisition_rate_limit_hz":
            return 10.0
        if name == "exposure_time_ms":
            return 3.5
        raise AssertionError(f"unexpected property query: {name}")

    await instrument.set_active_profile("single_gfp")
    monkeypatch.setattr(instrument._hal.cameras["camera_1"].props, "get_value", get_value)
    with pytest.raises(OperationRejectedError, match="max acquisition rate"):
        await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_x_line_moves_only_x_and_persists_physical_scan(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument

    async def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("held axes must not receive a motion command")

    monkeypatch.setattr(instrument._hal.stage.y, "move_abs", forbidden)
    monkeypatch.setattr(instrument._hal.stage.z, "move_abs", forbidden)
    divisions = record_paced_starts(instrument, monkeypatch)
    await add_line(instrument)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    assert manifest.volumes[0].scan is not None
    assert manifest.volumes[0].frames_total == 2
    assert writer.batches == [2]
    assert divisions == [EdgeDivision(cycles=2, divider=4, initial_delay=6)]
    assert await instrument._hal.stage.x.get_position() == pytest.approx(1260)
    record = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert record["axis"] == "x_axis"
    assert record["line_scan"]["end"] == 1160


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
@pytest.mark.parametrize(("axis", "y", "error"), [("y", 0, "configured for X"), ("x", 10, "held Y")])
async def test_line_preflight_refuses_wrong_axis_or_moved_hold_before_capture(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    axis: str,
    y: float,
    error: str,
) -> None:
    instrument = opened_instrument
    await add_line(instrument, axis=axis, y=y)
    with pytest.raises(OperationRejectedError, match=error):
        await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    assert not await records.acquisitions.list_manifests()
    assert await instrument._hal.stage.x.get_position() == 0
    assert writer.batches == []


@pytest.mark.parametrize("scan_options", [{"axis": "x", "mode": "free_run"}], indirect=True)
async def test_free_run_line_without_dwell_time_is_refused_before_motion(
    opened_instrument: Instrument, records: SQLiteRecords, writer: _Writer
) -> None:
    instrument = opened_instrument
    await add_line(instrument)
    task = instrument.state.value.plan[0]
    assert task.scan is not None
    # Automatic camera timing is deferred until the profile is applied; a missing dwell time is not.
    await instrument.update_task(task.id, TaskPatch(scan=task.scan.model_copy(update={"camera_rate_fraction": 0.95})))
    with pytest.raises(OperationRejectedError, match="need dwell_time_ms or target_frame_rate_hz"):
        await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    assert not await records.acquisitions.list_manifests()
    assert await instrument._hal.stage.x.get_position() == 0
    assert writer.batches == []


async def add_free_run_line(instrument: Instrument, *, dwell_time_ms: float = 100.0) -> None:
    await add_line(instrument)
    task = instrument.state.value.plan[0]
    assert task.scan is not None
    await instrument.update_task(
        task.id, TaskPatch(scan=task.scan.model_copy(update={"dwell_time_ms": dwell_time_ms, "runway_s": 1.0}))
    )


def report_ttl_sample_rate(instrument: Instrument, monkeypatch: pytest.MonkeyPatch, rate_hz: float) -> None:
    """Pin the DI sample rate the recorder reports, so planner limits can be placed exactly."""
    props = instrument._hal.recorders["scan_recorder"].props
    original = props.get_value

    async def get_value(name: str) -> object:
        return rate_hz if name == "sample_rate_hz" else await original(name)

    monkeypatch.setattr(props, "get_value", get_value)


@pytest.mark.parametrize("scan_options", [{"axis": "x", "mode": "free_run"}], indirect=True)
async def test_free_run_line_plans_speed_from_dwell_and_bounds_frames_per_camera(
    opened_instrument: Instrument, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = opened_instrument
    await add_free_run_line(instrument, dwell_time_ms=100.0)
    report_ttl_sample_rate(instrument, monkeypatch, 10_000.0)
    rate_hz = await instrument._hal.cameras["camera_1"].props.get_value("acquisition_rate_limit_hz")

    planned, violations = await instrument._plan_volume_pass(instrument.planned_volumes.value[0])

    assert violations == []
    assert planned is not None
    assert planned.free_run is not None
    assert planned.speed == pytest.approx(800.0), "80 um per 100 ms dwell"
    assert planned.free_run.n_planes == 2
    assert planned.free_run.ttl_division.cycles == 3
    assert planned.free_run.ttl_division.divider == 4
    assert planned.free_run.max_frames == {"camera_1": math.ceil(rate_hz * planned.timeout_s)}


@pytest.mark.parametrize("scan_options", [{"axis": "x", "mode": "free_run"}], indirect=True)
async def test_free_run_line_is_refused_when_the_recorder_does_not_report_its_sample_rate(
    opened_instrument: Instrument, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = opened_instrument
    await add_free_run_line(instrument)
    props = instrument._hal.recorders["scan_recorder"].props
    original = props.get_value

    async def get_value(name: str) -> object:
        if name == "sample_rate_hz":
            raise KeyError(name)
        return await original(name)

    monkeypatch.setattr(props, "get_value", get_value)

    planned, violations = await instrument._plan_volume_pass(instrument.planned_volumes.value[0])

    assert planned is None
    assert any("sample_rate_hz" in violation for violation in violations), violations


@pytest.mark.parametrize("scan_options", [{"axis": "x", "free_run": {}}], indirect=True)
async def test_free_run_line_plans_from_dwell_and_captures_through_the_free_run_path(
    opened_instrument: Instrument, records: SQLiteRecords, free_running_camera: "_FreeRunningCamera", tmp_path: Path
) -> None:
    instrument = opened_instrument
    await add_free_run_line(instrument, dwell_time_ms=100.0)
    planned, violations = await instrument._plan_volume_pass(instrument.planned_volumes.value[0])
    assert violations == []
    assert planned is not None
    assert planned.free_run is not None

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=30)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest
    assert free_running_camera.opened_frames == [planned.free_run.max_frames["camera_1"]], "writer sized by the planner"
    assert free_running_camera.batches == [(planned.free_run.max_frames["camera_1"], TriggerMode.OFF)]
    (scan_path,) = (tmp_path / "data").rglob("scan.json")
    block = json.loads(scan_path.read_text())["free_run"]
    assert block["dwell_time_ms"] == pytest.approx(100.0), "the operator's dwell reaches scan.json"
    assert block["plane_spacing_um"] == pytest.approx(80.0)
    assert block["stage_speed_um_s"] == pytest.approx(800.0)
    with np.load(scan_path.parent / block["events_file"]) as events:
        assert len(events["virtual_ttl_s"]) == planned.free_run.n_planes + 1, "a TTL on every plane boundary"


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_cancelling_x_line_halts_x_and_keeps_y_z_fixed(
    opened_instrument: Instrument, records: SQLiteRecords, writer: _Writer
) -> None:
    instrument = opened_instrument
    await instrument.add_task(
        AcquisitionTask(
            id="line",
            xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0, y=0)]),
            z=ZRange(start=0, end=0),
            profiles=["single_gfp"],
            scan=LineScan(camera_rate_fraction=None, axis="x", start=1000, end=9000, spacing=80, runway_s=0.1),
        )
    )
    axis = instrument._hal.stage.x
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))

    async def scanning() -> None:
        while True:
            if await axis.props.get_value("scan_mode") == "CONTINUOUS" and await axis.is_moving():
                return
            await asyncio.sleep(0.02)

    await asyncio.wait_for(scanning(), timeout=10)
    await instrument.stop_acquisition()
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.CANCELLED
    assert not await axis.is_moving()
    assert await axis.get_position() < 9000
    assert await axis.props.get_value("scan_mode") == "IDLE"
    assert await instrument._hal.stage.y.get_position() == 0
    assert await instrument._hal.stage.z.get_position() == 0
    assert await instrument._hal.recorders["scan_recorder"].get_state() == "idle"
    assert writer.batches == [100]


@pytest.mark.parametrize("limits", [(83.0, 100.0), (40.0, 83.0), (None, 83.0)])
async def test_automatic_rate_uses_slowest_camera_and_rejects_missing_timing(
    opened_instrument: Instrument, monkeypatch: pytest.MonkeyPatch, limits: tuple[float | None, float]
) -> None:
    instrument = opened_instrument
    with monkeypatch.context() as patch:
        profile = instrument.active_profile.model_copy(update={"channels": ["a", "b"]})
        patch.setattr(instrument, "_channel_config", lambda uid: SimpleNamespace(detection=uid))
        for uid, limit in zip(("a", "b"), limits, strict=True):

            async def get_value(name, result=limit):
                assert name == "acquisition_rate_limit_hz"
                return result

            patch.setitem(instrument._hal.cameras, uid, SimpleNamespace(props=SimpleNamespace(get_value=get_value)))
        rate, errors = await instrument._camera_scan_rate(profile, 0.95, 0.05)
        if limits[0] is None:
            assert rate is None
            assert errors
        else:
            assert not errors
            assert rate == pytest.approx(min(limits[0], limits[1]) * 0.95 / 1.05)


@pytest.mark.parametrize("scan_options", [{"missing_frames": {"camera_1": [1]}}], indirect=True)
async def test_incomplete_camera_pass_preserves_recorder_evidence(
    opened_instrument: Instrument, records: SQLiteRecords, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = opened_instrument
    await add_task(instrument)

    async def incomplete(*_args: Any) -> None:
        raise RuntimeError("scan stopped with missing camera frames")

    monkeypatch.setattr(instrument, "_await_pass", incomplete)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.FAILED
    report = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan_failure.json").read_text())
    assert report["error"] == "scan stopped with missing camera frames"
    assert report["division"]["cycles"] == 2
    assert "expected 2 exposures, recorded 1" in report["recorder_error"]
    assert await instrument._hal.recorders["scan_recorder"].get_state() == "idle"
    laser = instrument._hal.lasers["laser_488"]
    assert not (await laser.props.get("is_output_enabled")).ok["is_output_enabled"].value


async def test_window_is_armed_before_cameras_and_motion(
    opened_instrument: Instrument,
    writer: _Writer,
    records: SQLiteRecords,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    axis = instrument._hal.stage.scanning_axis
    generator = instrument._hal.signal_generators["daq"]
    info = await axis.get_continuous_scan_info()
    pacing = await generator.get_edge_pacing()
    assert info is not None
    assert pacing is not None
    events = []

    async def window_info():
        return info.model_copy(update={"window_available": True})

    async def window_pacing():
        return pacing.model_copy(update={"window_source": "pfi6"})

    async def arm(start, end):
        events.append(("window", start, end))

    original_start = axis.start_continuous_scan
    original_batch = writer.begin_batch
    original_paced = generator.start_paced
    original_wait = generator.wait_until_done

    async def start(target):
        events.append(("motion", target))
        await original_start(target)

    async def batch(frames):
        events.append(("camera", frames))
        await original_batch(frames)

    async def start_paced(division: EdgeDivision):
        events.append(("paced", division))
        return await original_paced(division)

    async def wait_until_done(timeout_s: float, **kwargs):
        events.append(("wait_done", timeout_s > 0))
        return await original_wait(timeout_s, **kwargs)

    monkeypatch.setattr(axis, "get_continuous_scan_info", window_info)
    monkeypatch.setattr(generator, "get_edge_pacing", window_pacing)
    monkeypatch.setattr(generator, "start_paced", start_paced)
    monkeypatch.setattr(generator, "wait_until_done", wait_until_done)
    monkeypatch.setattr(axis, "arm_scan_window", arm)
    monkeypatch.setattr(axis, "start_continuous_scan", start)
    monkeypatch.setattr(instrument._hal.cameras["camera_1"], "begin_batch", batch)
    await add_task(instrument)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED
    assert events[:3] == [
        ("window", 1000, 1160),
        ("camera", 2),
        ("paced", EdgeDivision(cycles=2, divider=4, initial_delay=2)),
    ]
    assert events[3][0] == "motion"
    assert events[4] == ("wait_done", True)
    scan = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert scan["plan"]["window"] == [1000, 1160]
    assert scan["plan"]["division"]["initial_delay"] == 2


@pytest.mark.parametrize("fail", [False, True])
async def test_continuous_progress_uses_first_camera_before_completion(fail: bool) -> None:
    """Progress must advance during a pass, including one that subsequently loses a camera."""
    count = 0

    async def count_a() -> int:
        nonlocal count
        count += 5
        return count

    count_b = AsyncMock(side_effect=AssertionError("second camera must not be queried for progress"))

    async def state() -> CaptureState:
        if count >= 15:
            if fail:
                raise RuntimeError("camera failed")
            return CaptureState.DONE
        return CaptureState.COLLECTING

    async def moving() -> bool:
        return count < 15

    update = AsyncMock()
    instrument = SimpleNamespace(_update_acquisition=update)
    channels = {
        "a": SimpleNamespace(
            camera=SimpleNamespace(captured_frames=count_a, capture_state=AsyncMock(return_value=CaptureState.DONE))
        ),
        "b": SimpleNamespace(camera=SimpleNamespace(captured_frames=count_b, capture_state=state)),
    }
    planned = SimpleNamespace(timeout_s=2, division=SimpleNamespace(cycles=20))
    manifest = object()
    run = Instrument._await_pass(
        cast("Instrument", instrument),
        cast("Mapping[str, Channel]", channels),
        cast("ContinuousAxisHandle", SimpleNamespace(continuous_scan_moving=moving)),
        cast("ContinuousPass", planned),
        cast("AcquisitionManifest", manifest),
    )
    if fail:
        with pytest.raises(RuntimeError, match="camera failed"):
            await run
    else:
        await run
    # A complete pass publishes its final count; a failed one does not.
    assert [call.kwargs["frames_captured"] for call in update.call_args_list] == [5, 10, 15, *([] if fail else [20])]
    assert all(call.args == (manifest,) for call in update.call_args_list)
    count_b.assert_not_awaited()


async def test_complete_capture_with_spatial_warnings_finishes_volume(
    opened_instrument: Instrument,
    writer: _Writer,
    records: SQLiteRecords,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await add_task(instrument)
    recorder = instrument._hal.recorders["scan_recorder"]
    original = recorder.finish
    warning = "camera_1: 1 exposure gaps differ from the spacing 80 by more than 5 (worst by 10)"

    async def finish(timeout_s):
        recorded = await original(timeout_s)
        return recorded.model_copy(update={"violations": [warning], "warnings": [warning]})

    monkeypatch.setattr(recorder, "finish", finish)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED
    assert manifest.failure is None
    assert manifest.volumes[0].status is VolumeStatus.COMPLETED
    assert manifest.volumes[0].warnings == [warning]
    assert writer.batches == [2]
    assert manifest.volumes[0].datasets["gfp"].status is DatasetStatus.COMPLETED
    scan = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert scan["recorded"]["warnings"] == [warning]
    assert scan["recorded"]["violations"] == [warning]


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_target_frame_rate_controls_speed_without_querying_camera_limit(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await add_line(instrument)
    task = instrument.state.value.plan[0]
    assert task.scan is not None
    await instrument.update_task(
        task.id,
        TaskPatch(
            scan=task.scan.model_copy(
                update={
                    "target_frame_rate_hz": 5,
                    "runway_s": 1,
                    "camera_rate_fraction": 0.95,
                }
            )
        ),
    )
    query = AsyncMock(side_effect=AssertionError("explicit targets must not query SDK timing"))
    monkeypatch.setattr(instrument, "_camera_scan_rate", query)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    report = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert report["plan"]["speed"] == pytest.approx(400)  # 80 um * 5 Hz, independent of profile's 12.5 Hz.
    assert report["line_scan"]["target_frame_rate_hz"] == 5
    query.assert_not_awaited()
    assert writer.batches == [2]


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
@pytest.mark.parametrize("start_warning", [False, True])
async def test_x_scan_array_positions_y_between_sweeps_and_keeps_z_fixed(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    monkeypatch: pytest.MonkeyPatch,
    start_warning: bool,
) -> None:
    instrument = opened_instrument
    await _add_y_stack(instrument, end=250.0, step=100.0)
    rows = instrument.planned_volumes.value
    assert [v.y for v in rows] == [0, 100, 200]
    y_moves, sweep_y = [], []
    y_axis = instrument._hal.stage.y
    original_move = y_axis.move_abs
    original_start = instrument._hal.stage.x.start_continuous_scan
    warning = "camera_1: first exposure is outside the predicted position range"
    if start_warning:
        recorder = instrument._hal.recorders["scan_recorder"]
        original_finish = recorder.finish

        async def finish(*args, **kwargs):
            recorded = await original_finish(*args, **kwargs)
            return recorded.model_copy(update={"violations": [warning], "warnings": [warning]})

        monkeypatch.setattr(recorder, "finish", finish)

    async def move_y(target, **kwargs):
        assert await instrument._hal.stage.x.props.get_value("scan_mode") == "IDLE"
        assert await instrument._hal.recorders["scan_recorder"].get_state() == "idle"
        y_moves.append(target)
        await original_move(target, **kwargs)

    async def start_sweep(target):
        sweep_y.append(await y_axis.get_position())
        assert not await y_axis.is_moving()
        await original_start(target)

    async def forbidden_z(*_args, **_kwargs):
        pytest.fail("Z must not move in an X-Scan array")

    monkeypatch.setattr(y_axis, "move_abs", move_y)
    monkeypatch.setattr(instrument._hal.stage.z, "move_abs", forbidden_z)
    monkeypatch.setattr(instrument._hal.stage.x, "start_continuous_scan", start_sweep)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    assert y_moves == [100, 200]
    assert sweep_y == [0, 100, 200]
    assert [v.y for v in manifest.volumes] == [0, 100, 200]
    assert all(
        v.scan is not None and v.scan.y_stack is not None and v.scan.y_stack.step == 100 for v in manifest.volumes
    )
    assert all(v.warnings == ([warning] if start_warning else []) for v in manifest.volumes)
    assert writer.batches == [2, 2, 2]


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_cancelling_array_during_y_positioning_halts_y(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await _add_y_stack(instrument, start=100.0, end=100.0)
    moving = asyncio.Event()
    halt = AsyncMock()

    async def move_y(*_args, **_kwargs):
        moving.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(instrument._hal.stage.y, "move_abs", move_y)
    monkeypatch.setattr(instrument._hal.stage.y, "halt", halt)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(moving.wait(), timeout=5)
    await instrument.stop_acquisition()
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.CANCELLED
    halt.assert_awaited_once()
    assert writer.batches == []


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_explicit_target_rejects_exposure_longer_than_target_period(
    opened_instrument: Instrument,
    writer: _Writer,
) -> None:
    instrument = opened_instrument
    await add_line(instrument)
    await instrument.set_device_properties("camera_1", {"exposure_time_ms": 100})
    task = instrument.state.value.plan[0]
    assert task.scan is not None
    await instrument.update_task(
        task.id,
        TaskPatch(
            scan=task.scan.model_copy(
                update={
                    "target_frame_rate_hz": 20,
                    "runway_s": 1,
                }
            )
        ),
    )
    with pytest.raises(OperationRejectedError, match="exposure must be shorter"):
        await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    assert writer.batches == []


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_diagnostic_run_continues_after_strip_error_and_logs_it_once(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await _add_y_stack(instrument, end=200.0, step=100.0)
    recorder = instrument._hal.recorders["scan_recorder"]
    finish = recorder.finish
    calls = 0

    async def fail_first_recording(*args, **kwargs):
        nonlocal calls
        recorded = await finish(*args, **kwargs)
        calls += 1
        if calls == 1:
            raise RuntimeError("simulated marker read failure")
        return recorded

    monkeypatch.setattr(recorder, "finish", fail_first_recording)
    await instrument.set_continue_on_error_next(True)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    assert started.continue_on_error
    assert not instrument.continue_on_error_next
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    assert [v.status for v in manifest.volumes] == [VolumeStatus.FAILED, VolumeStatus.COMPLETED, VolumeStatus.COMPLETED]
    assert manifest.volumes[0].datasets["gfp"].status is DatasetStatus.PARTIAL
    assert writer.batches == [2, 2, 2]
    diagnostic = json.loads((tmp_path / "data/run/diagnostics.json").read_text())
    assert diagnostic["continue_on_error"] is True
    assert len(diagnostic["errors"]) == 1
    assert diagnostic["errors"][0]["volume_index"] == 0
    assert diagnostic["errors"][0]["message"] == "simulated marker read failure"
    assert instrument.activity.value.kind == "idle"


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_diagnostic_mode_does_not_continue_after_cleanup_failure(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await _add_y_stack(instrument, end=100.0, step=100.0)
    teardown = instrument._teardown_capture

    async def cleanup_failure(*args, **kwargs):
        errors = await teardown(*args, **kwargs)
        return [*errors, RuntimeError("simulated window reset failure")]

    monkeypatch.setattr(instrument, "_teardown_capture", cleanup_failure)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE, continue_on_error=True))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.FAILED
    assert [v.status for v in manifest.volumes] == [VolumeStatus.FAILED, VolumeStatus.SKIPPED]
    assert writer.batches == [2]


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_diagnostic_mode_never_swallows_operator_cancellation(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await add_line(instrument)
    entering = asyncio.Event()

    async def wait_for_cancel(*_args, **_kwargs):
        entering.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(instrument, "_position_volume", wait_for_cancel)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE, continue_on_error=True))
    await asyncio.wait_for(entering.wait(), timeout=5)
    await instrument.stop_acquisition()
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.CANCELLED
    assert writer.batches == []


async def test_finish_failure_preserves_recorded_exposures(opened_instrument, records, writer, tmp_path, monkeypatch):
    instrument = opened_instrument
    await add_task(instrument)
    axis = instrument._hal.stage.scanning_axis
    monkeypatch.setattr(axis, "finish_continuous_scan", AsyncMock(side_effect=RuntimeError("endpoint unsettled")))
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.FAILED
    scan = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert scan["final"]["error"] == "endpoint unsettled"
    assert len(scan["recorded"]["frames"]["camera_1"]) == 2
    assert writer.batches == [2]


async def _add_y_stack(instrument: Instrument, *, start: float = 0.0, end: float = 100.0, step: float = 100.0) -> None:
    await add_line(instrument)
    task = instrument.state.value.plan[0]
    assert task.scan is not None
    scan = task.scan.model_copy(update={"y_stack": YScanRows(start=start, end=end, step=step)})
    await instrument.update_task(task.id, TaskPatch(scan=scan))


async def _wait_paused(instrument: Instrument) -> None:
    paused = asyncio.Event()

    def check(activity: object) -> None:
        if (
            isinstance(activity, CaptureActivity)
            and activity.acquisition is not None
            and activity.acquisition.phase is AcquisitionPhase.PAUSED
        ):
            paused.set()

    check(instrument.activity.value)
    unsub = instrument.activity.subscribe(check)
    try:
        await asyncio.wait_for(paused.wait(), timeout=5)
    finally:
        unsub()


@pytest.mark.parametrize(
    ("count", "moving", "message", "accepted"),
    [
        (4998, False, "delivered no frame within 10000 ms: Frame timeout", True),
        (4989, False, "delivered no frame within 10000 ms: Frame timeout", False),
        (0, False, "delivered no frame within 10000 ms: Frame timeout", False),
        (4998, True, "delivered no frame within 10000 ms: Frame timeout", False),
        (4998, False, "writer failed", False),
    ],
)
async def test_pass_tolerates_only_small_terminal_frame_timeouts(count, moving, message, accepted):
    instrument = SimpleNamespace(_update_acquisition=AsyncMock())
    channels = {
        "a": SimpleNamespace(
            camera=SimpleNamespace(
                captured_frames=AsyncMock(return_value=count),
                capture_state=AsyncMock(side_effect=RuntimeError(message)),
            )
        )
    }
    run = Instrument._await_pass(
        cast("Any", instrument),
        cast("Any", channels),
        cast("Any", SimpleNamespace(continuous_scan_moving=AsyncMock(return_value=moving))),
        cast("Any", SimpleNamespace(timeout_s=2, division=SimpleNamespace(cycles=5000))),
        cast("Any", object()),
    )
    if accepted:
        assert await run == {"a": count}
        assert instrument._update_acquisition.await_args.kwargs == {"frames_captured": count}
    else:
        with pytest.raises(RuntimeError, match=message):
            await run


@pytest.mark.parametrize("recorded_count", [4998, 4997])
def test_shortfall_requires_matching_exposure_evidence(recorded_count):

    shortage = "camera_1: expected 5000 exposures, recorded 4998"
    other_error = "exposure preceded recording"
    recorded = RecordedPass.model_construct(
        frames={"camera_1": [None] * recorded_count},
        violations=[shortage, other_error],
        warnings=[],
    )
    if recorded_count != 4998:
        # A violation (not a raise) so scan.json is still written before the pass fails.
        result = _warn_frame_shortfalls(recorded, {"camera_1": 4998}, 5000)
        assert any("exposure records disagree" in error for error in result.errors)
    else:
        result = _warn_frame_shortfalls(recorded, {"camera_1": 4998}, 5000)
        assert result.errors == [other_error]
        assert shortage in result.warnings
        assert recorded.warnings == []


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
@pytest.mark.parametrize("action", ["resume", "stop"])
async def test_xy_scan_pause_then_resume_or_stop(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    instrument = opened_instrument
    await _add_y_stack(instrument, end=200.0)
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    original_capture = instrument._capture_continuous
    calls = 0

    async def gated_capture(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            first_started.set()
            await release_first.wait()
        return await original_capture(*args, **kwargs)

    monkeypatch.setattr(instrument, "_capture_continuous", gated_capture)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(first_started.wait(), timeout=5)
    await instrument.pause_acquisition()
    release_first.set()
    await _wait_paused(instrument)
    assert writer.batches == [2]

    if action == "resume":
        await instrument.resume_acquisition()
        await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
        manifest = await records.acquisitions.get(started.id)
        assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
        assert [v.status for v in manifest.volumes] == [VolumeStatus.COMPLETED] * 3
        assert writer.batches == [2, 2, 2]
    else:
        await instrument.stop_acquisition()
        manifest = await records.acquisitions.get(started.id)
        assert manifest.status is AcquisitionStatus.CANCELLED
        assert [v.status for v in manifest.volumes] == [
            VolumeStatus.COMPLETED,
            VolumeStatus.CANCELLED,
            VolumeStatus.CANCELLED,
        ]
        assert writer.batches == [2]


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
@pytest.mark.usefixtures("writer")
async def test_pause_time_does_not_count_toward_dark_frame_threshold(
    opened_instrument: Instrument,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await _add_y_stack(instrument, end=200.0)
    await instrument.update_task(
        instrument.state.value.plan[0].id, TaskPatch(acquire_dark_frames=True, dark_frame_count=2)
    )
    first_started, release_first = asyncio.Event(), asyncio.Event()
    original_capture = instrument._capture_continuous

    async def gated_capture(*args, **kwargs):
        if not first_started.is_set():
            first_started.set()
            await release_first.wait()
        return await original_capture(*args, **kwargs)

    finalize = AsyncMock(side_effect=lambda manifest, *_: manifest)
    monkeypatch.setattr(instrument, "_capture_continuous", gated_capture)
    monkeypatch.setattr(instrument, "_capture_dark_frames", AsyncMock(return_value="2026-01-01T00:00:00+00:00"))
    monkeypatch.setattr(instrument, "_finalize_darkfield_metadata", finalize)
    started_at = time.monotonic()
    await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(first_started.wait(), timeout=5)
    await instrument.pause_acquisition()
    release_first.set()
    await _wait_paused(instrument)
    await asyncio.sleep(1.5)
    await instrument.resume_acquisition()
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)

    wall_s = time.monotonic() - started_at
    assert finalize.await_args is not None
    assert finalize.await_args.args[2].task_scan_duration_s < wall_s - 1.4


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_line_scan_writes_camera_sampling_yz_to_open_stack_and_scan_json(
    opened_instrument: Instrument,
    writer: _Writer,
    tmp_path: Path,
) -> None:
    instrument = opened_instrument
    await add_line(instrument)
    task = instrument.state.value.plan[0]
    assert task.scan is not None
    await instrument.update_task(
        task.id,
        TaskPatch(
            scan=task.scan.model_copy(update={"camera_sampling_yz": {"camera_1": CameraSamplingYZ(y=0.21, z=0.18)}})
        ),
    )
    await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    assert writer.opened_kwargs[0]["voxel_size_yx"] == (0.18, 0.21)
    scan_json = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert scan_json["camera_sampling_yz"]["camera_1"] == {"y": 0.21, "z": 0.18}


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_line_scan_without_camera_sampling_keeps_magnification_voxel_size(
    opened_instrument: Instrument,
    writer: _Writer,
    tmp_path: Path,
) -> None:
    await add_line(opened_instrument)
    await opened_instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(opened_instrument.wait_acquisition(), timeout=10)
    assert "voxel_size_yx" not in writer.opened_kwargs[0]
    scan_json = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan.json").read_text())
    assert scan_json["camera_sampling_yz"] == {}


@pytest.mark.parametrize(
    ("camera_id", "index", "expected_y"),
    [("camera_1", 1, 0.195), ("cam_1", 0, 0.195), ("cam1", 1, 0.195), ("camera_2", 0, 0.293), ("left", 1, 0.293)],
)
def test_default_camera_sampling_yz_names(camera_id: str, index: int, expected_y: float) -> None:
    assert default_camera_sampling_yz(camera_id, index).y == expected_y


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
@pytest.mark.usefixtures("writer")
async def test_continuous_capture_disables_lasers_before_window_disarm(
    opened_instrument: Instrument,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await add_line(instrument)
    events: list[str] = []
    axis = instrument._hal.stage.x
    laser = instrument._all_lasers()[0].laser
    orig_disarm, orig_call = axis.disarm_scan_window, laser.call

    async def track_disarm() -> None:
        events.append("disarm")
        await orig_disarm()

    async def track_laser_call(cmd: str, *args: object, **kwargs: object) -> object:
        if cmd == "output_disable":
            events.append("laser_off")
        return await orig_call(cmd, *args, **kwargs)

    monkeypatch.setattr(axis, "disarm_scan_window", track_disarm)
    monkeypatch.setattr(laser, "call", track_laser_call)
    await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    assert "disarm" in events
    assert events.index("laser_off") < events.index("disarm")


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_overlapped_y_pre_move_runs_with_close_stacks_after_lasers_off(
    opened_instrument, records, writer, monkeypatch
):
    instrument = opened_instrument
    await _add_y_stack(instrument)
    close_started = asyncio.Event()
    y_moved_during_close = asyncio.Event()
    y_moves: list[float] = []
    original_close = instrument._close_stacks
    original_move_y = instrument._hal.stage.y.move_abs

    async def tracked_close(chans):
        if not y_moves:
            close_started.set()
            await asyncio.wait_for(y_moved_during_close.wait(), timeout=5)
        return await original_close(chans)

    async def tracked_move_y(target, **kwargs):
        assert not await instrument._hal.lasers["laser_488"].props.get_value("is_output_enabled")
        y_moves.append(target)
        await original_move_y(target, **kwargs)
        if close_started.is_set():
            y_moved_during_close.set()

    monkeypatch.setattr(instrument, "_close_stacks", tracked_close)
    monkeypatch.setattr(instrument._hal.stage.y, "move_abs", tracked_move_y)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=15)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    assert y_moved_during_close.is_set()
    assert y_moves == [100]
    assert writer.batches == [2, 2]


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_xyz_stack_completes_y_strips_before_stepping_z(opened_instrument, records, writer, monkeypatch):
    instrument = opened_instrument
    await _add_y_stack(instrument)
    task = instrument.state.value.plan[0]
    await instrument.update_task(
        task.id, TaskPatch(scan=task.scan.model_copy(update={"z_stack": ZScanPlanes(start=0, end=100, step=100)}))
    )
    volumes = instrument.planned_volumes.value
    assert [(v.y, v.z_start) for v in volumes] == [(0, 0), (100, 0), (0, 100), (100, 100)]
    assert ZScanPlanes(start=17600, end=19800, step=200).positions == list(range(17600, 19801, 200))
    z_moves = []
    original_move = instrument._hal.stage.z.move_abs

    async def move_z(target, **kwargs):
        assert not await instrument._hal.lasers["laser_488"].props.get_value("is_output_enabled")
        z_moves.append(target)
        await original_move(target, **kwargs)

    monkeypatch.setattr(instrument._hal.stage.z, "move_abs", move_z)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), 15)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    assert z_moves == [100]
    assert writer.batches == [2] * 4


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_line_moves_z_to_hold_position_before_scanning(opened_instrument, records, writer, monkeypatch):
    instrument = opened_instrument
    await add_line(instrument, z=120)
    z_moves = []
    original_move = instrument._hal.stage.z.move_abs

    async def move_z(target, **kwargs):
        assert not await instrument._hal.lasers["laser_488"].props.get_value("is_output_enabled")
        z_moves.append(target)
        await original_move(target, **kwargs)

    monkeypatch.setattr(instrument._hal.stage.z, "move_abs", move_z)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    assert z_moves == [120]
    assert await instrument._hal.stage.z.get_position() == pytest.approx(120)
    assert writer.batches == [2]


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_held_z_outside_limits_is_rejected_before_motion(opened_instrument, writer):
    instrument = opened_instrument
    upper = await instrument._hal.stage.z.get_upper_limit()
    await add_line(instrument, z=upper + 1)
    before = await instrument._hal.stage.x.get_position()
    with pytest.raises(OperationRejectedError, match="held Z target"):
        await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    assert await instrument._hal.stage.x.get_position() == before
    assert not writer.batches


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_cancel_during_held_z_positioning_halts_z(opened_instrument, records, writer, monkeypatch):
    instrument = opened_instrument
    await add_line(instrument, z=120)
    positioning = asyncio.Event()

    async def moving(*_args, **_kwargs):
        positioning.set()
        await asyncio.Event().wait()

    halt = AsyncMock()
    monkeypatch.setattr(instrument._hal.stage.z, "move_abs", moving)
    monkeypatch.setattr(instrument._hal.stage.z, "halt", halt)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(positioning.wait(), 5)
    await instrument.stop_acquisition()
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.CANCELLED
    halt.assert_awaited_once()
    assert not writer.batches


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_z_stack_outside_limits_is_rejected_before_motion(opened_instrument, writer):
    instrument = opened_instrument
    await add_line(instrument)
    task = instrument.state.value.plan[0]
    upper = await instrument._hal.stage.z.get_upper_limit()
    await instrument.update_task(
        task.id, TaskPatch(scan=task.scan.model_copy(update={"z_stack": ZScanPlanes(start=upper + 1, end=upper + 1)}))
    )
    before = await instrument._hal.stage.x.get_position()
    with pytest.raises(OperationRejectedError, match="stacked Z target"):
        await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    assert await instrument._hal.stage.x.get_position() == before
    assert not writer.batches


@pytest.mark.parametrize("scan_options", [{"axis": "x"}], indirect=True)
async def test_cancel_during_z_positioning_halts_z(opened_instrument, records, writer, monkeypatch):
    instrument = opened_instrument
    await add_line(instrument)
    task = instrument.state.value.plan[0]
    await instrument.update_task(
        task.id, TaskPatch(scan=task.scan.model_copy(update={"z_stack": ZScanPlanes(start=100, end=100)}))
    )
    positioning = asyncio.Event()

    async def moving(*_args, **_kwargs):
        positioning.set()
        await asyncio.Event().wait()

    halt = AsyncMock()
    monkeypatch.setattr(instrument._hal.stage.z, "move_abs", moving)
    monkeypatch.setattr(instrument._hal.stage.z, "halt", halt)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(positioning.wait(), 5)
    await instrument.stop_acquisition()
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.CANCELLED
    halt.assert_awaited_once()
    assert not writer.batches


async def test_nominal_calibration_software_binned_camera_gets_its_line_time_per_stored_row() -> None:
    # 2000 sensor rows read out in 20 ms and binned by 4 in software.
    reported = {"readout_time_ms": 20.0, "output_frame_size_px": {"y": 500, "x": 3200}}

    async def get_value(name: str) -> object:
        return reported[name]

    camera = cast("CameraHandle", SimpleNamespace(props=SimpleNamespace(get_value=get_value)))

    calibration = await _nominal_calibration(camera)

    assert calibration["line_time_s"] == pytest.approx(4e-5), "the resampler delays stored rows, not sensor rows"
    assert calibration["sources"]["line_time_s"] == "nominal", "spread evenly over the rows, not measured"
    assert calibration["sources"]["readout_order"] == "nominal", "top-down is assumed; the camera was not asked"


class _FreeRunningCamera(_Writer):
    """Stands in for a free-running camera's writer: frames keep arriving until ``stop_batch``.

    ``delivered`` are the camera's frame numbers for the frames that reach the writer.
    """

    def __init__(self, root: Path, delivered: list[int]) -> None:
        super().__init__(root)
        self.delivered = delivered
        self.opened_frames: list[int] = []
        self.batches: list[tuple[int, TriggerMode]] = []  # type: ignore[assignment]
        self._stopped = False

    async def open_stack(self, *, storage: StorageSpec, subpath: PurePosixPath, **_kwargs: object) -> LocalLocation:
        if isinstance(num_frames := _kwargs.get("num_frames"), int):
            self.opened_frames.append(num_frames)
        return await super().open_stack(storage=storage, subpath=subpath, **_kwargs)

    async def begin_batch(self, num_frames: int, trigger_mode: TriggerMode = TriggerMode.ON) -> None:
        self.batches.append((num_frames, trigger_mode))
        self._stopped = False

    async def stop_batch(self) -> None:
        self._stopped = True

    async def capture_state(self) -> CaptureState:
        if self._closing:
            return CaptureState.CLOSED
        return CaptureState.DONE if self._stopped else CaptureState.COLLECTING

    async def captured_frames(self) -> int:
        return len(self.delivered)

    async def dropped_frames(self) -> int:
        return self.delivered[-1] - len(self.delivered)

    async def frame_numbers(self) -> FrameNumbers:
        return FrameNumbers(numbers=list(self.delivered), source="camera")


DELIVERED = [n for n in range(1, 26) if n not in (5, 9)]
MAX_FRAMES = 500


@pytest.fixture
async def free_running_camera(
    opened_instrument: Instrument, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> _FreeRunningCamera:
    fake = _FreeRunningCamera(tmp_path / "data", list(DELIVERED))
    camera = opened_instrument._hal.cameras["camera_1"]
    for name in (
        "check_writable",
        "open_stack",
        "begin_batch",
        "stop_batch",
        "capture_state",
        "captured_frames",
        "dropped_frames",
        "frame_numbers",
        "close_stack",
        "release_writer",
    ):
        monkeypatch.setattr(camera, name, getattr(fake, name))
    return fake


def plan_free_run(instrument: Instrument, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin a free-run plan on the triggered pass (one plane per planned frame) so capture tests control it exactly."""
    original = instrument._plan_volume_pass

    async def plan(volume: "PlannedVolume") -> "tuple[ContinuousPass | None, list[str]]":
        planned, violations = await original(volume)
        if planned is None:
            return None, violations
        free = FreeRunPlan(
            plane_spacing=volume.z_step,
            dwell_time_s=volume.z_step / planned.speed,
            n_planes=volume.frames_total,
            max_frames={"camera_1": MAX_FRAMES},
            ttl_division=planned.division.model_copy(update={"cycles": volume.frames_total + 1}),
            warnings=("dwell is under two frame periods",),
        )
        return replace(planned, free_run=free), violations

    monkeypatch.setattr(instrument, "_plan_volume_pass", plan)


@pytest.mark.parametrize("scan_options", [{"free_run": {}}], indirect=True)
async def test_free_run_pass_writes_every_frame_time_ttl_and_drop_per_the_contract(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    free_running_camera: _FreeRunningCamera,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    plan_free_run(instrument, monkeypatch)
    divisions = record_paced_starts(instrument, monkeypatch)
    generator = instrument._hal.signal_generators["daq"]
    profile_signals = instrument._store.value.imaging.profiles["single_gfp"].sync["daq"]
    loaded: list[Signals] = []
    load = generator.load

    async def record_load(signals: Signals) -> None:
        loaded.append(signals)
        await load(signals)

    monkeypatch.setattr(generator, "load", record_load)
    await add_task(instrument)

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=20)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED
    assert any("2 frames dropped (frame numbers 5, 9)" in w for w in manifest.volumes[0].warnings)
    assert "dwell is under two frame periods" in manifest.volumes[0].warnings, "planner warnings are kept"
    assert free_running_camera.opened_frames == [MAX_FRAMES], "the S1 writer is sized to the plan's frame bound"
    assert free_running_camera.batches == [(MAX_FRAMES, TriggerMode.OFF)], "the camera runs on its own timer"
    volume = tmp_path / "data/run/volumes/000001/single_gfp"
    scan = json.loads((volume / "scan.json").read_text())
    assert scan["mode"] == "free_run"
    block = scan["free_run"]
    assert {key: value for key, value in block.items() if key != "cameras"} == {
        "events_file": "scan_events.npz",
        "time_base": "daq",
        "plane_spacing_um": 80.0,
        "dwell_time_ms": pytest.approx(80.0),
        "stage_speed_um_s": pytest.approx(1000.0),
        "scan_axis": "z",
        "scan_direction": 1,
        "ttl_source": "di",
        "di_ttl_count": 3,
        "sync": "independent",
        "output_frame": "stage",
        "save_2d_image": True,
    }
    camera = block["cameras"]["camera_1"]
    assert camera["channel"] == "gfp"
    assert (camera["frames_delivered"], camera["frames_dropped"], camera["frames_untimed"]) == (23, 2, 0)
    assert camera["exposure_time_ms"] == 10
    assert camera["calibration"] == {
        "delta_s": 0.0,
        "line_time_s": 0.0,
        "readout_order": "top_down",
        "source": "nominal",
        "sources": {
            "delta_s": "nominal",
            "line_time_s": "nominal",
            "readout_order": "nominal",
            "frame_end_s": "nominal",
        },
    }, "every timing value is marked nominal, beside the keys the resampler already reads"
    assert scan["recorded"]["cameras"]["camera_1"]["undelivered_after_last"] > 0, "frames in flight at stop"

    with np.load(volume / "scan_events.npz") as events:
        ttl, virtual = events["ttl_s"], events["virtual_ttl_s"]
        assert len(virtual) == 3, "boundaries at 1000, 1080 and 1160 um"
        assert np.all(np.diff(ttl) > 0)
        assert ttl == pytest.approx(virtual + TTL_DELAY_S), "the DI TTLs trail the encoder by the divider delay"
        assert np.diff(virtual) == pytest.approx(0.08, abs=1e-3), "80 um at 1 mm/s"
        encoder_t, encoder_um = events["encoder_t_s"], events["encoder_um"]
        assert np.all(np.diff(encoder_t) > 0)
        assert np.all(np.diff(encoder_um) >= 0)
        held = encoder_um[np.searchsorted(encoder_t, virtual, side="right") - 1]
        assert held.tolist() == [1000.0, 1080.0, 1160.0], "the trace places each TTL on its boundary"
        start, end = events["camera_1/frame_start_s"], events["camera_1/frame_end_s"]
        numbers = events["camera_1/frame_number"]
        assert numbers.tolist() == DELIVERED, "S1 frame i is the camera's frame numbers[i]"
        assert len(start) == len(end) == 23
        assert np.all(np.diff(start) > 0), "frame starts increase with the S1 index"
        assert start == pytest.approx((10 + (numbers - 1) * FRAME_PERIOD_S * 1e4) / 1e4), "each on its own edge"
        assert end - start == pytest.approx(0.010), "the nominal Expose Out time"
        assert events["camera_1/dropped_frame_number"].tolist() == [5, 9]
    assert [drop["frame_number"] for drop in scan["recorded"]["cameras"]["camera_1"]["drops"]] == [5, 9]

    def kind(signals: Signals) -> str:
        arrays = signals.arrays()
        if signals == profile_signals:
            return "profile"
        if np.all(arrays["laser_488"] == 5.0) and np.all(arrays["camera_1"] == 0.0):
            return "held"  # the laser gate high for the whole pass; the free-running camera never triggered
        return "rest" if all(np.all(array == 0.0) for array in arrays.values()) else "other"

    assert [kind(signals) for signals in loaded][-3:] == ["held", "rest", "profile"], (
        "gates are held high for the pass, returned to rest, then the profile's signals are restored"
    )
    assert [division.cycles for division in divisions] == [3], "the divider paces one TTL per boundary"
    assert await generator.get_loaded() == profile_signals, "the profile's signals are restored after the pass"
    recorder = instrument._hal.recorders["scan_recorder"]
    assert await recorder.get_state() == "idle"
    assert await instrument._hal.stage.scanning_axis.props.get_value("scan_mode") == "IDLE"


@pytest.mark.parametrize(
    "scan_options",
    [{"free_run": {}, "camera": {"sensor_size_px": "128,256", "roi": {"x": 16, "y": 40, "w": 100, "h": 70}}}],
    indirect=True,
)
async def test_free_run_acquisition_writes_an_acquisition_record_in_every_store_before_the_run_is_final(
    opened_instrument: Instrument, records: SQLiteRecords, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = opened_instrument
    plan_free_run(instrument, monkeypatch)
    await instrument.add_task(
        AcquisitionTask(
            id="task",
            xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0, y=0), Point2D(x=200, y=0)]),
            profiles=["single_gfp"],
            z=ZRange(start=1000.0, end=1080.0),
        )
    )
    await instrument.update_metadata(subject_id="mu0042", section="slab 3")

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=60)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    assert manifest.started_at is not None
    assert manifest.ended_at is not None
    run = tmp_path / "data/run"
    written = json.loads((run / "manifest.json").read_text())
    acquisition_id = f"acq-{manifest.started_at:%Y%m%d-%H%M%S}-{manifest.id.hex[:12]}"
    assert written["tracker"] == {"acquisition_id": acquisition_id, "subject_id": "mu0042", "section": "slab 3"}
    requested = written["state_snapshot"]["imaging"]["profiles"]["single_gfp"]["rois"]["camera_1"]
    assert requested == {"x": 16, "y": 40, "w": 100, "h": 70}, "the manifest only has the region that was asked for"

    stores = sorted(run.rglob("*.ome.zarr"))
    assert [store.relative_to(run).as_posix() for store in stores] == [
        "volumes/000001/single_gfp/gfp.ome.zarr",
        "volumes/000002/single_gfp/gfp.ome.zarr",
    ]
    image_ids = [volume["datasets"]["gfp"]["image_id"] for volume in written["volumes"]]
    assert len(set(image_ids)) == 2
    for number, (store, image_id) in enumerate(zip(stores, image_ids, strict=True), 1):
        record_path = store / "tform/voxel/acquisition.json"
        record = json.loads(record_path.read_text())
        steps = {step["kind"]: step for step in record["steps"]}
        assert re.fullmatch(r"img-\d{8}-\d{6}-[0-9a-f]{12}", image_id)
        assert (record["image_id"], record["acquisition_id"], record["volume"]) == (
            image_id,
            acquisition_id,
            f"{number:06d}",
        ), "the record names its store as the manifest does"
        assert record["camera"] == {"id": "camera_1", "serial": None, "model": None, "sensor_shape_yx": [128, 256]}
        assert record["image_axes_to_stage"] is None, "this instrument's camera is not calibrated to the stage"
        assert list(steps) == ["sensor_region", "camera_binning", "camera_mode", "frames_to_planes", "software_binning"]
        assert steps["sensor_region"] == {"kind": "sensor_region", "offset_yx": [48, 16], "shape_yx": [64, 96]}, (
            "the region the camera applied after moving the request onto its grid"
        )
        events_path = store.parent / "scan_events.npz"
        with np.load(events_path) as events:
            numbers = events["camera_1/frame_number"]
        frames = steps["frames_to_planes"]
        assert (frames["frame_number_source"], frames["first_frame_number"]) == ("camera", 1)
        assert frames["frame_count"] == len(numbers) > 0, "one stored frame for each frame the pass time-tagged"
        assert (record_path.parent / frames["dropped_frames_in"]).resolve() == events_path.resolve()
        assert record["dtype"] == "uint16"
        assert record["software"]["name"] == "voxel"
        assert record_path.stat().st_mtime <= manifest.ended_at.timestamp(), "written before the run was final"

    def files() -> dict[str, tuple[int, int]]:
        found = (path for path in run.rglob("*") if path.is_file())
        return {path.relative_to(run).as_posix(): (path.stat().st_mtime_ns, path.stat().st_size) for path in found}

    after_the_run = files()
    await instrument.close()
    assert files() == after_the_run, "nothing is rewritten once the run is final, not even when the cameras close"


@pytest.mark.parametrize("scan_options", [{"free_run": {"stop_on_frame_drop": True}}], indirect=True)
async def test_free_run_pass_can_stop_at_the_first_drop_and_keeps_its_evidence(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    free_running_camera: _FreeRunningCamera,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    plan_free_run(instrument, monkeypatch)
    await add_task(instrument)

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=20)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.FAILED
    volume = tmp_path / "data/run/volumes/000001/single_gfp"
    failure = json.loads((volume / "scan_failure.json").read_text())
    assert "stop_on_frame_drop" in failure["error"]
    assert failure["free_run"]["cameras"]["camera_1"]["frames_dropped"] == 2
    with np.load(volume / "scan_events.npz") as events:
        assert events["camera_1/dropped_frame_number"].tolist() == [5, 9]
    assert free_running_camera.batches == [(MAX_FRAMES, TriggerMode.OFF)]
    enabled = [await laser.props.get_value("is_output_enabled") for laser in instrument._hal.lasers.values()]
    assert not any(enabled), "laser output is inhibited after the failed pass"


@pytest.mark.parametrize("scan_options", [{"free_run": {}}], indirect=True)
@pytest.mark.usefixtures("free_running_camera")
async def test_free_run_pass_saves_its_time_tags_when_a_camera_fails_to_stop(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    plan_free_run(instrument, monkeypatch)
    await add_task(instrument)

    async def stuck() -> None:
        raise TimeoutError("camera did not stop")

    monkeypatch.setattr(instrument._hal.cameras["camera_1"], "stop_batch", stuck)

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=20)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.FAILED
    volume = tmp_path / "data/run/volumes/000001/single_gfp"
    failure = json.loads((volume / "scan_failure.json").read_text())
    assert "camera did not stop" in failure["error"]
    with np.load(volume / "scan_events.npz") as events:
        assert len(events["virtual_ttl_s"]) == 3, "the stage time-tags survive the failed stop"
        assert events["camera_1/dropped_frame_number"].tolist() == [5, 9]
    enabled = [await laser.props.get_value("is_output_enabled") for laser in instrument._hal.lasers.values()]
    assert not any(enabled), "laser output is inhibited after the failed stop"
    assert await instrument._hal.recorders["scan_recorder"].get_state() == "idle"


@pytest.mark.parametrize("scan_options", [{"free_run": {}}], indirect=True)
@pytest.mark.usefixtures("free_running_camera")
async def test_free_run_inhibits_lasers_before_camera_stop_and_surfaces_capture_error(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    plan_free_run(instrument, monkeypatch)
    await add_task(instrument)
    order: list[str] = []
    camera = instrument._hal.cameras["camera_1"]
    orig_inhibit = instrument._inhibit_laser_outputs
    orig_stop = camera.stop_batch

    async def track_inhibit() -> None:
        order.append("inhibit_lasers")
        await orig_inhibit()

    async def track_stop() -> None:
        order.append("stop_batch")
        await orig_stop()

    async def fail_state() -> CaptureState:
        raise RuntimeError("camera buffer overrun")

    monkeypatch.setattr(instrument, "_inhibit_laser_outputs", track_inhibit)
    monkeypatch.setattr(camera, "stop_batch", track_stop)
    monkeypatch.setattr(camera, "capture_state", fail_state)

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=20)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.FAILED
    assert order.index("inhibit_lasers") < order.index("stop_batch")
    failure = json.loads((tmp_path / "data/run/volumes/000001/single_gfp/scan_failure.json").read_text())
    assert "camera buffer overrun" in failure["error"]


@pytest.mark.parametrize("scan_options", [{"free_run": {}}], indirect=True)
@pytest.mark.parametrize("keep_sensor_stream", [True, False])
@pytest.mark.usefixtures("free_running_camera")
async def test_live_resample_matches_offline_and_respects_keep_sensor_stream(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep_sensor_stream: bool,
) -> None:
    instrument = opened_instrument
    plan_free_run(instrument, monkeypatch)
    await add_task(instrument)

    # Run once with live_resample=False so the mock pass produces scan.json + scan_events.npz
    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=20)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED

    volume = tmp_path / "data/run/volumes/000001/single_gfp"
    with np.load(volume / "scan_events.npz") as ev:
        n_frames = int(ev["camera_1/frame_start_s"].size)
    # Write a real S1 OME-Zarr matching the mock pass's frame count
    s1_path = volume / "gfp.ome.zarr"
    writer = OMEZarrWriter(slots=4)
    try:
        writer.begin_stack(
            WriterConfig(
                volume_shape=UIVec3D(z=n_frames, y=8, x=12),
                voxel_size=UVec3D(z=1.1, y=0.585, x=0.195),
                dtype=Dtype.UINT8,
                max_level=ScaleLevel.L0,
            ),
            Local(target=volume / "gfp"),
        )
        for idx in range(n_frames):
            with writer.new_frame() as buf:
                buf[:] = ((idx * 17 + np.arange(8 * 12).reshape(8, 12)) % 255).astype(np.uint8)
        writer.end_stack()
    finally:
        writer.close()
    assert s1_path.is_dir()
    acquired = {"image_id": "img-20261222-000000-0123456789ab", "steps": []}
    (s1_path / ACQUISITION_RECORD).parent.mkdir(parents=True)
    (s1_path / ACQUISITION_RECORD).write_text(json.dumps(acquired), encoding="utf-8")

    await instrument.update_output(
        WriterPatch(
            live_resample=True,
            keep_sensor_stream=keep_sensor_stream,
            sheet_angle_deg=28.0,
            sheet_axis="y",
            use_gpu=False,
        )
    )
    await instrument._maybe_live_resample(
        manifest,
        PurePosixPath("volumes/000001/single_gfp"),
        await instrument._plan_pass(manifest.volumes[0]),  # type: ignore[arg-type]
        ["gfp"],
    )

    assert (volume / "gfp.ome.zarr").is_dir()
    assert (volume / "gfp.resample.json").is_file()
    kept_record = json.loads((volume / "gfp.ome.zarr" / SOURCE_ACQUISITION_RECORD).read_text())
    assert kept_record.pop("stored")["voxel_um"] == [1.1, 0.585, 0.195]
    assert kept_record == acquired, "the acquired dataset's record outlives its frames"
    sensor_dir = volume / "sensor-stream"
    if keep_sensor_stream:
        assert (sensor_dir / "gfp.ome.zarr").is_dir()
        offline_out = tmp_path / "offline_c1"
        resample_pass(
            volume,
            source_dir=sensor_dir,
            output=offline_out,
            sheet_angle_deg=28.0,
            sheet_axis="y",
            use_gpu=False,
            stdout=io.StringIO(),
        )
        live_reader = TSArrayReader(volume / "gfp.ome.zarr/0")
        offline_reader = TSArrayReader(offline_out / "gfp.ome.zarr/0")
        assert live_reader.shape == offline_reader.shape
        live_arr = live_reader.read_3d(0, z1=live_reader.shape[-3])
        offline_arr = offline_reader.read_3d(0, z1=offline_reader.shape[-3])
        assert np.array_equal(live_arr, offline_arr)
    else:
        assert not sensor_dir.exists()


@pytest.mark.parametrize("keep_sensor_stream", [False, True])
@pytest.mark.parametrize("scan_options", [{"axis": "x", "free_run": {}}], indirect=True)
async def test_live_resample_writes_raw_l0_s1_when_sensor_stream_not_kept(
    opened_instrument: Instrument,
    free_running_camera: "_FreeRunningCamera",
    monkeypatch: pytest.MonkeyPatch,
    keep_sensor_stream: bool,
) -> None:
    instrument = opened_instrument
    await instrument.update_output(
        WriterPatch(
            live_resample=True,
            direct_gpu_resample=False,
            keep_sensor_stream=keep_sensor_stream,
            max_level=ScaleLevel.L3,
            compression=Compression.BLOSC_ZSTD,
            skip_empty_chunks=True,
            use_gpu=True,
        )
    )
    await add_free_run_line(instrument, dwell_time_ms=100.0)
    monkeypatch.setattr(instrument, "_finalize_live_resample", lambda *_args, **_kwargs: None)
    captured_settings: list[Any] = []
    captured_emit_preview: list[bool] = []
    original_open = free_running_camera.open_stack

    async def spy_open(*args: Any, **kwargs: Any) -> LocalLocation:
        captured_settings.append(kwargs["settings"])
        captured_emit_preview.append(bool(kwargs.get("emit_preview", True)))
        return await original_open(*args, **kwargs)

    monkeypatch.setattr(instrument._hal.cameras["camera_1"], "open_stack", spy_open)
    await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=30)

    assert len(captured_settings) == 1
    assert captured_emit_preview == [True], (
        "raw sensor stream preview stays active by default when display_resample_during_acquisition is off"
    )
    s1_settings = captured_settings[0]
    if keep_sensor_stream:
        assert s1_settings.max_level == ScaleLevel.L3
        assert s1_settings.compression == Compression.BLOSC_ZSTD
        assert s1_settings.skip_empty_chunks is True
        assert s1_settings.use_gpu is True
    else:
        assert s1_settings.max_level == ScaleLevel.L0
        assert s1_settings.compression == Compression.NONE
        assert s1_settings.skip_empty_chunks is False
        assert s1_settings.use_gpu is False


@pytest.mark.parametrize("scan_options", [{"axis": "x", "free_run": {}}], indirect=True)
async def test_add_stage_camera_task_plans_five_strips_around_where_the_stage_is(opened_instrument: Instrument) -> None:
    instrument = opened_instrument
    stage = instrument._hal.stage
    await asyncio.gather(stage.x.move_abs(5000, wait=True), stage.y.move_abs(300, wait=True))
    await stage.z.move_abs(40, wait=True)

    task = await instrument.add_stage_camera_task(volume_um=450, shift_um=100, spacing_um=80, dwell_time_ms=100)

    assert instrument.state.value.plan == [task]
    assert task.kind is TaskKind.STAGE_CAMERA_CALIBRATION
    assert task.profiles == [instrument.active_profile_id.value]
    volumes = instrument.planned_volumes.value
    # 450 um rounds up to six 80 um planes, centred on the stage's X.
    assert [(v.x, v.y, v.z_start) for v in volumes] == [
        (4760, 300, 40),
        (4760, 400, 40),
        (4760, 300, 140),
        (4860, 300, 40),
        (4760, 300, 40),
    ]
    assert {v.scan.end - v.scan.start for v in volumes if v.scan is not None} == {480}


@pytest.mark.parametrize("scan_options", [{"axis": "x", "free_run": {}}], indirect=True)
async def test_add_stage_camera_task_defaults_center_500um_with_independent_offsets(
    opened_instrument: Instrument,
) -> None:
    instrument = opened_instrument
    stage = instrument._hal.stage
    await asyncio.gather(stage.x.move_abs(5000, wait=True), stage.y.move_abs(300, wait=True))
    await stage.z.move_abs(40, wait=True)

    await instrument.add_stage_camera_task(spacing_um=10, dwell_time_ms=100)

    volumes = instrument.planned_volumes.value
    assert [(v.x, v.y, v.z_start) for v in volumes] == [
        (4750, 300, 40),
        (4750, 520, 40),
        (4750, 300, 130),
        (4850, 300, 40),
        (4750, 300, 40),
    ]
    assert {v.scan.end - v.scan.start for v in volumes if v.scan is not None} == {500}


async def test_add_stage_camera_task_instrument_that_does_not_scan_x_is_refused(opened_instrument: Instrument) -> None:
    with pytest.raises(OperationRejectedError, match="continuous X scans"):
        await opened_instrument.add_stage_camera_task()

    assert opened_instrument.state.value.plan == []


@pytest.mark.parametrize(
    "scan_options",
    [{"axis": "x", "free_run": {}, "camera": {"sensor_size_px": "64,64", "roi": {"x": 0, "y": 0, "w": 64, "h": 64}}}],
    indirect=True,
)
async def test_stage_camera_run_keeps_the_acquired_frames_and_stays_complete_when_the_target_did_not_move(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    instrument = opened_instrument
    plan_free_run(instrument, monkeypatch)
    await instrument.update_output(WriterPatch(live_resample=True, keep_sensor_stream=False))
    stage = instrument._hal.stage
    await asyncio.gather(stage.x.move_abs(5000, wait=True), stage.y.move_abs(300, wait=True))
    await stage.z.move_abs(40, wait=True)
    task = await instrument.add_stage_camera_task(volume_um=480, shift_um=160, spacing_um=80, dwell_time_ms=100)
    assert task.scan is not None
    await instrument.update_task(task.id, TaskPatch(scan=task.scan.model_copy(update={"runway_s": 0.3})))

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=120)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, manifest.failure
    run = tmp_path / "data/run"
    passes = sorted(path.parent for path in run.rglob("scan.json"))
    assert len(passes) == 5
    for folder in passes:
        store = folder / "gfp.ome.zarr"
        assert (store / ACQUISITION_RECORD).exists(), "the frames as acquired, though the instrument resamples live"
        assert not (folder / "sensor-stream").exists()
    positions = [json.loads((folder / "scan.json").read_text())["stage_position_um"] for folder in passes]
    assert [(position["y"], position["z"]) for position in positions] == [
        (300, 40),
        (460, 40),
        (300, 200),
        (300, 40),
        (300, 40),
    ], "where the stage reported it was held for each strip"
    # The simulated camera's picture does not follow the stage, so there is nothing to solve.
    assert f"Could not solve the stage-to-camera calibration of task {task.id}" in caplog.text
    assert "did not shift with the stage" in caplog.text
    assert instrument.stage_camera_calibrations() == []


async def test_stage_camera_calibrations_lists_newest_first_and_reads_only_its_own_reports(
    instrument: Instrument, tmp_path: Path
) -> None:
    folder = instrument._stage_camera_dir
    folder.mkdir(parents=True)
    for stamp, run_id, cams, offsets in (
        ("20261229-101500", "run-a", {"camera_1": {}}, []),
        (
            "20261230-153012",
            "run-b",
            {"camera_1": {}, "camera_2": {}},
            [{"reference": "camera_1", "camera": "camera_2"}],
        ),
    ):
        record = {
            "acquired_at": f"at {stamp}",
            "run_id": run_id,
            "task": "stage-camera-1",
            "cameras": cams,
            "camera_offsets": offsets,
        }
        (folder / f"stage-camera-{stamp}.json").write_text(json.dumps(record))
        (folder / f"stage-camera-{stamp}.html").write_text(f"<p>{run_id}</p>")
    (tmp_path / "outside.html").write_text("not a report")

    listed = instrument.stage_camera_calibrations()

    assert [(info.calibration_id, info.run_id, info.cameras, info.has_offsets) for info in listed] == [
        ("stage-camera-20261230-153012", "run-b", ["camera_1", "camera_2"], True),
        ("stage-camera-20261229-101500", "run-a", ["camera_1"], False),
    ]
    assert instrument.get_stage_camera_report_html("stage-camera-20261229-101500") == "<p>run-a</p>"
    for unknown in ("stage-camera-20250101-000000", f"../{'../' * 6}{tmp_path.name}/outside"):
        with pytest.raises(FileNotFoundError):
            instrument.get_stage_camera_report_html(unknown)


async def test_accept_and_clear_stage_camera_calibration_overrides_pixel_sizes_and_keeps_both_in_metadata(
    opened_instrument: Instrument,
) -> None:
    instrument = opened_instrument
    cam_id = next(iter(instrument._hal.topology.detection))
    before_meta = instrument._camera_optics_metadata(cam_id)
    assert before_meta["pixel_size_source"] == "theoretical"
    assert "theoretical_pixel_size_um" in before_meta
    assert "measured_pixel_size_um" not in before_meta
    before_fov = await instrument.fov.get()

    folder = instrument._stage_camera_dir
    folder.mkdir(parents=True, exist_ok=True)
    cal_id = "stage-camera-20261230-224611"
    theo_row = before_meta["theoretical_pixel_size_um"]["row"]
    theo_col = before_meta["theoretical_pixel_size_um"]["column"]
    measured_row, measured_col = theo_row * 1.12, theo_col * 1.05
    sensor_to_stage = [[0.07, 0.0], [0.0, -measured_col], [measured_row, 0.0]]
    cal_file = folder / f"{cal_id}.json"
    cal_file.write_text(
        json.dumps(
            {
                "calibration_id": cal_id,
                "cameras": {
                    cam_id: {
                        "sensor_to_stage": sensor_to_stage,
                        "geometry": {"sensor_pixel_um": {"row": measured_row, "column": measured_col}},
                        "keystone": {
                            "center_yx_px": [1536.0, 2304.0],
                            "scale_yx_px": [1536.0, 2304.0],
                            "row_coeffs_px": [2.5, -1.0, 0.5],
                            "col_coeffs_px": [-0.4, 3.0, -0.8],
                            "joint_sensor_to_stage": sensor_to_stage,
                        },
                    }
                },
                "camera_offsets": [
                    {
                        "reference": "ref_cam",
                        "camera": cam_id,
                        "offset_origin_um": [-80.0, -45.0, -195.0],
                        "offset_center_um": [10.0, 4.5, 24.0],
                    }
                ],
            }
        )
    )
    expected_sha = hashlib.sha256(cal_file.read_bytes()).hexdigest()

    updated = await instrument.accept_stage_camera_calibration(cal_id, camera_ids=[cam_id])
    cal = updated.detection[cam_id].calibrated_pixel_size_um
    assert cal is not None
    assert cal.row_um == pytest.approx(measured_row)
    assert cal.col_um == pytest.approx(measured_col)
    assert cal.calibration_id == cal_id
    assert cal.sha256 == expected_sha
    assert cal.sensor_to_stage == sensor_to_stage
    assert cal.keystone is not None
    assert cal.keystone.row_coeffs_px == [2.5, -1.0, 0.5]
    assert cal.keystone.joint_sensor_to_stage == sensor_to_stage
    assert cal.reference_camera == "ref_cam"
    assert cal.offset_origin_um == [-80.0, -45.0, -195.0]
    assert cal.offset_center_um == [10.0, 4.5, 24.0]

    after_meta = instrument._camera_optics_metadata(cam_id)
    assert after_meta["pixel_size_source"] == "calibrated"
    assert after_meta["theoretical_pixel_size_um"] == before_meta["theoretical_pixel_size_um"]
    assert after_meta["measured_pixel_size_um"] == {
        "row": pytest.approx(measured_row),
        "column": pytest.approx(measured_col),
    }
    assert after_meta["effective_pixel_size_um"] == after_meta["measured_pixel_size_um"]
    assert after_meta["calibration_id"] == cal_id
    assert after_meta["calibration_sha256"] == expected_sha
    assert after_meta["sensor_to_stage"] == sensor_to_stage
    assert after_meta["keystone"]["row_coeffs_px"] == [2.5, -1.0, 0.5]
    assert after_meta["reference_camera"] == "ref_cam"
    assert after_meta["offset_origin_um"] == [-80.0, -45.0, -195.0]
    assert after_meta["offset_center_um"] == [10.0, 4.5, 24.0]

    after_fov = await instrument.fov.get()
    assert after_fov != before_fov

    cleared = await instrument.clear_calibrated_pixel_size(cam_id)
    assert cleared.detection[cam_id].calibrated_pixel_size_um is None
    reverted_meta = instrument._camera_optics_metadata(cam_id)
    assert reverted_meta["pixel_size_source"] == "theoretical"
    assert "measured_pixel_size_um" not in reverted_meta
    assert await instrument.fov.get() == pytest.approx(before_fov)


def test_free_run_tracker_read_live_delta_matches_final_recording() -> None:
    """Incremental read_live_delta chunks concatenate cleanly to match the final FreeRunRecording."""
    arm = FreeRunArm(
        origin=100.0,
        edge_spacing=1.0,
        speed=100.0,
        plane_spacing=10.0,
        first_boundary=110.0,
        n_planes=5,
        direction=1,
        max_frames={"camera_1": 500},
        expose_out_s={"camera_1": 0.001},
        max_trace_entries=50_000,
    )
    rate_hz = 10_000.0
    tracker = FreeRunTracker(arm, ["camera_1"], rate_hz=rate_hz, filter_s=0.0, filter_clock_s=0.0)
    tracker.mark_motion(50)

    total = 8000
    idx = np.arange(total)
    pos = 100.0 + np.floor(np.maximum(idx - 50, 0) / rate_hz * 100.0 / 0.25) * 0.25
    exp_samples = np.arange(20, total, 100)
    counts = np.searchsorted(exp_samples, idx, side="right")

    trace_t: list[float] = []
    trace_um: list[float] = []
    exps: list[float] = []
    trace_cur = 0
    exp_cur: dict[str, int] = {"camera_1": 0}

    for start in range(0, total, 200):
        sl = slice(start, min(total, start + 200))
        tracker.add_block(pos[sl], {"camera_1": counts[sl]})
        delta = tracker.read_live_delta(trace_cur, exp_cur)
        trace_t.extend(delta.trace_t_s)
        trace_um.extend(delta.trace_um)
        exps.extend(delta.exposure_s["camera_1"])
        trace_cur = delta.trace_next
        exp_cur = dict(delta.exposure_next)

    final = tracker.result({})
    assert exps == final.exposure_s["camera_1"]
    # Final recording may append one closing sample at total-1 if position was unchanged at the end.
    assert trace_t == final.encoder_t_s[: len(trace_t)]
    assert trace_um == final.encoder_position[: len(trace_um)]


@pytest.mark.parametrize("display_resample", [False, True])
@pytest.mark.parametrize("scan_options", [{"axis": "x", "free_run": {}}], indirect=True)
async def test_direct_gpu_resample_streams_c1_without_writing_s1(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    display_resample: bool,
) -> None:
    """End-to-end Straight-to-GPU acquisition streams C1 directly without creating sensor-stream/ or post-pass."""
    if not gpu_resample_available():
        pytest.skip("CUDA GPU required for Straight-to-GPU resampling test")

    instrument = opened_instrument
    await instrument.update_output(
        WriterPatch(
            live_resample=True,
            direct_gpu_resample=True,
            display_resample_during_acquisition=display_resample,
            keep_sensor_stream=False,
            use_gpu=True,
            deskew=True,
            apply_keystone=True,
        )
    )
    await add_free_run_line(instrument, dwell_time_ms=100.0)

    def _forbid_post_pass(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("_finalize_live_resample must not run when direct_gpu_resample is active")

    monkeypatch.setattr(instrument, "_finalize_live_resample", _forbid_post_pass)

    # Verify display toggle: default False streams live raw sensor preview; True uses decoupled on-disk C1.
    captured_emit_preview: list[bool] = []
    cam = instrument._hal.cameras["camera_1"]
    orig_open_stack = cam.open_stack

    async def _recording_open_stack(*args: Any, **kwargs: Any) -> Any:
        captured_emit_preview.append(bool(kwargs.get("emit_preview", True)))
        return await orig_open_stack(*args, **kwargs)

    monkeypatch.setattr(cam, "open_stack", _recording_open_stack)

    decoupled_previews: list[tuple[str, str, tuple[int, ...]]] = []
    orig_schedule_preview = instrument._schedule_output_preview

    def _recording_schedule_preview(ch_id: str, frame: Any, *, stream_id: str, loop: Any = None) -> None:
        decoupled_previews.append((ch_id, stream_id, tuple(frame.shape)))
        orig_schedule_preview(ch_id, frame, stream_id=stream_id, loop=loop)

    monkeypatch.setattr(instrument, "_schedule_output_preview", _recording_schedule_preview)

    started = await instrument.start_acquisition(AcquisitionRequest(storage=STORAGE))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=30)

    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED, f"failed: {manifest.failure}"
    if display_resample:
        assert captured_emit_preview == [False]
        assert any(ch == "gfp" and sid == "direct-gpu-c1" for ch, sid, _ in decoupled_previews)
    else:
        assert captured_emit_preview == [True]
        assert decoupled_previews == []

    volume = tmp_path / "data/run/volumes/000001/single_gfp"
    assert not (volume / "sensor-stream").exists(), "S1 sensor-stream must never be written in Straight-to-GPU mode"
    assert (volume / "gfp.ome.zarr").is_dir()
    assert (volume / "gfp.2d.ome.zarr").is_dir()
    assert (volume / "gfp.overview.ome.zarr").is_dir()
    assert (volume / "gfp.coverage.npz").is_file()
    assert (volume / "gfp.resample.json").is_file()

    beside = json.loads((volume / "gfp.resample.json").read_text())
    assert beside["direct_gpu_resample"] is True
    assert beside["source"] is None
    assert beside["frames_used"] > 0

    c1_record = json.loads((volume / "gfp.ome.zarr/tform/voxel/resample.json").read_text())
    assert c1_record["kind"] == "free_run_resample"
    assert (volume / "gfp.ome.zarr/tform/voxel/source_acquisition.json").is_file()
    assert (volume / "gfp.2d.ome.zarr/tform/voxel/tform_track.json").is_file()
    assert (volume / "gfp.overview.ome.zarr/tform/voxel/tform_track.json").is_file()
    assert not (volume / "gfp.ome.zarr/tform/voxel/acquisition.json").exists()

    reader = TSArrayReader(volume / "gfp.ome.zarr/0")
    arr = reader.read_3d(0, z1=reader.shape[-3])
    assert arr.shape == tuple(beside["c1_shape"])
    assert int(arr.max()) > 0


def test_direct_resample_reverse_plan_and_picture_tform_records(tmp_path: Path) -> None:
    """Reverse calibrated direct-resample plan anchors C1 at low end and writes 3x3 tform_track.json on 2D outputs."""
    pass_dir = tmp_path / "pass"
    pass_dir.mkdir(parents=True)
    (pass_dir / "scan.json").write_text("{}", encoding="utf-8")
    (pass_dir / "scan_events.npz").write_bytes(b"")
    (pass_dir / "gfp.ome.zarr").mkdir()

    optics_meta: dict[str, Any] = {
        "calibration_id": "stage-camera-20261231-230112",
        "calibration_sha256": "abc123",
        "sensor_to_stage": [[0.2, 0.0], [0.0, 0.4], [0.35, 0.0]],
    }
    plan = build_live_resample_plan(
        pass_dir=pass_dir,
        channel_id="gfp",
        binned_shape_yx=(16, 20),
        raw_voxel_yx=(0.2, 0.2),
        roi_offset_yx=(0, 0),
        binning_yx=(1, 1),
        optics_meta=optics_meta,
        stage_position_um={"x": 1006.0, "y": 50.0, "z": 20.0},
        scan_axis="x",
        first_boundary=1006.0,
        n_planes=3,
        plane_spacing=2.0,
        direction=-1,
        planned_speed=200.0,
        exposure_s=0.005,
        row_timing={"delta_s": 0.0, "line_time_s": 0.0, "readout_order": "top_down", "source": "nominal"},
        output=WriterSettings(deskew=True, apply_keystone=True),
        save_2d_image=True,
    )
    assert plan.reverse_pass is True
    assert plan.source_z_um == pytest.approx(1000.0)
    assert plan.c1_origin is not None
    assert 996.0 <= plan.c1_origin[0] <= 1001.0

    voxel = UVec3D(z=plan.c1_voxel_size[0], y=plan.c1_voxel_size[1], x=plan.c1_voxel_size[2])
    origin = Vec3D(z=plan.c1_origin[0], y=plan.c1_origin[1], x=plan.c1_origin[2])
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=plan.c1_shape[0], y=plan.c1_shape[1], x=plan.c1_shape[2]),
        voxel_size=voxel,
        dtype=Dtype.UINT16,
        max_level=ScaleLevel.L0,
        origin=origin,
    )
    ov = _OverviewAccumulator(plan.overview_drop_axis, plan.c1_shape)
    for _ in range(plan.c1_shape[0]):
        ov.add(np.full(plan.c1_shape[1:], 100, dtype=np.uint16))
    pos = _reverse_pass_positions(
        cfg,
        source_z=plan.source_z_um,
        n_planes=plan.n_planes,
        plane_spacing=plan.plane_spacing,
    )
    assert pos.shape == (3, 4)
    img_2d, ov_2d = _write_overview_outputs(
        ov,
        voxel=voxel,
        origin=origin,
        config=cfg,
        positions=pos,
        backend=ArrayWriter.Backend.TS,
        image_2d_storage=Local(target=Path(plan.image_2d_target)) if plan.image_2d_target else None,
        overview_storage=Local(target=Path(plan.overview_target)) if plan.overview_target else None,
        overview_pixel_um=plan.overview_pixel_um,
    )
    res = LiveResampleResult(
        planes_written=plan.c1_shape[0],
        frames_used=6,
        frames_skipped=[],
        open_slots=4,
        open_planes=4,
        image_2d_target=plan.image_2d_target,
        overview_target=plan.overview_target,
        image_2d_meta=PictureMeta.from_projection(img_2d),
        overview_meta=PictureMeta.from_projection(ov_2d),
        source_shape_zyx=(6, 16, 20),
        source_voxel_zyx=(2.0, 0.2, 0.2),
    )
    outputs = FreeRunOutputs(
        block={"ttl_source": "virtual", "cameras": {"camera_1": {"frames_delivered": 6, "frames_dropped": 0}}},
        events={
            "ttl_s": np.array([0.0, 0.01, 0.02, 0.03]),
            "camera_1/frame_start_s": np.arange(6) * 0.005,
            "camera_1/frame_end_s": np.arange(6) * 0.005 + 0.004,
        },
        summary={"cameras": {"camera_1": {"notes": []}}},
        warnings=[],
        errors=[],
    )
    cal_rec = calibration_record_from_optics(
        "camera_1",
        optics_meta,
        software={"name": "voxel", "version": "0.1.0", "commit": "test", "dirty": False},
    )
    write_direct_resample_records(
        pass_dir=pass_dir,
        channel_id="gfp",
        camera_id="camera_1",
        plan=plan,
        result=res,
        outputs=outputs,
        dtype_str="uint16",
        calibration_record=cal_rec,
    )
    written_cal = json.loads((pass_dir / "gfp.ome.zarr" / CALIBRATION_RECORD).read_text())
    assert written_cal["kind"] == "stage_camera_calibration"
    assert written_cal["calibration_id"] == optics_meta["calibration_id"]
    assert written_cal["sensor_to_stage"] == optics_meta["sensor_to_stage"]
    assert "block_shifts" not in json.dumps(written_cal)
    track_2d = json.loads((pass_dir / "gfp.2d.ome.zarr/tform/voxel/tform_track.json").read_text())
    track_ov = json.loads((pass_dir / "gfp.overview.ome.zarr/tform/voxel/tform_track.json").read_text())
    p2u = np.asarray(track_2d["position"]["pixel_to_um"])
    assert p2u.shape == (3, 3)
    assert p2u[0, 1] == pytest.approx(-2.0)
    assert track_2d["position"]["stage_axes"] == ["x", "z", "y"]
    assert np.asarray(track_ov["position"]["pixel_to_um"]).shape == (3, 3)


@pytest.mark.parametrize("scan_options", [{"axis": "x", "free_run": {}}], indirect=True)
async def test_line_scan_per_task_mode_overrides_instrument_default_and_guards_forced_free_run_camera(
    opened_instrument: Instrument,
) -> None:
    instrument = opened_instrument
    profile_id = instrument.active_profile_id.value

    # Default (mode=None) inherits free_run from hal.continuous_scan; mode="triggered" overrides it per task.
    triggered_task = AcquisitionTask(
        id="ttl-override",
        xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0, y=0)]),
        scan=LineScan(axis="x", mode="triggered", start=0, end=200, spacing=50, dwell_time_ms=10),
        profiles=[profile_id],
        z=ZRange(start=0, end=0),
    )
    free_task = AcquisitionTask(
        id="free-default",
        xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0, y=0)]),
        scan=LineScan(axis="x", start=0, end=200, spacing=50, dwell_time_ms=10),
        profiles=[profile_id],
        z=ZRange(start=0, end=0),
    )
    await instrument.add_task(triggered_task)
    await instrument.add_task(free_task)
    vols = {v.task: v for v in instrument.planned_volumes.value}
    assert instrument._free_runs(vols["free-default"]) is True
    assert instrument._free_runs(vols["ttl-override"]) is False

    # If a profile camera has init.free_run=True, TTL-triggered preflight rejects it clearly.
    cam_id = next(iter(instrument._hal.topology.detection))
    topo = instrument._hal.topology
    patched_devices = dict(topo.devices)
    if cam_id in patched_devices:
        patched_devices[cam_id] = patched_devices[cam_id].model_copy(
            update={"init": {**patched_devices[cam_id].init, "free_run": True}}
        )
        instrument._hal.update_topology(topo.model_copy(update={"devices": patched_devices}))
    else:
        patched_nodes = {
            nid: node.model_copy(
                update={
                    "devices": {
                        uid: (cfg.model_copy(update={"init": {**cfg.init, "free_run": True}}) if uid == cam_id else cfg)
                        for uid, cfg in node.devices.items()
                    }
                }
            )
            for nid, node in topo.nodes.items()
        }
        instrument._hal.update_topology(topo.model_copy(update={"nodes": patched_nodes}))

    violations = await instrument._pass_violations([vols["ttl-override"]])
    assert any("free_run=true" in msg and cam_id in msg for msg in violations)
