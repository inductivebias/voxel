import asyncio
import json
import re
from pathlib import Path, PurePosixPath
from typing import Literal, cast

import pytest
from ome_zarr_writer import ScaleLevel
from vxl_records import (
    AcquisitionStatus,
    DatasetStatus,
    LocalLocation,
    LocationRole,
    LocationStatus,
    SQLiteRecords,
    StorageSpec,
    VolumeStatus,
)
from vxlib.vector import Vec3D

from vxl.devices.camera import CaptureState, StackIdentity
from vxl.devices.camera.base import TriggerMode
from vxl.hal.topology import AcquisitionGeometry
from vxl.instrument import (
    AcquisitionRequest,
    AcquisitionTask,
    Activity,
    CaptureActivity,
    IdleActivity,
    Instrument,
    InstrumentBusyError,
    Point2D,
    XYDefinition,
    XYMode,
    ZRange,
)
from vxl.instrument.config import ProfilePatch, TaskPatch, WriterPatch


class _Writer:
    def __init__(self, root: Path, *, close_error: bool = False) -> None:
        self.uid = "camera_1"
        self._root = root
        self._close_error = close_error
        self._closing = False
        self.released = False
        self.opened_kwargs: list[dict[str, object]] = []
        self.opened_subpaths: list[PurePosixPath] = []
        self.updated_darkfield: list[tuple[PurePosixPath, dict[str, object]]] = []
        self.batch_triggers: list[tuple[int, TriggerMode]] = []

    async def check_writable(self, _storage: StorageSpec) -> None:
        return

    async def open_stack(self, *, storage: StorageSpec, subpath: PurePosixPath, **_kwargs: object) -> LocalLocation:
        self._closing = False
        self.opened_subpaths.append(subpath)
        self.opened_kwargs.append(_kwargs)
        target = self._root / storage.path.as_posix() / f"{subpath.as_posix()}.ome.zarr"
        return LocalLocation(
            role=LocationRole.DESTINATION,
            status=LocationStatus.WRITING,
            host="camera-1",
            path=str(target),
        )

    async def update_dataset_darkfield(
        self,
        *,
        storage: StorageSpec,
        subpath: PurePosixPath,
        darkfield: dict[str, object],
    ) -> None:
        _ = storage
        self.updated_darkfield.append((subpath, darkfield))

    async def begin_batch(self, num_frames: int, trigger_mode: TriggerMode = TriggerMode.ON) -> None:
        self.batch_triggers.append((num_frames, trigger_mode))

    async def capture_state(self) -> CaptureState:
        return CaptureState.CLOSED if self._closing else CaptureState.DONE

    async def close_stack(self) -> None:
        if self._close_error:
            raise RuntimeError("writer close failed")
        self._closing = True

    async def release_writer(self) -> None:
        self.released = True


@pytest.fixture
async def writer(opened_instrument: Instrument, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Writer:
    instrument = opened_instrument
    writer = _Writer(tmp_path / "data")
    camera = instrument._hal.cameras["camera_1"]
    for name in (
        "check_writable",
        "open_stack",
        "update_dataset_darkfield",
        "begin_batch",
        "capture_state",
        "close_stack",
        "release_writer",
    ):
        monkeypatch.setattr(camera, name, getattr(writer, name))
    await instrument.add_task(
        AcquisitionTask(
            id="task",
            xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0, y=0)]),
            profiles=["single_gfp"],
            z=ZRange(start=0, end=0),
        )
    )
    return writer


async def test_acquisition_manifest_tracks_completed_dataset(
    opened_instrument: Instrument, records: SQLiteRecords, writer: _Writer, tmp_path: Path
) -> None:
    instrument = opened_instrument
    catalog = records.acquisitions
    storage = StorageSpec(path=PurePosixPath("run"))
    activities: list[Activity] = []
    instrument.activity.subscribe(activities.append)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=storage, operator="operator"))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=5)
    captures = [activity for activity in activities if isinstance(activity, CaptureActivity)]
    states = [capture.acquisition for capture in captures if capture.acquisition is not None]

    persisted = await catalog.get(started.id)
    dataset = persisted.volumes[0].datasets["gfp"]
    assert started.status is AcquisitionStatus.RUNNING
    assert started.volumes[0].task == "task"
    assert started.volumes[0].profile == "single_gfp"
    assert "origin" not in writer.opened_kwargs[0]
    assert "shear_xz" not in writer.opened_kwargs[0]
    assert writer.opened_kwargs[0]["channel_label"] == "GFP"
    assert cast("StackIdentity", writer.opened_kwargs[0]["identity"]).image_axes_to_stage is None, (
        "without a calibrated geometry the dataset's axes are not tied to the stage's"
    )
    assert captures[0] == CaptureActivity()
    assert states[0].frames_captured == 0
    assert any(capture.channels == ("gfp",) for capture in captures)
    assert isinstance(activities[-1], IdleActivity)
    assert any(state.manifest_revision > started.revision and state.frames_captured == 1 for state in states)
    assert persisted.status is AcquisitionStatus.COMPLETED
    assert persisted.volumes[0].status is VolumeStatus.COMPLETED
    assert dataset.status is DatasetStatus.COMPLETED
    location = dataset.locations[0]
    assert isinstance(location, LocalLocation)
    assert location.status is LocationStatus.AVAILABLE
    assert location.path == str(tmp_path / "data/run/volumes/000001/single_gfp/gfp.ome.zarr")
    assert persisted.state_snapshot == instrument.state.value.model_dump(mode="json")
    assert persisted.tracker is not None
    assert persisted.tracker.subject_id.startswith("unknown-"), "a run without a subject gets a placeholder"
    assert persisted.tracker.entered_subject_id is None
    assert (tmp_path / "data/run/manifest.json").is_file()
    power_rows = [json.loads(line) for line in (tmp_path / "data/run/laser_power.jsonl").read_text().splitlines()]
    assert power_rows[0]["acquisition_id"] == str(started.id)
    assert any(row["type"] == "sample" for row in power_rows)
    assert power_rows[-1]["acquisition_status"] == "completed"
    assert not (tmp_path / "data/run/record.json").exists()
    assert not writer.released
    assert isinstance(instrument.activity.value, IdleActivity)


@pytest.mark.usefixtures("writer")
async def test_start_acquisition_entered_subject_and_section_reach_the_manifest_with_tracker_ids(
    opened_instrument: Instrument, tmp_path: Path
) -> None:
    instrument = opened_instrument
    await instrument.update_metadata(subject_id="brain 42", section=" slab 3 ")

    started = await instrument.start_acquisition(AcquisitionRequest(storage=StorageSpec(path=PurePosixPath("run"))))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=5)

    manifest = json.loads((tmp_path / "data/run/manifest.json").read_text())
    acquisition_id = manifest["tracker"].pop("acquisition_id")
    assert re.fullmatch(rf"acq-\d{{8}}-\d{{6}}-{started.id.hex[:12]}", acquisition_id)
    assert manifest["tracker"] == {"subject_id": "brain-42", "entered_subject_id": "brain 42", "section": "slab 3"}
    image_id = manifest["volumes"][0]["datasets"]["gfp"]["image_id"]
    assert re.fullmatch(r"img-\d{8}-\d{6}-[0-9a-f]{12}", image_id)


async def test_writer_close_failure_marks_dataset_and_acquisition_failed(
    opened_instrument: Instrument, records: SQLiteRecords, writer: _Writer
) -> None:
    instrument = opened_instrument
    catalog = records.acquisitions
    storage = StorageSpec(path=PurePosixPath("run"))
    writer._close_error = True

    started = await instrument.start_acquisition(AcquisitionRequest(storage=storage, operator="operator"))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=5)

    persisted = await catalog.get(started.id)
    dataset = persisted.volumes[0].datasets["gfp"]
    assert persisted.status is AcquisitionStatus.FAILED
    assert persisted.failure is not None
    assert persisted.volumes[0].status is VolumeStatus.FAILED
    assert dataset.status is DatasetStatus.PARTIAL
    assert dataset.locations[0].status is LocationStatus.FAILED
    assert not writer.released
    assert isinstance(instrument.activity.value, CaptureActivity)
    with pytest.raises(InstrumentBusyError, match="already in progress"):
        await instrument.start_acquisition(AcquisitionRequest(storage=storage))


async def test_profile_preparation_failure_still_stops_daq_and_finalizes_volume(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    stopped = []

    async def fail():
        raise RuntimeError("profile preparation failed")

    async def stop():
        stopped.append(True)

    monkeypatch.setattr(instrument, "_apply_settings", fail)
    monkeypatch.setattr(instrument._hal.signal_generators["daq"], "stop", stop)
    started = await instrument.start_acquisition(AcquisitionRequest(storage=StorageSpec(path=PurePosixPath("run"))))
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=5)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.FAILED
    assert manifest.volumes[0].status is VolumeStatus.FAILED
    assert stopped
    assert not writer.released
    laser = instrument._hal.lasers["laser_488"]
    assert not (await laser.props.get("is_output_enabled")).ok["is_output_enabled"].value


@pytest.mark.parametrize(
    "selected", [{}, {"laser_561": "software"}, {"laser_488": "software", "laser_561": "software"}]
)
async def test_capture_uses_profile_lasers_independently_of_camera(
    opened_instrument: Instrument,
    writer: _Writer,
    monkeypatch: pytest.MonkeyPatch,
    records: SQLiteRecords,
    selected: dict[str, Literal["software", "digital", "analog"]],
) -> None:
    instrument = opened_instrument
    await instrument.update_profile(ProfilePatch(lasers=selected))
    observed = []

    async def start(repeat: int | None = None):
        assert repeat == 1
        enabled = set()
        for uid, laser in instrument._hal.lasers.items():
            if await laser.props.get_value("is_output_enabled"):
                enabled.add(uid)
                assert await laser.props.get_value("modulation_mode") == "software"
        observed.append(enabled)

    monkeypatch.setattr(instrument._hal.signal_generators["daq"], "start", start)
    manifest = await instrument.start_acquisition(
        AcquisitionRequest(storage=StorageSpec(path=PurePosixPath("independent-lasers")))
    )
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=5)
    assert (await records.acquisitions.get(manifest.id)).status is AcquisitionStatus.COMPLETED
    assert observed == [set(selected)]
    assert not writer.released
    for laser in instrument._hal.lasers.values():
        assert not await laser.props.get_value("is_output_enabled")


async def test_acquisition_skips_unchanged_camera_reconfiguration(
    opened_instrument: Instrument,
    writer: _Writer,
    records: SQLiteRecords,
) -> None:
    instrument = opened_instrument
    camera = instrument.active_channels["gfp"].camera
    await instrument.set_device_properties("camera_1", {"exposure_time_ms": 15.0})
    await camera.props.refresh()
    await camera.roi.get()
    await camera.sensor_size_px.get()

    set_calls: list[dict[str, object]] = []
    orig_set = camera.props.set

    async def record_set(**props: object):
        set_calls.append(props)
        return await orig_set(**props)

    camera.props.set = record_set  # type: ignore[method-assign]
    manifest = await instrument.start_acquisition(
        AcquisitionRequest(storage=StorageSpec(path=PurePosixPath("no-camera-reconfig")))
    )
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=5)
    assert (await records.acquisitions.get(manifest.id)).status is AcquisitionStatus.COMPLETED
    assert not writer.released
    assert set_calls == []


async def test_acquisition_passes_calibrated_geometry_and_channel_metadata(
    opened_instrument: Instrument, records: SQLiteRecords, writer: _Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument = opened_instrument
    camera_id = instrument.state.value.imaging.channels["gfp"].detection
    topology = instrument._hal.topology
    detection = dict(topology.detection)
    geometry = AcquisitionGeometry(
        stage_axes=("z", "y", "x"), offset=Vec3D(z=5, y=20, x=30), shear_xz=0.5, shear_yz=-0.25
    )
    detection[camera_id] = detection[camera_id].model_copy(update={"acquisition_geometry": geometry})
    monkeypatch.setattr(instrument._hal, "_topology", topology.model_copy(update={"detection": detection}))
    await instrument.update_task(
        "task", TaskPatch(xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=0, y=0), Point2D(x=10, y=0)]))
    )
    started = await instrument.start_acquisition(
        AcquisitionRequest(storage=StorageSpec(path=PurePosixPath("geometry")))
    )
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=10)
    assert len(writer.opened_kwargs) == 2
    for index, kwargs in enumerate(writer.opened_kwargs):
        origin = kwargs["origin"]
        shear_yz = kwargs["shear_yz"]
        shear_xz = kwargs["shear_xz"]
        assert isinstance(origin, Vec3D)
        assert isinstance(shear_yz, float)
        assert isinstance(shear_xz, float)
        assert origin.z == 5
        assert origin.y + shear_yz * origin.z == 20
        assert origin.x + shear_xz * origin.z == 30 + index * 10
        assert kwargs["channel_label"] == instrument.state.value.imaging.channels["gfp"].label
        assert kwargs["channel_color"] == instrument.state.value.imaging.channels["gfp"].colormap.lstrip("#").upper()
    assert started.volumes[0].x == 0
    manifest = await records.acquisitions.get(started.id)
    assert manifest.tracker is not None
    assert [kwargs["identity"] for kwargs in writer.opened_kwargs] == [
        StackIdentity.model_validate(
            {
                "image_id": volume.datasets["gfp"].image_id,
                "acquisition_id": manifest.tracker.acquisition_id,
                "volume": f"{number:06d}",
                "image_axes_to_stage": {"z": "z", "y": "y", "x": "x"},
                "dropped_frames_file": None,
            }
        )
        for number, volume in enumerate(manifest.volumes, 1)
    ], "each camera is handed the IDs the manifest records, its volume, and the calibration's stage axes"


async def test_stepped_batch_capture_starts_signal_generators_with_finite_batch_frame_repeat(
    opened_instrument: Instrument,
    writer: _Writer,
    records: SQLiteRecords,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instrument = opened_instrument
    await instrument.update_output(WriterPatch(max_level=ScaleLevel.L0, shard_z_chunks=1, batch_z_shards=1))
    assert instrument.state.value.output.batch_z == 64
    await instrument.update_profile(ProfilePatch(z_step=4.0))
    await instrument.update_task("task", TaskPatch(z=ZRange(start=0.0, end=520.0)))
    events: list[tuple[str, int | None]] = []
    daq = instrument._hal.signal_generators["daq"]
    orig_start = daq.start
    orig_stop = daq.stop
    orig_begin_batch = writer.begin_batch

    async def begin_batch(frames: int, trigger_mode: TriggerMode = TriggerMode.ON) -> None:
        events.append(("batch", frames))
        await orig_begin_batch(frames, trigger_mode)

    async def start(repeat: int | None = None) -> None:
        events.append(("start", repeat))
        await orig_start(repeat)

    async def stop() -> None:
        events.append(("stop", None))
        await orig_stop()

    monkeypatch.setattr(instrument._hal.cameras["camera_1"], "begin_batch", begin_batch)
    monkeypatch.setattr(daq, "start", start)
    monkeypatch.setattr(daq, "stop", stop)

    started = await instrument.start_acquisition(
        AcquisitionRequest(storage=StorageSpec(path=PurePosixPath("finite-batches")))
    )
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=5)
    manifest = await records.acquisitions.get(started.id)
    assert manifest.status is AcquisitionStatus.COMPLETED
    assert events == [
        ("batch", 64),
        ("start", 64),
        ("stop", None),
        ("batch", 64),
        ("start", 64),
        ("stop", None),
        ("batch", 3),
        ("start", 3),
        ("stop", None),
        ("stop", None),
    ]


@pytest.mark.parametrize(("threshold_s", "count", "expect_after"), [(600.0, 256, False), (0.0, 200, True)])
async def test_dark_frame_acquisition_before_and_conditional_after(
    opened_instrument: Instrument,
    records: SQLiteRecords,
    writer: _Writer,
    threshold_s: float,
    count: int,
    expect_after: bool,
) -> None:
    instrument = opened_instrument
    instrument._dark_frame_post_scan_threshold_s = threshold_s
    await instrument.update_task("task", TaskPatch(acquire_dark_frames=True, dark_frame_count=count))

    started = await instrument.start_acquisition(
        AcquisitionRequest(storage=StorageSpec(path=PurePosixPath("dark-run")))
    )
    await asyncio.wait_for(instrument.wait_acquisition(), timeout=5)
    persisted = await records.acquisitions.get(started.id)
    assert persisted.status is AcquisitionStatus.COMPLETED

    expected_subpaths = [
        PurePosixPath("volumes/000001/single_gfp/gfp.ome.zarr/dark/before"),
        PurePosixPath("volumes/000001/single_gfp/gfp"),
    ]
    if expect_after:
        expected_subpaths.append(PurePosixPath("volumes/000001/single_gfp/gfp.ome.zarr/dark/after"))
    assert writer.opened_subpaths == expected_subpaths
    assert ["identity" in kwargs for kwargs in writer.opened_kwargs] == [False, True, *([False] * expect_after)], (
        "dark-frame stacks are not in the manifest, so their cameras are told to write no acquisition record"
    )
    assert writer.opened_kwargs[0]["num_frames"] == count
    full, rem = divmod(count, 64)
    expected_dark = [(64, TriggerMode.OFF)] * full + ([(rem, TriggerMode.OFF)] if rem else [])
    assert writer.batch_triggers == [*expected_dark, (1, TriggerMode.ON), *(expected_dark if expect_after else [])]

    vol_df = persisted.volumes[0].darkfield
    assert vol_df is not None
    assert vol_df["enabled"] is True
    assert vol_df["frames"] == count
    assert "before" not in vol_df
    assert "after" not in vol_df
    ch_df = cast("dict[str, dict[str, object]]", vol_df["channels"])["gfp"]
    assert ch_df["before"] == "dark/before.ome.zarr"
    assert ch_df["acquisition_before"] == "volumes/000001/single_gfp/gfp.ome.zarr/dark/before.ome.zarr"
    assert ch_df["acquisition_after"] == (
        "volumes/000001/single_gfp/gfp.ome.zarr/dark/after.ome.zarr" if expect_after else None
    )
    assert len(writer.updated_darkfield) == 1
    assert writer.updated_darkfield[0][0] == PurePosixPath("volumes/000001/single_gfp/gfp")
    assert writer.updated_darkfield[0][1]["after"] == ("dark/after.ome.zarr" if expect_after else None)


async def test_writer_patch_accepts_compression_and_gpu_fields(opened_instrument: Instrument) -> None:
    await opened_instrument.update_output(
        WriterPatch(
            compression_level=5,
            compression_shuffle="shuffle",
            skip_empty_chunks=True,
            use_gpu=True,
        )
    )
    out = opened_instrument.state.value.output
    assert out.compression_level == 5
    assert out.compression_shuffle == "shuffle"
    assert out.skip_empty_chunks is True
    assert out.use_gpu is True
