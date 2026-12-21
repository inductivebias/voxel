import asyncio
import json
from pathlib import Path, PurePosixPath

import pytest
from ome_zarr_writer import (
    Local,
    OmeZarrDataset,
    ScaleLevel,
    Vec3D,
    WriterSettings,
    deskew_dataset,
    deskewed_width,
    shear_xz_from_angle,
)
from vxl_records import LocalLocation, StorageSpec
from vxl_records.tform import ACQUISITION_RECORD

from vxl._utils import software
from vxl.devices.camera import CaptureState, SensorROI, StackIdentity
from vxl.devices.camera.base import CameraController, TriggerMode
from vxl.devices.camera.simulated import SimulatedCamera
from vxl.system import System

pytestmark = pytest.mark.slow


async def test_close_stack_during_collection_drains_real_writer_and_camera_restarts(tmp_path: Path) -> None:
    camera = SimulatedCamera(
        "cancel-camera",
        frame_source={"pattern": "gradient_x", "sensor_size_px": "64,64"},
        start_delay_s=0,
        stop_delay_s=0,
    )
    camera.exposure_time_ms = 100
    controller = CameraController(camera, system=System(store=tmp_path, scratch=tmp_path / "scratch"))

    async def closed() -> None:
        async with asyncio.timeout(15):
            while await controller.capture_state() is not CaptureState.CLOSED:  # noqa: ASYNC110 - exercise the public polling API
                await asyncio.sleep(0.01)

    try:
        for name, frames in (("cancelled", 100), ("next", 1)):
            await controller.open_stack(
                num_frames=frames,
                z_step=1,
                magnification=1,
                storage=StorageSpec(path=PurePosixPath(name)),
                subpath=PurePosixPath("stack"),
                settings=WriterSettings(max_level=ScaleLevel.L0),
            )
            await controller.begin_batch(frames, trigger_mode=TriggerMode.OFF)
            await asyncio.sleep(0.03)
            await controller.close_stack()
            await controller.close_stack()
            await closed()
            assert camera.stream_info is None, "camera must stop before buffers are freed"
        await controller.release_writer()
    finally:
        await controller.close()


async def test_simulated_camera_stack_writes_v06_metadata_and_deskews(tmp_path: Path) -> None:
    camera = SimulatedCamera(
        "oblique-camera",
        frame_source={"pattern": "gradient_x", "sensor_size_px": "64,64"},
        start_delay_s=0,
        stop_delay_s=0,
    )
    camera.exposure_time_ms = 5
    controller = CameraController(camera, system=System(store=tmp_path, scratch=tmp_path / "scratch"))

    async def wait_state(target_state: CaptureState) -> None:
        async with asyncio.timeout(15):
            while await controller.capture_state() is not target_state:  # noqa: ASYNC110
                await asyncio.sleep(0.01)

    try:
        shear_xz = shear_xz_from_angle(28.0)
        location = await controller.open_stack(
            num_frames=8,
            z_step=0.5,
            magnification=1.0,
            storage=StorageSpec(path=PurePosixPath("oblique_run")),
            subpath=PurePosixPath("volumes/000001/gfp"),
            settings=WriterSettings(max_level=ScaleLevel.L1),
            origin=Vec3D(z=37000.0, y=100.0, x=200.0),
            shear_xz=shear_xz,
            channel_label="GFP",
            channel_color="00FF00",
        )
        assert isinstance(location, LocalLocation)
        await controller.begin_batch(8, trigger_mode=TriggerMode.OFF)
        await wait_state(CaptureState.DONE)
        await controller.close_stack()
        await wait_state(CaptureState.CLOSED)
        await controller.release_writer()
    finally:
        await controller.close()

    raw_path = Path(location.path)
    assert not (raw_path / "tform").exists(), "a stack opened without an identity, as dark frames are, gets no record"
    raw_meta = OmeZarrDataset.read_metadata(raw_path)
    assert raw_meta.group.attributes.ome.version == "0.6"
    assert raw_meta.shear_xz == pytest.approx(shear_xz)
    assert raw_meta.group.attributes.ome.omero is not None
    assert raw_meta.group.attributes.ome.omero.channels[0].label == "GFP"
    assert raw_meta.group.attributes.ome.omero.channels[0].color == "00FF00"

    deskewed_path = deskew_dataset(raw_path, Local(target=tmp_path / "deskewed_gfp"), slots=3)
    deskewed_meta = OmeZarrDataset.read_metadata(deskewed_path)
    expected_shear_factor = shear_xz * raw_meta.voxel_size.z / raw_meta.voxel_size.x
    expected_w = deskewed_width(64, 8, expected_shear_factor)
    assert deskewed_meta.group.attributes.ome.version == "0.6"
    assert deskewed_meta.shear_xz == 0.0
    assert deskewed_meta.volume_shape.x == expected_w
    assert deskewed_meta.volume_shape.y == 64
    assert deskewed_meta.volume_shape.z == 8


async def test_free_running_batch_records_frame_numbers_and_stops_on_request(tmp_path: Path) -> None:
    camera = SimulatedCamera(
        "free-run-camera",
        frame_source={"pattern": "gradient_x", "sensor_size_px": "64,64"},
        start_delay_s=0,
        stop_delay_s=0,
        lost_frame_numbers=[3, 6],
    )
    camera.exposure_time_ms = 5
    controller = CameraController(camera, system=System(store=tmp_path, scratch=tmp_path / "scratch"))

    async def wait_state(target_state: CaptureState) -> None:
        async with asyncio.timeout(15):
            while await controller.capture_state() is not target_state:  # noqa: ASYNC110
                await asyncio.sleep(0.01)

    try:
        await controller.open_stack(
            num_frames=1000,
            z_step=1,
            magnification=1,
            storage=StorageSpec(path=PurePosixPath("free_run")),
            subpath=PurePosixPath("stack"),
            settings=WriterSettings(max_level=ScaleLevel.L0),
        )
        await controller.begin_batch(1000, trigger_mode=TriggerMode.OFF)
        async with asyncio.timeout(15):
            while await controller.captured_frames() < 8:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        await controller.stop_batch()
        await wait_state(CaptureState.DONE)

        numbers = await controller.frame_numbers()
        assert numbers.source == "camera"
        delivered = await controller.captured_frames()
        assert 8 <= delivered < 1000, "the batch ended at the request, short of its bound"
        assert len(numbers.numbers) == delivered
        assert numbers.numbers[:6] == [1, 2, 4, 5, 7, 8], "lost exposures keep their numbers"
        assert await controller.dropped_frames() == 2
        await controller.close_stack()
        await wait_state(CaptureState.CLOSED)
    finally:
        await controller.close()


IDENTITY = StackIdentity(
    image_id="img-20261215-211112-4f9c2a7e1b3d",
    acquisition_id="acq-20261215-211112-6d2dfca75f8b",
    volume="000007",
    image_axes_to_stage={"z": "x", "y": "y", "x": "z"},
    dropped_frames_file="scan_events.npz",
)


async def test_close_stack_identified_stack_writes_its_acquisition_record_inside_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    camera = SimulatedCamera(
        "record-camera",
        frame_source={"pattern": "gradient_x", "sensor_size_px": "128,256"},
        start_delay_s=0,
        stop_delay_s=0,
        lost_frame_numbers=[1],
    )
    camera.exposure_time_ms = 5
    applied = camera.update_roi(SensorROI(x=16, y=40, w=100, h=70))
    camera.gpu_bin_y = 3
    camera.gpu_pre_filter = "highpass"
    monkeypatch.setenv("VOXEL_GIT_COMMIT", "commit-when-started")
    software._software_at_first_call.cache_clear()
    controller = CameraController(camera, system=System(store=tmp_path, scratch=tmp_path / "scratch"))

    async def wait_state(target_state: CaptureState) -> None:
        async with asyncio.timeout(60):
            while await controller.capture_state() is not target_state:  # noqa: ASYNC110
                await asyncio.sleep(0.01)

    try:
        location = await controller.open_stack(
            num_frames=1000,
            z_step=1,
            magnification=1,
            storage=StorageSpec(path=PurePosixPath("run")),
            subpath=PurePosixPath("volumes/000007/profile/gfp"),
            settings=WriterSettings(max_level=ScaleLevel.L0),
            identity=IDENTITY,
        )
        assert isinstance(location, LocalLocation)
        record_path = Path(location.path) / ACQUISITION_RECORD
        assert not record_path.exists(), "the record waits for the stack to close, when its frame count is final"
        readout_time_ms = camera.readout_time_ms
        camera.gpu_bin_y = 1
        monkeypatch.setenv("VOXEL_GIT_COMMIT", "checkout-changed-while-running")

        await controller.begin_batch(1000, trigger_mode=TriggerMode.OFF)
        async with asyncio.timeout(60):
            while await controller.captured_frames() < 4:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        await controller.stop_batch()
        await wait_state(CaptureState.DONE)
        delivered = await controller.captured_frames()
        await controller.close_stack()
        await wait_state(CaptureState.CLOSED)
        await controller.release_writer()
    finally:
        await controller.close()
        software._software_at_first_call.cache_clear()

    record = json.loads(record_path.read_text(encoding="utf-8"))
    steps = {step["kind"]: step for step in record["steps"]}
    assert (applied.y, applied.x, applied.h, applied.w) == (48, 16, 64, 96), "the request was moved onto the grid"
    assert steps["sensor_region"] == {"kind": "sensor_region", "offset_yx": [48, 16], "shape_yx": [64, 96]}, (
        "the region the camera applied, not the one requested"
    )
    assert list(steps) == [
        "sensor_region",
        "camera_binning",
        "camera_mode",
        "frames_to_planes",
        "prefilter",
        "software_binning",
    ], "steps are listed in the order they are applied"
    assert {key: record[key] for key in ("image_id", "acquisition_id", "volume", "image_axes_to_stage")} == {
        "image_id": IDENTITY.image_id,
        "acquisition_id": IDENTITY.acquisition_id,
        "volume": "000007",
        "image_axes_to_stage": {"z": "x", "y": "y", "x": "z"},
    }
    assert record["camera"] == {"id": "record-camera", "serial": None, "model": None, "sensor_shape_yx": [128, 256]}
    assert steps["camera_binning"]["factor_yx"] == [1, 1]
    assert steps["camera_mode"] == {
        "kind": "camera_mode",
        "readout": "rolling",
        "readout_order": None,
        "sensor_mode": "Dynamic Range",
        "readout_time_ms": readout_time_ms,
        "line_time_s": pytest.approx(readout_time_ms / 1000 / 64),
        "exposure_time_ms": 5.0,
    }, "what the camera does not report, here its row order, stays null"
    assert steps["frames_to_planes"] == {
        "kind": "frames_to_planes",
        "rule": "delivered_frame_index",
        "frame_number_source": "camera",
        "first_frame_number": 2,
        "frame_count": delivered,
        "dropped_frames_in": "../../../scan_events.npz",
    }, "the camera's first exposure never arrived, so the first stored frame is its second"
    assert steps["prefilter"] == {
        "kind": "prefilter",
        "name": "highpass",
        "size": 3,
        "sigma": pytest.approx(0.5**0.5),
        "add": 100.0,
    }
    assert steps["software_binning"] == {
        "kind": "software_binning",
        "factor_yx": [3, 1],
        "mode": "mean",
        "remainder": "trailing rows and columns dropped",
        "rounding": "round_half_up",
        "clip": [0, 65535],
    }, "a setting changed after the stack opened does not reach its record"
    assert record["dtype"] == "uint16"
    assert record["software"]["name"] == "voxel"
    assert record["software"]["commit"] == "commit-when-started", "records name the code the controller started with"
    stored = OmeZarrDataset.read_metadata(Path(location.path)).volume_shape
    assert (stored.z, stored.y, stored.x) == (delivered, 64 // 3, 96), "the record's steps end at the stored array"


async def test_close_stack_cancelled_mid_grab_numbers_the_frame_that_still_reaches_the_store(tmp_path: Path) -> None:
    camera = SimulatedCamera(
        "cancelled-camera",
        frame_source={"pattern": "gradient_x", "sensor_size_px": "64,64"},
        start_delay_s=0,
        stop_delay_s=0,
    )
    camera.exposure_time_ms = 100  # each grab after the first blocks about 100 ms, so the close lands inside one
    controller = CameraController(camera, system=System(store=tmp_path, scratch=tmp_path / "scratch"))

    try:
        location = await controller.open_stack(
            num_frames=100,
            z_step=1,
            magnification=1,
            storage=StorageSpec(path=PurePosixPath("run")),
            subpath=PurePosixPath("gfp"),
            settings=WriterSettings(max_level=ScaleLevel.L0),
            identity=IDENTITY,
        )
        assert isinstance(location, LocalLocation)
        await controller.begin_batch(100, trigger_mode=TriggerMode.OFF)
        async with asyncio.timeout(15):
            while await controller.captured_frames() < 2:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        counted_before_close = await controller.captured_frames()
        await controller.close_stack()
        async with asyncio.timeout(15):
            while await controller.capture_state() is not CaptureState.CLOSED:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        numbers = await controller.frame_numbers()
        await controller.release_writer()
    finally:
        await controller.close()

    stored = OmeZarrDataset.read_metadata(Path(location.path)).volume_shape.z
    record = json.loads((Path(location.path) / ACQUISITION_RECORD).read_text(encoding="utf-8"))
    (frames,) = (step for step in record["steps"] if step["kind"] == "frames_to_planes")
    assert stored == counted_before_close + 1, "the grab in flight when the stack closed still reached the store"
    assert numbers.numbers == list(range(1, stored + 1)), "every stored frame keeps the camera's number for it"
    assert (frames["frame_count"], frames["first_frame_number"]) == (stored, 1)


async def test_close_stack_record_that_cannot_be_written_fails_the_close(tmp_path: Path) -> None:
    camera = SimulatedCamera(
        "unwritable-camera",
        frame_source={"pattern": "gradient_x", "sensor_size_px": "64,64"},
        start_delay_s=0,
        stop_delay_s=0,
    )
    camera.exposure_time_ms = 5
    controller = CameraController(camera, system=System(store=tmp_path, scratch=tmp_path / "scratch"))

    async def settled() -> CaptureState:
        async with asyncio.timeout(60):
            while (state := await controller.capture_state()) in (CaptureState.COLLECTING, CaptureState.CLOSING):  # noqa: ASYNC110
                await asyncio.sleep(0.01)
            return state

    try:
        location = await controller.open_stack(
            num_frames=2,
            z_step=1,
            magnification=1,
            storage=StorageSpec(path=PurePosixPath("run")),
            subpath=PurePosixPath("gfp"),
            settings=WriterSettings(max_level=ScaleLevel.L0),
            identity=IDENTITY,
        )
        assert isinstance(location, LocalLocation)
        # A file where the record's folder belongs, as a full or read-only disk would also refuse it.
        (Path(location.path) / ACQUISITION_RECORD.parts[0]).write_text("in the way", encoding="utf-8")
        await controller.begin_batch(2, trigger_mode=TriggerMode.OFF)
        assert await settled() is CaptureState.DONE
        await controller.close_stack()

        with pytest.raises(RuntimeError, match="Capture task failed"):
            await settled()
        await controller.release_writer()
    finally:
        await controller.close()
