from unittest.mock import AsyncMock

import pytest

from vxl.devices.camera.base import SnapshotFrameInfo
from vxl.instrument import OperationRejectedError


async def test_snapshot_builds_metadata_with_current_property_api(opened_instrument, monkeypatch):
    instrument = opened_instrument
    camera = instrument._hal.cameras["camera_1"]
    monkeypatch.setattr(camera, "arm_capture", AsyncMock())
    monkeypatch.setattr(camera, "capture_frames_raw", AsyncMock(return_value=1))
    process = AsyncMock(
        return_value=SnapshotFrameInfo(
            camera_id="camera_1",
            width=64,
            height=64,
            dtype="uint16",
            min_adu=0,
            max_adu=42,
            mean_adu=20,
            std_adu=2,
        )
    )
    monkeypatch.setattr(camera, "process_snapshot", process)
    snapshot = await instrument.snapshot(save_tiff=False)
    assert snapshot.frames
    metadata = process.call_args.kwargs["metadata"]
    assert metadata["exposure_time_ms"] > 0
    laser = next(iter(metadata["lasers"].values()))
    assert laser["wavelength"] > 0
    assert laser["source_power_setpoint_mw"] >= 0
    assert "output_level_percent" in laser
    assert process.call_args.kwargs["save_path"] is None
    for handle in instrument._hal.lasers.values():
        assert not await handle.props.get_value("is_output_enabled")


async def test_stationary_captures_reject_offline_fallback_hardware(opened_instrument):
    instrument = opened_instrument
    instrument._hal._device_interfaces["camera_1"] = instrument._hal._device_interfaces["camera_1"].model_copy(
        update={"is_fallback": True}
    )
    with pytest.raises(OperationRejectedError, match="Hardware unavailable: camera_1"):
        await instrument.snapshot(save_tiff=False)
    with pytest.raises(OperationRejectedError, match="Hardware unavailable: camera_1"):
        await instrument.run_snr_diagnostics(num_frames=4, dark_frames=0)


async def test_arm_failure_frees_cameras_and_lasers_stay_off(opened_instrument, monkeypatch):
    instrument = opened_instrument
    camera = instrument._hal.cameras["camera_1"]
    monkeypatch.setattr(camera, "arm_capture", AsyncMock(side_effect=RuntimeError("arm failed")))
    release = AsyncMock(return_value=0)
    monkeypatch.setattr(camera, "capture_frames_raw", release)
    with pytest.raises(BaseExceptionGroup):
        await instrument.snapshot(save_tiff=False)
    release.assert_awaited_with(0)
    for handle in instrument._hal.lasers.values():
        assert not await handle.props.get_value("is_output_enabled")


async def test_laser_off_failure_is_raised_but_never_masks_capture_error(opened_instrument, monkeypatch):
    instrument = opened_instrument
    camera = instrument._hal.cameras["camera_1"]
    monkeypatch.setattr(camera, "arm_capture", AsyncMock())
    real_inhibit = instrument._inhibit_laser_outputs
    calls = 0

    async def _inhibit_fails_after_capture() -> None:
        nonlocal calls
        calls += 1
        await real_inhibit()
        if calls > 1:  # the first call is the pre-capture inhibit in _stationary_capture
            raise RuntimeError("laser off failed")

    monkeypatch.setattr(instrument, "_inhibit_laser_outputs", _inhibit_fails_after_capture)

    monkeypatch.setattr(camera, "capture_frames_raw", AsyncMock(return_value=1))
    with pytest.raises(RuntimeError, match="laser off failed"):
        await instrument.snapshot(save_tiff=False)

    calls = 0
    monkeypatch.setattr(camera, "capture_frames_raw", AsyncMock(side_effect=RuntimeError("grab failed")))
    with pytest.raises(BaseExceptionGroup) as excinfo:
        await instrument.snapshot(save_tiff=False)
    assert excinfo.group_contains(RuntimeError, match="grab failed")


async def test_snr_rejects_single_dark_frame_and_releases_buffers_on_failure(opened_instrument, monkeypatch):
    instrument = opened_instrument
    with pytest.raises(OperationRejectedError, match="dark_frames"):
        await instrument.run_snr_diagnostics(num_frames=4, dark_frames=1)

    camera = instrument._hal.cameras["camera_1"]
    monkeypatch.setattr(camera, "arm_capture", AsyncMock())

    async def _capture(num_frames: int = 1, *, slot_key: str = "snapshot") -> int:
        if slot_key == "dark":
            raise RuntimeError("dark burst failed")
        return num_frames

    capture = AsyncMock(side_effect=_capture)
    monkeypatch.setattr(camera, "capture_frames_raw", capture)
    with pytest.raises(BaseExceptionGroup):
        await instrument.run_snr_diagnostics(num_frames=4, dark_frames=2)
    capture.assert_awaited_with(0)  # the buffered signal stack is released


async def test_capture_pixel_size_is_magnification_derived(opened_instrument):
    instrument = opened_instrument
    camera = instrument._hal.cameras["camera_1"]
    pixel = await camera.pixel_size_um.get()
    binning = int(await camera.props.get_value("binning"))
    magnification = instrument._hal.topology.detection["camera_1"].magnification
    (py, px), exp_ms = await instrument._camera_capture_info(camera)
    assert py == pytest.approx(pixel.y * binning / magnification)
    assert px == pytest.approx(pixel.x * binning / magnification)
    assert exp_ms > 0
