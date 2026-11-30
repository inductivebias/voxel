from unittest.mock import AsyncMock

from vxl.devices.camera.base import SnapshotFrameInfo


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
