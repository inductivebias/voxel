from vxlib.vector import IVec2D

from vxl.devices.camera.simulated import SimulatedCamera


def test_simulated_camera_acquisition_rate_limit_and_gpu_binning() -> None:
    cam = SimulatedCamera("cam")
    cam.update_roi(cam.roi.model_copy(update={"w": 64, "h": 64}))
    assert cam.acquisition_rate_limit_hz is not None
    assert cam.acquisition_rate_limit_hz > 0
    assert cam.output_frame_size_px == IVec2D(y=64, x=64)
    assert not cam.has_gpu_binning

    cam.gpu_bin_y = 2
    cam.gpu_bin_x = 4
    assert cam.has_gpu_binning
    assert cam.output_frame_size_px == IVec2D(y=32, x=16)

    cam.start(frame_count=1)
    try:
        raw = cam.grab_frame_owned()
    finally:
        cam.stop()
    binned = cam.apply_gpu_binning_2d(raw)
    assert binned.shape == (32, 16)
