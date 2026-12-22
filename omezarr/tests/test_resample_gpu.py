"""CPU-vs-GPU parity tests for CudaPlaneAccumulator and FrameResampler(use_gpu=True)."""

import numpy as np
import pytest
from ome_zarr_writer.resample import (
    FrameResampler,
    FrameTiming,
    camera_frame_mapping,
    stage_frame_mapping,
)
from ome_zarr_writer.resample_gpu import gpu_resample_available

pytestmark = pytest.mark.skipif(not gpu_resample_available(), reason="CUDA GPU not available")


def _run_pair(
    ttl: np.ndarray,
    timing: FrameTiming,
    mapping,
    frames: np.ndarray,
    *,
    dtype=np.float32,
    cval: float = 0.0,
):
    cpu = FrameResampler(ttl, timing, mapping, dtype=dtype, cval=cval, use_gpu=False)
    gpu = FrameResampler(ttl, timing, mapping, dtype=dtype, cval=cval, use_gpu=True)
    cpu_planes = np.stack([p.copy() for p in cpu.planes(enumerate(frames))], axis=0)
    gpu_planes = np.stack([p.copy() for p in gpu.planes(enumerate(frames))], axis=0)
    return cpu_planes, gpu_planes, cpu.coverage, gpu.coverage, cpu.accumulator, gpu.accumulator


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_gpu_camera_frame_matches_cpu(dtype) -> None:
    rng = np.random.default_rng(7)
    ttl = np.linspace(0.0, 0.12, 13)
    h, w, n_frames = 24, 32, 14
    starts = np.linspace(0.002, 0.105, n_frames)
    timing = FrameTiming(frame_start_s=starts, frame_end_s=starts + 0.009, line_time_s=2e-4, readout_order="top_down")
    mapping = camera_frame_mapping((h, w), 12, pixel_size_yx=(0.5, 0.5), shear_xz=0.45, shear_yz=0.0, plane_spacing=1.0)
    frames = rng.uniform(100.0, 2000.0, size=(n_frames, h, w)).astype(dtype)

    cpu_p, gpu_p, cpu_cov, gpu_cov, cpu_acc, gpu_acc = _run_pair(ttl, timing, mapping, frames, dtype=dtype, cval=5.0)
    assert gpu_acc.n_slots == cpu_acc.n_slots
    np.testing.assert_allclose(gpu_cov, cpu_cov, rtol=1e-6, atol=1e-6)
    atol = 1.0 if np.issubdtype(dtype, np.integer) else 1e-3
    np.testing.assert_allclose(gpu_p.astype(np.float64), cpu_p.astype(np.float64), rtol=1e-4, atol=atol)


def test_gpu_stage_frame_tilted_sheet_matches_cpu() -> None:
    rng = np.random.default_rng(13)
    ttl = np.linspace(0.0, 0.10, 11)
    h, w, n_frames = 20, 28, 12
    starts = np.linspace(0.001, 0.088, n_frames)
    timing = FrameTiming(
        frame_start_s=starts, frame_end_s=starts + 0.008, line_time_s=1.5e-4, readout_order="bottom_up"
    )
    mapping, _voxel, _origin = stage_frame_mapping(
        (h, w), 10, pixel_size_yx=(0.5, 0.5), shear_xz=0.47, shear_yz=0.1, plane_spacing=1.0
    )
    frames = rng.uniform(50.0, 1500.0, size=(n_frames, h, w)).astype(np.float32)

    cpu_p, gpu_p, cpu_cov, gpu_cov, cpu_acc, gpu_acc = _run_pair(
        ttl, timing, mapping, frames, dtype=np.float32, cval=-1.0
    )
    assert gpu_acc.n_slots == cpu_acc.n_slots
    np.testing.assert_allclose(gpu_cov, cpu_cov, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(gpu_p, cpu_p, rtol=1e-4, atol=1e-3)


def test_gpu_wide_exposure_sizes_slots_and_pieces_dynamically() -> None:
    """Exposure spanning > 16 Z' planes must not wrap slots or drop row pieces on GPU."""
    rng = np.random.default_rng(99)
    n_planes = 30
    ttl = np.linspace(0.0, 0.30, n_planes + 1)
    h, w, n_frames = 12, 16, 4
    starts = np.array([0.00, 0.04, 0.08, 0.12])
    ends = starts + 0.19  # spans ~19 planes (> hardcoded 16 slots / 12 piece-pairs)
    timing = FrameTiming(frame_start_s=starts, frame_end_s=ends, line_time_s=0.0)
    mapping = camera_frame_mapping(
        (h, w), n_planes, pixel_size_yx=(1.0, 1.0), shear_xz=0.0, shear_yz=0.0, plane_spacing=1.0
    )
    frames = rng.uniform(200.0, 800.0, size=(n_frames, h, w)).astype(np.float32)

    cpu_p, gpu_p, cpu_cov, gpu_cov, cpu_acc, gpu_acc = _run_pair(ttl, timing, mapping, frames, dtype=np.float32)
    assert gpu_acc.n_slots == cpu_acc.n_slots > 16
    np.testing.assert_allclose(gpu_cov, cpu_cov, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(gpu_p, cpu_p, rtol=1e-4, atol=1e-3)


def test_gpu_close_before_inf_and_out_of_order_rejection() -> None:
    ttl = np.linspace(0.0, 0.05, 6)
    h, w = 8, 8
    starts = np.array([0.005, 0.025])
    timing = FrameTiming(frame_start_s=starts, frame_end_s=starts + 0.005)
    mapping = camera_frame_mapping((h, w), 5, pixel_size_yx=(1.0, 1.0), shear_xz=0.0, shear_yz=0.0, plane_spacing=1.0)
    gpu = FrameResampler(ttl, timing, mapping, dtype=np.float32, use_gpu=True)
    # Must not raise OverflowError when closing with +inf; drains all 5 empty planes cleanly.
    drained = list(gpu.accumulator.close_before(float("inf")))
    assert len(drained) == 5
    # Now slots are already closed past frame 0; adding a frame targeting earlier slots must raise ValueError.
    with pytest.raises(ValueError, match="outside the open slots"):
        gpu.accumulator.add(np.zeros((h, w), dtype=np.float32), np.full(h, 0.005), np.full(h, 0.010))
