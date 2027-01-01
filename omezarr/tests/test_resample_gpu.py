"""CPU-vs-GPU parity tests for CudaPlaneAccumulator and FrameResampler(use_gpu=True)."""

import numpy as np
import pytest
from ome_zarr_writer.dataset import BinningMode, PreFilterType
from ome_zarr_writer.preprocess import PreprocessConfig, filter_and_bin_volume
from ome_zarr_writer.resample import (
    CalibratedGeometry,
    FrameResampler,
    FrameTiming,
    KeystoneSpec,
    TimeModel,
    calibrated_stage_frame_mapping,
    camera_frame_mapping,
    row_delays,
    stage_frame_mapping,
    time_model,
)
from ome_zarr_writer.resample_gpu import StreamingCudaResampler, gpu_resample_available

pytestmark = pytest.mark.skipif(not gpu_resample_available(), reason="CUDA GPU not available")


def _run_pair(
    ttl: np.ndarray | TimeModel,
    timing: FrameTiming,
    mapping,
    frames: np.ndarray,
    *,
    dtype: type[np.floating] | type[np.integer] = np.float32,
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


def test_calibrated_stage_frame_with_keystone_roll_and_offset_aligns_two_cameras_on_cpu_and_gpu() -> None:
    """Calibrated affine + quadratic keystone + inter-camera offset aligns two cameras to true stage coords."""
    angle = np.radians(66.0)
    px1 = 0.5
    # Camera 1: rows -> (+cos X, +sin Z), cols -> (+Y).
    s2s_1 = np.array([[px1 * np.cos(angle), 0.0], [0.0, px1], [px1 * np.sin(angle), 0.0]])
    # Camera 2: coarser pixels (0.75 um), +3 deg roll, cropped ROI (4, 6), and known 3D stage offset.
    px2 = 0.75
    roll = np.radians(3.0)
    r2_base = np.array([px2 * np.cos(angle), 0.0, px2 * np.sin(angle)])
    c2_base = np.array([0.0, px2, 0.0])
    s2s_2 = np.column_stack(
        [np.cos(roll) * r2_base + np.sin(roll) * c2_base, -np.sin(roll) * r2_base + np.cos(roll) * c2_base]
    )
    offset_origin_2 = np.array([2.4, -3.1, 1.8])
    roi_2 = (4, 6)

    ks_1 = KeystoneSpec(
        center_yx_px=(16.0, 20.0),
        scale_yx_px=(16.0, 20.0),
        row_coeffs_px=(3.2, 1.2, 1.0),
        col_coeffs_px=(-0.8, 3.0, -1.0),
    )
    ks_2 = KeystoneSpec(
        center_yx_px=(14.0, 16.0),
        scale_yx_px=(14.0, 16.0),
        row_coeffs_px=(-2.0, 0.8, 0.5),
        col_coeffs_px=(0.5, -2.2, 0.8),
    )

    stage_start = np.array([100.0, 50.0, 20.0])
    n_planes = 24
    plane_spacing = 1.0
    ttl = np.linspace(0.0, 0.24, n_planes + 1)
    n_frames = 48
    starts = np.linspace(0.002, 0.232, n_frames)
    timing = FrameTiming(frame_start_s=starts, frame_end_s=starts + 0.004)
    # Place a bright Gaussian bead near a corner of the shared FOV where keystone displacement is largest.
    bead_stage = np.array([115.0, 67.5, 32.8])  # (x, y, z)

    def render_stack(
        shape: tuple[int, int], s2s: np.ndarray, ks: KeystoneSpec, roi: tuple[int, int], off: np.ndarray
    ) -> np.ndarray:
        h, w = shape
        ys, xs = np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64)
        yg, xg = np.meshgrid(ys, xs, indexing="ij")
        r = yg + roi[0]
        c = xg + roi[1]
        u = (r - ks.center_yx_px[0]) / ks.scale_yx_px[0]
        v = (c - ks.center_yx_px[1]) / ks.scale_yx_px[1]
        r_corr = r + ks.row_coeffs_px[0] * u**2 + ks.row_coeffs_px[1] * u * v + ks.row_coeffs_px[2] * v**2
        c_corr = c + ks.col_coeffs_px[0] * u**2 + ks.col_coeffs_px[1] * u * v + ks.col_coeffs_px[2] * v**2
        pts_rc = np.stack([r_corr, c_corr], axis=-1) @ s2s.T  # (h, w, 3)
        stack = np.empty((n_frames, h, w), dtype=np.float32)
        for fi in range(n_frames):
            t_mid = starts[fi] + 0.002
            z_prime = (t_mid - ttl[0]) / (ttl[1] - ttl[0])
            p_stage = stage_start + off + pts_rc
            p_stage[..., 0] += z_prime * plane_spacing
            d2 = np.sum((p_stage - bead_stage) ** 2, axis=-1)
            stack[fi] = 1000.0 * np.exp(-d2 / (2.0 * 1.1**2))
        return stack

    stack_1 = render_stack((32, 40), s2s_1, ks_1, (0, 0), np.zeros(3))
    stack_2 = render_stack((20, 24), s2s_2, ks_2, roi_2, offset_origin_2)

    cal_1 = CalibratedGeometry(sensor_to_stage=s2s_1, scan_axis="x", stage_start_um=stage_start, keystone=ks_1)
    cal_2 = CalibratedGeometry(
        sensor_to_stage=s2s_2,
        scan_axis="x",
        stage_start_um=stage_start,
        roi_offset_yx=roi_2,
        offset_origin_um=offset_origin_2,
        keystone=ks_2,
    )
    map_1, orig_1, vox_1, axes_1 = calibrated_stage_frame_mapping(
        (32, 40), n_planes, cal_1, plane_spacing=plane_spacing
    )
    map_2, orig_2, vox_2, axes_2 = calibrated_stage_frame_mapping(
        (20, 24), n_planes, cal_2, plane_spacing=plane_spacing
    )
    assert axes_1 == ("x", "z", "y")
    assert axes_2 == ("x", "z", "y")

    cpu_1, gpu_1, *_ = _run_pair(ttl, timing, map_1, stack_1, dtype=np.float32)
    cpu_2, gpu_2, *_ = _run_pair(ttl, timing, map_2, stack_2, dtype=np.float32)
    np.testing.assert_allclose(gpu_1, cpu_1, rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(gpu_2, cpu_2, rtol=1e-4, atol=1e-2)

    def centroid_stage_xyz(vol: np.ndarray, orig, vox) -> np.ndarray:
        mask = vol > 0.3 * float(vol.max())
        idx = np.argwhere(mask)
        w = vol[mask]
        c = (idx * w[:, None]).sum(axis=0) / w.sum()
        # axes are ("x", "z", "y") -> return (x, y, z)
        return np.array([orig.z + c[0] * vox.z, orig.x + c[2] * vox.x, orig.y + c[1] * vox.y])

    pos_1 = centroid_stage_xyz(gpu_1, orig_1, vox_1)
    pos_2 = centroid_stage_xyz(gpu_2, orig_2, vox_2)
    np.testing.assert_allclose(pos_1, bead_stage, atol=0.35)
    np.testing.assert_allclose(pos_2, bead_stage, atol=0.35)
    np.testing.assert_allclose(pos_1, pos_2, atol=0.35)

    # Without keystone, the corner bead is visibly displaced (> 0.6 um).
    cal_1_noks = CalibratedGeometry(sensor_to_stage=s2s_1, scan_axis="x", stage_start_um=stage_start, keystone=None)
    map_1_noks, orig_noks, vox_noks, _ = calibrated_stage_frame_mapping(
        (32, 40), n_planes, cal_1_noks, plane_spacing=plane_spacing
    )
    _, gpu_noks, *_ = _run_pair(ttl, timing, map_1_noks, stack_1, dtype=np.float32)
    pos_noks = centroid_stage_xyz(gpu_noks, orig_noks, vox_noks)
    assert float(np.linalg.norm(pos_noks - bead_stage)) > 0.6


@pytest.mark.parametrize("direction", [1, -1])
def test_streaming_cuda_resampler_matches_offline_with_fused_preprocess_and_keystone(direction: int) -> None:
    """StreamingCudaResampler fed incremental encoder chunks + raw frames matches offline preprocess + GPU resample."""
    rng = np.random.default_rng(7 if direction == 1 else 13)
    raw_h, raw_w = 32, 96  # bin_x=3 -> binned (32, 32)
    prep = PreprocessConfig(bin_y=1, bin_x=3, bin_mode=BinningMode.MEAN, pre_filter=PreFilterType.MEDIAN, filter_size=3)
    binned_h, binned_w = raw_h // prep.bin_y, raw_w // prep.bin_x

    n_planes = 24
    plane_spacing = 1.0
    speed = 200.0  # um/s -> 5 ms per plane
    first_boundary = 1000.0 if direction == 1 else 1024.0
    # Include runway before first_boundary and overrun after last boundary
    t_total = 0.20
    enc_t = np.linspace(0.0, t_total, 2001)
    start_pos = first_boundary - direction * 8.0
    enc_um = start_pos + direction * speed * enc_t
    # Virtual TTLs where encoder crosses boundaries 0..n_planes
    boundaries = first_boundary + direction * plane_spacing * np.arange(n_planes + 1)
    signed_pos = direction * enc_um
    ttl_idx = np.searchsorted(np.maximum.accumulate(signed_pos), direction * boundaries, side="left")
    ttl_s = enc_t[ttl_idx]
    model = time_model(ttl_s, enc_t, enc_um, direction=1 if direction == 1 else -1)

    # Free-running frames at 500 Hz (2 ms period, 0.8 ms exposure) spanning runway, window, and overrun
    n_frames = 90
    f_start = 0.005 + np.arange(n_frames) * 0.002
    f_end = f_start + 0.0008
    # Smooth synthetic fluorescence volume (Gaussian beads + background) so bilinear gather and 2-tap scatter agree
    yy, xx = np.indices((raw_h, raw_w), dtype=np.float64)
    tt = np.arange(n_frames, dtype=np.float64)[:, None, None]
    bead_a = 1500.0 * np.exp(
        -(((tt - 38.0) / 3.0) ** 2 + ((yy[None] - 14.0) / 2.5) ** 2 + ((xx[None] - 42.0) / 5.0) ** 2)
    )
    bead_b = 1200.0 * np.exp(
        -(((tt - 55.0) / 3.0) ** 2 + ((yy[None] - 20.0) / 2.5) ** 2 + ((xx[None] - 66.0) / 5.0) ** 2)
    )
    raw_stack = np.clip(
        np.round(120.0 + bead_a + bead_b + rng.normal(0.0, 2.0, size=(n_frames, raw_h, raw_w))), 0, 65535
    ).astype(np.uint16)

    s2s = np.array([[0.08, -0.005], [-0.012, 0.175], [0.165, -0.001]], dtype=np.float64)
    ks = KeystoneSpec(
        center_yx_px=(16.0, 48.0),
        scale_yx_px=(16.0, 48.0),
        row_coeffs_px=(-1.2, 0.4, 0.3),
        col_coeffs_px=(0.2, -1.8, 0.9),
    )
    cal = CalibratedGeometry(
        sensor_to_stage=s2s,
        scan_axis="x",
        stage_start_um=np.array([first_boundary, 50.0, 20.0]),
        binning_yx=(1, 3),
        keystone=ks,
    )
    mapping, _, _, _ = calibrated_stage_frame_mapping(
        (binned_h, binned_w),
        n_planes,
        cal,
        scan_direction=1 if direction == 1 else -1,
        plane_spacing=plane_spacing,
    )
    timing = FrameTiming(
        frame_start_s=f_start,
        frame_end_s=f_end,
        delta_s=0.0001,
        line_time_s=1e-5,
        readout_order="top_down",
    )

    # 1) Offline reference: preprocess volume then CudaPlaneAccumulator
    binned_stack = filter_and_bin_volume(
        raw_stack,
        bin_y=prep.bin_y,
        bin_x=prep.bin_x,
        bin_mode=prep.bin_mode,
        pre_filter=prep.pre_filter,
        filter_size=prep.filter_size,
        use_gpu=True,
    )
    _, offline_gpu, *_ = _run_pair(model, timing, mapping, binned_stack, dtype=np.uint16)

    # 2) StreamingCudaResampler fed in 20 ms encoder chunks + raw frames one by one
    resampler = StreamingCudaResampler(
        (raw_h, raw_w),
        mapping.matrix,
        mapping.out_shape,
        first_plane=mapping.first_plane,
        n_planes=n_planes,
        first_boundary=first_boundary,
        plane_spacing=plane_spacing,
        direction=1 if direction == 1 else -1,
        planned_speed=speed,
        exposure_s=0.0008,
        preprocess=prep,
        row_delay_s=row_delays(binned_h, timing.line_time_s, timing.readout_order),
        delta_s=timing.delta_s,
        dtype=np.uint16,
        cval=0.0,
        keystone=mapping.keystone,
        initial_knot_cap=64,
    )
    emitted: list[np.ndarray] = []
    chunk_step = 200  # 20 ms at 10 kHz
    enc_cursor = 0
    for i in range(n_frames):
        need_t = f_end[i] + timing.delta_s + binned_h * timing.line_time_s
        while enc_cursor < len(enc_t) and (enc_cursor == 0 or enc_t[enc_cursor - 1] < need_t):
            nxt = min(len(enc_t), enc_cursor + chunk_step)
            resampler.append_encoder_trace(enc_t[enc_cursor:nxt], enc_um[enc_cursor:nxt])
            enc_cursor = nxt
        emitted.extend(resampler.splat_raw_frame(raw_stack[i], float(f_start[i]), float(f_end[i])))
    if enc_cursor < len(enc_t):
        resampler.append_encoder_trace(enc_t[enc_cursor:], enc_um[enc_cursor:])
    emitted.extend(resampler.close_all())

    streaming_out = np.stack(emitted)
    assert streaming_out.shape == offline_gpu.shape
    # Compare interior (avoiding 1-px outer-edge gather vs scatter border convention)
    inner_s = streaming_out[:, 2:-2, 2:-2].astype(np.float64)
    inner_o = offline_gpu[:, 2:-2, 2:-2].astype(np.float64)
    valid = (inner_s > 0) & (inner_o > 0)
    assert valid.any()
    corr = float(np.corrcoef(inner_s[valid], inner_o[valid])[0, 1])
    assert corr > 0.999, f"streaming gather vs offline scatter correlation={corr:.6f}"
    # Verify 3D bead centroid parity to < 0.1 voxel
    ws = np.clip(inner_s - 200.0, 0.0, None)
    wo = np.clip(inner_o - 200.0, 0.0, None)
    coords = np.indices(ws.shape, dtype=np.float64)
    cs = np.array([(ws * c).sum() / ws.sum() for c in coords])
    co = np.array([(wo * c).sum() / wo.sum() for c in coords])
    assert float(np.linalg.norm(cs - co)) < 0.1, f"centroid mismatch: {cs - co}"
