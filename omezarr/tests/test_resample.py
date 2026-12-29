"""Tests for resampling free-running camera frames onto stage planes (`ome_zarr_writer.resample`)."""

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ome_zarr_writer import (
    Compression,
    DownscaleType,
    Dtype,
    Local,
    OmeZarrDataset,
    ScaleLevel,
    UIVec3D,
    UVec3D,
    Vec3D,
    WriterConfig,
    WriterSettings,
)
from ome_zarr_writer.array.ts import TSArrayReader, TSArrayWriter
from ome_zarr_writer.deskew import deskew_slice, deskew_volume
from ome_zarr_writer.resample import (
    READOUT_ORDERS,
    FrameResampler,
    FrameTiming,
    OutputFrame,
    OutputMapping,
    PlaneAccumulator,
    ProjectionAxis,
    ReadoutOrder,
    camera_frame_mapping,
    plane_coordinate,
    projection_map,
    resample_dataset,
    row_delays,
    row_light_intervals,
    stage_basis,
    stage_frame_mapping,
    time_model,
)


def _resample(
    frames: np.ndarray,
    timing: FrameTiming,
    ttl: np.ndarray,
    mapping: OutputMapping | None = None,
    *,
    cval: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream in-memory S1 frames through `FrameResampler`; return C1 and the coverage table."""
    if mapping is None:
        mapping = _identity_mapping(frames.shape[1:], ttl.size - 1)
    resampler = FrameResampler(ttl, timing, mapping, dtype=frames.dtype, cval=cval)
    planes = [plane.copy() for plane in resampler.planes(enumerate(frames))]
    return np.stack(planes), resampler.coverage


def _identity_mapping(shape: tuple[int, ...], n_planes: int) -> OutputMapping:
    height, width = shape
    return camera_frame_mapping(
        (height, width), n_planes, pixel_size_yx=(1.0, 1.0), shear_xz=0.0, shear_yz=0.0, plane_spacing=1.0
    )


@st.composite
def _free_run(draw: st.DrawFn, *, line_time: bool = True) -> tuple[np.ndarray, FrameTiming]:
    """Uneven TTLs and a free-running camera: any period, exposure, start offset and rolling shutter."""
    intervals = draw(st.lists(st.floats(0.5, 2.0), min_size=2, max_size=8))
    ttl = np.concatenate([[0.0], np.cumsum(intervals)])
    # At least two frames start inside the record, so some light always lands on a plane.
    period = min(draw(st.floats(0.2, 2.5)), ttl[-1] / 2.0)
    exposure = period * draw(st.floats(0.1, 1.0))
    offset = draw(st.floats(-period, 0.0))
    starts = np.arange(offset, ttl[-1] + 0.5, period)
    timing = FrameTiming(
        frame_start_s=starts,
        frame_end_s=starts + exposure,
        delta_s=draw(st.floats(-0.2, 0.2)),
        line_time_s=draw(st.floats(0.0, 0.05)) if line_time else 0.0,
        readout_order=draw(st.sampled_from(READOUT_ORDERS)),
    )
    return ttl, timing


def _mapping(frame: str, shape: tuple[int, int], n_planes: int, angle_deg: float, shear_yz: float) -> OutputMapping:
    geometry = {
        "pixel_size_yx": (0.4, 0.5),
        "shear_xz": float(np.cos(np.radians(angle_deg))),
        "shear_yz": shear_yz,
        "plane_spacing": 0.7,
    }
    if frame == "camera":
        return camera_frame_mapping(shape, n_planes, **geometry)
    mapping, _, _ = stage_frame_mapping(shape, n_planes, **geometry)
    return mapping


def test_plane_coordinate_interpolates_between_ttls_and_extrapolates_ends() -> None:
    ttl = np.array([0.0, 2.6, 5.8]) * 1e-3

    z = plane_coordinate(np.array([0.0, 1.3, 2.6, 4.2, 6.6, -1.3]) * 1e-3, ttl)

    np.testing.assert_allclose(z, [0.0, 0.5, 1.0, 1.5, 2.25, -0.5])


def test_row_delays_follow_readout_order() -> None:
    np.testing.assert_allclose(row_delays(4, 2.0, "top_down"), [0, 2, 4, 6])
    np.testing.assert_allclose(row_delays(4, 2.0, "bottom_up"), [6, 4, 2, 0])
    np.testing.assert_allclose(row_delays(4, 2.0, "center_out"), [2, 0, 0, 2])
    np.testing.assert_allclose(row_delays(5, 2.0, "center_out"), [4, 2, 0, 2, 4])
    with pytest.raises(ValueError, match="readout order"):
        row_delays(4, 2.0, "sideways")  # type: ignore[arg-type]


def test_row_light_intervals_shift_each_row_by_delta_and_its_delay() -> None:
    t0, t1 = row_light_intervals(1.0, 1.5, np.array([0.0, 0.1]), 0.01)

    np.testing.assert_allclose(t0, [1.01, 1.11])
    np.testing.assert_allclose(t1, [1.51, 1.61])


def test_plane_accumulator_unreached_plane_gets_cval_and_zero_coverage() -> None:
    ttl = np.arange(4, dtype=np.float64)
    frames = np.full((2, 2, 3), 100, dtype=np.uint16)
    # Frames cover planes 0 and 2; plane 1 is never exposed.
    timing = FrameTiming(frame_start_s=np.array([0.0, 2.0]), frame_end_s=np.array([1.0, 3.0]))

    out, coverage = _resample(frames, timing, ttl, cval=7.0)

    np.testing.assert_array_equal(out[[0, 2]], 100)
    np.testing.assert_array_equal(out[1], 7)
    np.testing.assert_allclose(coverage, [[1, 1], [0, 0], [1, 1]])


def test_plane_accumulator_rejects_a_frame_reaching_a_closed_plane() -> None:
    ttl = np.arange(8.0)
    acc = PlaneAccumulator(ttl, _identity_mapping((1, 2), 7), light_range=(np.array([5.0, 0.5]), np.array([6.0, 1.5])))
    list(acc.close_before(5.0))

    with pytest.raises(ValueError, match="time order"):
        acc.add(np.ones((1, 2)), np.array([0.5]), np.array([1.5]))


def test_camera_frame_on_ttl_aligned_frames_keeps_s1_and_deskews_like_deskew_slice() -> None:
    rng = np.random.default_rng(seed=1217)
    n_planes, height, width = 5, 3, 9
    ttl = np.cumsum(rng.uniform(1.0, 2.0, n_planes + 1))
    frames = rng.uniform(0.0, 1000.0, size=(n_planes, height, width)).astype(np.float32)
    timing = FrameTiming(frame_start_s=ttl[:-1], frame_end_s=ttl[1:])
    mapping = camera_frame_mapping(
        (height, width), n_planes, pixel_size_yx=(0.4, 0.4), shear_xz=0.6, shear_yz=0.0, plane_spacing=1.0
    )
    shear_factor = 0.6 * 1.0 / 0.4

    c1, _ = _resample(frames, timing, ttl, mapping)

    np.testing.assert_array_equal(c1, frames)
    np.testing.assert_array_equal(deskew_volume(c1, shear_factor), deskew_volume(frames, shear_factor))


def test_camera_frame_places_each_exposure_at_its_true_shift_like_deskew_slice() -> None:
    # Frames lag the TTLs by 0.3 of a plane at constant speed, so each plane mixes 0.7 of one frame
    # (centred 0.15 plane after the plane centre) and 0.3 of the previous (0.35 plane before it).
    # Each piece must be shifted sideways by the shear over that distance, as deskew_slice would.
    rng = np.random.default_rng(seed=20261217)
    n_frames, height, width, lag = 6, 2, 12, 0.3
    ttl = np.arange(n_frames + 2, dtype=np.float64)
    frames = rng.uniform(0.0, 1000.0, size=(n_frames, height, width)).astype(np.float32)
    timing = FrameTiming(frame_start_s=ttl[:n_frames] + lag, frame_end_s=ttl[:n_frames] + lag + 1.0)
    shear_factor = 0.8 * 1.0 / 0.5
    mapping = camera_frame_mapping(
        (height, width), n_frames + 1, pixel_size_yx=(0.5, 0.5), shear_xz=0.8, shear_yz=0.0, plane_spacing=1.0
    )

    c1, _ = _resample(frames, timing, ttl, mapping)

    pad = 3  # deskew_slice shifts right only; pad, shift, and crop back to the C1 grid
    for k in range(1, n_frames):
        late = deskew_slice(frames[k], pad + 0.15 * shear_factor, out_width=width + 2 * pad)
        early = deskew_slice(frames[k - 1], pad - 0.35 * shear_factor, out_width=width + 2 * pad)
        expected = (0.7 * late + 0.3 * early)[:, pad : pad + width]
        interior = slice(2, width - 2)  # edge columns lose taps that fall outside the grid
        np.testing.assert_allclose(c1[k][:, interior], expected[:, interior], rtol=1e-5, err_msg=f"plane {k}")


def _bead_frame(
    travel: np.ndarray, width: int, bead: np.ndarray, sigma: float, geometry: dict[str, float]
) -> np.ndarray:
    """What each pixel sees of a Gaussian bead through a thin sheet, row y after `travel[y]` um of motion.

    Pixel (Y, X) sees the sample point `X * px` along the sensor columns, `Y * py` along the rows, plus
    the travel along the motion, in the camera basis (column, row, sheet normal).
    """
    motion = stage_basis(geometry["shear_xz"], 0.0).motion
    rows = np.arange(travel.size, dtype=np.float64)[:, None, None]
    cols = np.arange(width, dtype=np.float64)[None, :, None]
    point = (
        cols * geometry["px"] * np.array([1.0, 0.0, 0.0])
        + rows * geometry["py"] * np.array([0.0, 1.0, 0.0])
        + travel[:, None, None] * motion
    )
    return np.exp(-np.sum((point - bead) ** 2, axis=-1) / (2.0 * sigma**2))


def test_stage_frame_shows_a_tilted_sheet_bead_round_at_its_true_position() -> None:
    rng = np.random.default_rng(seed=4211)
    geometry = {"px": 0.4, "py": 0.4, "shear_xz": float(np.cos(np.radians(45.0))), "spacing": 0.5}
    height, width, n_planes, sigma = 32, 48, 34, 1.0
    basis = stage_basis(geometry["shear_xz"], 0.0)
    # The bead in stage coordinates (along the motion, lateral, depth) from pixel (0, 0) at TTL 0.
    truth = np.array([12.0, 6.2, 7.1])
    bead = truth @ np.stack([basis.motion, basis.lateral, basis.depth])
    # Uneven TTLs; free-running 0.7-period frames with 0.6-period exposures and a rolling shutter.
    ttl = np.cumsum(rng.uniform(0.8, 1.2, n_planes + 1))
    starts = np.arange(ttl[0] - 0.5, ttl[-1], 0.7)
    line_time = 0.01
    rows = np.arange(height, dtype=np.float64)
    frames = np.empty((starts.size, height, width), dtype=np.float32)
    t0 = starts[:, None] + line_time * rows
    for i in range(starts.size):
        # Integrate each row's exposure over 24 sub-steps of the piecewise-linear stage motion.
        times = t0[i][:, None] + 0.6 * (np.arange(24) + 0.5) / 24
        travel = plane_coordinate(times, ttl) * geometry["spacing"]
        frames[i] = np.mean([_bead_frame(travel[:, s], width, bead, sigma, geometry) for s in range(24)], axis=0)
    mapping, (u0, v0), (du, dv) = stage_frame_mapping(
        (height, width),
        n_planes,
        pixel_size_yx=(geometry["py"], geometry["px"]),
        shear_xz=geometry["shear_xz"],
        shear_yz=0.0,
        plane_spacing=geometry["spacing"],
    )

    c1, _ = _resample(frames, FrameTiming(starts, starts + 0.6, line_time_s=line_time), ttl, mapping)

    along = (mapping.first_plane + np.arange(c1.shape[0]) + 0.5) * geometry["spacing"]
    lateral = u0 + du * np.arange(c1.shape[1])
    depth = v0 + dv * np.arange(c1.shape[2])
    coords = np.stack(np.meshgrid(along, lateral, depth, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = c1.reshape(-1).astype(np.float64)
    centre = weights @ coords / weights.sum()
    spread = coords - centre
    covariance = (weights[:, None] * spread).T @ spread / weights.sum()
    widths = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(widths, widths)
    np.testing.assert_allclose(centre, truth, atol=0.05, err_msg="bead centre (along, lateral, depth), um")
    np.testing.assert_allclose(widths, sigma, rtol=0.04, err_msg="bead width along each stage axis, um")
    assert np.all(np.abs(correlation[np.triu_indices(3, 1)]) < 0.02), f"bead is sheared: {correlation}"


@settings(deadline=None, max_examples=40)
@given(
    free_run=_free_run(),
    frame=st.sampled_from(["camera", "stage"]),
    angle_deg=st.floats(30.0, 80.0),
    shear_yz=st.sampled_from([0.0, 0.1]),
    value=st.floats(1.0, 4000.0),
)
def test_resample_uniform_frames_give_uniform_c1(
    free_run: tuple[np.ndarray, FrameTiming], frame: str, angle_deg: float, shear_yz: float, value: float
) -> None:
    ttl, timing = free_run
    shape = (4, 6)
    frames = np.full((timing.frame_start_s.size, *shape), value, dtype=np.float32)

    c1, _ = _resample(frames, timing, ttl, _mapping(frame, shape, ttl.size - 1, angle_deg, shear_yz), cval=np.nan)

    observed = c1[np.isfinite(c1)]
    assert observed.size > 0
    np.testing.assert_allclose(observed, value, rtol=1e-5)


@settings(deadline=None, max_examples=40)
@given(free_run=_free_run())
def test_resample_camera_frame_fills_unobserved_voxels_with_cval_never_dividing(
    free_run: tuple[np.ndarray, FrameTiming],
) -> None:
    ttl, timing = free_run
    rng = np.random.default_rng(seed=7)
    frames = rng.uniform(1.0, 100.0, size=(timing.frame_start_s.size, 3, 4)).astype(np.float32)

    c1, coverage = _resample(frames, timing, ttl, cval=np.nan)

    unobserved = np.isnan(c1).all(axis=2)
    assert np.all(unobserved[coverage == 0.0]), "a row with zero coverage must hold cval"
    assert not np.any(unobserved[coverage > 1e-9]), "an observed row must hold its weighted mean"
    assert not np.isnan(c1[~unobserved]).any(), "rows are observed or not as a whole"


@settings(deadline=None, max_examples=40)
@given(
    intervals=st.lists(st.floats(1e-3, 5.0), min_size=1, max_size=10),
    shear_xz=st.floats(-0.9, 0.9),
    readout_order=st.sampled_from(READOUT_ORDERS),
    seed=st.integers(0, 2**32 - 1),
)
def test_resample_one_frame_per_plane_between_ttls_reproduces_s1_bit_for_bit(
    intervals: list[float], shear_xz: float, readout_order: ReadoutOrder, seed: int
) -> None:
    ttl = np.concatenate([[0.0], np.cumsum(intervals)])
    n_planes = ttl.size - 1
    frames = np.random.default_rng(seed).integers(0, 65535, size=(n_planes, 3, 5), dtype=np.uint16)
    timing = FrameTiming(frame_start_s=ttl[:-1], frame_end_s=ttl[1:], readout_order=readout_order)
    mapping = camera_frame_mapping(
        (3, 5), n_planes, pixel_size_yx=(0.4, 0.4), shear_xz=shear_xz, shear_yz=0.0, plane_spacing=1.0
    )

    c1, coverage = _resample(frames, timing, ttl, mapping)

    np.testing.assert_array_equal(c1, frames)
    np.testing.assert_allclose(coverage, 1.0)


@settings(deadline=None, max_examples=30)
@given(
    free_run=_free_run(),
    frame=st.sampled_from(["camera", "stage"]),
    untimed=st.sets(st.integers(0, 40), max_size=6),
    seed=st.integers(0, 2**32 - 1),
)
def test_resample_untimed_frames_are_skipped_and_their_planes_average_the_frames_that_arrived(
    free_run: tuple[np.ndarray, FrameTiming], frame: str, untimed: set[int], seed: int
) -> None:
    ttl, timing = free_run
    shape = (3, 5)
    n_frames = timing.frame_start_s.size
    lost = sorted(i for i in untimed if i < n_frames)
    frames = np.random.default_rng(seed).uniform(1.0, 100.0, size=(n_frames, *shape)).astype(np.float32)
    frames[lost] = 1e6  # an untimed frame's pixels must not reach C1
    start, end = timing.frame_start_s.copy(), timing.frame_end_s.copy()
    start[lost] = np.nan
    end[lost[::2]] = np.nan
    with_gaps = FrameTiming(start, end, timing.delta_s, timing.line_time_s, timing.readout_order)
    kept = np.setdiff1d(np.arange(n_frames), lost)
    arrived = FrameTiming(
        timing.frame_start_s[kept], timing.frame_end_s[kept], timing.delta_s, timing.line_time_s, timing.readout_order
    )
    mapping = _mapping(frame, shape, ttl.size - 1, 60.0, 0.0)

    resampler = FrameResampler(ttl, with_gaps, mapping, dtype=np.float32, cval=np.nan)
    c1 = np.stack([plane.copy() for plane in resampler.planes(enumerate(frames))])
    expected, expected_coverage = _resample(frames[kept], arrived, ttl, mapping, cval=np.nan)

    assert resampler.frames_skipped == tuple(lost)
    np.testing.assert_array_equal(c1, expected)
    np.testing.assert_array_equal(resampler.coverage, expected_coverage)


def _quantized_trace(t: np.ndarray, position: np.ndarray, edge: float) -> tuple[np.ndarray, np.ndarray]:
    """A recorder's change-point trace of `position` quantized to `edge`: first sample and every count change."""
    counts = np.floor(position / edge + 1e-9)
    keep = np.union1d(np.flatnonzero(np.r_[True, np.diff(counts) != 0]), [counts.size - 1])
    return t[keep], counts[keep] * edge


def _ttls_from(t: np.ndarray, position: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    return t[np.searchsorted(position, boundaries, side="left")]


def test_time_model_places_rows_through_a_stall_inside_one_plane():
    # 0.8 of plane 0 in the first 0.1 s, a stall to 0.9 s, the last 0.2 by 1 s; then constant speed.
    t = np.linspace(0.0, 2.0, 200_001)
    position = np.interp(t, [0.0, 0.1, 0.9, 1.0, 2.0], [0.0, 0.8, 0.8, 1.0, 2.0])
    ttl = np.array([0.0, 1.0, 2.0])
    enc_t, enc_um = _quantized_trace(t, position, edge=0.001)

    traced = time_model(ttl, enc_t, enc_um)
    linear = time_model(ttl)

    assert traced.name == "encoder_trace"
    assert plane_coordinate(0.5, traced) == pytest.approx(0.8, abs=2e-3), "mid-stall rows sit where the stage was"
    assert plane_coordinate(0.5, linear) == pytest.approx(0.5), "linear timing misplaces them by 0.3 plane"
    assert plane_coordinate(ttl, traced).tolist() == [0.0, 1.0, 2.0], "TTLs stay on plane boundaries"


@settings(max_examples=50, deadline=None)
@given(
    factors=st.lists(st.floats(min_value=0.0, max_value=4.0), min_size=8, max_size=40),
    counts_per_plane=st.integers(min_value=8, max_value=80),
)
def test_time_model_follows_the_encoder_within_quantization(factors: list[float], counts_per_plane: int):
    edge = 1.0 / counts_per_plane
    t = np.linspace(0.0, 1.0, 20_001)
    # Speed varies piecewise, stalls included; the stage travels 3.5 planes, so 4 TTLs fall inside.
    speed = np.repeat(np.asarray(factors) + 0.05, -(-t.size // len(factors)))[: t.size]
    position = np.cumsum(speed)
    position = 3.5 * (position - position[0]) / (position[-1] - position[0])
    ttl = _ttls_from(t, position, np.arange(4) * 1.0)
    enc_t, enc_um = _quantized_trace(t, position, edge)

    model = time_model(ttl, enc_t, enc_um)
    inside = (t > ttl[0]) & (t < ttl[-1])
    z = plane_coordinate(t[inside], model)
    k = np.searchsorted(ttl, t[inside], side="right") - 1
    at_ttl = np.interp(ttl, t, position)
    truth = k + (position[inside] - at_ttl[k]) / (at_ttl[k + 1] - at_ttl[k])

    assert model.name == "encoder_trace"
    assert np.all(np.diff(z) >= 0), "Z' never runs backwards"
    assert np.max(np.abs(z - truth)) <= 3.0 / counts_per_plane, "within a few encoder counts of the true position"


def test_time_model_without_a_covering_trace_is_linear_between_ttls():
    ttl = np.array([0.0, 1.0, 2.0])

    short = time_model(ttl, np.array([0.5, 1.5]), np.array([0.5, 1.5]))

    assert short.name == "ttl_piecewise_linear"
    assert plane_coordinate(0.25, short) == pytest.approx(0.25)


def _sheared_grid(n_planes: int, height: int, width: int, *, shear_xz: float, shear_yz: float = 0.0) -> WriterConfig:
    return WriterConfig(
        volume_shape=UIVec3D(z=n_planes, y=height, x=width),
        voxel_size=UVec3D(z=2.0, y=0.4, x=0.4),
        dtype=Dtype.UINT16,
        max_level=ScaleLevel.L0,
        downscale_type=DownscaleType.MEAN,
        origin=Vec3D(z=100.0, y=10.0, x=20.0),
        shear_xz=shear_xz,
        shear_yz=shear_yz,
        channel_label="green",
    )


def _write_dataset(target: Path, grid: WriterConfig, frames: np.ndarray) -> Path:
    """Store `frames` as the dataset `<target>.ome.zarr` on `grid`; return its path."""
    store = target.with_name(f"{target.name}.ome.zarr")
    grid.dataset.write_metadata(store)
    # Written directly: the frame writer's worker processes take longer to start than a test should.
    array = TSArrayWriter()
    array.open(store / "0")
    try:
        array.write_slice(0, 0, frames)
    finally:
        array.close()
    return store


def test_resample_dataset_sheet_along_the_motion_resamples_in_the_camera_frame_without_a_stage_matrix(
    tmp_path: Path,
) -> None:
    grid = _sheared_grid(3, 4, 6, shear_xz=1.0)
    source = _write_dataset(tmp_path / "s1", grid, np.full((3, 4, 6), 1000, dtype=np.uint16))
    ttl = 0.003 * np.arange(4)

    result = resample_dataset(
        source,
        Local(target=tmp_path / "c1"),
        ttl_s=ttl,
        timing=FrameTiming(frame_start_s=ttl[:-1], frame_end_s=ttl[1:]),
        plane_spacing=2.0,
        output_frame="camera",
    )

    assert result.frame_matrices["stage"] is None, "a sheet along the motion has no stage frame"
    np.testing.assert_array_equal(result.frame_matrices["camera"], result.mapping.matrix)
    assert (result.config.shear_xz, result.config.voxel_size.z) == (1.0, 2.0), "the grid returned is the one written"


@pytest.mark.parametrize("output_frame", ["camera", "stage"])
@pytest.mark.parametrize("voxel_size_yx", [(0.0, 0.0), (0.4, -0.4), (float("nan"), 0.4), (float("inf"), 0.4)])
def test_resample_dataset_voxel_size_that_is_not_positive_is_refused_in_either_frame(
    tmp_path: Path, output_frame: OutputFrame, voxel_size_yx: tuple[float, float]
) -> None:
    ttl = 0.003 * np.arange(4)

    with pytest.raises(ValueError, match="voxel_size_yx must be positive"):
        resample_dataset(
            tmp_path / "never-read.ome.zarr",
            Local(target=tmp_path / "c1"),
            ttl_s=ttl,
            timing=FrameTiming(frame_start_s=ttl[:-1], frame_end_s=ttl[1:]),
            plane_spacing=2.0,
            output_frame=output_frame,
            voxel_size_yx=voxel_size_yx,
        )

    assert not (tmp_path / "c1.ome.zarr").exists()


def _seen_at(
    grid: WriterConfig, frame: OutputFrame, stage_um: np.ndarray, row: np.ndarray, column: np.ndarray
) -> np.ndarray:
    """Where the point is that sensor pixel `(row, column)` sees with the stage at `stage_um`, as `(z, y, x)`.

    `grid` is the acquired dataset's, in stage coordinates. In the camera frame the answer is in that
    dataset's own coordinates: z is the stage position, and y and x are the pixel's place on the sensor,
    moved by the shear times the stage position. In the stage frame, for a sheet tilted along its columns
    only, z runs along the scan, y across it and x into the sample, from the point pixel (0, 0) sees with
    the stage at the dataset's z origin. Which way the stage is moving does not enter into it.
    """
    assert grid.origin is not None
    origin, voxel = grid.origin, grid.voxel_size
    if frame == "camera":
        y = origin.y + row * voxel.y + grid.shear_yz * stage_um
        x = origin.x + column * voxel.x + grid.shear_xz * stage_um
        return np.stack(np.broadcast_arrays(stage_um, y, x), axis=-1)
    assert grid.shear_yz == 0.0
    along_scan, into_sample = grid.shear_xz, np.sqrt(1.0 - grid.shear_xz**2)
    z = stage_um + column * voxel.x * along_scan
    y = origin.y + row * voxel.y
    x = origin.x + grid.shear_xz * origin.z + column * voxel.x * into_sample
    return np.stack(np.broadcast_arrays(z, y, x), axis=-1)


@pytest.mark.parametrize(
    ("output_frame", "reverse", "dropped_axis"),
    [
        ("camera", False, "z"),
        ("camera", False, "x"),
        ("camera", False, "y"),
        ("camera", True, "y"),
        ("stage", False, "y"),
        ("stage", True, "y"),
        pytest.param("camera", True, "z", marks=pytest.mark.slow),
        pytest.param("camera", True, "x", marks=pytest.mark.slow),
        pytest.param("stage", False, "z", marks=pytest.mark.slow),
        pytest.param("stage", False, "x", marks=pytest.mark.slow),
        pytest.param("stage", True, "z", marks=pytest.mark.slow),
        pytest.param("stage", True, "x", marks=pytest.mark.slow),
    ],
)
def test_resample_pictures_show_a_linear_scene_at_the_positions_they_report(
    tmp_path: Path, output_frame: OutputFrame, reverse: bool, dropped_axis: ProjectionAxis
) -> None:
    n_planes, height, width = 8, 16, 10
    s1 = _sheared_grid(n_planes, height, width, shear_xz=0.5, shear_yz=-0.25 if output_frame == "camera" else 0.0)
    assert s1.origin is not None
    spacing = s1.voxel_size.z
    # In the stage frame a tilted sheet reaches the end planes of a column only in part, so a picture averaged
    # along the scan can be compared only where the scene does not change along it.
    along_scan = 0.0 if (output_frame, dropped_axis) == ("stage", "z") else 7.0
    slope = np.array([along_scan, 40.0, 30.0])

    def scene(position_zyx: np.ndarray) -> np.ndarray:
        # Brightness is linear in position, so the mean of any voxels is the scene at their mean position.
        return 3000.0 + position_zyx @ slope

    # One frame per plane, exposed while the stage crosses it: the frame shows the scene at the plane's middle.
    # A reverse pass starts at the far end of its window and comes down to the dataset's z origin.
    plane, row, column = np.meshgrid(np.arange(n_planes), np.arange(height), np.arange(width), indexing="ij")
    travelled = (plane + 0.5) * spacing
    stage_um = s1.origin.z + (n_planes * spacing - travelled if reverse else travelled)
    frames = np.round(scene(_seen_at(s1, output_frame, stage_um, row, column))).astype(np.uint16)
    source = _write_dataset(tmp_path / "s1", s1, frames)

    ttl = 0.003 * np.arange(n_planes + 1)
    result = resample_dataset(
        source,
        Local(target=tmp_path / "c1"),
        ttl_s=ttl,
        timing=FrameTiming(frame_start_s=ttl[:-1], frame_end_s=ttl[1:]),
        plane_spacing=spacing,
        output_frame=output_frame,
        scan_direction=-1 if reverse else 1,
        reverse_pass=reverse,
        image_2d_storage=Local(target=tmp_path / "c1.2d"),
        overview_storage=Local(target=tmp_path / "c1.overview"),
        overview_drop_axis=dropped_axis,
    )

    assert result.image_2d is not None
    assert result.overview is not None
    assert result.image_2d.resampled_to_um is None
    assert result.overview.resampled_to_um == 1.0
    # A C1 voxel holds the scene at its own place only where the scan reached the whole of it: where the scene
    # changes along the scan its whole thickness, otherwise any of it. `offset` is how far along the motion,
    # in planes, the pixel behind each voxel sits.
    n_out, out_h, out_w = result.mapping.out_shape
    per_row, per_column, constant = result.mapping.skew
    offset = per_row * np.arange(out_h)[:, None] + per_column * np.arange(out_w) + constant
    index = np.arange(n_out)[:, None, None] + result.mapping.first_plane
    if along_scan:
        reached = (index >= offset - 1e-9) & (index + 1 <= n_planes + offset + 1e-9)
    else:
        reached = (index + 1 > offset + 1e-9) & (index < n_planes + offset - 1e-9)
    behind = reached.all(axis="zyx".index(dropped_axis))
    comparable = behind if dropped_axis == "z" else behind.T
    last = np.array(comparable.shape) - 1
    for picture in (result.image_2d, result.overview):
        stored = TSArrayReader(Path(picture.target) / "0").read_3d(0, 1)[0].astype(np.float64)
        rows, columns = np.indices(stored.shape)
        position = np.stack([rows, columns, np.ones_like(rows)], axis=-1) @ picture.pixel_to_um.T
        # Where the pixel was taken from in the picture at C1's pixel size: between which of its pixels. A
        # resampled picture repeats its edge value beyond the first and last pixel centres it was made from.
        taken_at = (position - result.image_2d.pixel_to_um[:, 2]) @ np.linalg.pinv(result.image_2d.pixel_to_um[:, :2]).T
        low, high = np.floor(taken_at + 1e-9).astype(int), np.ceil(taken_at - 1e-9).astype(int)
        inside = np.all((low >= 0) & (high <= last), axis=-1)
        low, high = np.clip(low, 0, last), np.clip(high, 0, last)
        for r in (low[..., 0], high[..., 0]):
            for c in (low[..., 1], high[..., 1]):
                inside &= comparable[r, c]
        assert inside.sum() >= 6
        # The scene is rounded when it is stored, a resampled voxel when it is written, and the picture again.
        np.testing.assert_allclose(stored[inside], scene(position)[inside], atol=1.51)


def test_projection_map_sheared_grid_reports_how_far_the_voxels_behind_a_pixel_spread() -> None:
    _, averaged_um = projection_map("z", _sheared_grid(6, 10, 15, shear_xz=0.5, shear_yz=-0.25))

    assert averaged_um == pytest.approx((12.0, 3.0, 6.0)), "6 planes of 2 um, tilted by 0.25 in y and 0.5 in x"


def test_plane_accumulator_saturates_uint16_instead_of_wrapping() -> None:
    ttl = np.arange(4, dtype=np.float64)
    frames = np.full((2, 2, 3), 65535, dtype=np.uint16)
    # Frames cover planes 0 and 2; plane 1 is unobserved and receives negative cval.
    timing = FrameTiming(frame_start_s=np.array([0.0, 2.0]), frame_end_s=np.array([1.0, 3.0]))

    out, _ = _resample(frames, timing, ttl, cval=-5.0)

    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out[[0, 2]], 65535)
    np.testing.assert_array_equal(out[1], 0)


def test_resample_dataset_writes_single_level_2d_outputs_when_source_has_l3(tmp_path: Path) -> None:
    grid = WriterConfig(
        volume_shape=UIVec3D(z=8, y=16, x=16),
        voxel_size=UVec3D(z=2.0, y=0.5, x=0.5),
        dtype=Dtype.UINT16,
        max_level=ScaleLevel.L3,
        downscale_type=DownscaleType.MEAN,
        origin=Vec3D(z=0.0, y=0.0, x=0.0),
        channel_label="green",
    )
    frames = np.full((8, 16, 16), 1234, dtype=np.uint16)
    source = _write_dataset(tmp_path / "s1", grid, frames)
    ttl = 0.003 * np.arange(9)

    result = resample_dataset(
        source,
        Local(target=tmp_path / "c1"),
        ttl_s=ttl,
        timing=FrameTiming(frame_start_s=ttl[:-1], frame_end_s=ttl[1:]),
        plane_spacing=2.0,
        output_frame="camera",
        image_2d_storage=Local(target=tmp_path / "c1.2d"),
        overview_storage=Local(target=tmp_path / "c1.overview"),
        overview_pixel_um=4.0,
    )

    assert result.image_2d is not None
    assert result.overview is not None
    for proj, expected_shape in ((result.image_2d, (1, 16, 16)), (result.overview, (1, 2, 2))):
        target = Path(proj.target)
        assert (target / "0" / "zarr.json").is_file()
        assert not (target / "1").exists(), "2D projections must be single-level L0 OME-Zarrs"
        data = TSArrayReader(target / "0").read_3d(0, 1)
        assert data.shape == expected_shape
        np.testing.assert_array_equal(data, 1234)


def test_resample_dataset_forwards_output_settings_from_raw_l0_source(tmp_path: Path) -> None:
    """When S1 is a temporary uncompressed L0 dataset, output_settings configures C1's pyramid and codec."""
    grid = WriterConfig(
        volume_shape=UIVec3D(z=8, y=16, x=16),
        voxel_size=UVec3D(z=2.0, y=1.0, x=1.0),
        dtype=Dtype.UINT16,
        max_level=ScaleLevel.L0,
        compression=Compression.NONE,
        origin=Vec3D(z=0.0, y=0.0, x=0.0),
        channel_label="green",
    )
    frames = np.arange(8 * 16 * 16, dtype=np.uint16).reshape((8, 16, 16))
    source = _write_dataset(tmp_path / "s1", grid, frames)
    ttl = 0.003 * np.arange(9)
    desired = WriterSettings(
        max_level=ScaleLevel.L2,
        downscale_type=DownscaleType.MAX,
        compression=Compression.BLOSC_ZSTD,
    )

    result = resample_dataset(
        source,
        Local(target=tmp_path / "c1"),
        ttl_s=ttl,
        timing=FrameTiming(frame_start_s=ttl[:-1], frame_end_s=ttl[1:]),
        plane_spacing=2.0,
        output_frame="camera",
        output_settings=desired,
    )

    meta = OmeZarrDataset.read_metadata(Path(result.target))
    assert meta.max_level == ScaleLevel.L2
    multiscales = meta.group.attributes.ome.multiscales
    assert multiscales is not None
    assert multiscales[0].type == DownscaleType.MAX
    zarr_meta = (Path(result.target) / "0" / "zarr.json").read_text(encoding="utf-8")
    assert '"cname":"zstd"' in zarr_meta or '"cname": "zstd"' in zarr_meta
    assert (Path(result.target) / "2" / "zarr.json").is_file()
