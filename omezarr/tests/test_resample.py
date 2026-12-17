"""Tests for resampling free-running camera frames onto stage planes (`ome_zarr_writer.resample`)."""

import numpy as np
import pytest
from ome_zarr_writer.deskew import deskew_slice, deskew_volume
from ome_zarr_writer.resample import (
    OutputMapping,
    PlaneAccumulator,
    camera_frame_mapping,
    overlap_weights,
    plane_coordinate,
    row_delays,
    row_light_intervals,
    stage_basis,
    stage_frame_mapping,
)


def _resample(
    frames: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    ttl: np.ndarray,
    mapping: OutputMapping | None = None,
    *,
    cval: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate frames (row r of frame i lit over `[t0[i, r], t1[i, r]]`) in order, collecting C1."""
    if mapping is None:
        mapping = _identity_mapping(frames.shape[1:], ttl.size - 1)
    z_first = plane_coordinate(t0.min(axis=1), ttl)
    z_last = plane_coordinate(t1.max(axis=1), ttl)
    acc = PlaneAccumulator(ttl, mapping, light_range=(z_first, z_last), dtype=frames.dtype, cval=cval)
    z_next = np.minimum.accumulate(z_first[::-1])[::-1]
    planes: list[np.ndarray] = []
    for i, frame in enumerate(frames):
        planes.extend(plane.copy() for plane in acc.close_before(z_next[i]))
        acc.add(frame, t0[i], t1[i])
    planes.extend(plane.copy() for plane in acc.close_all())
    return np.stack(planes), acc.coverage


def _identity_mapping(shape: tuple[int, ...], n_planes: int) -> OutputMapping:
    height, width = shape
    return camera_frame_mapping(
        (height, width), n_planes, pixel_size_yx=(1.0, 1.0), shear_xz=0.0, shear_yz=0.0, plane_spacing=1.0
    )


def test_plane_coordinate_interpolates_between_ttls_and_extrapolates_ends() -> None:
    ttl = np.array([0.0, 2.6, 5.8]) * 1e-3

    z = plane_coordinate(np.array([0.0, 1.3, 2.6, 4.2, 6.6, -1.3]) * 1e-3, ttl)

    np.testing.assert_allclose(z, [0.0, 0.5, 1.0, 1.5, 2.25, -0.5])


def test_overlap_weights_splits_a_straddling_exposure_by_time() -> None:
    # The worked example: TTLs at 0, 2.6 and 5.8 ms, a frame exposed 2.1 to 3.1 ms gives half its
    # weight to each plane even though the planes have different speeds.
    planes, weights = overlap_weights([2.1e-3, 0.5e-3], [3.1e-3, 1.5e-3], [0.0, 2.6e-3, 5.8e-3])

    np.testing.assert_array_equal(planes, [[0, 1], [0, -1]])
    np.testing.assert_allclose(weights, [[0.5, 0.5], [1.0, 0.0]])


def test_overlap_weights_drop_light_outside_the_ttl_record() -> None:
    planes, weights = overlap_weights([-0.5], [0.5], [0.0, 1.0, 2.0])

    np.testing.assert_array_equal(planes, [[0]])
    np.testing.assert_allclose(weights, [[0.5]])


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
    t0 = np.array([[0.0, 0.0], [2.0, 2.0]])
    t1 = t0 + 1.0

    out, coverage = _resample(frames, t0, t1, ttl, cval=7.0)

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
    t0 = np.repeat(ttl[:-1, None], height, axis=1)
    t1 = np.repeat(ttl[1:, None], height, axis=1)
    mapping = camera_frame_mapping(
        (height, width), n_planes, pixel_size_yx=(0.4, 0.4), shear_xz=0.6, shear_yz=0.0, plane_spacing=1.0
    )
    shear_factor = 0.6 * 1.0 / 0.4

    c1, _ = _resample(frames, t0, t1, ttl, mapping)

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
    t0 = np.repeat(ttl[:n_frames, None] + lag, height, axis=1)
    t1 = t0 + 1.0
    shear_factor = 0.8 * 1.0 / 0.5
    mapping = camera_frame_mapping(
        (height, width), n_frames + 1, pixel_size_yx=(0.5, 0.5), shear_xz=0.8, shear_yz=0.0, plane_spacing=1.0
    )

    c1, _ = _resample(frames, t0, t1, ttl, mapping)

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
    t1 = t0 + 0.6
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

    c1, _ = _resample(frames, t0, t1, ttl, mapping)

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
