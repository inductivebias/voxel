"""Tests for resampling free-running camera frames onto stage planes (`ome_zarr_writer.resample`)."""

import numpy as np
import pytest
from ome_zarr_writer.resample import (
    PlaneAccumulator,
    overlap_weights,
    plane_coordinate,
    row_delays,
    row_light_intervals,
)


def _resample(
    frames: np.ndarray, t0: np.ndarray, t1: np.ndarray, ttl: np.ndarray, *, capacity: int, cval: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate frames (rows timed by `t0[i]`, `t1[i]`) in order, popping planes as they close."""
    n_planes = ttl.size - 1
    acc = PlaneAccumulator(ttl, frames.shape[1:], capacity=capacity, cval=cval)
    out = np.empty((n_planes, *frames.shape[1:]), dtype=frames.dtype)
    z_next = np.minimum.accumulate(plane_coordinate(t0.min(axis=1), ttl)[::-1])[::-1]
    for i, frame in enumerate(frames):
        for _ in range(acc.ready(z_next[i])):
            acc.pop(out[acc.next_plane])
        acc.add(frame, t0[i], t1[i])
    for _ in range(acc.ready(np.inf)):
        acc.pop(out[acc.next_plane])
    return out, acc.coverage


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

    np.testing.assert_array_equal(planes, [[0, -1]])
    np.testing.assert_allclose(weights, [[0.5, 0.0]])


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

    out, coverage = _resample(frames, t0, t1, ttl, capacity=3, cval=7.0)

    np.testing.assert_array_equal(out[[0, 2]], 100)
    np.testing.assert_array_equal(out[1], 7)
    np.testing.assert_allclose(coverage, [[1, 1], [0, 0], [1, 1]])


def test_plane_accumulator_rejects_a_frame_reaching_a_closed_plane() -> None:
    acc = PlaneAccumulator(np.arange(4.0), (1, 2), capacity=2)
    acc.add(np.ones((1, 2)), np.array([1.0]), np.array([2.0]))
    acc.pop(np.empty((1, 2)))
    acc.pop(np.empty((1, 2)))

    with pytest.raises(ValueError, match="time order"):
        acc.add(np.ones((1, 2)), np.array([0.5]), np.array([1.5]))
