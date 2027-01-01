"""Stage-to-camera calibration from shifted volumes of one target.

The same bright target is acquired as short strips whose stage start positions differ by a known shift
along each stage axis. Registering every pair of strips gives how far the image moved, in camera
coordinates, for each stage shift, and together these fix one matrix per camera:

    sample position (stage um) = strip start position + camera_to_stage @ (frame, sensor row, sensor column)

A strip is the frames taken at even spacing, inside its scan window, and its start position is the reported
stage position at the first of them. Camera coordinates count frames and whole-sensor pixels, so the matrix
does not depend on the binning the strips were stored with.
"""

import math
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np
from vxl_records.models.acquisition import ScanStrip

STAGE_AXES = ("x", "y", "z")
CAMERA_AXES = ("frame", "sensor_row", "sensor_column")
# The calibration's strips, in acquisition order: the target, one shift per stage axis, and the target again.
STRIP_LABELS = ("origin", "y", "z", "x", "origin_repeat")
# Stage shifts whose smallest singular value is below this fraction of the largest do not span three axes.
_MIN_SHIFT_SPREAD = 1e-3


class Volume(Protocol):
    """A stored (frame, row, column) array that reads one block at a time; a numpy array is one."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __getitem__(self, key: tuple[slice, ...], /) -> np.ndarray: ...


def calibration_strips(
    *,
    x: float,
    y: float,
    z: float,
    volume_um: float = 500.0,
    shift_um: float | None = None,
    shift_x_um: float = 100.0,
    shift_y_um: float = 220.0,
    shift_z_um: float = 90.0,
) -> dict[str, ScanStrip]:
    """Plan the calibration's X strips around the target at ``(x, y, z)``, by label, in acquisition order.

    The first strip is centred on the target (``x ± volume_um / 2``). One strip is shifted along each stage
    axis from that first strip, and the last repeats the first so drift over the calibration is measured.
    Passing ``shift_um`` sets all three axes to that shift; otherwise ``shift_x_um``, ``shift_y_um``, and
    ``shift_z_um`` apply independently.
    """
    dx = shift_um if shift_um is not None else shift_x_um
    dy = shift_um if shift_um is not None else shift_y_um
    dz = shift_um if shift_um is not None else shift_z_um
    if not (0 < dx < volume_um and dy > 0 and dz > 0):
        raise ValueError(
            f"shifts ({dx:g}, {dy:g}, {dz:g} um) must be positive and "
            f"X shift smaller than the volume ({volume_um:g} um)"
        )
    start = x - volume_um / 2

    def strip(sx: float = 0.0, sy: float = 0.0, sz: float = 0.0) -> ScanStrip:
        return ScanStrip(y=y + sy, z=z + sz, x_start=start + sx, x_end=start + sx + volume_um)

    strips = (strip(), strip(sy=dy), strip(sz=dz), strip(sx=dx), strip())
    return dict(zip(STRIP_LABELS, strips, strict=True))


class _Correlator:
    """Reusable 3D phase-correlation workspace for blocks of one shape.

    Precomputes the Hanning window and frequency-domain Gaussian lowpass in float32 once per shape, caches
    ``conj(rfftn(a))`` across refinement passes, and skips the peak score when only the shift is needed.
    """

    def __init__(self, shape: tuple[int, ...], *, smoothing: float = 1.0) -> None:
        self.shape = shape
        ndim = len(shape)
        window = np.ones(shape, dtype=np.float32)
        for axis, size in enumerate(shape):
            window *= np.hanning(size).astype(np.float32).reshape([-1 if i == axis else 1 for i in range(ndim)])
        self.window = window

        lowpass = np.ones((*shape[:-1], shape[-1] // 2 + 1), dtype=np.float32)
        for axis, size in enumerate(shape):
            frequency = np.fft.rfftfreq(size) if axis == ndim - 1 else np.fft.fftfreq(size)
            factor = np.exp(-2.0 * (math.pi * smoothing * frequency) ** 2).astype(np.float32)
            lowpass *= factor.reshape([-1 if i == axis else 1 for i in range(ndim)])
        self.lowpass = lowpass

    def prepare(self, a: np.ndarray) -> np.ndarray:
        block = a.astype(np.float32, copy=False)
        return np.conj(np.fft.rfftn((block - block.mean()) * self.window))

    def correlate(self, conj_a: np.ndarray, b: np.ndarray, *, compute_peak: bool = False) -> tuple[np.ndarray, float]:
        block_b = b.astype(np.float32, copy=False)
        cross = np.fft.rfftn((block_b - block_b.mean()) * self.window)
        cross *= conj_a
        cross /= np.abs(cross) + np.float32(1e-12)
        cross *= self.lowpass
        surface = np.fft.irfftn(cross, s=self.shape, axes=range(len(self.shape)))
        peak = np.unravel_index(int(np.argmax(surface)), self.shape)
        shift = np.empty(len(self.shape))
        for axis, size in enumerate(self.shape):
            below, above = (
                float(surface[(*peak[:axis], (peak[axis] + step) % size, *peak[axis + 1 :])]) for step in (-1, 1)
            )
            centre = float(surface[peak])
            if min(below, above) > 0:
                below, centre, above = math.log(below), math.log(centre), math.log(above)
            curvature = below - 2 * centre + above
            offset = 0.0 if curvature >= 0 else 0.5 * (below - above) / curvature
            index = peak[axis] + offset
            shift[axis] = index - size if index > size / 2 else index
        if not compute_peak:
            return shift, math.nan
        return shift, float(surface[peak] - surface.mean()) / max(float(surface.std()), 1e-12)


def phase_correlation(a: np.ndarray, b: np.ndarray, *, smoothing: float = 1.0) -> tuple[np.ndarray, float]:
    """Find how far ``b``'s content is shifted from ``a``'s, for two blocks of one shape.

    Args:
        a: The reference block.
        b: The block holding the same content, moved.
        smoothing: Width in voxels of the Gaussian the correlation peak is given, which sets how the peak is
            interpolated between voxels.

    Returns:
        The shift along each axis in voxels (positive when content sits at higher indices in ``b``), and the
        peak's height in units of the correlation surface's spread.
    """
    if a.shape != b.shape:
        raise ValueError(f"blocks must share a shape, got {a.shape} and {b.shape}")
    correlator = _Correlator(a.shape, smoothing=smoothing)
    return correlator.correlate(correlator.prepare(a), b, compute_peak=True)


# Bytes of stored frames read and binned at a time, and how many such reads run at once.
_SLAB_BYTES = 1 << 30
_WORKERS = min(8, os.cpu_count() or 1)


def bin_volumes(volumes: Sequence[Volume], *, coarse_size: int = 160) -> tuple[list[np.ndarray], tuple[int, ...]]:
    """Mean-bin the part every volume holds to at most ``coarse_size`` voxels a side.

    Returns:
        The binned volumes, all of one shape, and the bin factor along each axis.
    """
    shape = [min(sizes) for sizes in zip(*(volume.shape[-3:] for volume in volumes), strict=True)]
    factors = tuple(max(1, math.ceil(size / coarse_size)) for size in shape)
    frames, rows, columns = (size // factor for size, factor in zip(shape, factors, strict=True))
    # Whole binned frames per read: enough to keep reads few, small enough that a strip never has to fit in memory.
    group = max(1, _SLAB_BYTES // (2 * factors[0] * rows * factors[1] * columns * factors[2]))

    def binned(volume: Volume, first: int) -> np.ndarray:
        count = min(group, frames - first)
        slab = volume[first * factors[0] : (first + count) * factors[0], : rows * factors[1], : columns * factors[2]]
        # Area resampling by whole factors is the mean of each bin; it is far quicker than numpy on full frames.
        small = np.stack(
            [cv2.resize(frame.astype(np.float32), (columns, rows), interpolation=cv2.INTER_AREA) for frame in slab]
        )
        return small.reshape(count, factors[0], rows, columns).mean(axis=1)

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        jobs = [[pool.submit(binned, volume, first) for first in range(0, frames, group)] for volume in volumes]
        return [np.concatenate([job.result() for job in strip]) for strip in jobs], factors


# Voxels read beyond each side of a block so it can be moved by a fraction of a voxel.
_MARGIN = 2


def _moved(block: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """Sample ``block`` ``fraction`` of a voxel further along each axis, by cubic convolution, less its margins."""
    for axis, t in enumerate(fraction):
        size = block.shape[axis] - 2 * _MARGIN

        def taken(step: int, axis: int = axis, size: int = size, block: np.ndarray = block) -> np.ndarray:
            return block[(slice(None),) * axis + (slice(_MARGIN + step, _MARGIN + step + size),)]

        if t == 0:
            block = taken(0)
            continue
        weights = (
            (-(t**3) + 2 * t**2 - t) / 2,
            (3 * t**3 - 5 * t**2 + 2) / 2,
            (-3 * t**3 + 4 * t**2 + t) / 2,
            (t**3 - t**2) / 2,
        )
        moved = np.float32(weights[0]) * taken(-1)
        for step, weight in zip((0, 1, 2), weights[1:], strict=True):
            moved += np.float32(weight) * taken(step)
        block = moved
    return block


def _converged_shift(
    a: Volume,
    b: Volume,
    corner: np.ndarray,
    shape: np.ndarray,
    guess: np.ndarray,
    *,
    passes: int = 6,
    tolerance: float = 0.01,
    correlator: _Correlator | None = None,
) -> np.ndarray | None:
    """Refine ``guess`` at how far ``b``'s content is shifted from that of ``a``'s block at ``corner``.

    A windowed correlation of two blocks reads a shift short, by more the smoother the content. So each pass
    reads ``b``'s block where the estimate so far puts it, moved by the estimate's fraction of a voxel, and
    correlates what is left; the shortfall shrinks with the remaining shift and is gone once the passes
    settle. ``None`` when the estimate leads outside ``b``.
    """
    in_a = tuple(slice(int(low), int(low + size)) for low, size in zip(corner, shape, strict=True))
    corr = correlator if correlator is not None else _Correlator(tuple(int(size) for size in shape))
    conj_a = corr.prepare(a[in_a])
    estimate = np.asarray(guess, dtype=np.float64)
    cached_whole: tuple[int, ...] | None = None
    cached_b: np.ndarray | None = None
    for _ in range(passes):
        whole = np.floor(estimate).astype(int)
        whole_key = tuple(int(v) for v in whole)
        if whole_key != cached_whole or cached_b is None:
            low = corner + whole - _MARGIN
            high = corner + whole + shape + _MARGIN
            if np.any(low < 0) or np.any(high > b.shape[-3:]):
                return None
            in_b = tuple(slice(int(start), int(stop)) for start, stop in zip(low, high, strict=True))
            cached_b = b[in_b].astype(np.float32)
            cached_whole = whole_key
        residual, _ = corr.correlate(conj_a, _moved(cached_b, estimate - whole), compute_peak=False)
        estimate = estimate + residual
        if np.all(np.abs(residual) < tolerance):
            break
    return estimate


def _overlap(a_shape: Sequence[int], b_shape: Sequence[int], shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The low and high corners, in ``a``, of where ``b`` shifted by ``shift`` also holds data, margins included."""
    low = np.maximum(0, np.ceil(-shift).astype(int) + _MARGIN + 1)
    high = np.minimum(a_shape, np.asarray(b_shape) - np.ceil(shift).astype(int) - _MARGIN - 1)
    return low, high


@dataclass(frozen=True)
class BlockShift:
    """One full-resolution block's centre in volume ``a`` and its measured shift in ``b`` (stored voxels)."""

    center: np.ndarray
    shift: np.ndarray


@dataclass(frozen=True)
class Registration:
    """How far one volume's content is shifted from another's, in stored voxels along (frame, row, column).

    ``scatter`` is the spread of the full-resolution blocks' answers about their median, and ``blocks`` how
    many agreed; with no blocks the shift is the binned volumes' estimate alone and ``scatter`` is NaN.
    ``peak`` is the binned volumes' correlation peak, in units of the correlation surface's spread.
    ``block_shifts`` keeps every surviving block's centre and shift for spatial field/keystone fitting.
    """

    shift: np.ndarray
    scatter: np.ndarray
    blocks: int
    peak: float
    block_shifts: tuple[BlockShift, ...] = ()


def _select_stratified_corners(
    corners: Sequence[np.ndarray],
    low: np.ndarray,
    high: np.ndarray,
    block: np.ndarray,
    structure: Callable[[np.ndarray], float],
    max_blocks: int,
) -> list[np.ndarray]:
    """Spread block selection across the sensor (row, col) field, picking the highest-variance block per cell."""
    if len(corners) <= max_blocks:
        return sorted(corners, key=structure, reverse=True)
    # Partition sensor (row, col) into a balanced grid targeting ~max_blocks cells so corners & edges are covered.
    span_r = max(1.0, float(high[1] - low[1]))
    span_c = max(1.0, float(high[2] - low[2]))
    n_r = max(1, min(int(max(1, (high[1] - low[1]) // block[1])), round(math.sqrt(max_blocks * span_r / span_c))))
    n_c = max(1, min(int(max(1, (high[2] - low[2]) // block[2])), max(1, max_blocks // n_r)))
    cells: dict[tuple[int, int], list[tuple[float, np.ndarray]]] = {}
    for corner in corners:
        center = corner + block / 2.0
        ir = min(n_r - 1, max(0, int((center[1] - low[1]) / span_r * n_r)))
        ic = min(n_c - 1, max(0, int((center[2] - low[2]) / span_c * n_c)))
        cells.setdefault((ir, ic), []).append((structure(corner), corner))
    for entries in cells.values():
        entries.sort(key=lambda item: item[0], reverse=True)
    chosen: list[np.ndarray] = []
    # Round-robin across spatial cells: best block in every cell first, then second-best if budget remains.
    tier = 0
    while len(chosen) < max_blocks:
        added = False
        for key in sorted(cells):
            if tier < len(cells[key]):
                chosen.append(cells[key][tier][1])
                added = True
                if len(chosen) >= max_blocks:
                    break
        if not added:
            break
        tier += 1
    return chosen


def register_volumes(
    a: Volume,
    b: Volume,
    coarse_a: np.ndarray,
    coarse_b: np.ndarray,
    factors: Sequence[int],
    *,
    block_shape: tuple[int, int, int] = (64, 256, 256),
    max_blocks: int = 24,
    max_residual: float = 4.0,
    initial_shift: np.ndarray | None = None,
) -> Registration:
    """Find how far ``b``'s content is shifted from ``a``'s.

    The binned volumes are correlated whole and then over their overlap for a first estimate (unless
    ``initial_shift`` in stored voxels is supplied, e.g. from cycle-closure recovery), which full-resolution
    blocks spread across the overlap then refine.
    """
    scale = np.asarray(factors)
    if initial_shift is None:
        # Heavier coarse low-pass damps high-frequency keystone decoherence on full-field volumes without
        # starving tiny coarse boxes of frequency bins.
        coarse_smoothing = 2.0 if min(coarse_a.shape) >= 64 else 1.0
        coarse_shift, peak = phase_correlation(coarse_a, coarse_b, smoothing=coarse_smoothing)
    else:
        coarse_shift, peak = np.asarray(initial_shift, dtype=np.float64) / scale, float("nan")
    low, high = _overlap(coarse_a.shape, coarse_b.shape, coarse_shift)
    if np.all(high - low >= 8):
        settled = _converged_shift(coarse_a, coarse_b, low, high - low, coarse_shift)
        coarse_shift = coarse_shift if settled is None else settled
    first = coarse_shift * scale

    low, high = _overlap(a.shape[-3:], b.shape[-3:], first)
    block = np.minimum(block_shape, high - low)
    block_shifts: list[BlockShift] = []
    if np.all(block >= 8):
        corners = [low + np.array(index) * block for index in np.ndindex(*((high - low) // block))]

        def structure(corner: np.ndarray) -> float:
            window = tuple(
                slice(c // f, max(c // f + 1, (c + s) // f)) for c, s, f in zip(corner, block, factors, strict=True)
            )
            return float(coarse_a[window].var())

        selected = _select_stratified_corners(corners, low, high, block, structure, max_blocks)
        block_correlator = _Correlator(tuple(int(size) for size in block))
        for corner in selected:
            found = _converged_shift(a, b, corner, block, first, correlator=block_correlator)
            if found is not None and np.all(np.abs(found - first) <= max_residual * scale):
                block_shifts.append(BlockShift(center=corner + block / 2.0, shift=found))
    if not block_shifts:
        return Registration(first, np.full(3, np.nan), 0, peak)
    stack = np.stack([item.shift for item in block_shifts])
    shift = np.median(stack, axis=0)
    return Registration(
        shift,
        1.4826 * np.median(np.abs(stack - shift), axis=0),
        len(block_shifts),
        peak,
        tuple(block_shifts),
    )


@dataclass(frozen=True)
class FrameLine:
    """The straight line through a strip's frame positions along the scan axis.

    ``start_um`` is the reported position at frame 0, ``pitch_um`` the signed travel per frame, and ``rms_um``
    how far the frames stray from the line.
    """

    start_um: float
    pitch_um: float
    rms_um: float


def frame_line(frames: np.ndarray, positions_um: np.ndarray) -> FrameLine:
    """Fit the line ``position = start + pitch * frame`` through the frames with a known position."""
    known = np.isfinite(positions_um)
    if np.count_nonzero(known) < 2:
        raise ValueError("fewer than two frames have a recorded position")
    pitch, start = np.polyfit(frames[known], positions_um[known], 1)
    residual = positions_um[known] - (start + pitch * frames[known])
    return FrameLine(float(start), float(pitch), float(np.sqrt(np.mean(residual**2))))


@dataclass(frozen=True)
class TimingModel:
    """Row- and frame-timing assumptions used when solving a calibration (``line_time_s`` per sensor row)."""

    line_time_s: float = 0.0
    line_time_source: str = "default_zero"
    readout_order: str = "top_down"
    readout_order_source: str = "nominal"
    delta_s: float = 0.0
    delta_s_source: str = "nominal"
    stage_speed_um_s: float | None = None
    rolling_shutter_compensated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "line_time_s": self.line_time_s,
            "line_time_source": self.line_time_source,
            "readout_order": self.readout_order,
            "readout_order_source": self.readout_order_source,
            "delta_s": self.delta_s,
            "delta_s_source": self.delta_s_source,
            "stage_speed_um_s": self.stage_speed_um_s,
            "rolling_shutter_compensated": self.rolling_shutter_compensated,
        }


def row_delay_s(row: float, sensor_rows: int, line_time_s: float, readout_order: str) -> float:
    """Rolling-shutter readout delay (seconds) of whole-sensor ``row`` relative to frame start."""
    if line_time_s <= 0.0 or sensor_rows <= 0:
        return 0.0
    if readout_order == "bottom_up":
        return (sensor_rows - 1 - row) * line_time_s
    if readout_order == "center_out":
        return abs(row - (sensor_rows - 1) / 2.0) * line_time_s
    return row * line_time_s


@dataclass(frozen=True)
class Solution:
    """One camera's matrices, uncertainties, and how well each registered pair fits them.

    ``camera_to_stage`` has a column per camera axis (frame, sensor row, sensor column) giving the stage-space
    step in um, along (x, y, z), of one step on that axis; ``stage_to_camera`` is its inverse. When solved
    with the encoder frame step pinned, column 0 of ``camera_to_stage`` equals the encoder step identically,
    ``sensor_to_stage`` holds the six fitted sensor numbers (3x2), and ``frame_step_check_um`` holds the
    unconstrained image-implied frame step as a cross-check.
    """

    camera_to_stage: np.ndarray
    stage_to_camera: np.ndarray
    residual_camera: np.ndarray
    residual_um: np.ndarray
    camera_to_stage_se: np.ndarray | None = None
    pixel_size_se_um: tuple[float, float] | None = None
    sheet_angle_se_deg: float | None = None
    frame_step_check_um: float | None = None
    frame_step_diff_pct: float | None = None

    @property
    def sensor_to_stage(self) -> np.ndarray:
        """The 3x2 optics affine mapping (sensor_row, sensor_column) to stage (x, y, z) in um."""
        return self.camera_to_stage[:, 1:3]

    @property
    def sensor_to_stage_se(self) -> np.ndarray | None:
        return None if self.camera_to_stage_se is None else self.camera_to_stage_se[:, 1:3]


def _propagate_uncertainty(
    camera_to_stage: np.ndarray,
    stage_to_camera_cov: np.ndarray,
    *,
    scan_axis: str = "x",
) -> tuple[np.ndarray, tuple[float, float], float]:
    """First-order uncertainty propagation from ``stage_to_camera`` covariance to ``camera_to_stage`` & geometry.

    ``stage_to_camera_cov`` has shape ``(3, 3, 3)``: for each row ``i`` of ``stage_to_camera``, the ``(3, 3)``
    covariance matrix of ``stage_to_camera[i, :]`` (with 0 variance on pinned entries).
    """
    m = camera_to_stage
    # dM = -M @ dS @ M => dM[r, c] = -sum_i sum_j M[r, i] * M[j, c] * dS[i, j].
    # Since rows i of S are independent fits, Var(M[r, c]) = sum_i M[r, i]^2 * (M[:, c]^T @ Cov(S[i, :]) @ M[:, c]).
    var_m = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        cov_i = stage_to_camera_cov[i]
        for c in range(3):
            v = m[:, c]
            q = float(v @ cov_i @ v)
            var_m[:, c] += (m[:, i] ** 2) * max(q, 0.0)
    se_m = np.sqrt(var_m)

    # Pixel size SE: |col_k| = norm(m[:, k]), d|col_k|/dm[:, k] = unit_k.
    px_se = []
    for k in (1, 2):
        step = float(np.linalg.norm(m[:, k]))
        u = m[:, k] / max(step, 1e-12)
        var_step = 0.0
        for i in range(3):
            coeff = float(u @ m[:, i])
            v = m[:, k]
            var_step += (coeff**2) * max(float(v @ stage_to_camera_cov[i] @ v), 0.0)
        px_se.append(math.sqrt(max(var_step, 0.0)))

    # Sheet angle SE via finite-difference Jacobian over the 6 sensor entries of S.
    eps = 1e-7
    base_angle = describe(m, scan_axis=scan_axis)["sheet_angle_deg"]
    s_mat = np.linalg.inv(m)
    var_angle = 0.0
    for i in range(3):
        grad_i = np.zeros(3, dtype=np.float64)
        for j in range(3):
            if stage_to_camera_cov[i, j, j] <= 0.0:
                continue
            s_pert = s_mat.copy()
            s_pert[i, j] += eps
            grad_i[j] = (describe(np.linalg.inv(s_pert), scan_axis=scan_axis)["sheet_angle_deg"] - base_angle) / eps
        var_angle += max(float(grad_i @ stage_to_camera_cov[i] @ grad_i), 0.0)
    return se_m, (px_se[0], px_se[1]), math.sqrt(max(var_angle, 0.0))


def _pinned_cov_s(other_idx: Sequence[int], sub_covs: Sequence[np.ndarray]) -> np.ndarray:
    """Embed `(2, 2)` covariance blocks for the two non-scan columns into a `(3, 3, 3)` `stage_to_camera` tensor."""
    cov_s = np.zeros((3, 3, 3), dtype=np.float64)
    grid = np.ix_(other_idx, other_idx)
    for row_i, sub_cov in enumerate(sub_covs):
        cov_s[row_i, grid[0], grid[1]] = sub_cov
    return cov_s


def solve(
    stage_shifts_um: np.ndarray,
    camera_shifts: np.ndarray,
    *,
    encoder_frame_pitch_um: float | None = None,
    scan_axis: str = "x",
) -> Solution:
    """Solve for the matrices and uncertainties from pairs of volumes.

    When ``encoder_frame_pitch_um`` is supplied (signed um/frame along ``scan_axis``), the frame column of
    ``camera_to_stage`` is pinned identically to the encoder and only the six sensor entries are fitted, while
    the unconstrained 3x3 frame step is reported in ``frame_step_check_um`` as a cross-check.
    """
    spread = np.linalg.svd(stage_shifts_um, compute_uv=False)
    if spread.size < 3 or spread[-1] < _MIN_SHIFT_SPREAD * spread[0]:
        raise ValueError("the stage shifts do not span all three stage axes")

    # Unconstrained 3x3 fit (used directly when no encoder pitch is given, and as a cross-check when pinned).
    unconstrained_moved = np.linalg.lstsq(stage_shifts_um, camera_shifts, rcond=None)[0].T
    moved = np.linalg.svd(unconstrained_moved, compute_uv=False)
    if moved[-1] < _MIN_SHIFT_SPREAD * moved[0] or moved[0] == 0:
        raise ValueError("the images did not shift with the stage along all three axes; is the target in view?")
    unconstrained_c2s = np.linalg.inv(-unconstrained_moved)
    unconstrained_pitch = float(np.linalg.norm(unconstrained_c2s[:, 0]))

    n_obs = stage_shifts_um.shape[0]
    cov_s = np.zeros((3, 3, 3), dtype=np.float64)

    if encoder_frame_pitch_um is not None and math.isfinite(encoder_frame_pitch_um) and abs(encoder_frame_pitch_um) > 0:
        scan_idx = STAGE_AXES.index(scan_axis)
        other_idx = [idx for idx in range(3) if idx != scan_idx]
        # Pinning column 0 of camera_to_stage to encoder_frame_pitch_um * e_scan fixes column scan_idx of
        # stage_to_camera to (1 / encoder_frame_pitch_um, 0, 0), leaving 6 linear unknowns in the other 2 columns.
        stage_to_camera = np.zeros((3, 3), dtype=np.float64)
        stage_to_camera[0, scan_idx] = 1.0 / encoder_frame_pitch_um
        target = camera_shifts.astype(np.float64).copy()
        target[:, 0] += stage_shifts_um[:, scan_idx] / encoder_frame_pitch_um
        x_other = stage_shifts_um[:, other_idx]
        fitted = np.linalg.lstsq(x_other, target, rcond=None)[0].T  # (3, 2) = -stage_to_camera[:, other_idx]
        stage_to_camera[:, other_idx] = -fitted
        camera_to_stage = np.linalg.inv(stage_to_camera)
        residual = camera_shifts + stage_shifts_um @ stage_to_camera.T
        dof = max(1, n_obs - 2)
        xtx_inv = np.linalg.pinv(x_other.T @ x_other)
        cov_s = _pinned_cov_s(other_idx, [xtx_inv * (float(np.sum(residual[:, i] ** 2)) / dof) for i in range(3)])
        se_m, px_se, angle_se = _propagate_uncertainty(camera_to_stage, cov_s, scan_axis=scan_axis)
        diff_pct = (unconstrained_pitch - abs(encoder_frame_pitch_um)) / abs(encoder_frame_pitch_um) * 100.0
        return Solution(
            camera_to_stage,
            stage_to_camera,
            residual,
            residual @ camera_to_stage.T,
            camera_to_stage_se=se_m,
            pixel_size_se_um=px_se,
            sheet_angle_se_deg=angle_se,
            frame_step_check_um=unconstrained_pitch,
            frame_step_diff_pct=float(diff_pct),
        )

    stage_to_camera = -unconstrained_moved
    camera_to_stage = unconstrained_c2s
    residual = camera_shifts - stage_shifts_um @ unconstrained_moved.T
    dof = max(1, n_obs - 3)
    xtx_inv = np.linalg.pinv(stage_shifts_um.T @ stage_shifts_um)
    for i in range(3):
        cov_s[i] = xtx_inv * (float(np.sum(residual[:, i] ** 2)) / dof)
    se_m, px_se, angle_se = _propagate_uncertainty(camera_to_stage, cov_s, scan_axis=scan_axis)
    return Solution(
        camera_to_stage,
        stage_to_camera,
        residual,
        residual @ camera_to_stage.T,
        camera_to_stage_se=se_m,
        pixel_size_se_um=px_se,
        sheet_angle_se_deg=angle_se,
        frame_step_check_um=unconstrained_pitch,
    )


@dataclass(frozen=True)
class KeystoneModel:
    """Quadratic sensor-plane keystone displacement field solved jointly with the encoder-pinned optics affine.

    For whole-sensor coordinates ``(r, c)`` with ``u = (r - center_row) / scale_row`` and
    ``v = (c - center_col) / scale_col``, the keystone-corrected sensor coordinate is::

        r' = r + row_coeffs[0]*u^2 + row_coeffs[1]*u*v + row_coeffs[2]*v^2
        c' = c + col_coeffs[0]*u^2 + col_coeffs[1]*u*v + col_coeffs[2]*v^2

    where ``row_coeffs = (k_rr, k_rc, k_cc)`` and ``col_coeffs = (m_rr, m_rc, m_cc)`` are in whole-sensor pixels.
    """

    center_yx_px: tuple[float, float]
    scale_yx_px: tuple[float, float]
    sensor_shape_yx: tuple[int, int]
    row_coeffs_px: np.ndarray
    col_coeffs_px: np.ndarray
    row_coeffs_se_px: np.ndarray
    col_coeffs_se_px: np.ndarray
    joint_sensor_to_stage: np.ndarray
    joint_sensor_to_stage_se: np.ndarray
    blocks_used: int
    rms_without_keystone_px: tuple[float, float]
    rms_with_keystone_px: tuple[float, float]
    rms_without_keystone_um: float
    rms_with_keystone_um: float
    corner_max_displacement_px: float
    grid_shape_yx: tuple[int, int]
    grid_spacing_yx_px: tuple[float, float]
    grid_max_interpolation_error_px: float
    displacement_grid_yx_px: np.ndarray  # (grid_r, grid_c, 2): [dr, dc] in whole-sensor pixels

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": "quadratic_sensor_plane",
            "convention": "corrected_yx = observed_yx + displacement_yx",
            "units": "whole_sensor_pixels",
            "center_yx_px": list(self.center_yx_px),
            "scale_yx_px": list(self.scale_yx_px),
            "sensor_shape_yx": list(self.sensor_shape_yx),
            "terms": ["u^2", "u*v", "v^2"],
            "row_coeffs_px": self.row_coeffs_px,
            "col_coeffs_px": self.col_coeffs_px,
            "row_coeffs_se_px": self.row_coeffs_se_px,
            "col_coeffs_se_px": self.col_coeffs_se_px,
            "joint_sensor_to_stage": self.joint_sensor_to_stage,
            "joint_sensor_to_stage_se": self.joint_sensor_to_stage_se,
            "blocks_used": self.blocks_used,
            "rms_without_keystone_px": {
                "row": self.rms_without_keystone_px[0],
                "column": self.rms_without_keystone_px[1],
            },
            "rms_with_keystone_px": {
                "row": self.rms_with_keystone_px[0],
                "column": self.rms_with_keystone_px[1],
            },
            "rms_without_keystone_um": self.rms_without_keystone_um,
            "rms_with_keystone_um": self.rms_with_keystone_um,
            "corner_max_displacement_px": self.corner_max_displacement_px,
            "displacement_grid": {
                "shape_yx": list(self.grid_shape_yx),
                "spacing_yx_px": list(self.grid_spacing_yx_px),
                "max_interpolation_error_px": self.grid_max_interpolation_error_px,
                "displacement_yx_px": self.displacement_grid_yx_px,
            },
        }


def _sample_keystone_grid(
    sensor_shape_yx: tuple[int, int],
    center_yx: tuple[float, float],
    scale_yx: tuple[float, float],
    row_coeffs: np.ndarray,
    col_coeffs: np.ndarray,
    grid_size: int,
) -> tuple[np.ndarray, float, float]:
    """Sample the quadratic keystone field on a ``grid_size x grid_size`` whole-sensor grid."""
    grid_r = np.linspace(0.0, float(sensor_shape_yx[0]), grid_size)
    grid_c = np.linspace(0.0, float(sensor_shape_yx[1]), grid_size)
    ug = (grid_r[:, None] - center_yx[0]) / scale_yx[0]
    vg = (grid_c[None, :] - center_yx[1]) / scale_yx[1]
    dr = row_coeffs[0] * ug**2 + row_coeffs[1] * ug * vg + row_coeffs[2] * vg**2
    dc = col_coeffs[0] * ug**2 + col_coeffs[1] * ug * vg + col_coeffs[2] * vg**2
    grid = np.stack([dr, dc], axis=-1).astype(np.float64)
    # Bilinear interpolation error bound on a quadratic polynomial over cell size (hu, hv).
    h = 2.0 / max(grid_size - 1, 1)
    interp_err = max(
        0.125 * h**2 * (abs(2 * row_coeffs[0]) + abs(2 * row_coeffs[2])) + 0.25 * h**2 * abs(row_coeffs[1]),
        0.125 * h**2 * (abs(2 * col_coeffs[0]) + abs(2 * col_coeffs[2])) + 0.25 * h**2 * abs(col_coeffs[1]),
    )
    corners = np.hypot(grid[[0, 0, -1, -1], [0, -1, 0, -1], 0], grid[[0, 0, -1, -1], [0, -1, 0, -1], 1])
    return grid, float(interp_err), float(corners.max())


def solve_keystone(
    block_stage_shifts_um: np.ndarray,
    block_centers_a_yx: np.ndarray,
    block_shifts_frc: np.ndarray,
    *,
    sensor_shape_yx: tuple[int, int],
    encoder_frame_pitch_um: float,
    scan_axis: str = "x",
    grid_size: int = 17,
) -> KeystoneModel | None:
    """Jointly fit the encoder-pinned 6-parameter optics affine and quadratic sensor-plane keystone field.

    Returns ``None`` when there are too few blocks or insufficient spatial spread across the sensor.
    """
    n_blocks = block_shifts_frc.shape[0]
    if n_blocks < 12 or sensor_shape_yx[0] <= 0 or sensor_shape_yx[1] <= 0 or abs(encoder_frame_pitch_um) <= 0:
        return None
    scan_idx = STAGE_AXES.index(scan_axis)
    other_idx = [idx for idx in range(3) if idx != scan_idx]
    center_r, center_c = sensor_shape_yx[0] / 2.0, sensor_shape_yx[1] / 2.0
    scale_r, scale_c = max(center_r, 1.0), max(center_c, 1.0)

    ua = (block_centers_a_yx[:, 0] - center_r) / scale_r
    va = (block_centers_a_yx[:, 1] - center_c) / scale_c
    ub = (block_centers_a_yx[:, 0] + block_shifts_frc[:, 1] - center_r) / scale_r
    vb = (block_centers_a_yx[:, 1] + block_shifts_frc[:, 2] - center_c) / scale_c

    x_other = block_stage_shifts_um[:, other_idx]
    q_diff = np.column_stack([ub**2 - ua**2, ub * vb - ua * va, vb**2 - va**2])
    design = np.column_stack([-x_other, -q_diff])

    def _well_conditioned(mat: np.ndarray) -> bool:
        svals = np.linalg.svd(mat, compute_uv=False)
        return svals.size >= 5 and bool(svals[-1] >= 1e-4 * svals[0])

    if not _well_conditioned(design):
        return None

    p_row = np.linalg.lstsq(design, block_shifts_frc[:, 1], rcond=None)[0]
    p_col = np.linalg.lstsq(design, block_shifts_frc[:, 2], rcond=None)[0]
    err = np.hypot(block_shifts_frc[:, 1] - design @ p_row, block_shifts_frc[:, 2] - design @ p_col)
    mad = 1.4826 * float(np.median(np.abs(err - np.median(err))))
    inliers = err <= max(4.0 * mad, 3.0)
    if int(inliers.sum()) >= 12 and not bool(np.all(inliers)):
        block_stage_shifts_um = block_stage_shifts_um[inliers]
        block_shifts_frc = block_shifts_frc[inliers]
        x_other, design, n_blocks = x_other[inliers], design[inliers], int(inliers.sum())
        if not _well_conditioned(design):
            return None
        p_row = np.linalg.lstsq(design, block_shifts_frc[:, 1], rcond=None)[0]
        p_col = np.linalg.lstsq(design, block_shifts_frc[:, 2], rcond=None)[0]

    frame_target = block_shifts_frc[:, 0] + block_stage_shifts_um[:, scan_idx] / encoder_frame_pitch_um
    s0_other = -np.linalg.lstsq(x_other, frame_target, rcond=None)[0]
    res_f = frame_target + x_other @ s0_other
    res_r_no = block_shifts_frc[:, 1] - x_other @ np.linalg.lstsq(x_other, block_shifts_frc[:, 1], rcond=None)[0]
    res_c_no = block_shifts_frc[:, 2] - x_other @ np.linalg.lstsq(x_other, block_shifts_frc[:, 2], rcond=None)[0]
    res_r_yes = block_shifts_frc[:, 1] - design @ p_row
    res_c_yes = block_shifts_frc[:, 2] - design @ p_col

    stage_to_camera = np.zeros((3, 3), dtype=np.float64)
    stage_to_camera[0, scan_idx] = 1.0 / encoder_frame_pitch_um
    stage_to_camera[0, other_idx] = s0_other
    stage_to_camera[1, other_idx] = p_row[:2]
    stage_to_camera[2, other_idx] = p_col[:2]
    if abs(float(np.linalg.det(stage_to_camera))) < 1e-12:
        return None
    camera_to_stage = np.linalg.inv(stage_to_camera)

    xtx_inv_f = np.linalg.pinv(x_other.T @ x_other)
    dtd_inv = np.linalg.pinv(design.T @ design)
    var_f = float(np.sum(res_f**2)) / max(1, n_blocks - 2)
    var_r = float(np.sum(res_r_yes**2)) / max(1, n_blocks - 5)
    var_c = float(np.sum(res_c_yes**2)) / max(1, n_blocks - 5)
    row_se = np.sqrt(np.maximum(np.diag(dtd_inv)[2:] * var_r, 0.0))
    col_se = np.sqrt(np.maximum(np.diag(dtd_inv)[2:] * var_c, 0.0))

    cov_s = _pinned_cov_s(other_idx, (xtx_inv_f * var_f, dtd_inv[:2, :2] * var_r, dtd_inv[:2, :2] * var_c))
    se_m, _, _ = _propagate_uncertainty(camera_to_stage, cov_s, scan_axis=scan_axis)

    res_no_um = np.column_stack([res_f, res_r_no, res_c_no]) @ camera_to_stage.T
    res_yes_um = np.column_stack([res_f, res_r_yes, res_c_yes]) @ camera_to_stage.T
    grid, interp_err, corner_max = _sample_keystone_grid(
        sensor_shape_yx, (center_r, center_c), (scale_r, scale_c), p_row[2:], p_col[2:], grid_size
    )
    return KeystoneModel(
        center_yx_px=(center_r, center_c),
        scale_yx_px=(scale_r, scale_c),
        sensor_shape_yx=sensor_shape_yx,
        row_coeffs_px=p_row[2:],
        col_coeffs_px=p_col[2:],
        row_coeffs_se_px=row_se,
        col_coeffs_se_px=col_se,
        joint_sensor_to_stage=camera_to_stage[:, 1:3],
        joint_sensor_to_stage_se=se_m[:, 1:3],
        blocks_used=n_blocks,
        rms_without_keystone_px=(float(np.sqrt(np.mean(res_r_no**2))), float(np.sqrt(np.mean(res_c_no**2)))),
        rms_with_keystone_px=(float(np.sqrt(np.mean(res_r_yes**2))), float(np.sqrt(np.mean(res_c_yes**2)))),
        rms_without_keystone_um=float(np.sqrt(np.mean(np.sum(res_no_um**2, axis=1)))),
        rms_with_keystone_um=float(np.sqrt(np.mean(np.sum(res_yes_um**2, axis=1)))),
        corner_max_displacement_px=corner_max,
        grid_shape_yx=(grid_size, grid_size),
        grid_spacing_yx_px=(
            float(sensor_shape_yx[0]) / max(grid_size - 1, 1),
            float(sensor_shape_yx[1]) / max(grid_size - 1, 1),
        ),
        grid_max_interpolation_error_px=interp_err,
        displacement_grid_yx_px=grid,
    )


def describe(camera_to_stage: np.ndarray, *, scan_axis: str = "x") -> dict[str, Any]:
    """Read the instrument's geometry off a ``camera_to_stage`` matrix.

    Returns:
        The step per frame, sensor row and sensor column (um); the stage axis each camera axis mostly follows
        and its sign; the angle between sensor rows and columns; the sheet's angle to the scan axis (the
        imaged plane is the one sensor rows and columns span); and whether camera axes taken as (frame, row,
        column) are right-handed in stage space.
    """
    steps = np.linalg.norm(camera_to_stage, axis=0)
    units = camera_to_stage / steps
    # Assign frame's dominant stage axis first, then choose the best remaining bijection for (row, col)
    # so oblique sheets with sheet_angle_deg < 45 deg do not map both frame and a sensor axis to scan_axis.
    axis_0 = int(np.argmax(np.abs(units[:, 0])))
    rem = [i for i in range(3) if i != axis_0]
    if abs(units[rem[0], 1]) + abs(units[rem[1], 2]) >= abs(units[rem[1], 1]) + abs(units[rem[0], 2]):
        assigned = (axis_0, rem[0], rem[1])
    else:
        assigned = (axis_0, rem[1], rem[0])
    follows = {
        name: {"stage_axis": STAGE_AXES[axis], "sign": 1 if units[axis, index] > 0 else -1}
        for index, (name, axis) in enumerate(zip(CAMERA_AXES, assigned, strict=True))
    }
    normal = np.cross(units[:, 1], units[:, 2])
    normal /= np.linalg.norm(normal)
    return {
        "frame_pitch_um": float(steps[0]),
        "sensor_pixel_um": {"row": float(steps[1]), "column": float(steps[2])},
        "follows": follows,
        "row_column_angle_deg": float(np.degrees(np.arccos(np.clip(units[:, 1] @ units[:, 2], -1.0, 1.0)))),
        "sheet_angle_deg": float(np.degrees(np.arcsin(abs(normal[STAGE_AXES.index(scan_axis)])))),
        "right_handed": bool(np.linalg.det(camera_to_stage) > 0),
    }


def nominal_camera_to_stage(
    camera_to_stage: np.ndarray,
    *,
    frame_pitch_um: float,
    pixel_row_um: float,
    pixel_col_um: float,
    sheet_angle_deg: float | None = None,
    scan_axis: str = "x",
) -> np.ndarray | None:
    """Build the expected theoretical ``camera_to_stage`` matrix from nominal optics and the solved axis mapping."""
    if not all(math.isfinite(v) and v > 0 for v in (frame_pitch_um, pixel_row_um, pixel_col_um)):
        return None
    scan_idx = STAGE_AXES.index(scan_axis)
    nominal = np.zeros((3, 3), dtype=np.float64)
    steps = (frame_pitch_um, pixel_row_um, pixel_col_um)
    axis_0 = int(np.argmax(np.abs(camera_to_stage[:, 0])))
    nominal[axis_0, 0] = (1.0 if camera_to_stage[axis_0, 0] >= 0 else -1.0) * steps[0]

    # Whichever sensor axis has the larger solved projection onto the scan axis carries the sheet tilt.
    tilted_col = 1 if abs(camera_to_stage[scan_idx, 1]) >= abs(camera_to_stage[scan_idx, 2]) else 2
    other_col = 2 if tilted_col == 1 else 1
    remaining = [idx for idx in range(3) if idx != axis_0]
    axis_other = max(remaining, key=lambda idx: abs(float(camera_to_stage[idx, other_col])))
    axis_tilted = next(idx for idx in remaining if idx != axis_other)

    nominal[axis_other, other_col] = (1.0 if camera_to_stage[axis_other, other_col] >= 0 else -1.0) * steps[other_col]
    theta = (
        math.radians(float(sheet_angle_deg))
        if sheet_angle_deg is not None and 0 < float(sheet_angle_deg) < 90
        else math.pi / 2
    )
    tilted_sign = 1.0 if camera_to_stage[axis_tilted, tilted_col] >= 0 else -1.0
    if theta < math.pi / 2 and axis_tilted != scan_idx:
        tilt_sign = 1.0 if camera_to_stage[scan_idx, tilted_col] >= 0 else -1.0
        nominal[axis_tilted, tilted_col] = tilted_sign * steps[tilted_col] * math.sin(theta)
        nominal[scan_idx, tilted_col] = tilt_sign * steps[tilted_col] * math.cos(theta)
    else:
        nominal[axis_tilted, tilted_col] = tilted_sign * steps[tilted_col]
    return nominal if abs(float(np.linalg.det(nominal))) > 1e-12 else None


@dataclass(frozen=True)
class CameraVolume:
    """One camera's view of one calibration strip.

    ``position_um`` is the reported stage position, along (x, y, z), at the first of ``frames``. ``binning``
    is how many frames, sensor rows and sensor columns one stored voxel spans.
    """

    label: str
    frames: Volume
    position_um: np.ndarray
    binning: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class PairPictures:
    """Pictures for judging one registered pair of strips by eye.

    Each holds the binned strip's brightest value along frames, rows and columns in turn: ``reference`` the
    first strip, ``before`` the second as stored, ``after`` the second moved back by the calculated shift,
    and ``expected`` the second moved back by the theoretical nominal optics shift (when available).
    """

    reference: tuple[np.ndarray, ...]
    before: tuple[np.ndarray, ...]
    after: tuple[np.ndarray, ...]
    expected: tuple[np.ndarray, ...] | None = None


def shift_volume(volume: np.ndarray, coarse_shift: np.ndarray) -> np.ndarray:
    """Move ``volume`` back by ``coarse_shift`` binned voxels, filling uncovered margins with its minimum."""
    moved = np.full_like(volume, volume.min())
    source, target = [], []
    for size, shift in zip(volume.shape, np.rint(coarse_shift).astype(int), strict=True):
        source.append(slice(max(0, shift), min(size, size + shift)))
        target.append(slice(max(0, -shift), min(size, size - shift)))
    moved[tuple(target)] = volume[tuple(source)]
    return moved


def _max_views(volume: np.ndarray) -> tuple[np.ndarray, ...]:
    return tuple(volume.max(axis=axis) for axis in range(3))


def pair_pictures(
    coarse_a: np.ndarray,
    coarse_b: np.ndarray,
    coarse_shift: np.ndarray,
    *,
    expected_shift: np.ndarray | None = None,
) -> PairPictures:
    """Picture a pair of binned strips whose second holds the first's content ``coarse_shift`` voxels further on."""
    return PairPictures(
        _max_views(coarse_a),
        _max_views(coarse_b),
        _max_views(shift_volume(coarse_b, coarse_shift)),
        None if expected_shift is None else _max_views(shift_volume(coarse_b, expected_shift)),
    )


@dataclass(frozen=True)
class CameraCalibration:
    """One camera's solution, the registered pairs behind it, and pictures of the strips and pairs.

    Each pair holds the two labels, the stage shift (um), the measured image shift with its scatter (camera
    units), the number of blocks behind it, the coarse peak height and the solution's residuals. ``previews``
    are the binned strips' brightest values along frames, by label, ``pictures`` each pair's, and
    ``expected_composites`` / ``calculated_composites`` every strip shifted into the first strip's frame.
    """

    solution: Solution
    pairs: list[dict[str, Any]]
    previews: dict[str, np.ndarray]
    pictures: dict[tuple[str, str], PairPictures]
    expected_composites: dict[str, tuple[np.ndarray, ...]] = field(default_factory=dict)
    calculated_composites: dict[str, tuple[np.ndarray, ...]] = field(default_factory=dict)
    keystone: KeystoneModel | None = None
    coarse: tuple[np.ndarray, ...] = ()
    coarse_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sensor_shape_yx: tuple[int, int] = (0, 0)
    sensor_offset_yx: tuple[int, int] = (0, 0)
    strip_labels: tuple[str, ...] = ()
    strip_positions_um: tuple[np.ndarray, ...] = ()
    timing_model: TimingModel | None = None
    scan_axis: str = "x"


def _cycle_consensus(
    n_volumes: int,
    order: Sequence[tuple[int, int]],
    shifts: Sequence[np.ndarray],
) -> dict[tuple[int, int], tuple[np.ndarray, float]]:
    """For each pair ``(i, j)``, compute the median 2-hop loop-closure prediction and its spread."""
    if n_volumes < 4:
        return {}
    lookup: dict[tuple[int, int], np.ndarray] = {}
    for (i, j), shift in zip(order, shifts, strict=True):
        lookup[i, j] = shift
        lookup[j, i] = -shift
    out: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    for i, j in order:
        preds = np.stack([lookup[i, k] + lookup[k, j] for k in range(n_volumes) if k not in (i, j)])
        med = np.median(preds, axis=0)
        spread = float(np.median(np.linalg.norm(preds - med, axis=1)))
        out[i, j] = (med, spread)
    return out


def _repair_inconsistent_pairs(
    n_volumes: int,
    order: Sequence[tuple[int, int]],
    pairs: list[dict[str, Any]],
    binning: np.ndarray,
    register_pair: Callable[[int, int, np.ndarray | None], dict[str, Any]],
) -> None:
    """Repair or exclude pairs that locked onto a false coarse peak, detected via 2-hop loop closure."""
    consensus = _cycle_consensus(n_volumes, order, [pair["camera_shift"] for pair in pairs])
    for idx, (first, second) in enumerate(order):
        if (first, second) not in consensus:
            continue
        expected_shift, loop_spread = consensus[first, second]
        discrepancy = float(np.linalg.norm(pairs[idx]["camera_shift"] - expected_shift))
        if discrepancy > max(20.0, 5.0 * loop_spread) and loop_spread < 0.25 * discrepancy:
            repaired = register_pair(first, second, expected_shift / binning)
            repaired_err = float(np.linalg.norm(repaired["camera_shift"] - expected_shift))
            if repaired["blocks"] > 0 and repaired_err <= max(20.0, 5.0 * loop_spread):
                repaired["recovered"] = True
                pairs[idx] = repaired
            else:
                pairs[idx]["excluded"] = True


def _keystone_from_pairs(
    pairs: Sequence[Mapping[str, Any]],
    *,
    sensor_shape_yx: tuple[int, int],
    encoder_frame_pitch_um: float,
    scan_axis: str,
) -> KeystoneModel | None:
    active = [pair for pair in pairs if not pair.get("excluded")]
    blk_stage = [pair["stage_shift_um"] for pair in active for _ in pair["block_shifts"]]
    blk_centers = [entry["center"][1:3] for pair in active for entry in pair["block_shifts"]]
    blk_shifts = [entry["shift"] for pair in active for entry in pair["block_shifts"]]
    if not blk_shifts:
        return None
    return solve_keystone(
        np.stack(blk_stage),
        np.stack(blk_centers),
        np.stack(blk_shifts),
        sensor_shape_yx=sensor_shape_yx,
        encoder_frame_pitch_um=encoder_frame_pitch_um,
        scan_axis=scan_axis,
    )


def calibrate_camera(
    volumes: Sequence[CameraVolume],
    *,
    coarse_size: int = 160,
    on_pair: Callable[[str, str, PairPictures], None] | None = None,
    expected_matrix: Callable[[np.ndarray], np.ndarray | None] | None = None,
    encoder_frame_pitch_um: float | None = None,
    scan_axis: str = "x",
    timing_model: TimingModel | None = None,
    sensor_shape_yx: tuple[int, int] | None = None,
    sensor_offset_yx: tuple[int, int] = (0, 0),
    **blocks: Any,
) -> CameraCalibration:
    """Register every pair of ``volumes`` and solve for the camera's matrices and keystone field."""
    if len({volume.binning for volume in volumes}) != 1:
        raise ValueError("the strips were stored with different binning")
    binning = np.asarray(volumes[0].binning)
    coarse, factors = bin_volumes([volume.frames for volume in volumes], coarse_size=coarse_size)
    scale = binning * np.asarray(factors)
    pictures: dict[tuple[str, str], PairPictures] = {}
    inferred_sensor = sensor_shape_yx or (
        round(float(volumes[0].frames.shape[-2] * binning[1])) + sensor_offset_yx[0],
        round(float(volumes[0].frames.shape[-1] * binning[2])) + sensor_offset_yx[1],
    )
    offset_yx = np.array([float(sensor_offset_yx[0]), float(sensor_offset_yx[1])], dtype=np.float64)
    shutter_active = (
        timing_model is not None
        and timing_model.line_time_s > 0.0
        and timing_model.stage_speed_um_s is not None
        and encoder_frame_pitch_um is not None
        and abs(encoder_frame_pitch_um) > 0
    )

    def shutter_frame_correction(row_a: float, row_b: float) -> float:
        """Add back rolling-shutter scan travel between ``row_a`` and ``row_b`` so optics affine is speed-invariant."""
        if (
            not shutter_active
            or timing_model is None
            or timing_model.stage_speed_um_s is None
            or encoder_frame_pitch_um is None
        ):
            return 0.0
        dt = row_delay_s(row_b, inferred_sensor[0], timing_model.line_time_s, timing_model.readout_order) - row_delay_s(
            row_a, inferred_sensor[0], timing_model.line_time_s, timing_model.readout_order
        )
        # Signed velocity and signed encoder pitch share scan_direction, so v / pitch = frame_rate_hz > 0.
        return (abs(timing_model.stage_speed_um_s) * dt) / abs(encoder_frame_pitch_um)

    def registered(first: int, second: int, initial_shift: np.ndarray | None = None) -> dict[str, Any]:
        a, b = volumes[first], volumes[second]
        found = register_volumes(
            a.frames, b.frames, coarse[first], coarse[second], factors, initial_shift=initial_shift, **blocks
        )
        pictures[a.label, b.label] = pair_pictures(coarse[first], coarse[second], found.shift / factors)
        if on_pair is not None:
            on_pair(a.label, b.label, pictures[a.label, b.label])
        cam_shift = found.shift * binning
        block_entries = []
        for item in found.block_shifts:
            center_sensor = item.center * binning
            center_sensor[1:3] += offset_yx
            shift_sensor = item.shift * binning
            if shutter_active:
                shift_sensor = shift_sensor.copy()
                shift_sensor[0] += shutter_frame_correction(center_sensor[1], center_sensor[1] + shift_sensor[1])
            block_entries.append({"center": center_sensor, "shift": shift_sensor})
        if shutter_active:
            mid_row = inferred_sensor[0] / 2.0
            cam_shift = cam_shift.copy()
            cam_shift[0] += shutter_frame_correction(mid_row, mid_row + cam_shift[1])
        return {
            "a": a.label,
            "b": b.label,
            "stage_shift_um": b.position_um - a.position_um,
            "camera_shift": cam_shift,
            "scatter": found.scatter * binning,
            "blocks": found.blocks,
            "peak": found.peak,
            "block_shifts": block_entries,
        }

    order = [(first, second) for first in range(len(volumes)) for second in range(first + 1, len(volumes))]
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        pairs = list(pool.map(lambda pair: registered(*pair), order))

    _repair_inconsistent_pairs(len(volumes), order, pairs, binning, registered)

    pictures = {(pair["a"], pair["b"]): pictures[pair["a"], pair["b"]] for pair in pairs}
    fit_pairs = [pair for pair in pairs if not pair.get("excluded")]
    if len(fit_pairs) < 3:
        fit_pairs = pairs
    solution = solve(
        np.stack([pair["stage_shift_um"] for pair in fit_pairs]),
        np.stack([pair["camera_shift"] for pair in fit_pairs]),
        encoder_frame_pitch_um=encoder_frame_pitch_um,
        scan_axis=scan_axis,
    )
    for pair in pairs:
        res_cam = pair["camera_shift"] + solution.stage_to_camera @ pair["stage_shift_um"]
        pair["residual_camera"], pair["residual_um"] = res_cam, solution.camera_to_stage @ res_cam

    pitch_for_keystone = (
        encoder_frame_pitch_um
        if encoder_frame_pitch_um is not None
        else float(solution.camera_to_stage[STAGE_AXES.index(scan_axis), 0])
    )
    keystone = _keystone_from_pairs(
        pairs,
        sensor_shape_yx=inferred_sensor,
        encoder_frame_pitch_um=pitch_for_keystone,
        scan_axis=scan_axis,
    )

    expected_s2c: np.ndarray | None = None
    if expected_matrix is not None and (expected_c2s := expected_matrix(solution.camera_to_stage)) is not None:
        expected_s2c = np.linalg.inv(expected_c2s)
        for first, second in order:
            a, b = volumes[first], volumes[second]
            exp_shift = (-expected_s2c @ (b.position_um - a.position_um)) / scale
            existing = pictures[a.label, b.label]
            pictures[a.label, b.label] = PairPictures(
                existing.reference,
                existing.before,
                existing.after,
                _max_views(shift_volume(coarse[second], exp_shift)),
            )

    origin_pos = volumes[0].position_um
    calculated_composites = {
        vol.label: _max_views(
            shift_volume(vol_coarse, (-solution.stage_to_camera @ (vol.position_um - origin_pos)) / scale)
        )
        for vol, vol_coarse in zip(volumes, coarse, strict=True)
    }
    expected_composites = (
        {
            vol.label: _max_views(shift_volume(vol_coarse, (-expected_s2c @ (vol.position_um - origin_pos)) / scale))
            for vol, vol_coarse in zip(volumes, coarse, strict=True)
        }
        if expected_s2c is not None
        else {}
    )
    previews = {volume.label: binned.max(axis=0) for volume, binned in zip(volumes, coarse, strict=True)}
    return CameraCalibration(
        solution,
        pairs,
        previews,
        pictures,
        expected_composites,
        calculated_composites,
        keystone,
        coarse=tuple(coarse),
        coarse_scale=(float(scale[0]), float(scale[1]), float(scale[2])),
        sensor_shape_yx=inferred_sensor,
        sensor_offset_yx=sensor_offset_yx,
        strip_labels=tuple(volume.label for volume in volumes),
        strip_positions_um=tuple(volume.position_um.copy() for volume in volumes),
        timing_model=timing_model,
        scan_axis=scan_axis,
    )


OFFSET_CONVENTION = (
    "sample position (stage um) = strip start position + camera_to_stage @ (frame, sensor_row, sensor_column) "
    "+ offset_origin_um"
)


def warp_affine_3d(
    volume: np.ndarray,
    matrix: np.ndarray,
    offset: np.ndarray,
    output_shape: tuple[int, int, int],
    *,
    fill: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Trilinearly resample ``volume`` onto ``output_shape`` where ``src = matrix @ dst + offset``.

    Returns the resampled float32 array and a boolean mask of voxels whose source coordinate fell inside ``volume``.
    """
    src = volume.astype(np.float32, copy=False)
    fill_val = float(np.median(src)) if fill is None else float(fill)
    out = np.full(output_shape, fill_val, dtype=np.float32)
    valid_mask = np.zeros(output_shape, dtype=bool)
    sz, sy, sx = src.shape
    m = np.asarray(matrix, dtype=np.float32)
    b = np.asarray(offset, dtype=np.float32)
    oy = np.arange(output_shape[1], dtype=np.float32)[:, None]
    ox = np.arange(output_shape[2], dtype=np.float32)[None, :]
    z_base = m[0, 1] * oy + m[0, 2] * ox + b[0]
    y_base = m[1, 1] * oy + m[1, 2] * ox + b[1]
    x_base = m[2, 1] * oy + m[2, 2] * ox + b[2]

    for zi in range(output_shape[0]):
        zf = z_base + m[0, 0] * zi
        yf = y_base + m[1, 0] * zi
        xf = x_base + m[2, 0] * zi
        in_bounds = (zf >= 0) & (zf <= sz - 1) & (yf >= 0) & (yf <= sy - 1) & (xf >= 0) & (xf <= sx - 1)
        if not np.any(in_bounds):
            continue
        valid_mask[zi] = in_bounds
        zv, yv, xv = zf[in_bounds], yf[in_bounds], xf[in_bounds]
        z0 = np.minimum(zv.astype(np.int32), max(sz - 2, 0))
        y0 = np.minimum(yv.astype(np.int32), max(sy - 2, 0))
        x0 = np.minimum(xv.astype(np.int32), max(sx - 2, 0))
        z1 = np.minimum(z0 + 1, sz - 1)
        y1 = np.minimum(y0 + 1, sy - 1)
        x1 = np.minimum(x0 + 1, sx - 1)
        dz, dy, dx = zv - z0, yv - y0, xv - x0
        wz0, wy0, wx0 = 1.0 - dz, 1.0 - dy, 1.0 - dx
        out[zi][in_bounds] = (
            wz0 * wy0 * wx0 * src[z0, y0, x0]
            + wz0 * wy0 * dx * src[z0, y0, x1]
            + wz0 * dy * wx0 * src[z0, y1, x0]
            + wz0 * dy * dx * src[z0, y1, x1]
            + dz * wy0 * wx0 * src[z1, y0, x0]
            + dz * wy0 * dx * src[z1, y0, x1]
            + dz * dy * wx0 * src[z1, y1, x0]
            + dz * dy * dx * src[z1, y1, x1]
        )
    return out, valid_mask


def _acquired_camera_transform(cal: CameraCalibration) -> tuple[np.ndarray, np.ndarray]:
    """Effective acquired-volume ``(camera_to_stage, rolling_shutter_origin_um)`` including row readout skew."""
    m_acq = cal.solution.camera_to_stage.astype(np.float64).copy()
    c_rs = np.zeros(3, dtype=np.float64)
    timing = cal.timing_model
    if (
        timing is None
        or not timing.rolling_shutter_compensated
        or timing.line_time_s <= 0.0
        or timing.stage_speed_um_s is None
    ):
        return m_acq, c_rs
    scan_idx = STAGE_AXES.index(cal.scan_axis)
    sign = 1.0 if m_acq[scan_idx, 0] >= 0 else -1.0
    v_signed = sign * abs(timing.stage_speed_um_s)
    if timing.readout_order == "top_down":
        m_acq[scan_idx, 1] += v_signed * timing.line_time_s
    elif timing.readout_order == "bottom_up":
        m_acq[scan_idx, 1] -= v_signed * timing.line_time_s
        c_rs[scan_idx] = v_signed * max(0, cal.sensor_shape_yx[0] - 1) * timing.line_time_s
    else:
        c_rs[scan_idx] = v_signed * row_delay_s(
            cal.sensor_shape_yx[0] / 2.0,
            cal.sensor_shape_yx[0],
            timing.line_time_s,
            timing.readout_order,
        )
    return m_acq, c_rs


def _valid_crop(mask: np.ndarray, *, min_side: int = 16) -> tuple[slice, slice, slice]:
    """Tight bounding box of ``mask`` when every side is at least ``min_side``, else the full volume."""
    coords = np.argwhere(mask)
    if coords.size == 0:
        return (slice(None), slice(None), slice(None))
    low = coords.min(axis=0)
    high = coords.max(axis=0) + 1
    if np.any(high - low < min_side):
        return (slice(None), slice(None), slice(None))
    return (slice(int(low[0]), int(high[0])), slice(int(low[1]), int(high[1])), slice(int(low[2]), int(high[2])))


@dataclass(frozen=True)
class CameraPairOffset:
    """Measured 3D stage-space offset bringing ``camera`` into ``reference``'s coordinate frame."""

    reference: str
    camera: str
    offset_origin_um: np.ndarray
    offset_center_um: np.ndarray
    offset_scatter_um: np.ndarray
    offset_se_um: np.ndarray | None
    offset_center_reference_camera: np.ndarray
    strips: list[dict[str, Any]]
    pictures: PairPictures

    def as_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "camera": self.camera,
            "convention": OFFSET_CONVENTION,
            "offset_origin_um": self.offset_origin_um,
            "offset_center_um": self.offset_center_um,
            "offset_scatter_um": self.offset_scatter_um,
            "offset_se_um": self.offset_se_um,
            "offset_center_reference_camera": self.offset_center_reference_camera,
            "strips_used": len(self.strips),
            "strips": self.strips,
        }


def solve_camera_offset(
    reference_id: str,
    reference: CameraCalibration,
    camera_id: str,
    camera: CameraCalibration,
) -> CameraPairOffset:
    """Measure the 3D stage-space offset of ``camera`` relative to ``reference`` across shared strips.

    Each strip of ``camera`` is affinely warped into ``reference``'s coarse voxel grid using the two cameras'
    calibrated transforms (accounting for different pixel sizes, frame pitches, roll, ROI offsets, bin-centre
    shifts, and rolling-shutter skew) and registered in two phase-correlation passes.
    """
    ref_strips = {
        label: (vol, pos)
        for label, vol, pos in zip(reference.strip_labels, reference.coarse, reference.strip_positions_um, strict=True)
    }
    cam_strips = {
        label: (vol, pos)
        for label, vol, pos in zip(camera.strip_labels, camera.coarse, camera.strip_positions_um, strict=True)
    }
    shared_labels = [label for label in reference.strip_labels if label in cam_strips]
    if not shared_labels:
        raise ValueError(f"no shared binned strips between '{reference_id}' and '{camera_id}'")

    m_a_opt = reference.solution.camera_to_stage
    m_b_opt = camera.solution.camera_to_stage
    m_a, c_a = _acquired_camera_transform(reference)
    m_b, c_b = _acquired_camera_transform(camera)
    s_b = np.linalg.inv(m_b)

    scale_a = np.asarray(reference.coarse_scale, dtype=np.float64)
    scale_b = np.asarray(camera.coarse_scale, dtype=np.float64)
    p_a = (
        np.array([0.0, float(reference.sensor_offset_yx[0]), float(reference.sensor_offset_yx[1])])
        + (scale_a - 1.0) / 2.0
    )
    p_b = np.array([0.0, float(camera.sensor_offset_yx[0]), float(camera.sensor_offset_yx[1])]) + (scale_b - 1.0) / 2.0
    center_a = np.array([0.0, reference.sensor_shape_yx[0] / 2.0, reference.sensor_shape_yx[1] / 2.0])
    center_b = np.array([0.0, camera.sensor_shape_yx[0] / 2.0, camera.sensor_shape_yx[1] / 2.0])
    center_to_origin = m_a_opt @ center_a - m_b_opt @ center_b

    a_warp = np.diag(1.0 / scale_b) @ s_b @ m_a @ np.diag(scale_a)

    def warp_strip(
        vol_a: np.ndarray, pos_a: np.ndarray, vol_b: np.ndarray, pos_b: np.ndarray, off_origin: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        b_warp = (s_b @ (pos_a - pos_b + c_a - c_b + m_a @ p_a - off_origin) - p_b) / scale_b
        return warp_affine_3d(vol_b, a_warp, b_warp, vol_a.shape)

    strip_entries: list[dict[str, Any]] = []
    first_before: np.ndarray | None = None
    for label in shared_labels:
        vol_a, pos_a = ref_strips[label]
        vol_b, pos_b = cam_strips[label]
        warped_1, _ = warp_strip(vol_a, pos_a, vol_b, pos_b, center_to_origin)
        if first_before is None:
            first_before = warped_1
        smooth_1 = 2.0 if min(vol_a.shape) >= 64 else 1.0
        shift_1, peak = phase_correlation(vol_a, warped_1, smoothing=smooth_1)
        off_origin = center_to_origin - m_a @ (scale_a * shift_1)

        # Iterative re-warp refinement removes Hanning-window shortfall and edge truncation.
        for _ in range(4):
            warped, valid = warp_strip(vol_a, pos_a, vol_b, pos_b, off_origin)
            box = _valid_crop(valid)
            shift, peak = phase_correlation(vol_a[box], warped[box], smoothing=1.0)
            off_origin = off_origin - m_a @ (scale_a * shift)
            if np.all(np.abs(shift) < 0.02):
                break
        strip_entries.append(
            {
                "label": label,
                "offset_origin_um": off_origin,
                "offset_center_um": off_origin - center_to_origin,
                "peak": float(peak),
            }
        )

    origins = np.stack([entry["offset_origin_um"] for entry in strip_entries])
    centers = np.stack([entry["offset_center_um"] for entry in strip_entries])
    med_origin = np.median(origins, axis=0)
    med_center = np.median(centers, axis=0)
    scatter = 1.4826 * np.median(np.abs(centers - med_center), axis=0)
    se = np.std(centers, axis=0, ddof=1) / math.sqrt(len(centers)) if len(centers) >= 2 else None

    first_vol_a, first_pos_a = ref_strips[shared_labels[0]]
    first_vol_b, first_pos_b = cam_strips[shared_labels[0]]
    first_after, _ = warp_strip(first_vol_a, first_pos_a, first_vol_b, first_pos_b, med_origin)
    pictures = PairPictures(
        reference=_max_views(first_vol_a),
        before=_max_views(first_before if first_before is not None else first_after),
        after=_max_views(first_after),
    )
    return CameraPairOffset(
        reference=reference_id,
        camera=camera_id,
        offset_origin_um=med_origin,
        offset_center_um=med_center,
        offset_scatter_um=scatter,
        offset_se_um=se,
        offset_center_reference_camera=reference.solution.stage_to_camera @ med_center,
        strips=strip_entries,
        pictures=pictures,
    )


def as_json(value: Any) -> Any:
    """``value`` with numpy arrays and scalars as lists and numbers, and NaN as ``None``."""
    if isinstance(value, Mapping):
        return {key: as_json(item) for key, item in value.items()}
    if isinstance(value, np.ndarray | list | tuple):
        return [as_json(item) for item in (value.tolist() if isinstance(value, np.ndarray) else value)]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value
