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


def calibration_strips(*, x: float, y: float, z: float, volume_um: float, shift_um: float) -> dict[str, ScanStrip]:
    """Plan the calibration's X strips around the target at ``(x, y, z)``, by label, in acquisition order.

    The first strip is centred on the target. One strip is shifted by ``shift_um`` along each stage axis,
    each from that first strip, and the last repeats the first so drift over the calibration is measured.
    """
    if not 0 < shift_um < volume_um:
        raise ValueError(f"shift ({shift_um:g} um) must be positive and smaller than the volume ({volume_um:g} um)")
    start = x - volume_um / 2

    def strip(dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> ScanStrip:
        return ScanStrip(y=y + dy, z=z + dz, x_start=start + dx, x_end=start + dx + volume_um)

    strips = (strip(), strip(dy=shift_um), strip(dz=shift_um), strip(dx=shift_um), strip())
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
class Registration:
    """How far one volume's content is shifted from another's, in stored voxels along (frame, row, column).

    ``scatter`` is the spread of the full-resolution blocks' answers about their median, and ``blocks`` how
    many agreed; with no blocks the shift is the binned volumes' estimate alone and ``scatter`` is NaN.
    ``peak`` is the binned volumes' correlation peak, in units of the correlation surface's spread.
    """

    shift: np.ndarray
    scatter: np.ndarray
    blocks: int
    peak: float


def register_volumes(
    a: Volume,
    b: Volume,
    coarse_a: np.ndarray,
    coarse_b: np.ndarray,
    factors: Sequence[int],
    *,
    block_shape: tuple[int, int, int] = (64, 256, 256),
    max_blocks: int = 12,
    max_residual: float = 4.0,
) -> Registration:
    """Find how far ``b``'s content is shifted from ``a``'s.

    The binned volumes are correlated whole and then over their overlap for a first estimate, which
    full-resolution blocks from the most structured parts of the overlap then refine.

    Args:
        a: The reference volume.
        b: The volume holding the same target, moved.
        coarse_a: ``a`` as `bin_volumes` binned it.
        coarse_b: ``b`` binned with it.
        factors: The bin factor along each axis.
        block_shape: Shape of each full-resolution block; clipped to the overlap.
        max_blocks: Most blocks correlated.
        max_residual: A block whose answer differs from the first estimate by more than this many binned
            voxels on any axis has locked on to something else and is dropped.
    """
    scale = np.asarray(factors)
    coarse_shift, peak = phase_correlation(coarse_a, coarse_b)
    low, high = _overlap(coarse_a.shape, coarse_b.shape, coarse_shift)
    if np.all(high - low >= 8):
        settled = _converged_shift(coarse_a, coarse_b, low, high - low, coarse_shift)
        coarse_shift = coarse_shift if settled is None else settled
    first = coarse_shift * scale

    low, high = _overlap(a.shape[-3:], b.shape[-3:], first)
    block = np.minimum(block_shape, high - low)
    estimates: list[np.ndarray] = []
    if np.all(block >= 8):
        corners = [low + np.array(index) * block for index in np.ndindex(*((high - low) // block))]

        def structure(corner: np.ndarray) -> float:
            window = tuple(
                slice(c // f, max(c // f + 1, (c + s) // f)) for c, s, f in zip(corner, block, factors, strict=True)
            )
            return float(coarse_a[window].var())

        block_correlator = _Correlator(tuple(int(size) for size in block))
        for corner in sorted(corners, key=structure, reverse=True)[:max_blocks]:
            found = _converged_shift(a, b, corner, block, first, correlator=block_correlator)
            if found is not None and np.all(np.abs(found - first) <= max_residual * scale):
                estimates.append(found)
    if not estimates:
        return Registration(first, np.full(3, np.nan), 0, peak)
    stack = np.stack(estimates)
    shift = np.median(stack, axis=0)
    return Registration(shift, 1.4826 * np.median(np.abs(stack - shift), axis=0), len(estimates), peak)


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
class Solution:
    """One camera's matrices and how well each registered pair fits them.

    ``camera_to_stage`` has a column per camera axis (frame, sensor row, sensor column) giving the stage-space
    step in um, along (x, y, z), of one step on that axis; ``stage_to_camera`` is its inverse. The residuals
    are each pair's measured image shift less the shift the matrices predict, in camera units and in um.
    """

    camera_to_stage: np.ndarray
    stage_to_camera: np.ndarray
    residual_camera: np.ndarray
    residual_um: np.ndarray


def solve(stage_shifts_um: np.ndarray, camera_shifts: np.ndarray) -> Solution:
    """Solve for the matrices from pairs of volumes.

    Args:
        stage_shifts_um: ``(pairs, 3)`` second volume's start position less the first's, along (x, y, z).
        camera_shifts: ``(pairs, 3)`` how far the second volume's content is shifted from the first's, along
            (frame, sensor row, sensor column).

    Raises:
        ValueError: The stage shifts do not span all three axes, or the images did not shift with them.
    """
    spread = np.linalg.svd(stage_shifts_um, compute_uv=False)
    if spread.size < 3 or spread[-1] < _MIN_SHIFT_SPREAD * spread[0]:
        raise ValueError("the stage shifts do not span all three stage axes")
    # A point fixed in the sample satisfies start + camera_to_stage @ q = constant in every volume, so the
    # image moves by -stage_to_camera @ (stage shift). The registration errors are in the image shifts.
    moved_per_um = np.linalg.lstsq(stage_shifts_um, camera_shifts, rcond=None)[0].T
    stage_to_camera = -moved_per_um
    moved = np.linalg.svd(moved_per_um, compute_uv=False)
    if moved[-1] < _MIN_SHIFT_SPREAD * moved[0] or moved[0] == 0:
        raise ValueError("the images did not shift with the stage along all three axes; is the target in view?")
    camera_to_stage = np.linalg.inv(stage_to_camera)
    residual = camera_shifts - stage_shifts_um @ moved_per_um.T
    return Solution(camera_to_stage, stage_to_camera, residual, residual @ camera_to_stage.T)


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
    follows = {}
    for index, name in enumerate(CAMERA_AXES):
        axis = int(np.argmax(np.abs(units[:, index])))
        follows[name] = {"stage_axis": STAGE_AXES[axis], "sign": 1 if units[axis, index] > 0 else -1}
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


def calibrate_camera(
    volumes: Sequence[CameraVolume],
    *,
    coarse_size: int = 160,
    on_pair: Callable[[str, str, PairPictures], None] | None = None,
    expected_matrix: Callable[[np.ndarray], np.ndarray | None] | None = None,
    **blocks: Any,
) -> CameraCalibration:
    """Register every pair of ``volumes`` and solve for the camera's matrices.

    Args:
        volumes: The camera's strips, in acquisition order.
        coarse_size: Largest side of the binned strips, in voxels.
        on_pair: Called with each pair's labels and pictures as soon as the pair is registered.
        expected_matrix: Optional callback returning the theoretical ``camera_to_stage`` matrix for
            rendering expected-vs-calculated overlap pictures.
        **blocks: Block settings passed to `register_volumes`.
    """
    if len({volume.binning for volume in volumes}) != 1:
        raise ValueError("the strips were stored with different binning")
    binning = np.asarray(volumes[0].binning)
    coarse, factors = bin_volumes([volume.frames for volume in volumes], coarse_size=coarse_size)
    scale = binning * np.asarray(factors)
    pictures: dict[tuple[str, str], PairPictures] = {}

    def registered(first: int, second: int) -> dict[str, Any]:
        a, b = volumes[first], volumes[second]
        found = register_volumes(a.frames, b.frames, coarse[first], coarse[second], factors, **blocks)
        pictures[a.label, b.label] = pair_pictures(coarse[first], coarse[second], found.shift / factors)
        if on_pair is not None:
            on_pair(a.label, b.label, pictures[a.label, b.label])
        return {
            "a": a.label,
            "b": b.label,
            "stage_shift_um": b.position_um - a.position_um,
            "camera_shift": found.shift * binning,
            "scatter": found.scatter * binning,
            "blocks": found.blocks,
            "peak": found.peak,
        }

    order = [(first, second) for first in range(len(volumes)) for second in range(first + 1, len(volumes))]
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        pairs = list(pool.map(lambda pair: registered(*pair), order))
    pictures = {(pair["a"], pair["b"]): pictures[pair["a"], pair["b"]] for pair in pairs}
    solution = solve(
        np.stack([pair["stage_shift_um"] for pair in pairs]), np.stack([pair["camera_shift"] for pair in pairs])
    )
    for pair, residual, residual_um in zip(pairs, solution.residual_camera, solution.residual_um, strict=True):
        pair["residual_camera"], pair["residual_um"] = residual, residual_um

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
    return CameraCalibration(solution, pairs, previews, pictures, expected_composites, calculated_composites)


def as_json(value: Any) -> Any:
    """``value`` with numpy arrays and scalars as lists and numbers, and NaN as ``None``."""
    if isinstance(value, Mapping):
        return {key: as_json(item) for key, item in value.items()}
    if isinstance(value, np.ndarray | list | tuple):
        return [as_json(item) for item in (value.tolist() if isinstance(value, np.ndarray) else value)]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value
