"""Offsets between cameras, from one target that every camera sees.

Moving the stage moves every camera's picture alike, so a stage-to-camera calibration cannot say where one
camera looks relative to another. Here one strip of a target bright in every channel is fitted camera to
camera, by an affine map found from the pictures alone. With a stage-to-camera matrix for the reference
camera, the fit gives each camera's offset in stage space:

    sample position (stage um) = strip start position + camera_to_stage @ (frame, sensor row, sensor column) + offset

The reference camera's offset is zero. Sensor rows and columns count from the whole sensor's first pixel, so
an offset does not depend on the sensor region or binning a strip was stored with.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .stage_camera import Volume, bin_volumes, phase_correlation

# The eight ways one camera's rows and columns can lie on another's: (row from, column from), each as
# (source axis, sign) with axis 1 the reference's rows and 2 its columns.
_ARRANGEMENTS = {
    "rows, columns": ((1, 1), (2, 1)),
    "rows, columns reversed": ((1, 1), (2, -1)),
    "rows reversed, columns": ((1, -1), (2, 1)),
    "rows reversed, columns reversed": ((1, -1), (2, -1)),
    "columns, rows": ((2, 1), (1, 1)),
    "columns, rows reversed": ((2, 1), (1, -1)),
    "columns reversed, rows": ((2, -1), (1, 1)),
    "columns reversed, rows reversed": ((2, -1), (1, -1)),
}
# Blocks whose centres span less than this fraction of their largest spread cannot fix a full affine map.
_MIN_CENTRE_SPREAD = 0.05
# A block is matched only when the other camera's strip covers this fraction of it: a block it covers in
# part reads its shift short.
_MIN_BLOCK_COVER = 0.95


def affine(
    linear: np.ndarray | Sequence[float], translation: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0)
) -> np.ndarray:
    """The 4x4 map ``out = linear @ in + translation``; a sequence for ``linear`` is its diagonal."""
    out = np.eye(4)
    linear = np.asarray(linear, dtype=np.float64)
    out[:3, :3] = np.diag(linear) if linear.ndim == 1 else linear
    out[:3, 3] = translation
    return out


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map ``(..., 3)`` points through a 4x4 affine map."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def sensor_coordinates(binning_yx: tuple[int, int], region_offset_yx: tuple[int, int] = (0, 0)) -> np.ndarray:
    """The map from a stored voxel's index to (frame, sensor row, sensor column) at the voxel's centre."""
    scale = (1.0, float(binning_yx[0]), float(binning_yx[1]))
    centre = [0.0, *(offset + (factor - 1) / 2 for offset, factor in zip(region_offset_yx, binning_yx, strict=True))]
    return affine(scale, centre)


def sample(volume: Volume, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read ``volume`` at fractional ``(..., 3)`` indices by trilinear interpolation.

    Returns:
        The values, zero where a point's neighbours leave the volume, and which points lie inside.
    """
    shape = np.asarray(volume.shape[-3:])
    base = np.floor(points).astype(int)
    inside = np.all((base >= 0) & (base + 1 < shape), axis=-1)
    values = np.zeros(points.shape[:-1], dtype=np.float32)
    if not inside.any():
        return values, inside
    low, high = base[inside].min(axis=0), base[inside].max(axis=0) + 2
    box = volume[tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))].astype(np.float32)
    index, fraction = base[inside] - low, (points[inside] - base[inside]).astype(np.float32)
    total = np.zeros(len(index), dtype=np.float32)
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(corner, fraction, 1 - fraction), axis=1)
        total += weight * box[index[:, 0] + corner[0], index[:, 1] + corner[1], index[:, 2] + corner[2]]
    values[inside] = total
    return values, inside


def _grid(corner: np.ndarray | Sequence[int], shape: np.ndarray | Sequence[int]) -> np.ndarray:
    """The ``(*shape, 3)`` voxel indices of a block at ``corner``."""
    axes = [np.arange(low, low + size, dtype=np.float64) for low, size in zip(corner, shape, strict=True)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def _binned_coordinates(factors: Sequence[int]) -> np.ndarray:
    """The map from a binned voxel's index to the stored index at its centre."""
    return affine([float(f) for f in factors], [(f - 1) / 2 for f in factors])


@dataclass(frozen=True)
class CameraFit:
    """How one camera's stored strip lies on the reference camera's.

    ``to_moving`` is the 4x4 map from a reference stored voxel to the same point's stored voxel in the other
    camera, and ``to_reference`` its inverse. ``arrangement`` names how its rows and columns lie on the
    reference's. ``fitted`` is ``affine`` when the blocks fixed the whole map, or ``translation`` when they were
    too few or too close together and only the shift was fitted, the rest staying as the nominal voxel sizes
    give it. ``residual`` is the blocks' RMS misfit along each reference axis, in reference voxels, and
    ``peak`` the binned strips' correlation peak. ``overlay`` pictures the binned reference strip and the other
    camera's laid on it, as the brightest value along frames of each.
    """

    to_moving: np.ndarray
    to_reference: np.ndarray
    arrangement: str
    fitted: str
    blocks: int
    residual: np.ndarray
    peak: float
    overlay: tuple[np.ndarray, np.ndarray]


def _first_guesses(
    reference_shape: Sequence[int],
    moving_shape: Sequence[int],
    reference_step_um: Sequence[float],
    moving_step_um: Sequence[float],
) -> dict[str, np.ndarray]:
    """One reference-to-moving map per arrangement, from the nominal voxel sizes, with the strips' centres matched."""
    centre_r = (np.asarray(reference_shape[-3:]) - 1) / 2
    centre_m = (np.asarray(moving_shape[-3:]) - 1) / 2
    guesses = {}
    for name, arrangement in _ARRANGEMENTS.items():
        linear = np.zeros((3, 3))
        linear[0, 0] = reference_step_um[0] / moving_step_um[0]
        for moving_axis, (source, sign) in zip((1, 2), arrangement, strict=True):
            linear[moving_axis, source] = sign * reference_step_um[source] / moving_step_um[moving_axis]
        guesses[name] = affine(linear, centre_m - linear @ centre_r)
    return guesses


def _fit_affine(centres: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The least-squares 4x4 map taking ``centres`` to ``targets``."""
    design = np.hstack([centres, np.ones((len(centres), 1))])
    solved = np.linalg.lstsq(design, targets, rcond=None)[0]
    return affine(solved[:3].T, solved[3])


def _refine_on_blocks(
    reference: Volume,
    moving: Volume,
    to_moving: np.ndarray,
    coarse_r: np.ndarray,
    factors_r: Sequence[int],
    *,
    block_shape: tuple[int, int, int],
    max_blocks: int,
    passes: int,
    tolerance: float,
) -> tuple[np.ndarray, str, int, np.ndarray]:
    """Refit ``to_moving`` to full-resolution blocks of the reference strip until the blocks stop moving.

    Returns:
        The map, whether the whole ``affine`` map or only its ``translation`` was fitted, the number of blocks
        behind it, and their RMS misfit along each reference axis in reference voxels.
    """
    block = np.minimum(block_shape, reference.shape[-3:])
    corners = [np.array(index) * block for index in np.ndindex(*(np.asarray(reference.shape[-3:]) // block))]

    def structure(corner: np.ndarray) -> float:
        window = tuple(
            slice(c // f, max(c // f + 1, (c + s) // f)) for c, s, f in zip(corner, block, factors_r, strict=True)
        )
        return float(coarse_r[window].var())

    corners = sorted(corners, key=structure, reverse=True)[:max_blocks]
    fitted, used, residual = "translation", 0, np.full(3, np.nan)
    for _ in range(passes):
        centres, targets, moves = [], [], []
        for corner in corners:
            points = _grid(corner, block)
            values, inside = sample(moving, apply(to_moving, points))
            if inside.mean() < _MIN_BLOCK_COVER:
                continue
            values[~inside] = values[inside].mean()
            in_reference = tuple(slice(int(c), int(c + s)) for c, s in zip(corner, block, strict=True))
            shift, _ = phase_correlation(reference[in_reference], values)
            if np.any(np.abs(shift) > block / 4):
                continue
            centre = corner + (block - 1) / 2
            centres.append(centre)
            targets.append(apply(to_moving, centre + shift))
            moves.append(shift)
        if len(centres) < 1:
            break
        at, to, used = np.stack(centres), np.stack(targets), len(centres)
        spread = np.linalg.svd(at - at.mean(axis=0), compute_uv=False)
        if used >= 6 and spread[-1] > _MIN_CENTRE_SPREAD * spread[0]:
            fitted, to_moving = "affine", _fit_affine(at, to)
        else:
            fitted = "translation"
            to_moving = affine(to_moving[:3, :3], to_moving[:3, 3] + np.median(to - apply(to_moving, at), axis=0))
        # The misfit in reference voxels: what each block still asks for beyond the refitted map.
        misfit = (to - apply(to_moving, at)) @ np.linalg.inv(to_moving[:3, :3]).T
        residual = np.sqrt(np.mean(misfit**2, axis=0))
        if np.all(np.abs(np.stack(moves)) < tolerance):
            break
    return to_moving, fitted, used, residual


def fit_cameras(
    reference: Volume,
    moving: Volume,
    reference_step_um: Sequence[float],
    moving_step_um: Sequence[float],
    *,
    coarse_size: int = 96,
    block_shape: tuple[int, int, int] = (32, 128, 128),
    max_blocks: int = 24,
    passes: int = 5,
    tolerance: float = 0.02,
) -> CameraFit:
    """Fit the affine map between two cameras' strips of one target, from the pictures alone.

    The binned strips pick how the cameras' rows and columns lie on each other and the shift between them.
    Full-resolution blocks of the reference strip are then matched against the other camera's strip laid on
    them by the map so far, and the map refitted to the blocks, until the blocks stop moving.

    Args:
        reference: The reference camera's strip.
        moving: The other camera's strip of the same target.
        reference_step_um: Nominal size of a reference stored voxel along (frame, row, column), for the first guess.
        moving_step_um: The same for the other camera.
        coarse_size: Largest side of the binned strips, in voxels.
        block_shape: Shape of each full-resolution block, in reference voxels; clipped to the strip.
        max_blocks: Most blocks matched.
        passes: Most rounds of matching and refitting.
        tolerance: The rounds stop once no block moves by more than this many voxels.
    """
    (coarse_r,), factors_r = bin_volumes([reference], coarse_size=coarse_size)
    (coarse_m,), factors_m = bin_volumes([moving], coarse_size=coarse_size)
    binned_r, binned_m = _binned_coordinates(factors_r), _binned_coordinates(factors_m)
    grid = _grid((0, 0, 0), coarse_r.shape)

    def laid_on_reference(to_moving: np.ndarray) -> np.ndarray:
        """The binned moving strip on the binned reference grid, its mean where it holds nothing."""
        values, inside = sample(coarse_m, apply(np.linalg.inv(binned_m) @ to_moving @ binned_r, grid))
        values[~inside] = values[inside].mean() if inside.any() else 0.0
        return values

    def shifted(to_moving: np.ndarray, shift: np.ndarray) -> np.ndarray:
        # A point found `shift` further on is the point the map sends from there.
        return to_moving @ affine(np.ones(3), shift)

    best_peak, arrangement, to_moving = -math.inf, "", np.eye(4)
    for name, guess in _first_guesses(reference.shape, moving.shape, reference_step_um, moving_step_um).items():
        shift, peak = phase_correlation(coarse_r, laid_on_reference(guess))
        if peak > best_peak:
            best_peak, arrangement, to_moving = peak, name, shifted(guess, shift * factors_r)
    for _ in range(passes):
        shift, _ = phase_correlation(coarse_r, laid_on_reference(to_moving))
        to_moving = shifted(to_moving, shift * factors_r)
        if np.all(np.abs(shift) < tolerance):
            break

    to_moving, fitted, used, residual = _refine_on_blocks(
        reference,
        moving,
        to_moving,
        coarse_r,
        factors_r,
        block_shape=block_shape,
        max_blocks=max_blocks,
        passes=passes,
        tolerance=tolerance,
    )
    return CameraFit(
        to_moving=to_moving,
        to_reference=np.linalg.inv(to_moving),
        arrangement=arrangement,
        fitted=fitted,
        blocks=used,
        residual=residual,
        peak=best_peak,
        overlay=(coarse_r.max(axis=0), laid_on_reference(to_moving).max(axis=0)),
    )


def camera_offset(
    to_reference: np.ndarray,
    centre: np.ndarray,
    *,
    reference_start_um: np.ndarray,
    start_um: np.ndarray,
    reference_to_stage: np.ndarray,
    to_stage: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """A camera's offset in stage space, given the reference camera's stage-to-camera matrix.

    Args:
        to_reference: The 4x4 map from the camera's (frame, sensor row, sensor column) to the reference camera's.
        centre: The middle of the camera's strip in its own coordinates, where the offset is made exact.
        reference_start_um: The reference camera's strip start position, along (x, y, z).
        start_um: The camera's strip start position.
        reference_to_stage: The reference camera's ``camera_to_stage`` matrix.
        to_stage: The camera's own ``camera_to_stage`` matrix, or ``None`` to take it from the reference's
            through the fit.

    Returns:
        The offset (um), and the matrix by which the camera's own ``camera_to_stage`` differs from the one the
        fit gives it (um per frame or sensor pixel); ``None`` when ``to_stage`` is not given.
    """
    through_fit = reference_to_stage @ to_reference[:3, :3]
    seen_by_reference = reference_start_um + reference_to_stage @ apply(to_reference, centre)
    offset = seen_by_reference - start_um - (through_fit if to_stage is None else to_stage) @ centre
    return offset, None if to_stage is None else to_stage - through_fit
