"""Resample free-running camera frames onto stage planes.

A free-run pass stores S1: one image per camera frame (z = delivered frame index), plus time-tags on
one clock for every stage TTL and every frame's exposure start and end. TTL k starts plane k, the
interval ``[ttl_s[k], ttl_s[k + 1])``. This module builds C1, one image per plane:

- `time_model` maps a time to Z', the fractional plane coordinate, with TTL k at Z' = k. Between
  TTLs it follows the encoder trace when one covers the pass, and otherwise assumes constant speed;
  `plane_coordinate` evaluates it.
- `row_delays` and `row_light_intervals` give each sensor row's light interval from the frame's
  exposure start and end, the delay to light collection, the line time, and the readout order.
- `camera_frame_mapping` and `stage_frame_mapping` place each pixel in C1 through one 4 x 4 matrix.
  The camera frame keeps camera slices at each plane's centre (S1's shear stays in the metadata);
  the stage frame makes each plane a slab perpendicular to the motion, so the sheet's tilt spreads
  one frame's pixels over many planes. Overlap weights split a pixel along the motion and 2-tap
  interpolation across it, so each pixel touches at most 8 voxels per plane piece.
- `PlaneAccumulator` accumulates frames into C1 as a weighted mean, with a coverage table
  (planes x S1 rows, fraction of each plane's interval the row observed). Voxels no light reached
  get `cval`, never a division by zero.
- `resample_dataset` streams an S1 OME-Zarr dataset into a C1 dataset with bounded memory.
"""

import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
from cloudpathlib import S3Path
from numba import njit, prange
from numpy.typing import ArrayLike
from vxlib.vector import UIVec3D, UVec3D, Vec3D

from ome_zarr_writer.array import ArrayWriter
from ome_zarr_writer.array.ts import TSArrayReader
from ome_zarr_writer.dataset import DownscaleType, OmeZarrDataset, ScaleLevel
from ome_zarr_writer.deskew import l0_physical_matrix, shear_xz_from_angle, two_tap
from ome_zarr_writer.sizing import MIN_SLOTS
from ome_zarr_writer.storage import Local, S3Store, Storage
from ome_zarr_writer.writer import OMEZarrWriter, WriterConfig, WriterSettings, _as_ome_zarr

if TYPE_CHECKING:
    from ome_zarr_writer.resample_gpu import CudaPlaneAccumulator

log = logging.getLogger(__name__)

type ReadoutOrder = Literal["top_down", "bottom_up", "center_out"]
type OutputFrame = Literal["stage", "camera"]
READOUT_ORDERS: tuple[ReadoutOrder, ...] = ("top_down", "bottom_up", "center_out")

_READ_SLAB_Z = 32
_EXTENT_TOLERANCE = 1e-9


def _check_ttl(ttl_s: ArrayLike) -> np.ndarray:
    ttl = np.ascontiguousarray(ttl_s, dtype=np.float64)
    if ttl.ndim != 1 or ttl.size < 2:
        raise ValueError(f"ttl_s needs at least two TTL times, got shape {ttl.shape}")
    if not np.all(np.isfinite(ttl)) or not np.all(np.diff(ttl) > 0.0):
        raise ValueError("ttl_s must be finite and strictly increasing")
    return ttl


@dataclass(frozen=True)
class TimeModel:
    """Z' as a function of time: piecewise linear through `knots`, with TTL k at Z' = k exactly.

    `knots` is `(2, n)`: times (strictly increasing) and their Z' (non-decreasing), starting at TTL 0
    and ending at the last TTL. Times outside the record extrapolate the first or last TTL interval's
    mean speed. `name` records which model built the knots.
    """

    ttl_s: np.ndarray
    knots: np.ndarray
    name: Literal["ttl_piecewise_linear", "encoder_trace"]

    @property
    def n_planes(self) -> int:
        return self.ttl_s.size - 1


def time_model(
    ttl_s: ArrayLike,
    encoder_t_s: ArrayLike | None = None,
    encoder_position: ArrayLike | None = None,
    *,
    direction: Literal[1, -1] = 1,
) -> TimeModel:
    """Build the time model for TTLs `ttl_s`, refined by an encoder trace when one covers them.

    The trace (`encoder_t_s`, `encoder_position`) may hold every sample or only the samples where the
    position changed. Within each TTL interval, Z' follows the fraction of that interval's travel the
    encoder had covered, so a stall or surge inside one plane moves rows to where the stage really
    was. Travel is taken from the running peak along `direction`, so dither and settling never move
    Z' backwards. Without a trace that spans every TTL, Z' is linear in time between TTLs.
    """
    ttl = _check_ttl(ttl_s)
    linear = TimeModel(ttl, np.stack([ttl, np.arange(ttl.size, dtype=np.float64)]), "ttl_piecewise_linear")
    if encoder_t_s is None or encoder_position is None:
        return linear
    enc_t = np.asarray(encoder_t_s, dtype=np.float64)
    enc_p = np.asarray(encoder_position, dtype=np.float64)
    if enc_t.ndim != 1 or enc_t.shape != enc_p.shape or enc_t.size < 2 or enc_t[0] > ttl[0] or enc_t[-1] < ttl[-1]:
        return linear
    if not (np.all(np.isfinite(enc_t)) and np.all(np.isfinite(enc_p)) and np.all(np.diff(enc_t) > 0)):
        return linear
    along = np.maximum.accumulate(direction * enc_p)
    # The time each new position was first reached; linear between them is the motion's best estimate.
    first = np.flatnonzero(np.r_[True, np.diff(along) > 0])
    reach_t, reach_p = enc_t[first], along[first]
    at_ttl = np.interp(ttl, reach_t, reach_p)
    travel = np.diff(at_ttl)
    if np.any(travel <= 0):
        return linear
    inside = (reach_t > ttl[0]) & (reach_t < ttl[-1])
    inner_t = reach_t[inside]
    k = np.searchsorted(ttl, inner_t, side="right") - 1
    inner_z = k + (reach_p[inside] - at_ttl[k]) / travel[k]
    inner_z = np.clip(inner_z, k, k + 1)
    keep = ~np.isin(inner_t, ttl)
    times = np.concatenate([ttl, inner_t[keep]])
    zs = np.concatenate([np.arange(ttl.size, dtype=np.float64), inner_z[keep]])
    order = np.argsort(times, kind="stable")
    knots = np.ascontiguousarray(np.stack([times[order], np.maximum.accumulate(zs[order])]))
    return TimeModel(ttl, knots, "encoder_trace")


def _as_model(ttl_or_model: "ArrayLike | TimeModel") -> TimeModel:
    return ttl_or_model if isinstance(ttl_or_model, TimeModel) else time_model(ttl_or_model)


_MIN_PLANE_OVERLAP = 1e-5  # ignore zero-measure float rounding slivers on exact plane boundaries


@njit(cache=True, inline="always")
def _n_planes(knots: np.ndarray) -> int:
    return round(knots[1, knots.shape[1] - 1])


@njit(cache=True, inline="always")
def _end_spans(knots: np.ndarray) -> tuple[float, float]:
    """Durations of the first and last TTL intervals, which set the speed outside the record."""
    times, zs = knots[0], knots[1]
    n = times.shape[0]
    j1 = np.searchsorted(zs, 1.0, side="left")
    jl = np.searchsorted(zs, zs[n - 1] - 1.0, side="left")
    return times[j1] - times[0], times[n - 1] - times[jl]


@njit(cache=True, inline="always")
def _plane_coordinate(t: float, knots: np.ndarray) -> float:
    times, zs = knots[0], knots[1]
    n = times.shape[0]
    if t < times[0]:
        first, _ = _end_spans(knots)
        return (t - times[0]) / first
    if t >= times[n - 1]:
        _, last = _end_spans(knots)
        return zs[n - 1] + (t - times[n - 1]) / last
    i = np.searchsorted(times, t, side="right") - 1
    return zs[i] + (t - times[i]) / (times[i + 1] - times[i]) * (zs[i + 1] - zs[i])


@njit(cache=True, inline="always")
def _plane_time(
    z: float,
    knots: np.ndarray,
    n_planes: float,
    t_first: float,
    t_last: float,
    first_span: float,
    last_span: float,
) -> float:
    if z <= 0.0:
        return t_first + z * first_span
    if z >= n_planes:
        return t_last + (z - n_planes) * last_span
    times, zs = knots[0], knots[1]
    i = np.searchsorted(zs, z, side="right") - 1
    if i < 0:
        i = 0
    elif i >= times.shape[0] - 1:
        i = times.shape[0] - 2
    dz = zs[i + 1] - zs[i]
    if dz <= 0.0:
        return times[i]
    return times[i] + (z - zs[i]) / dz * (times[i + 1] - times[i])


@njit(cache=True)
def _plane_coordinates(t: np.ndarray, knots: np.ndarray) -> np.ndarray:
    out = np.empty(t.shape[0])
    for i in range(t.shape[0]):
        out[i] = _plane_coordinate(t[i], knots)
    return out


def plane_coordinate(t: ArrayLike, ttl_s: "ArrayLike | TimeModel") -> np.ndarray:
    """Z' at times `t` under a time model, or under linear-between-TTLs timing for TTL times `ttl_s`.

    Linear timing gives `k + (t - ttl_s[k]) / (ttl_s[k + 1] - ttl_s[k])` for
    `ttl_s[k] <= t < ttl_s[k + 1]`. Times before the first or after the last TTL extrapolate the first or
    last interval's speed. NaN times give NaN.
    """
    model = _as_model(ttl_s)
    times = np.asarray(t, dtype=np.float64)
    return _plane_coordinates(times.ravel(), model.knots).reshape(times.shape)


def row_delays(n_rows: int, line_time_s: float, readout_order: ReadoutOrder) -> np.ndarray:
    """Delay of each sensor row's exposure after row 0 of the readout, in seconds.

    `center_out` reads the two middle rows first and moves outward, both halves together.
    """
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")
    if not (math.isfinite(line_time_s) and line_time_s >= 0.0):
        raise ValueError(f"line_time_s must be finite and non-negative, got {line_time_s}")
    rows = np.arange(n_rows, dtype=np.float64)
    match readout_order:
        case "top_down":
            index = rows
        case "bottom_up":
            index = (n_rows - 1) - rows
        case "center_out":
            index = np.floor(np.abs(rows - (n_rows - 1) / 2.0))
        case _:
            raise ValueError(f"Unknown readout order {readout_order!r}")
    return index * line_time_s


def row_light_intervals(
    frame_start_s: float, frame_end_s: float, row_delay_s: np.ndarray, delta_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's light interval `[start + delta + delay, end + delta + delay]` for one frame.

    `frame_start_s` and `frame_end_s` are the frame's exposure edges, `delta_s` the delay from those
    edges to light collection, and `row_delay_s` the per-row delays from `row_delays`.
    """
    shift = row_delay_s + delta_s
    return frame_start_s + shift, frame_end_s + shift


def _int_bounds(dtype: np.dtype) -> tuple[bool, float, float]:
    """Return ``(rint, lo_val, hi_val)`` for clamping rounded integer outputs."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return True, float(info.min), float(info.max)
    return False, -math.inf, math.inf


@njit(cache=True)
def _accumulate_coverage(coverage: np.ndarray, t0: np.ndarray, t1: np.ndarray, ttl: np.ndarray) -> None:
    n_planes = ttl.shape[0] - 1
    for r in range(t0.shape[0]):
        if not (t1[r] > t0[r]):
            continue
        k = max(np.searchsorted(ttl, t0[r], side="right") - 1, 0)
        while k < n_planes and ttl[k] < t1[r]:
            overlap = min(t1[r], ttl[k + 1]) - max(t0[r], ttl[k])
            if overlap > 0.0:
                coverage[k, r] += overlap / (ttl[k + 1] - ttl[k])
            k += 1


_NO_KEYSTONE = np.zeros(10, dtype=np.float64)


@dataclass(frozen=True)
class KeystoneSpec:
    """Quadratic sensor-plane keystone displacement model in whole-sensor pixels.

    Matches ``vxl.instrument.stage_camera.KeystoneModel``:
        ``u = (r - center_r) / scale_r``, ``v = (c - center_c) / scale_c``
        ``r' = r + row_coeffs[0]*u^2 + row_coeffs[1]*u*v + row_coeffs[2]*v^2``
        ``c' = c + col_coeffs[0]*u^2 + col_coeffs[1]*u*v + col_coeffs[2]*v^2``
    """

    center_yx_px: tuple[float, float]
    scale_yx_px: tuple[float, float]
    row_coeffs_px: tuple[float, float, float]
    col_coeffs_px: tuple[float, float, float]

    def to_stored_coeffs(
        self,
        roi_offset_yx: tuple[int, int] = (0, 0),
        binning_yx: tuple[int, int] = (1, 1),
    ) -> np.ndarray:
        """Pack into the 10-float stored-pixel quadratic vector ``[ay, by, ax, bx, dr0..2, dc0..2]``."""
        r_off, c_off = roi_offset_yx
        b_r, b_c = max(1, int(binning_yx[0])), max(1, int(binning_yx[1]))
        cr, cc = self.center_yx_px
        sr, sc = max(abs(self.scale_yx_px[0]), 1.0), max(abs(self.scale_yx_px[1]), 1.0)
        ay = b_r / sr
        by = (r_off + 0.5 * (b_r - 1) - cr) / sr
        ax = b_c / sc
        bx = (c_off + 0.5 * (b_c - 1) - cc) / sc
        return np.array(
            [
                ay,
                by,
                ax,
                bx,
                self.row_coeffs_px[0] / b_r,
                self.row_coeffs_px[1] / b_r,
                self.row_coeffs_px[2] / b_r,
                self.col_coeffs_px[0] / b_c,
                self.col_coeffs_px[1] / b_c,
                self.col_coeffs_px[2] / b_c,
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class CalibratedGeometry:
    """Calibrated stage-to-camera optics, ROI placement, inter-camera offset, and optional keystone.

    ``sensor_to_stage`` is ``(3, 2)`` giving stage ``(x, y, z)`` um per whole-sensor ``(row, column)``.
    ``stage_start_um`` is the stage ``(x, y, z)`` position at TTL 0 (um).
    """

    sensor_to_stage: np.ndarray
    scan_axis: Literal["x", "y", "z"]
    stage_start_um: np.ndarray
    binning_yx: tuple[int, int] = (1, 1)
    roi_offset_yx: tuple[int, int] = (0, 0)
    offset_origin_um: np.ndarray | None = None
    keystone: KeystoneSpec | None = None

    def p0_stage_um(self) -> np.ndarray:
        """Physical stage `(x, y, z)` position (um) of stored pixel `(0, 0)` at TTL 0."""
        b_r, b_c = max(1, int(self.binning_yx[0])), max(1, int(self.binning_yx[1]))
        r_off, c_off = self.roi_offset_yx
        p0_sensor = np.array([r_off + 0.5 * (b_r - 1), c_off + 0.5 * (b_c - 1)], dtype=np.float64)
        offset_um = (
            np.zeros(3, dtype=np.float64)
            if self.offset_origin_um is None
            else np.asarray(self.offset_origin_um, dtype=np.float64)
        )
        return (
            np.asarray(self.stage_start_um, dtype=np.float64) + offset_um + np.asarray(self.sensor_to_stage) @ p0_sensor
        )

    def low_scan_origin_um(self, n_planes: int, plane_spacing: float, scan_direction: Literal[1, -1]) -> float:
        """Low-end stage coordinate along `scan_axis` for stored pixel `(0, 0)` across a forward or reverse sweep."""
        z_ttl0 = float(self.p0_stage_um()[("x", "y", "z").index(self.scan_axis)])
        return z_ttl0 if scan_direction == 1 else z_ttl0 - n_planes * plane_spacing


@dataclass(frozen=True)
class OutputMapping:
    """Where S1 pixels land in C1, for one output frame.

    `matrix` (4 x 4) maps a pixel `(row, column, Z', 1)` to `(a, u, v, 1)`: `a` is its position
    along the motion in planes (plane k holds `a` in `[k, k + 1)`), and `(u, v)` its fractional
    C1 row and column. `a` must have unit slope in Z'. `(u, v)` are evaluated with Z' measured from
    the receiving plane's centre, so a camera-frame plane keeps the layout of a frame exposed at
    that centre; in the stage frame they do not depend on Z' at all.

    When `keystone` (shape `(10,)`) is supplied, stored coordinates `(row, column)` are first mapped
    through the quadratic sensor-plane displacement `(row', column')` before multiplying by `matrix`.
    Because both `(u, v)` and `a - Z'` remain linear functions of `(row', column')`, `skew` is unchanged.

    C1 plane 0 is plane `first_plane` along the motion; `out_shape` is C1's (planes, rows, columns).
    """

    frame: OutputFrame
    matrix: np.ndarray
    in_shape: tuple[int, int]
    out_shape: tuple[int, int, int]
    first_plane: int
    keystone: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.matrix.shape != (4, 4) or self.matrix[0, 2] != 1.0:
            raise ValueError("matrix must be 4 x 4 with unit slope of a in Z'")
        if (self.matrix[0, :2] != 0.0).any() and (self.matrix[1:3, 2] != 0.0).any():
            raise ValueError("C1 rows and columns may depend on Z' only when a depends on Z' alone")
        if self.keystone is not None and self.keystone.shape != (10,):
            raise ValueError(f"keystone must have shape (10,), got {self.keystone.shape}")

    @property
    def skew(self) -> np.ndarray:
        """`(g_u, g_v, g_0)` with `a - Z' = g_u * u + g_v * v + g_0` for the pixel landing at `(u, v)`."""
        along = self.matrix[0, :2]
        if not along.any():
            return np.zeros(3)
        lateral = self.matrix[1:3, :2]
        g = np.linalg.solve(lateral.T, along)
        return np.array([g[0], g[1], self.matrix[0, 3] - g @ self.matrix[1:3, 3]])


def camera_frame_mapping(
    in_shape: tuple[int, int],
    n_planes: int,
    *,
    pixel_size_yx: tuple[float, float],
    shear_xz: float,
    shear_yz: float,
    plane_spacing: float,
) -> OutputMapping:
    """C1 planes are camera frames placed at each plane's centre, keeping the S1 shear in metadata.

    A pixel exposed off the plane's centre moves sideways by the shear over that distance, with 2-tap
    interpolation; at the centre it stays where the camera put it.
    """
    py, px = pixel_size_yx
    matrix = np.eye(4)
    matrix[0] = [0.0, 0.0, 1.0, 0.0]
    matrix[1] = [1.0, 0.0, shear_yz * plane_spacing / py, 0.0]
    matrix[2] = [0.0, 1.0, shear_xz * plane_spacing / px, 0.0]
    height, width = in_shape
    return OutputMapping("camera", matrix, in_shape, (n_planes, height, width), first_plane=0)


class NoStageFrameError(ValueError):
    """The sheet lies along the motion, so nothing moves out of it and no stage frame can be built."""


@dataclass(frozen=True)
class StageBasis:
    """Orthonormal stage-frame axes in the camera basis (sensor column, sensor row, sheet normal)."""

    motion: np.ndarray
    lateral: np.ndarray
    depth: np.ndarray


def stage_basis(shear_xz: float, shear_yz: float) -> StageBasis:
    """Stage axes for a sheet that `shear_xz`, `shear_yz` shear per unit of travel.

    Travel moves the sample by `shear_xz` along the sensor columns and `shear_yz` along the rows per
    unit of distance (`shear_xz = cos(angle)` for a sheet at `angle` to the motion), and the rest out
    of the sheet. `lateral` is the axis orthogonal to the motion nearest the sensor rows, and `depth`
    completes the set so that (depth, lateral, motion), C1's (x, y, z), is right-handed; it points
    along increasing sensor columns.

    Raises:
        NoStageFrameError: if the shear leaves no motion out of the sheet.
    """
    in_sheet = shear_xz**2 + shear_yz**2
    if not in_sheet < 1.0:
        raise NoStageFrameError(f"Shear ({shear_xz}, {shear_yz}) leaves no motion out of the sheet")
    motion = np.array([shear_xz, shear_yz, math.sqrt(1.0 - in_sheet)])
    row = np.array([0.0, 1.0, 0.0])
    lateral = row - shear_yz * motion
    lateral /= np.linalg.norm(lateral)
    depth = np.cross(lateral, motion)
    return StageBasis(motion=motion, lateral=lateral, depth=depth)


def stage_frame_mapping(
    in_shape: tuple[int, int],
    n_planes: int,
    *,
    pixel_size_yx: tuple[float, float],
    shear_xz: float,
    shear_yz: float,
    plane_spacing: float,
    voxel_size_yx: tuple[float, float] | None = None,
) -> tuple[OutputMapping, tuple[float, float], tuple[float, float]]:
    """C1 planes are slabs one plane spacing thick, perpendicular to the motion.

    A pixel at row Y, column X and travel Z' * `plane_spacing` sees the sample point
    `P = (X * px + shear_xz * s, Y * py + shear_yz * s, n * s)` in the camera basis, the convention
    of the S1 shear affine. Its stage coordinates are P along the `stage_basis` axes; along the
    motion that is Z' plus an offset proportional to the pixel's distance along the tilted sheet.

    Returns:
        The mapping, the position of C1 voxel row 0 and column 0 along the lateral and depth axes
        relative to S1 pixel (0, 0) at TTL 0 (micrometres), and the C1 `(row, column)` voxel size.
        `voxel_size_yx` defaults to the camera's own sampling along each stage axis.
    """
    py, px = pixel_size_yx
    basis = stage_basis(shear_xz, shear_yz)
    # Micrometres per sensor row and column along each stage axis.
    per_row = py * np.array([basis.motion[1], basis.lateral[1], basis.depth[1]])
    per_col = px * np.array([basis.motion[0], basis.lateral[0], basis.depth[0]])
    if voxel_size_yx is None:
        voxel_size_yx = (abs(per_row[1]), abs(per_col[2]))
    du, dv = voxel_size_yx
    if not (du > 0.0 and dv > 0.0):
        raise ValueError(f"voxel_size_yx must be positive, got {voxel_size_yx}")
    height, width = in_shape
    corners = np.array([[y, x] for y in (0, height - 1) for x in (0, width - 1)], dtype=np.float64)
    along = corners @ np.array([per_row[0], per_col[0]]) / plane_spacing
    u = corners @ np.array([per_row[1], per_col[1]]) / du
    v = corners @ np.array([per_row[2], per_col[2]]) / dv
    matrix = np.eye(4)
    matrix[0] = [per_row[0] / plane_spacing, per_col[0] / plane_spacing, 1.0, 0.0]
    matrix[1] = [per_row[1] / du, per_col[1] / du, 0.0, -u.min()]
    matrix[2] = [per_row[2] / dv, per_col[2] / dv, 0.0, -v.min()]
    # Round-off must not add a plane, row or column when an extent is a whole number of voxels.
    first = math.floor(along.min() + _EXTENT_TOLERANCE)
    out_planes = math.ceil(n_planes + along.max() - _EXTENT_TOLERANCE) - first
    out_rows = math.ceil(u.max() - u.min() - _EXTENT_TOLERANCE) + 1
    out_cols = math.ceil(v.max() - v.min() - _EXTENT_TOLERANCE) + 1
    mapping = OutputMapping("stage", matrix, in_shape, (out_planes, out_rows, out_cols), first_plane=first)
    return mapping, (float(u.min() * du), float(v.min() * dv)), (float(du), float(dv))


def _apply_keystone_stored(y: np.ndarray, x: np.ndarray, ks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uk = ks[0] * y + ks[1]
    vk = ks[2] * x + ks[3]
    uk2, ukvk, vk2 = uk * uk, uk * vk, vk * vk
    return y + ks[4] * uk2 + ks[5] * ukvk + ks[6] * vk2, x + ks[7] * uk2 + ks[8] * ukvk + ks[9] * vk2


def calibrated_stage_frame_mapping(
    in_shape: tuple[int, int],
    n_planes: int,
    calibration: CalibratedGeometry,
    *,
    scan_direction: Literal[1, -1] = 1,
    plane_spacing: float,
    voxel_size_yx: tuple[float, float] | None = None,
) -> tuple[OutputMapping, Vec3D, UVec3D, tuple[str, str, str]]:
    """Build an orthogonal stage-frame mapping directly from a calibrated ``sensor_to_stage`` matrix.

    Places every pixel at its calibrated stage ``(x, y, z)`` position — removing sheet tilt, sheet yaw,
    row-column shear, inter-camera roll, and (when provided) quadratic sensor-plane keystone — while setting
    the OME-Zarr origin to the true physical stage coordinates (including ROI offset and ``offset_origin_um``).

    Returns:
        ``(mapping, origin, voxel_size, stage_axes)`` where ``stage_axes`` names the stage axes along C1
        ``(plane, row, column)`` (e.g. ``("x", "z", "y")``).
    """
    stage_axes = ("x", "y", "z")
    scan_idx = stage_axes.index(calibration.scan_axis)
    b_r, b_c = max(1, int(calibration.binning_yx[0])), max(1, int(calibration.binning_yx[1]))
    a_mat = np.asarray(calibration.sensor_to_stage, dtype=np.float64)
    if a_mat.shape != (3, 2):
        raise ValueError(f"sensor_to_stage must have shape (3, 2), got {a_mat.shape}")
    b_mat = a_mat * np.array([[float(b_r), float(b_c)]], dtype=np.float64)

    other = [idx for idx in range(3) if idx != scan_idx]
    u_idx = other[0] if abs(b_mat[other[0], 0]) >= abs(b_mat[other[1], 0]) else other[1]
    v_idx = other[1] if u_idx == other[0] else other[0]
    lateral_det = b_mat[u_idx, 0] * b_mat[v_idx, 1] - b_mat[u_idx, 1] * b_mat[v_idx, 0]
    if abs(lateral_det) < 1e-12:
        raise NoStageFrameError("Calibrated sensor_to_stage does not span two axes orthogonal to the scan")

    if voxel_size_yx is None:
        du = math.hypot(float(b_mat[u_idx, 0]), float(b_mat[u_idx, 1]))
        dv = math.hypot(float(b_mat[v_idx, 0]), float(b_mat[v_idx, 1]))
    else:
        du, dv = voxel_size_yx
    if not (du > 0.0 and dv > 0.0):
        raise ValueError(f"voxel_size_yx must be positive, got {(du, dv)}")

    ks = (
        calibration.keystone.to_stored_coeffs(calibration.roi_offset_yx, (b_r, b_c))
        if calibration.keystone is not None
        else None
    )
    height, width = in_shape
    # Sample across the whole field (not only corners) so quadratic keystone curvature never clips at edges.
    ys = np.linspace(0.0, float(max(height - 1, 0)), 9)
    xs = np.linspace(0.0, float(max(width - 1, 0)), 9)
    yg, xg = np.meshgrid(ys, xs, indexing="ij")
    yp, xp = _apply_keystone_stored(yg, xg, ks) if ks is not None else (yg, xg)

    sign = float(scan_direction)
    along = sign * (b_mat[scan_idx, 0] * yp + b_mat[scan_idx, 1] * xp) / plane_spacing
    u_raw = (b_mat[u_idx, 0] * yp + b_mat[u_idx, 1] * xp) / du
    v_raw = (b_mat[v_idx, 0] * yp + b_mat[v_idx, 1] * xp) / dv
    u_min, u_max = float(u_raw.min()), float(u_raw.max())
    v_min, v_max = float(v_raw.min()), float(v_raw.max())

    matrix = np.eye(4, dtype=np.float64)
    matrix[0] = [sign * b_mat[scan_idx, 0] / plane_spacing, sign * b_mat[scan_idx, 1] / plane_spacing, 1.0, 0.0]
    matrix[1] = [b_mat[u_idx, 0] / du, b_mat[u_idx, 1] / du, 0.0, -u_min]
    matrix[2] = [b_mat[v_idx, 0] / dv, b_mat[v_idx, 1] / dv, 0.0, -v_min]
    first = math.floor(float(along.min()) + _EXTENT_TOLERANCE)
    out_planes = math.ceil(n_planes + float(along.max()) - _EXTENT_TOLERANCE) - first
    out_rows = math.ceil(u_max - u_min - _EXTENT_TOLERANCE) + 1
    out_cols = math.ceil(v_max - v_min - _EXTENT_TOLERANCE) + 1

    p0_stage = calibration.p0_stage_um()
    low_z = calibration.low_scan_origin_um(n_planes, plane_spacing, scan_direction)
    origin = Vec3D(
        z=float(low_z + (first + 0.5) * plane_spacing),
        y=float(p0_stage[u_idx] + u_min * du),
        x=float(p0_stage[v_idx] + v_min * dv),
    )
    mapping = OutputMapping("stage", matrix, in_shape, (out_planes, out_rows, out_cols), first_plane=first, keystone=ks)
    return (
        mapping,
        origin,
        UVec3D(z=plane_spacing, y=float(du), x=float(dv)),
        (
            stage_axes[scan_idx],
            stage_axes[u_idx],
            stage_axes[v_idx],
        ),
    )


@njit(cache=True, inline="always")
def _skew_shift(g0: float, g1: float, g2: float, u: int, v: int) -> int:
    return math.floor(g0 * u + g1 * v + g2)


# The splat kernel gives each band of C1 rows to one thread, so no two threads add to the same voxel;
# a sensor row whose taps straddle a band edge is visited by both bands, each keeping its own taps.
# Per-pixel work is written out in the kernel rather than in helpers taking arrays: numba's per-call
# overhead on array arguments costs several times the arithmetic.


@njit(cache=True, inline="always")
def _warp_keystone(yf: float, xf: float, ks: np.ndarray) -> tuple[float, float]:
    uk = ks[0] * yf + ks[1]
    vk = ks[2] * xf + ks[3]
    uk2 = uk * uk
    ukvk = uk * vk
    vk2 = vk * vk
    return yf + ks[4] * uk2 + ks[5] * ukvk + ks[6] * vk2, xf + ks[7] * uk2 + ks[8] * ukvk + ks[9] * vk2


@njit(cache=True, parallel=True)
def _splat_pixels(  # noqa: C901
    frame: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    z0_arr: np.ndarray,
    z1_arr: np.ndarray,
    knots: np.ndarray,
    first_span: float,
    last_span: float,
    m: np.ndarray,
    g: np.ndarray,
    total: np.ndarray,
    weight: np.ndarray,
    bands: np.ndarray,
    row_u_lo: np.ndarray,
    row_u_hi: np.ndarray,
    uniform_rows: bool,
    ks: np.ndarray,
    has_keystone: bool,
) -> None:
    """Splat one frame into the slot accumulator, hoisting per-row work when offsets are row-uniform."""
    height, width = frame.shape
    n_slots, out_h, out_w = total.shape
    n_knots = knots.shape[1]
    t_first = knots[0, 0]
    t_last = knots[0, n_knots - 1]
    n_planes_f = float(_n_planes(knots))
    zs_all = knots[1]
    g0, g1, g2 = g[0], g[1], g[2]
    slot_shift = _skew_shift(g0, g1, g2, 0, 0)
    for b in prange(bands.shape[0] - 1):
        u_lo = bands[b]
        u_hi = bands[b + 1]
        for y in range(height):
            if row_u_hi[y] < u_lo or row_u_lo[y] >= u_hi or not (t1[y] > t0[y]):
                continue
            z0 = z0_arr[y]
            z1 = z1_arr[y]
            lo_z = max(z0, 0.0)
            hi_z = min(z1, n_planes_f)
            if hi_z <= lo_z:
                continue
            j_lo = max(0, np.searchsorted(zs_all, lo_z, side="right") - 1)
            j_hi = min(n_knots, max(j_lo + 2, np.searchsorted(zs_all, hi_z, side="left") + 1))
            rk = knots[:, j_lo:j_hi]
            inv_duration = 1.0 / (t1[y] - t0[y])
            if uniform_rows:
                offset = m[0, 0] * y + m[0, 3]
                k = math.floor(lo_z + offset)
                while k < hi_z + offset:
                    lo = max(lo_z, k - offset)
                    hi = min(hi_z, k + 1 - offset)
                    if hi - lo > _MIN_PLANE_OVERLAP:
                        t_lo = (
                            t0[y]
                            if lo == z0
                            else _plane_time(lo, rk, n_planes_f, t_first, t_last, first_span, last_span)
                        )
                        t_hi = (
                            t1[y]
                            if hi == z1
                            else _plane_time(hi, rk, n_planes_f, t_first, t_last, first_span, last_span)
                        )
                        w = (t_hi - t_lo) * inv_duration
                        d = 0.5 * (lo + hi) + offset - (k + 0.5)
                        iu, wu0, wu1 = two_tap(m[1, 0] * y + m[1, 2] * d + m[1, 3])
                        iv, wv0, wv1 = two_tap(m[2, 0] * y + m[2, 2] * d + m[2, 3])
                        slot = (k - slot_shift) % n_slots
                        for du in range(2):
                            uu = iu + du
                            wu = (wu0 if du == 0 else wu1) * w
                            if wu <= 0.0 or uu < u_lo or uu >= u_hi or uu < 0 or uu >= out_h:
                                continue
                            for dv in range(2):
                                shift = iv + dv
                                wv = wu * (wv0 if dv == 0 else wv1)
                                if wv <= 0.0:
                                    continue
                                for x in range(max(0, -shift), min(width, out_w - shift)):
                                    total[slot, uu, x + shift] += wv * frame[y, x]
                                    weight[slot, uu, x + shift] += wv
                    k += 1
                continue
            for x in range(width):
                yf, xf = _warp_keystone(float(y), float(x), ks) if has_keystone else (float(y), float(x))
                offset = m[0, 0] * yf + m[0, 1] * xf + m[0, 3]
                k = math.floor(lo_z + offset)
                while k < hi_z + offset:
                    lo = max(lo_z, k - offset)
                    hi = min(hi_z, k + 1 - offset)
                    if hi - lo > _MIN_PLANE_OVERLAP:
                        t_lo = (
                            t0[y]
                            if lo == z0
                            else _plane_time(lo, rk, n_planes_f, t_first, t_last, first_span, last_span)
                        )
                        t_hi = (
                            t1[y]
                            if hi == z1
                            else _plane_time(hi, rk, n_planes_f, t_first, t_last, first_span, last_span)
                        )
                        w = (t_hi - t_lo) * inv_duration
                        d = 0.5 * (lo + hi) + offset - (k + 0.5)
                        iu, wu0, wu1 = two_tap(m[1, 0] * yf + m[1, 1] * xf + m[1, 2] * d + m[1, 3])
                        iv, wv0, wv1 = two_tap(m[2, 0] * yf + m[2, 1] * xf + m[2, 2] * d + m[2, 3])
                        for du in range(2):
                            uu = iu + du
                            wu = (wu0 if du == 0 else wu1) * w
                            if wu <= 0.0 or uu < u_lo or uu >= u_hi or uu < 0 or uu >= out_h:
                                continue
                            for dv in range(2):
                                vv = iv + dv
                                wv = wu * (wv0 if dv == 0 else wv1)
                                if wv <= 0.0 or vv < 0 or vv >= out_w:
                                    continue
                                slot = (k - _skew_shift(g0, g1, g2, uu, vv)) % n_slots
                                total[slot, uu, vv] += wv * frame[y, x]
                                weight[slot, uu, vv] += wv
                    k += 1


@njit(cache=True, parallel=True)
def _close_slot(
    total: np.ndarray,
    weight: np.ndarray,
    j: int,
    g: np.ndarray,
    first_plane: int,
    out: np.ndarray,
    n_out: int,
    cval: float,
    rint: bool,
    lo_val: float,
    hi_val: float,
) -> None:
    # Slot j holds, at C1 voxel (u, v), plane j + shift(u, v); write its weighted mean there and clear it.
    n_slots, out_h, out_w = total.shape
    ring = out.shape[0]
    slot = j % n_slots
    g0, g1, g2 = g[0], g[1], g[2]
    for u in prange(out_h):
        for v in range(out_w):
            p = j + _skew_shift(g0, g1, g2, u, v) - first_plane
            if 0 <= p < n_out:
                w = weight[slot, u, v]
                value = total[slot, u, v] / w if w > 0.0 else cval
                if rint:
                    value = np.rint(value)
                    if value < lo_val:
                        value = lo_val
                    elif value > hi_val:
                        value = hi_val
                out[p % ring, u, v] = value
            total[slot, u, v] = 0.0
            weight[slot, u, v] = 0.0


class PlaneAccumulator:
    """Weighted-mean accumulation of S1 frames into C1 planes with bounded memory.

    Light is summed (weight x value, and weight) in a ring of slots that follows the sheet: slot j
    holds, at C1 voxel (u, v), plane `j + shift(u, v)`, where the shift is the pixel's offset along
    the motion rounded down. One exposure therefore touches only a few slots even when, in the stage
    frame, a frame's pixels spread over hundreds of planes. A slot is divided out once no later
    frame can reach it, into a ring of finished planes held in the output dtype; a plane leaves that
    ring once all of its voxels are final. Voxels no light reached get `cval`.

    Call `add` for each frame in time order, with `close_before` between frames and `close_all` at
    the end; both yield finished C1 planes in order (views, valid until the next call).
    """

    def __init__(
        self,
        ttl_s: "ArrayLike | TimeModel",
        mapping: OutputMapping,
        *,
        light_range: tuple[np.ndarray, np.ndarray],
        dtype: np.dtype | type = np.float32,
        cval: float = 0.0,
    ) -> None:
        """
        Args:
            ttl_s: The time model, or TTL times defining the planes with linear timing between them.
            mapping: where pixels land in C1.
            light_range: Z' of each frame's first and last light, in the order frames will be added;
                these size the slot ring.
            dtype: C1 data type; integer types are rounded to nearest.
            cval: value for voxels no light reached.
        """
        model = _as_model(ttl_s)
        self._ttl, self._knots = model.ttl_s, model.knots
        self._first_span, self._last_span = _end_spans(self._knots)
        self.mapping = mapping
        self.n_planes = model.n_planes
        self._m = np.ascontiguousarray(mapping.matrix, dtype=np.float64)
        self._g = mapping.skew
        n_out, out_h, out_w = mapping.out_shape
        g0, g1, g2 = (float(c) for c in self._g)
        corners = [_skew_shift(g0, g1, g2, u, v) for u in (0, out_h - 1) for v in (0, out_w - 1)]
        self._shift_min, self._shift_max = min(corners), max(corners)
        # A tap lands up to one voxel from the pixel in u and v, and flooring adds one more plane.
        self._margin = math.ceil(abs(self._g[0]) + abs(self._g[1])) + 2
        self.n_slots = self._slot_capacity(*light_range)
        self._total = np.zeros((self.n_slots, out_h, out_w), dtype=np.float32)
        self._weight = np.zeros((self.n_slots, out_h, out_w), dtype=np.float32)
        self._out = np.empty((self._shift_max - self._shift_min + 1, out_h, out_w), dtype=dtype)
        self._rint, self._lo_val, self._hi_val = _int_bounds(self._out.dtype)
        self.coverage = np.zeros((self.n_planes, mapping.in_shape[0]))
        self._cval = float(cval)
        # Start low enough that a frame's earliest possible slot is still open.
        self._next_slot = min(mapping.first_plane - self._shift_max, -self._margin)
        self._last_slot = mapping.first_plane + n_out - 1 - self._shift_min
        self._bands = np.linspace(0, out_h, min(out_h, 64) + 1).astype(np.int64)
        self._has_keystone = mapping.keystone is not None
        self._ks = (
            np.ascontiguousarray(mapping.keystone, dtype=np.float64) if mapping.keystone is not None else _NO_KEYSTONE
        )
        self._row_u = self._row_extents()
        m = self._m
        # A row's pieces, C1 row and column shift are then the same for all its pixels (camera frame).
        self._uniform_rows = bool(
            not self._has_keystone
            and m[0, 1] == 0.0
            and m[1, 1] == 0.0
            and m[2, 1] == 1.0
            and self._g[0] == 0.0
            and self._g[1] == 0.0
        )

    @property
    def open_planes(self) -> int:
        """Finished planes held at once in the output dtype."""
        return self._out.shape[0]

    def _slot_range(self, z_first: np.ndarray, z_last: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        first = np.floor(np.clip(z_first, 0, self.n_planes)) - self._margin
        last = np.ceil(np.clip(z_last, 0, self.n_planes)) + self._margin
        return first, last

    def _slot_capacity(self, z_first: np.ndarray, z_last: np.ndarray) -> int:
        if z_first.size == 0:
            return 1
        first, last = self._slot_range(z_first, z_last)
        still_open = np.minimum.accumulate(first[::-1])[::-1]
        return int(np.max(np.maximum.accumulate(last) - still_open)) + 1

    def _row_extents(self) -> tuple[np.ndarray, np.ndarray]:
        """C1 rows each sensor row can reach, over its columns and centred Z' in [-0.5, 0.5]."""
        height, width = self.mapping.in_shape
        m = self._m
        y = np.arange(height, dtype=np.float64)[:, None]
        if self._has_keystone:
            xs = np.linspace(0.0, float(max(width - 1, 0)), 9)[None, :]
            yp, xp = _apply_keystone_stored(y, xs, self._ks)
            u_base = m[1, 0] * yp + m[1, 1] * xp + m[1, 3]
            d_pad = 0.5 * abs(m[1, 2]) + 1.0
            return (
                np.floor(u_base.min(axis=1) - d_pad).astype(np.int64),
                np.floor(u_base.max(axis=1) + d_pad).astype(np.int64) + 1,
            )
        corners = np.array([[x, d] for x in (0.0, width - 1.0) for d in (-0.5, 0.5)])
        u = m[1, 0] * y + m[1, 1] * corners[:, 0] + m[1, 2] * corners[:, 1] + m[1, 3]
        return np.floor(u.min(axis=1)).astype(np.int64), np.floor(u.max(axis=1)).astype(np.int64) + 1

    def add(self, frame: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> None:
        """Accumulate one frame whose row r collected light over `[t0[r], t1[r]]`."""
        if frame.shape != self.mapping.in_shape or t0.shape != (frame.shape[0],) or t1.shape != t0.shape:
            raise ValueError(f"frame {frame.shape} and row times {t0.shape}, {t1.shape} do not match the mapping")
        z0 = _plane_coordinates(t0, self._knots)
        z1 = _plane_coordinates(t1, self._knots)
        # 0-d arrays, as `_slot_range` takes and the error message formats.
        first, last = self._slot_range(np.array(float(np.min(z0))), np.array(float(np.max(z1))))
        if first < self._next_slot or last >= self._next_slot + self.n_slots:
            raise ValueError(
                f"Frame reaches slots {first:.0f}..{last:.0f}, outside the open slots "
                f"{self._next_slot}..{self._next_slot + self.n_slots - 1}; frames must arrive in time order"
            )
        row_u_lo, row_u_hi = self._row_u
        _splat_pixels(
            frame, t0, t1, z0, z1, self._knots, self._first_span, self._last_span,
            self._m, self._g, self._total, self._weight, self._bands, row_u_lo, row_u_hi, self._uniform_rows,
            self._ks, self._has_keystone,
        )  # fmt: skip
        _accumulate_coverage(self.coverage, t0, t1, self._ttl)

    def close_before(self, z_next: float) -> Iterator[np.ndarray]:
        """Close what no frame with light at Z' >= `z_next` can reach; yield finished planes in order."""
        if math.isfinite(z_next):
            first, _ = self._slot_range(np.array(z_next), np.array(z_next))
            through = min(int(first) - 1, self._last_slot)
        else:
            through = self._last_slot
        n_out = self.mapping.out_shape[0]
        while self._next_slot <= through:
            j = self._next_slot
            _close_slot(
                self._total,
                self._weight,
                j,
                self._g,
                self.mapping.first_plane,
                self._out,
                n_out,
                self._cval,
                self._rint,
                self._lo_val,
                self._hi_val,
            )
            self._next_slot += 1
            # Plane j + shift_min has now received its last voxel.
            plane = j + self._shift_min - self.mapping.first_plane
            if 0 <= plane < n_out:
                yield self._out[plane % self._out.shape[0]]

    def close_all(self) -> Iterator[np.ndarray]:
        """Close every remaining slot and yield the remaining planes in order."""
        return self.close_before(math.inf)


@dataclass(frozen=True)
class FrameTiming:
    """Time-tags for the S1 frames of one camera, on the TTL clock.

    `frame_start_s[i]` and `frame_end_s[i]` are S1 frame i's exposure edges (NaN when untimed);
    `delta_s` delays them to light collection, and `line_time_s` with `readout_order` gives each
    row's further delay.
    """

    frame_start_s: np.ndarray
    frame_end_s: np.ndarray
    delta_s: float = 0.0
    line_time_s: float = 0.0
    readout_order: ReadoutOrder = "top_down"

    def __post_init__(self) -> None:
        if self.frame_start_s.shape != self.frame_end_s.shape or self.frame_start_s.ndim != 1:
            raise ValueError("frame_start_s and frame_end_s must be matching 1D arrays")
        if not math.isfinite(self.delta_s):
            raise ValueError(f"delta_s must be finite, got {self.delta_s}")

    def timed(self) -> np.ndarray:
        """Indices of frames with a usable exposure, failing if their starts go backwards."""
        start, end = self.frame_start_s, self.frame_end_s
        timed = np.flatnonzero(np.isfinite(start) & np.isfinite(end) & (end > start))
        if np.any(np.diff(start[timed]) <= 0.0):
            raise ValueError("Timed frame starts must be strictly increasing")
        return timed

    def light_range(self, n_rows: int, ttl_s: "ArrayLike | TimeModel") -> tuple[np.ndarray, np.ndarray]:
        """Z' of each timed frame's first and last light, for `PlaneAccumulator`."""
        delays = row_delays(n_rows, self.line_time_s, self.readout_order)
        timed = self.timed()
        first = self.frame_start_s[timed] + self.delta_s + delays.min()
        last = self.frame_end_s[timed] + self.delta_s + delays.max()
        return plane_coordinate(first, ttl_s), plane_coordinate(last, ttl_s)


class FrameResampler:
    """Streams one camera's S1 frames into C1 planes, skipping frames without a usable time.

    `planes` takes `(S1 index, image)` pairs for the timed frames in order (others are ignored) and
    yields each finished C1 plane in order; copy a plane before asking for the next. A plane a
    skipped or dropped frame would have reached averages the frames that arrived.
    """

    def __init__(
        self,
        ttl_s: "ArrayLike | TimeModel",
        timing: FrameTiming,
        mapping: OutputMapping,
        *,
        dtype: np.dtype | type = np.float32,
        cval: float = 0.0,
        use_gpu: bool = False,
    ) -> None:
        self._model = _as_model(ttl_s)
        self._timing = timing
        self.timed = timing.timed()
        self._delays = row_delays(mapping.in_shape[0], timing.line_time_s, timing.readout_order)
        z_first, z_last = timing.light_range(mapping.in_shape[0], self._model)
        # The earliest light any later frame collects bounds what may close before each frame.
        self._z_next = np.minimum.accumulate(z_first[::-1])[::-1]
        self.accumulator: PlaneAccumulator | CudaPlaneAccumulator
        if use_gpu:
            self.accumulator = self._init_gpu_or_cpu(mapping, z_first, z_last, dtype=dtype, cval=cval)
        else:
            self.accumulator = PlaneAccumulator(
                self._model, mapping, light_range=(z_first, z_last), dtype=dtype, cval=cval
            )

    def _init_gpu_or_cpu(
        self,
        mapping: OutputMapping,
        z_first: np.ndarray,
        z_last: np.ndarray,
        *,
        dtype: np.dtype | type,
        cval: float,
    ) -> "PlaneAccumulator | CudaPlaneAccumulator":
        from ome_zarr_writer.pyramid_gpu import get_free_gpu_bytes  # noqa: PLC0415
        from ome_zarr_writer.resample_gpu import CudaPlaneAccumulator  # noqa: PLC0415

        try:
            g0, g1, g2 = (float(c) for c in mapping.skew)
            _, out_h, out_w = mapping.out_shape
            corners = [_skew_shift(g0, g1, g2, u, v) for u in (0, out_h - 1) for v in (0, out_w - 1)]
            margin = math.ceil(abs(g0) + abs(g1)) + 2
            if z_first.size == 0:
                slot_cap = 1
            else:
                first_s = np.floor(np.clip(z_first, 0.0, self._model.n_planes)) - margin
                last_s = np.ceil(np.clip(z_last, 0.0, self._model.n_planes)) + margin
                still_open = np.minimum.accumulate(first_s[::-1])[::-1]
                slot_cap = max(1, int(np.max(np.maximum.accumulate(last_s) - still_open)) + 1)
            ring_cap = max(8, max(corners) - min(corners) + 4)
            est_bytes = (
                slot_cap * out_h * out_w * 8  # total + weight (float32 x 2)
                + ring_cap * out_h * out_w * np.dtype(dtype).itemsize
            )
            free_bytes = get_free_gpu_bytes()
            if free_bytes > 0 and est_bytes > 0.85 * free_bytes:
                log.warning(
                    "GPU resample buffer estimate (%.2f GiB) exceeds 85%% of free VRAM (%.2f GiB); using CPU",
                    est_bytes / (1024**3),
                    free_bytes / (1024**3),
                )
                return PlaneAccumulator(self._model, mapping, light_range=(z_first, z_last), dtype=dtype, cval=cval)
            return CudaPlaneAccumulator(
                self._model.knots,
                mapping.matrix,
                mapping.in_shape,
                mapping.out_shape,
                first_plane=mapping.first_plane,
                dtype=dtype,
                cval=cval,
                light_range=(z_first, z_last),
                ttl_s=self._model.ttl_s,
                keystone=mapping.keystone,
            )
        except Exception as exc:
            log.warning("Failed to initialize GPU resampler (%s); falling back to CPU", exc)
            return PlaneAccumulator(self._model, mapping, light_range=(z_first, z_last), dtype=dtype, cval=cval)

    @property
    def frames_skipped(self) -> tuple[int, ...]:
        """S1 indices of frames without a usable time."""
        every = np.arange(self._timing.frame_start_s.size)
        return tuple(int(i) for i in np.setdiff1d(every, self.timed))

    @property
    def coverage(self) -> np.ndarray:
        """Planes x S1 rows: the fraction of each plane's TTL interval the row observed."""
        return np.minimum(self.accumulator.coverage, 1.0)

    def planes(self, frames: Iterable[tuple[int, np.ndarray]]) -> Iterator[np.ndarray]:
        timed = set(self.timed.tolist())
        order = 0
        try:
            for index, frame in frames:
                if index not in timed:
                    continue
                if index != self.timed[order]:
                    raise ValueError(f"Expected S1 frame {self.timed[order]} next, got {index}")
                yield from self.accumulator.close_before(self._z_next[order])
                t0, t1 = row_light_intervals(
                    float(self._timing.frame_start_s[index]),
                    float(self._timing.frame_end_s[index]),
                    self._delays,
                    self._timing.delta_s,
                )
                self.accumulator.add(frame, t0, t1)
                order += 1
            if order != self.timed.size:
                raise ValueError(f"Got {order} of {self.timed.size} timed frames")
            yield from self.accumulator.close_all()
        finally:
            release = getattr(self.accumulator, "release_device_buffers", None)
            if release is not None:
                release()


# How `resample_dataset` fills a C1 voxel, in the words a record of its output uses. Change it with the
# code it names: the splat kernels split a pixel's light along the motion by the time spent in each plane
# (`_pieces`) and between the two nearest voxels across it (`two_tap`), and `_close_slot` divides what
# reached a voxel by its weight.
RESAMPLING_METHOD: Mapping[str, str] = MappingProxyType(
    {"weights": "time_overlap", "lateral": "2-tap", "reduction": "weighted_mean"}
)


type ProjectionAxis = Literal["z", "y", "x"]

# The C1 array axes (0 plane, 1 row, 2 column) that a projection's rows and columns follow.
_PROJECTION_AXES: Mapping[ProjectionAxis, tuple[int, int]] = MappingProxyType({"z": (1, 2), "x": (1, 0), "y": (2, 0)})


@dataclass(frozen=True)
class Projection:
    """A 2D picture of C1, stored as its own dataset: the mean of C1 along `dropped_axis`.

    `pixel_to_um` (3 x 3) maps a pixel `(row, column, 1)` to a position `(z, y, x)` in C1's physical
    frame: the average position of the C1 voxels the pixel was averaged from. Every voxel along
    `dropped_axis` has the same weight in the mean, so that is the midpoint of the run of voxels. In a
    sheared C1 the run is tilted, and the midpoint follows the tilt. The picture's own stored transform
    keeps C1's origin and has no shear, so it does not say this; `pixel_to_um` does. For a reverse pass
    (see `resample_dataset`) the positions are where the voxels really were, not where C1's stored
    transform puts them.

    `averaged_um` is the length of that run along `(z, y, x)`: the thickness averaged along
    `dropped_axis` and, in a sheared C1, how far the run spreads across the picture.

    `resampled_to_um` is the pixel size the mean was then resampled to, or `None` for C1's own pixels.
    """

    target: Path | S3Path
    dropped_axis: ProjectionAxis
    pixel_to_um: np.ndarray
    averaged_um: tuple[float, float, float]
    resampled_to_um: float | None = None


def _shear_matrix(grid: WriterConfig) -> np.ndarray:
    shear = np.eye(3)
    shear[1, 0], shear[2, 0] = grid.shear_yz, grid.shear_xz
    return shear


def stored_positions(grid: WriterConfig) -> np.ndarray:
    """The 3 x 4 matrix taking a voxel index `(plane, row, column, 1)` to the `(z, y, x)` `grid`'s transform gives."""
    voxel, origin = grid.voxel_size, grid.origin
    start = (0.0, 0.0, 0.0) if origin is None else (origin.z, origin.y, origin.x)
    return _shear_matrix(grid) @ np.column_stack([np.diag([voxel.z, voxel.y, voxel.x]), start])


def _reverse_pass_positions(grid: WriterConfig, *, source_z: float, n_planes: int, plane_spacing: float) -> np.ndarray:
    """As `stored_positions`, but where C1's voxels really were in a reverse pass (see `resample_dataset`).

    C1's transform puts TTL 0 at the source's z origin `source_z` and counts z up in the order the planes
    were acquired. The pass started `n_planes * plane_spacing` beyond that origin and came down to it, so a
    plane's true z is its stored z mirrored about the middle of that window.

    For a reverse pass (`scan_direction == -1`), `resample_dataset` negates `shear_xz`/`shear_yz` before
    resampling so the stage-frame C1 is already straightened (`grid.shear_* == 0`). For a camera-frame C1,
    `grid.shear_*` is negated relative to the source stage coordinates, so applying `-grid.shear_*` to the
    mirrored true z recovers the physical `(y, x)` positions.
    """
    voxel, origin = grid.voxel_size, grid.origin
    oz, oy, ox = (0.0, 0.0, 0.0) if origin is None else (origin.z, origin.y, origin.x)
    unsheared = np.array(
        [
            [-voxel.z, 0.0, 0.0, 2.0 * source_z + n_planes * plane_spacing - oz],
            [0.0, voxel.y, 0.0, oy],
            [0.0, 0.0, voxel.x, ox],
        ]
    )
    shear = np.eye(3)
    shear[1, 0], shear[2, 0] = -grid.shear_yz, -grid.shear_xz
    return shear @ unsheared


def projection_map(
    dropped_axis: ProjectionAxis, grid: WriterConfig, positions: np.ndarray | None = None
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """`Projection.pixel_to_um` and `Projection.averaged_um` for the mean of `grid` along `dropped_axis`.

    `positions` (3 x 4, as from `stored_positions`) says where each voxel is when that is not where
    `grid`'s own transform puts it.
    """
    shape = grid.volume_shape
    # A voxel's index (plane, row, column) sits at `start + step @ index`.
    placed = stored_positions(grid) if positions is None else positions
    step, start = placed[:, :3], placed[:, 3]
    dropped = "zyx".index(dropped_axis)
    rows, columns = _PROJECTION_AXES[dropped_axis]
    n_averaged = (shape.z, shape.y, shape.x)[dropped]
    midpoint = start + step[:, dropped] * (n_averaged - 1) / 2
    run = np.abs(step[:, dropped]) * n_averaged
    return np.column_stack([step[:, rows], step[:, columns], midpoint]), (float(run[0]), float(run[1]), float(run[2]))


@dataclass(frozen=True)
class ResampleResult:
    """What `resample_dataset` wrote and which frames it used.

    C1 was written through `mapping`, onto the grid `config`. `frame_matrices` holds
    `OutputMapping.matrix` for each output frame under the geometry used, whichever frame was written;
    a frame that cannot express the geometry has `None`. `image_2d` and `overview` are the 2D pictures
    of C1 that were asked for.
    """

    target: Path | S3Path
    mapping: OutputMapping
    frame_matrices: Mapping[OutputFrame, np.ndarray | None]
    config: WriterConfig
    coverage: np.ndarray
    frames_used: int
    frames_skipped: tuple[int, ...]
    open_slots: int
    open_planes: int
    image_2d: Projection | None = None
    overview: Projection | None = None
    stage_axes: tuple[str, str, str] | None = None


@dataclass(frozen=True)
class SourceGeometry:
    """Pixel size, pre-shear origin and shear of an S1 dataset."""

    voxel_size: UVec3D
    origin: Vec3D
    shear_xz: float
    shear_yz: float

    @classmethod
    def read(cls, meta: OmeZarrDataset) -> "SourceGeometry":
        """Geometry of a dataset written by `OMEZarrWriter` (scale, translation, z shear only)."""
        matrix = l0_physical_matrix(meta)
        voxel = meta.voxel_size
        shear = np.eye(3)
        shear[1, 0] = matrix[2, 1] / voxel.z
        shear[2, 0] = matrix[3, 1] / voxel.z
        if not np.allclose(matrix[1:4, 1:4], shear @ np.diag([voxel.z, voxel.y, voxel.x]), rtol=1e-10, atol=1e-12):
            raise ValueError("Resampling supports scale, translation and z shear; the source has other affine terms")
        tz, ty, tx = np.linalg.solve(shear, matrix[1:4, 4])
        return cls(
            voxel_size=voxel,
            origin=Vec3D(z=float(tz), y=float(ty), x=float(tx)),
            shear_xz=float(shear[2, 0]),
            shear_yz=float(shear[1, 0]),
        )


def _output_geometry(
    source: SourceGeometry,
    shape: UIVec3D,
    n_planes: int,
    *,
    output_frame: OutputFrame,
    plane_spacing: float,
    voxel_size_yx: tuple[float, float] | None,
    anchor_source: SourceGeometry | None = None,
) -> tuple[OutputMapping, UVec3D, Vec3D, float, float]:
    """The mapping and C1 voxel size, pre-shear origin and shear for one output frame.

    S1 pixel (0, 0) at TTL 0 is placed at the S1 origin, so both frames keep the S1 anchor.
    """
    pixel = (source.voxel_size.y, source.voxel_size.x)
    if output_frame == "camera":
        mapping = camera_frame_mapping(
            (shape.y, shape.x),
            n_planes,
            pixel_size_yx=pixel,
            shear_xz=source.shear_xz,
            shear_yz=source.shear_yz,
            plane_spacing=plane_spacing,
        )
        origin = Vec3D(z=source.origin.z + 0.5 * plane_spacing, y=source.origin.y, x=source.origin.x)
        voxel = UVec3D(z=plane_spacing, y=pixel[0], x=pixel[1])
        return mapping, voxel, origin, source.shear_xz, source.shear_yz
    mapping, (u0, v0), (du, dv) = stage_frame_mapping(
        (shape.y, shape.x),
        n_planes,
        pixel_size_yx=pixel,
        shear_xz=source.shear_xz,
        shear_yz=source.shear_yz,
        plane_spacing=plane_spacing,
        voxel_size_yx=voxel_size_yx,
    )
    # Physical position of S1 pixel (0, 0) on the S1 z origin (always in un-negated stage coordinates).
    anchor = source if anchor_source is None else anchor_source
    oz = anchor.origin.z
    anchor_y = anchor.origin.y + anchor.shear_yz * oz
    anchor_x = anchor.origin.x + anchor.shear_xz * oz
    origin = Vec3D(z=oz + (mapping.first_plane + 0.5) * plane_spacing, y=anchor_y + u0, x=anchor_x + v0)
    return mapping, UVec3D(z=plane_spacing, y=du, x=dv), origin, 0.0, 0.0


def _frame_matrices(
    written: OutputMapping,
    source: SourceGeometry,
    shape: UIVec3D,
    n_planes: int,
    *,
    plane_spacing: float,
    voxel_size_yx: tuple[float, float] | None,
) -> dict[OutputFrame, np.ndarray | None]:
    """`ResampleResult.frame_matrices`, given the mapping C1 is written through."""
    other: OutputFrame = "stage" if written.frame == "camera" else "camera"
    try:
        unused = _output_geometry(
            source, shape, n_planes, output_frame=other, plane_spacing=plane_spacing, voxel_size_yx=voxel_size_yx
        )[0].matrix
    except NoStageFrameError:
        # A camera-frame resample of such a sheet still works; it just has no stage-frame counterpart.
        unused = None
    return {written.frame: written.matrix, other: unused}


def _interp_axis0(arr: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Vectorized 1D linear interpolation along axis 0, clamping coordinates to edge values."""
    n = arr.shape[0]
    c = np.clip(coords, 0.0, n - 1.0)
    i0 = np.floor(c).astype(np.intp)
    i1 = np.minimum(i0 + 1, n - 1)
    f = (c - i0).astype(np.float32)
    return arr[i0] * (np.float32(1.0) - f[:, None]) + arr[i1] * f[:, None]


def _resample_2d_to_pixel_um(
    proj: np.ndarray,
    voxel_yx: tuple[float, float],
    target_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a 2D array from ``voxel_yx`` micrometers/pixel to isotropic ``target_um`` pixels.

    Returns the new array and the 3 x 3 matrix taking one of its pixels `(row, column, 1)` to the
    place in `proj`, in fractional pixels, that it was sampled at.
    """
    h, w = proj.shape
    vy, vx = voxel_yx
    new_h = max(1, round(h * vy / target_um))
    new_w = max(1, round(w * vx / target_um))
    if new_h == h and new_w == w:
        return proj, np.eye(3)
    # Separable 1D linear interpolation along Y then X in physical micrometer coordinates.
    sy, sx = target_um / vy, target_um / vx
    coords_y = (np.arange(new_h, dtype=np.float64) + 0.5) * sy - 0.5
    coords_x = (np.arange(new_w, dtype=np.float64) + 0.5) * sx - 0.5
    tmp = _interp_axis0(proj.astype(np.float32, copy=False), coords_y)
    out = _interp_axis0(tmp.T, coords_x).T
    # Both grids start at the same edge, so the centre of pixel i is at (i + 0.5) pixels of its own size.
    sampled_at = np.array(
        [
            [sy, 0.0, 0.5 * sy - 0.5],
            [0.0, sx, 0.5 * sx - 0.5],
            [0.0, 0.0, 1.0],
        ]
    )
    return out, sampled_at


def _write_2d_omezarr(
    proj: np.ndarray,
    *,
    storage: Storage,
    voxel_yx: tuple[float, float],
    origin_yx: tuple[float, float],
    config: WriterConfig,
    backend: ArrayWriter.Backend,
) -> Path | S3Path:
    """Write a 2D `(1, H, W)` single-level (L0) OME-Zarr image directly in-process."""
    h, w = proj.shape
    ov_config = WriterConfig(
        volume_shape=UIVec3D(z=1, y=h, x=w),
        voxel_size=UVec3D(z=1.0, y=voxel_yx[0], x=voxel_yx[1]),
        voxel_unit=config.voxel_unit,
        dtype=config.dtype,
        max_level=ScaleLevel.L0,
        downscale_type=config.downscale_type,
        origin=Vec3D(z=0.0, y=origin_yx[0], x=origin_yx[1]),
        shear_xz=0.0,
        shear_yz=0.0,
        channel_label=config.channel_label,
        channel_color=config.channel_color,
    )
    target = _as_ome_zarr(storage.target)
    store: S3Store | None = None if isinstance(storage, Local) else storage.store
    ov_config.dataset.write_metadata(target)
    writer_cls = ArrayWriter.Backend.TS if backend == ArrayWriter.Backend.GPU else backend
    arr_writer = writer_cls()
    arr_writer.open(target / "0", store)
    try:
        arr_writer.write_slice(0, 0, np.ascontiguousarray(proj)[None])
    finally:
        arr_writer.close()
    return target


def _cast_to_dtype(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype == np.uint8:
        return np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if dtype == np.uint16:
        return np.clip(np.round(arr), 0, 65535).astype(np.uint16)
    return arr.astype(dtype)


class _OverviewAccumulator:
    """Accumulates a 2D mean projection along ``drop_axis`` while C1 planes stream."""

    def __init__(self, drop_axis: ProjectionAxis, out_shape: tuple[int, int, int]) -> None:
        n_out, out_h, out_w = out_shape
        self.drop_axis: ProjectionAxis = drop_axis
        self.plane_idx = 0
        if drop_axis == "z":
            self._buf = np.zeros((out_h, out_w), dtype=np.float64)
        elif drop_axis == "x":
            self._buf = np.zeros((out_h, n_out), dtype=np.float32)
        elif drop_axis == "y":
            self._buf = np.zeros((n_out, out_w), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported overview_drop_axis: {drop_axis!r}")

    def add(self, plane: np.ndarray) -> None:
        if self.drop_axis == "z":
            self._buf += plane
        elif self.drop_axis == "x":
            self._buf[:, self.plane_idx] = np.mean(plane, axis=1, dtype=np.float32)
        else:
            self._buf[self.plane_idx, :] = np.mean(plane, axis=0, dtype=np.float32)
        self.plane_idx += 1

    def finalize(self, voxel: UVec3D, origin: Vec3D) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
        """The projection, with rows and columns along the C1 axes `_PROJECTION_AXES` names, and the
        pixel size and origin it is stored with."""
        if self.drop_axis == "z":
            return (
                (self._buf / max(1, self.plane_idx)).astype(np.float32),
                (float(voxel.y), float(voxel.x)),
                (float(origin.y), float(origin.x)),
            )
        if self.drop_axis == "x":
            return self._buf, (float(voxel.y), float(voxel.z)), (float(origin.y), float(origin.z))
        return self._buf.T, (float(voxel.x), float(voxel.z)), (float(origin.x), float(origin.z))


def _write_overview_outputs(
    overview: _OverviewAccumulator,
    *,
    voxel: UVec3D,
    origin: Vec3D,
    config: WriterConfig,
    positions: np.ndarray | None,
    backend: ArrayWriter.Backend,
    image_2d_storage: Storage | None,
    overview_storage: Storage | None,
    overview_pixel_um: float,
) -> tuple[Projection | None, Projection | None]:
    """Store the projection at C1's pixel size and at `overview_pixel_um`.

    `config` is C1's grid and `positions` where its voxels are, as `projection_map` takes them.
    """
    proj_f, voxel_2d, origin_2d = overview.finalize(voxel, origin)
    dropped = overview.drop_axis
    pixel_to_um, averaged_um = projection_map(dropped, config, positions)
    dtype = config.dtype.dtype

    def write(picture: np.ndarray, storage: Storage, voxel_yx: tuple[float, float]) -> Path | S3Path:
        target = _write_2d_omezarr(
            _cast_to_dtype(picture, dtype),
            storage=storage,
            voxel_yx=voxel_yx,
            # The stored transform stays C1's own origin on the two axes kept, without C1's shear or the
            # shift resampling causes. `Projection.pixel_to_um` is where the pixels sit.
            origin_yx=origin_2d,
            config=config,
            backend=backend,
        )
        if target is None:
            raise RuntimeError("OMEZarrWriter did not expose a target path")
        return target

    image_2d: Projection | None = None
    if image_2d_storage is not None:
        image_2d = Projection(write(proj_f, image_2d_storage, voxel_2d), dropped, pixel_to_um, averaged_um)
    overview_2d: Projection | None = None
    if overview_storage is not None:
        resampled, sampled_at = _resample_2d_to_pixel_um(proj_f, voxel_2d, overview_pixel_um)
        target = write(resampled, overview_storage, (overview_pixel_um, overview_pixel_um))
        overview_2d = Projection(target, dropped, pixel_to_um @ sampled_at, averaged_um, overview_pixel_um)
    return image_2d, overview_2d


def _resolve_source_geometry(
    meta: OmeZarrDataset,
    calibration: CalibratedGeometry | None,
    sheet_angle_deg: float | None,
    sheet_axis: Literal["x", "y"],
    *,
    n_planes: int = 0,
    plane_spacing: float = 1.0,
    scan_direction: Literal[1, -1] = 1,
) -> SourceGeometry:
    geometry = SourceGeometry.read(meta)
    if calibration is not None and sheet_angle_deg is None:
        a_mat = np.asarray(calibration.sensor_to_stage, dtype=np.float64)
        b_r, b_c = max(1, int(calibration.binning_yx[0])), max(1, int(calibration.binning_yx[1]))
        b_mat = a_mat * np.array([[float(b_r), float(b_c)]], dtype=np.float64)
        scan_idx = ("x", "y", "z").index(calibration.scan_axis)
        other = [idx for idx in range(3) if idx != scan_idx]
        u_idx = other[0] if abs(b_mat[other[0], 0]) >= abs(b_mat[other[1], 0]) else other[1]
        v_idx = other[1] if u_idx == other[0] else other[0]
        p0_stage = calibration.p0_stage_um()
        low_z = calibration.low_scan_origin_um(n_planes, plane_spacing, scan_direction)
        row_step, col_step = float(np.linalg.norm(b_mat[:, 0])), float(np.linalg.norm(b_mat[:, 1]))
        return SourceGeometry(
            UVec3D(z=geometry.voxel_size.z, y=row_step, x=col_step),
            Vec3D(z=low_z, y=float(p0_stage[u_idx]), x=float(p0_stage[v_idx])),
            float(b_mat[scan_idx, 1] / max(col_step, 1e-12)),
            float(b_mat[scan_idx, 0] / max(row_step, 1e-12)),
        )
    if sheet_angle_deg is not None:
        tilt = shear_xz_from_angle(sheet_angle_deg)
        if sheet_axis == "y":
            return SourceGeometry(
                geometry.voxel_size, geometry.origin, 0.0, math.copysign(tilt, geometry.shear_yz or 1.0)
            )
        return SourceGeometry(
            geometry.voxel_size, geometry.origin, math.copysign(tilt, geometry.shear_xz or 1.0), geometry.shear_yz
        )
    return geometry


def resample_dataset(  # noqa: C901
    source: Path | S3Path,
    storage: Storage,
    *,
    ttl_s: "ArrayLike | TimeModel",
    timing: FrameTiming,
    plane_spacing: float,
    output_frame: OutputFrame = "stage",
    sheet_angle_deg: float | None = None,
    sheet_axis: Literal["x", "y"] = "x",
    scan_direction: Literal[1, -1] = 1,
    voxel_size_yx: tuple[float, float] | None = None,
    cval: float = 0.0,
    use_gpu: bool = False,
    slots: int = MIN_SLOTS,
    backend: ArrayWriter.Backend = ArrayWriter.Backend.TS,
    source_store: S3Store | None = None,
    image_2d_storage: Storage | None = None,
    overview_storage: Storage | None = None,
    overview_pixel_um: float = 1.0,
    overview_drop_axis: ProjectionAxis = "z",
    on_plane: Callable[[np.ndarray], None] | None = None,
    reverse_pass: bool = False,
    output_settings: WriterSettings | None = None,
    calibration: CalibratedGeometry | None = None,
) -> ResampleResult:
    """Stream S1 frames from `source` onto the TTL planes and write C1 to `storage`.

    `ttl_s` is the time model (see `time_model`), or TTL times with linear timing between them.
    C1 plane k is the weighted mean of the light collected while the sample was in plane k, with
    z voxel size `plane_spacing` and plane centres at the TTL interval midpoints. TTL 0 is taken to
    sit at the source's z origin. The sheet geometry is the source's shear affine; `sheet_angle_deg`,
    when given, sets `|shear_xz| = cos(sheet_angle_deg)` and keeps the source's sign and yz shear.
    In the `"camera"` frame C1 keeps the source's pixel grid and shear affine; in the `"stage"` frame
    C1 is unsheared, with voxel size
    `(plane_spacing, *voxel_size_yx)` (default: the camera's sampling along each stage axis).
    Frames without a usable time are skipped and returned in `frames_skipped`.

    `reverse_pass` says the stage moved toward smaller positions and `source`'s geometry is in stage
    coordinates: its z origin is the low end of the pass, where the last TTL sits, and its shear is per
    unit of stage position. C1 is written exactly as without it, planes in the order acquired from that
    origin upward, so C1's own transform is then mirrored along the scan axis. Only the 2D pictures'
    `Projection.pixel_to_um` differ: they say where the pixels really were.
    """
    if not (math.isfinite(plane_spacing) and plane_spacing > 0.0):
        raise ValueError(f"plane_spacing must be positive, got {plane_spacing}")
    # Checked for either frame: the camera frame does not use it, but the stage-frame matrix returned does.
    if voxel_size_yx is not None and not all(math.isfinite(size) and size > 0.0 for size in voxel_size_yx):
        raise ValueError(f"voxel_size_yx must be positive, got {voxel_size_yx}")
    model = _as_model(ttl_s)
    meta = OmeZarrDataset.read_metadata(source)
    shape = meta.volume_shape
    n_frames = timing.frame_start_s.size
    if n_frames > shape.z:
        raise ValueError(f"Timing lists {n_frames} frames but {source} holds {shape.z}")
    geometry = _resolve_source_geometry(
        meta,
        calibration,
        sheet_angle_deg,
        sheet_axis,
        n_planes=model.n_planes,
        plane_spacing=plane_spacing,
        scan_direction=scan_direction,
    )
    calibrated_stage_axes: tuple[str, str, str] | None = None
    anchor_geometry = geometry
    if scan_direction == -1:
        geometry = SourceGeometry(geometry.voxel_size, geometry.origin, -geometry.shear_xz, -geometry.shear_yz)
    if calibration is not None and sheet_angle_deg is None and output_frame == "stage":
        mapping, origin, voxel, calibrated_stage_axes = calibrated_stage_frame_mapping(
            (shape.y, shape.x),
            model.n_planes,
            calibration,
            scan_direction=scan_direction,
            plane_spacing=plane_spacing,
            voxel_size_yx=voxel_size_yx,
        )
        shear_xz, shear_yz = 0.0, 0.0
    else:
        mapping, voxel, origin, shear_xz, shear_yz = _output_geometry(
            geometry,
            shape,
            model.n_planes,
            output_frame=output_frame,
            plane_spacing=plane_spacing,
            voxel_size_yx=voxel_size_yx,
            anchor_source=anchor_geometry,
        )

    resampler = FrameResampler(model, timing, mapping, dtype=meta.dtype.dtype, cval=cval, use_gpu=use_gpu)

    multiscales = meta.group.attributes.ome.multiscales
    omero = meta.group.attributes.ome.omero
    n_out, out_h, out_w = mapping.out_shape
    if output_settings is not None:
        config = WriterConfig(
            volume_shape=UIVec3D(z=n_out, y=out_h, x=out_w),
            voxel_size=voxel,
            voxel_unit=meta.voxel_unit,
            dtype=meta.dtype,
            max_level=output_settings.max_level,
            downscale_type=output_settings.downscale_type,
            compression=output_settings.compression,
            compression_level=output_settings.compression_level,
            compression_shuffle=output_settings.compression_shuffle,
            skip_empty_chunks=output_settings.skip_empty_chunks,
            shard_z_chunks=output_settings.shard_z_chunks,
            batch_z_shards=output_settings.batch_z_shards,
            target_shard_gb=output_settings.target_shard_gb,
            use_gpu=output_settings.use_gpu,
            origin=origin,
            shear_xz=shear_xz,
            shear_yz=shear_yz,
            channel_label=omero.channels[0].label if omero and omero.channels else "channel 0",
            channel_color=omero.channels[0].color if omero and omero.channels else "FFFFFF",
            darkfield=meta.group.attributes.darkfield,
        )
    else:
        config = WriterConfig(
            volume_shape=UIVec3D(z=n_out, y=out_h, x=out_w),
            voxel_size=voxel,
            voxel_unit=meta.voxel_unit,
            dtype=meta.dtype,
            max_level=meta.max_level,
            downscale_type=multiscales[0].type if multiscales and multiscales[0].type else DownscaleType.GAUSSIAN,
            origin=origin,
            shear_xz=shear_xz,
            shear_yz=shear_yz,
            channel_label=omero.channels[0].label if omero and omero.channels else "channel 0",
            channel_color=omero.channels[0].color if omero and omero.channels else "FFFFFF",
            darkfield=meta.group.attributes.darkfield,
        )

    reader = TSArrayReader(source / "0", store=source_store)
    writer = OMEZarrWriter(backend=None if output_settings is not None else backend, slots=slots)

    want_2d = image_2d_storage is not None or overview_storage is not None
    overview = _OverviewAccumulator(overview_drop_axis, mapping.out_shape) if want_2d else None

    def frames() -> Iterator[tuple[int, np.ndarray]]:
        for indices, slab in _timed_slabs(reader, resampler.timed):
            yield from zip(indices.tolist(), slab, strict=True)

    try:
        writer.begin_stack(config, storage)
        for plane in resampler.planes(frames()):
            with writer.new_frame() as frame:
                np.copyto(frame, plane)
            if overview is not None:
                overview.add(plane)
            if on_plane is not None:
                on_plane(plane)
        target = writer.target
        writer.end_stack()
    finally:
        writer.close()
    if target is None:
        raise RuntimeError("OMEZarrWriter did not expose a target path")

    image_2d: Projection | None = None
    overview_2d: Projection | None = None
    if overview is not None:
        positions = None
        if reverse_pass:
            positions = _reverse_pass_positions(
                config, source_z=geometry.origin.z, n_planes=model.n_planes, plane_spacing=plane_spacing
            )
        image_2d, overview_2d = _write_overview_outputs(
            overview,
            voxel=voxel,
            origin=origin,
            config=config,
            positions=positions,
            backend=backend,
            image_2d_storage=image_2d_storage,
            overview_storage=overview_storage,
            overview_pixel_um=overview_pixel_um,
        )

    accumulator = resampler.accumulator
    return ResampleResult(
        target=target,
        mapping=mapping,
        frame_matrices=_frame_matrices(
            mapping, geometry, shape, model.n_planes, plane_spacing=plane_spacing, voxel_size_yx=voxel_size_yx
        ),
        config=config,
        coverage=resampler.coverage,
        frames_used=int(resampler.timed.size),
        frames_skipped=resampler.frames_skipped,
        open_slots=accumulator.n_slots,
        open_planes=accumulator.open_planes,
        image_2d=image_2d,
        overview=overview_2d,
        stage_axes=calibrated_stage_axes,
    )


def _timed_slabs(reader: TSArrayReader, timed: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(frame indices, frames)` for the timed frames, reading contiguous slabs."""
    if timed.size == 0:
        return
    for z0 in range(int(timed[0]), int(timed[-1]) + 1, _READ_SLAB_Z):
        z1 = min(z0 + _READ_SLAB_Z, int(timed[-1]) + 1)
        wanted = timed[(timed >= z0) & (timed < z1)]
        if wanted.size == 0:
            continue
        slab = reader.read_3d(z0=z0, z1=z1)
        yield wanted, slab if wanted.size == z1 - z0 else slab[wanted - z0]
