"""Resample free-running camera frames onto stage planes.

A free-run pass stores S1: one image per camera frame (z = delivered frame index), plus time-tags on
one clock for every stage TTL and every frame's exposure start and end. TTL k starts plane k, the
interval ``[ttl_s[k], ttl_s[k + 1])``. This module builds C1, one image per plane:

- `plane_coordinate` maps a time to Z', the fractional plane coordinate, assuming constant speed
  between consecutive TTLs.
- `row_delays` and `row_light_intervals` give each sensor row's light interval from the frame's
  exposure start and end, the delay to light collection, the line time, and the readout order.
- `overlap_weights` splits a row's light interval across planes in proportion to the time spent in
  each, so each row's weights sum to 1.
- `PlaneAccumulator` accumulates frames into planes as a weighted mean, with a coverage table
  (planes x rows, fraction of each plane's interval some exposure observed). Planes no frame
  reached are flagged by zero coverage and filled with `cval`, never divided by zero.
- `resample_dataset` streams an S1 OME-Zarr dataset into a C1 dataset with bounded memory.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from cloudpathlib import S3Path
from numba import njit, prange
from numpy.typing import ArrayLike
from vxlib.vector import UIVec3D, UVec3D, Vec3D

from ome_zarr_writer.array import ArrayWriter
from ome_zarr_writer.array.ts import TSArrayReader
from ome_zarr_writer.dataset import DownscaleType, OmeZarrDataset
from ome_zarr_writer.deskew import l0_physical_matrix
from ome_zarr_writer.sizing import MIN_SLOTS
from ome_zarr_writer.storage import S3Store, Storage
from ome_zarr_writer.writer import OMEZarrWriter, WriterConfig

type ReadoutOrder = Literal["top_down", "bottom_up", "center_out"]
READOUT_ORDERS: tuple[ReadoutOrder, ...] = ("top_down", "bottom_up", "center_out")

_READ_SLAB_Z = 32


def _check_ttl(ttl_s: ArrayLike) -> np.ndarray:
    ttl = np.ascontiguousarray(ttl_s, dtype=np.float64)
    if ttl.ndim != 1 or ttl.size < 2:
        raise ValueError(f"ttl_s needs at least two TTL times, got shape {ttl.shape}")
    if not np.all(np.isfinite(ttl)) or not np.all(np.diff(ttl) > 0.0):
        raise ValueError("ttl_s must be finite and strictly increasing")
    return ttl


@njit(cache=True, inline="always")
def _plane_coordinate(t: float, ttl: np.ndarray) -> float:
    # The first and last TTL intervals extend linearly past the ends of the record.
    k = min(max(np.searchsorted(ttl, t, side="right") - 1, 0), ttl.shape[0] - 2)
    return k + (t - ttl[k]) / (ttl[k + 1] - ttl[k])


@njit(cache=True, inline="always")
def _plane_time(z: float, ttl: np.ndarray) -> float:
    k = min(max(math.floor(z), 0), ttl.shape[0] - 2)
    return ttl[k] + (z - k) * (ttl[k + 1] - ttl[k])


@njit(cache=True)
def _plane_coordinates(t: np.ndarray, ttl: np.ndarray) -> np.ndarray:
    out = np.empty(t.shape[0])
    for i in range(t.shape[0]):
        out[i] = _plane_coordinate(t[i], ttl)
    return out


def plane_coordinate(t: ArrayLike, ttl_s: ArrayLike) -> np.ndarray:
    """Z' at times `t`: `k + (t - ttl_s[k]) / (ttl_s[k + 1] - ttl_s[k])` for `ttl_s[k] <= t < ttl_s[k + 1]`.

    Times before the first or after the last TTL extrapolate the first or last interval's speed.
    NaN times give NaN.
    """
    ttl = _check_ttl(ttl_s)
    times = np.asarray(t, dtype=np.float64)
    return _plane_coordinates(times.ravel(), ttl).reshape(times.shape)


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


@njit(cache=True)
def _row_pieces(
    t0: float, t1: float, ttl: np.ndarray, planes: np.ndarray, weights: np.ndarray, centers: np.ndarray
) -> int:
    """Split light interval `[t0, t1]` across planes by time; return the piece count.

    Piece i gives `weights[i]`, its fraction of `t1 - t0`, to plane `planes[i]`; `centers[i]` is the
    piece's midpoint in Z'. Light outside the TTL record (Z' < 0 or Z' > n_planes) is left out, so a
    row's weights sum to 1 only when its interval lies within the record.
    """
    if not (t1 > t0):
        return 0
    n_planes = ttl.shape[0] - 1
    z0 = _plane_coordinate(t0, ttl)
    z1 = _plane_coordinate(t1, ttl)
    first = max(math.floor(z0), 0)
    count = 0
    k = first
    while k < z1 and k < n_planes:
        lo = max(z0, float(k))
        hi = min(z1, float(k + 1))
        if hi > lo:
            # Use the recorded edge times where the piece ends at the interval's ends, so a row inside
            # one plane gets weight exactly 1.
            t_lo = t0 if lo == z0 else _plane_time(lo, ttl)
            t_hi = t1 if hi == z1 else _plane_time(hi, ttl)
            if count >= planes.shape[0]:
                raise ValueError("Light interval spans more planes than the piece buffer holds")
            planes[count] = k
            weights[count] = (t_hi - t_lo) / (t1 - t0)
            centers[count] = 0.5 * (lo + hi)
            count += 1
        k += 1
    return count


def _max_pieces(t0: np.ndarray, t1: np.ndarray, ttl: np.ndarray) -> int:
    z0 = plane_coordinate(t0, ttl)
    z1 = plane_coordinate(t1, ttl)
    spans = np.ceil(z1) - np.floor(z0)
    finite = spans[np.isfinite(spans)]
    return max(int(finite.max(initial=0.0)), 1)


@njit(cache=True)
def _overlap_table(
    t0: np.ndarray, t1: np.ndarray, ttl: np.ndarray, planes: np.ndarray, weights: np.ndarray, centers: np.ndarray
) -> None:
    for r in range(t0.shape[0]):
        _row_pieces(t0[r], t1[r], ttl, planes[r], weights[r], centers[r])


def overlap_weights(t0: ArrayLike, t1: ArrayLike, ttl_s: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Weight table splitting each light interval `[t0[r], t1[r]]` across planes.

    Returns:
        `(planes, weights)`, both shaped `(rows, max_pieces)`: row r gives `weights[r, j]` of its
        light to plane `planes[r, j]`. Unused entries have plane -1 and weight 0.
    """
    ttl = _check_ttl(ttl_s)
    start = np.atleast_1d(np.asarray(t0, dtype=np.float64))
    end = np.atleast_1d(np.asarray(t1, dtype=np.float64))
    if start.shape != end.shape or start.ndim != 1:
        raise ValueError(f"t0 and t1 must be matching 1D arrays, got {start.shape} and {end.shape}")
    width = _max_pieces(start, end, ttl)
    planes = np.full((start.size, width), -1, dtype=np.int64)
    weights = np.zeros((start.size, width))
    centers = np.zeros((start.size, width))
    _overlap_table(start, end, ttl, planes, weights, centers)
    return planes, weights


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


@njit(cache=True, parallel=True)
def _splat_rows(
    frame: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    ttl: np.ndarray,
    total: np.ndarray,
    weight: np.ndarray,
    max_pieces: int,
) -> None:
    height, width = frame.shape
    capacity = total.shape[0]
    for y in prange(height):
        planes = np.empty(max_pieces, dtype=np.int64)
        weights = np.empty(max_pieces)
        centers = np.empty(max_pieces)
        count = _row_pieces(t0[y], t1[y], ttl, planes, weights, centers)
        for j in range(count):
            slot = planes[j] % capacity
            w = weights[j]
            for x in range(width):
                total[slot, y, x] += w * frame[y, x]
                weight[slot, y, x] += w


@njit(cache=True, parallel=True)
def _finish_plane(total: np.ndarray, weight: np.ndarray, slot: int, out: np.ndarray, cval: float, rint: bool) -> None:
    height, width = out.shape
    for y in prange(height):
        for x in range(width):
            w = weight[slot, y, x]
            value = total[slot, y, x] / w if w > 0.0 else cval
            out[y, x] = np.rint(value) if rint else value
            total[slot, y, x] = 0.0
            weight[slot, y, x] = 0.0


class PlaneAccumulator:
    """Weighted-mean accumulation of S1 frames into C1 planes, held in a ring of `capacity` planes.

    Call `add` for each frame in time order and `pop` once `ready` says the next plane can no longer
    receive light. Every plane is popped exactly once, in order, so a caller writes C1 sequentially.
    """

    def __init__(self, ttl_s: ArrayLike, frame_shape: tuple[int, int], *, capacity: int, cval: float = 0.0) -> None:
        self._ttl = _check_ttl(ttl_s)
        self.n_planes = self._ttl.size - 1
        if capacity < 1:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = min(capacity, self.n_planes)
        height, width = frame_shape
        self._total = np.zeros((self.capacity, height, width), dtype=np.float32)
        self._weight = np.zeros((self.capacity, height, width), dtype=np.float32)
        self.coverage = np.zeros((self.n_planes, height))
        self._cval = float(cval)
        self._next = 0

    @property
    def next_plane(self) -> int:
        return self._next

    def add(self, frame: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> None:
        """Accumulate one frame whose row r collected light over `[t0[r], t1[r]]`."""
        if frame.shape != self._total.shape[1:] or t0.shape != (frame.shape[0],) or t1.shape != t0.shape:
            raise ValueError(f"frame {frame.shape} and row times {t0.shape}, {t1.shape} do not match the planes")
        # Light outside the TTL record is dropped, so only the part inside it must hit open planes.
        z_first = max(float(plane_coordinate(np.min(t0), self._ttl)), 0.0)
        z_last = min(float(plane_coordinate(np.max(t1), self._ttl)), float(self.n_planes))
        if z_first < self._next or math.ceil(z_last) > self._next + self.capacity:
            raise ValueError(
                f"Frame spans Z' {z_first:.3f}..{z_last:.3f}, outside the open planes "
                f"{self._next}..{self._next + self.capacity}; frames must arrive in time order"
            )
        max_pieces = _max_pieces(t0, t1, self._ttl)
        _splat_rows(frame, t0, t1, self._ttl, self._total, self._weight, max_pieces)
        _accumulate_coverage(self.coverage, t0, t1, self._ttl)

    def ready(self, z_next: float) -> int:
        """Planes complete once every remaining frame starts at Z' >= `z_next`."""
        last = self.n_planes if not math.isfinite(z_next) else min(math.floor(z_next), self.n_planes)
        return max(0, last - self._next)

    def pop(self, out: np.ndarray) -> int:
        """Write the next plane's weighted mean into `out` and return its index."""
        if self._next >= self.n_planes:
            raise IndexError("All planes have been popped")
        rint = bool(np.issubdtype(out.dtype, np.integer))
        _finish_plane(self._total, self._weight, self._next % self.capacity, out, self._cval, rint)
        plane = self._next
        self._next += 1
        return plane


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


@dataclass(frozen=True)
class ResampleResult:
    """What `resample_dataset` wrote and which frames it used."""

    target: Path | S3Path
    coverage: np.ndarray
    frames_used: int
    frames_skipped: tuple[int, ...]
    capacity: int


def _ring_capacity(z_first: np.ndarray, z_last: np.ndarray, n_planes: int) -> int:
    """Planes open at once when frames reach `[z_first[i], z_last[i]]` in order and each plane is
    closed once no later frame can reach it."""
    if z_first.size == 0:
        return 1
    closed = np.clip(np.floor(np.minimum.accumulate(z_first[::-1])[::-1]), 0, n_planes)
    reached = np.clip(np.maximum.accumulate(np.ceil(z_last)), 0, n_planes)
    return max(int(np.max(reached - closed)), 1)


@dataclass(frozen=True)
class _SourceGeometry:
    voxel_size: UVec3D
    origin: Vec3D
    shear_xz: float
    shear_yz: float


def _source_geometry(meta: OmeZarrDataset) -> _SourceGeometry:
    """Voxel size, pre-shear origin and shear of an S1 dataset written by `OMEZarrWriter`."""
    matrix = l0_physical_matrix(meta)
    voxel = meta.voxel_size
    shear = np.eye(3)
    shear[1, 0] = matrix[2, 1] / voxel.z
    shear[2, 0] = matrix[3, 1] / voxel.z
    if not np.allclose(matrix[1:4, 1:4], shear @ np.diag([voxel.z, voxel.y, voxel.x]), rtol=1e-10, atol=1e-12):
        raise ValueError("Resampling supports scale, translation and z shear; the source has other affine terms")
    tz, ty, tx = np.linalg.solve(shear, matrix[1:4, 4])
    return _SourceGeometry(
        voxel_size=voxel,
        origin=Vec3D(z=float(tz), y=float(ty), x=float(tx)),
        shear_xz=float(shear[2, 0]),
        shear_yz=float(shear[1, 0]),
    )


def resample_dataset(
    source: Path | S3Path,
    storage: Storage,
    *,
    ttl_s: ArrayLike,
    timing: FrameTiming,
    plane_spacing: float,
    cval: float = 0.0,
    slots: int = MIN_SLOTS,
    backend: ArrayWriter.Backend = ArrayWriter.Backend.TS,
    source_store: S3Store | None = None,
) -> ResampleResult:
    """Stream S1 frames from `source` onto the TTL planes and write C1 to `storage`.

    C1 plane k is the weighted mean of the light S1 collected between TTL k and TTL k + 1, with
    z voxel size `plane_spacing` and plane centres at the interval midpoints. TTL 0 is taken to sit
    at the source's z origin; y, x and the source's shear carry over unchanged. Frames without a
    usable time are skipped and returned in `frames_skipped`.
    """
    if not (math.isfinite(plane_spacing) and plane_spacing > 0.0):
        raise ValueError(f"plane_spacing must be positive, got {plane_spacing}")
    ttl = _check_ttl(ttl_s)
    meta = OmeZarrDataset.read_metadata(source)
    shape = meta.volume_shape
    n_frames = timing.frame_start_s.size
    if n_frames > shape.z:
        raise ValueError(f"Timing lists {n_frames} frames but {source} holds {shape.z}")
    geometry = _source_geometry(meta)

    delays = row_delays(shape.y, timing.line_time_s, timing.readout_order)
    timed = timing.timed()
    first_light = timing.frame_start_s[timed] + timing.delta_s + delays.min()
    last_light = timing.frame_end_s[timed] + timing.delta_s + delays.max()
    z_first = plane_coordinate(first_light, ttl)
    z_last = plane_coordinate(last_light, ttl)
    # The plane a later frame can still reach bounds which planes may close before frame i.
    z_next = np.append(np.minimum.accumulate(z_first[::-1])[::-1], np.inf)
    capacity = _ring_capacity(z_first, z_last, ttl.size - 1)
    accumulator = PlaneAccumulator(ttl, (shape.y, shape.x), capacity=capacity, cval=cval)

    multiscales = meta.group.attributes.ome.multiscales
    omero = meta.group.attributes.ome.omero
    config = WriterConfig(
        volume_shape=UIVec3D(z=accumulator.n_planes, y=shape.y, x=shape.x),
        voxel_size=UVec3D(z=plane_spacing, y=geometry.voxel_size.y, x=geometry.voxel_size.x),
        voxel_unit=meta.voxel_unit,
        dtype=meta.dtype,
        max_level=meta.max_level,
        downscale_type=multiscales[0].type if multiscales and multiscales[0].type else DownscaleType.GAUSSIAN,
        origin=Vec3D(z=geometry.origin.z + 0.5 * plane_spacing, y=geometry.origin.y, x=geometry.origin.x),
        shear_xz=geometry.shear_xz,
        shear_yz=geometry.shear_yz,
        channel_label=omero.channels[0].label if omero and omero.channels else "channel 0",
        channel_color=omero.channels[0].color if omero and omero.channels else "FFFFFF",
    )

    reader = TSArrayReader(source / "0", store=source_store)
    writer = OMEZarrWriter(backend=backend, slots=slots)

    def write_ready(z: float) -> None:
        for _ in range(accumulator.ready(z)):
            with writer.new_frame() as plane:
                accumulator.pop(plane)

    try:
        writer.begin_stack(config, storage)
        for position, frames in _timed_slabs(reader, timed):
            for index, frame in zip(position, frames, strict=True):
                order = int(np.searchsorted(timed, index))
                write_ready(z_next[order])
                t0, t1 = row_light_intervals(
                    float(timing.frame_start_s[index]), float(timing.frame_end_s[index]), delays, timing.delta_s
                )
                accumulator.add(frame, t0, t1)
        write_ready(math.inf)
        target = writer.target
        writer.end_stack()
    finally:
        writer.close()
    if target is None:
        raise RuntimeError("OMEZarrWriter did not expose a target path")
    skipped = tuple(int(i) for i in np.setdiff1d(np.arange(n_frames), timed))
    return ResampleResult(
        target=target,
        coverage=np.minimum(accumulator.coverage, 1.0),
        frames_used=int(timed.size),
        frames_skipped=skipped,
        capacity=accumulator.capacity,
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
        yield wanted, slab[wanted - z0]
