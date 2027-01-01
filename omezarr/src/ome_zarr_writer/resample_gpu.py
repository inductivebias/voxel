"""CUDA-accelerated PlaneAccumulator for free-run resampling in ome-zarr-writer."""

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from numba import cuda, float32

from ome_zarr_writer.pyramid_gpu import flush_gpu_deallocations, is_gpu_available
from ome_zarr_writer.resample import _accumulate_coverage, _int_bounds

gpu_resample_available = is_gpu_available


_MIN_PLANE_OVERLAP = 1e-5  # ignore zero-measure float rounding slivers on exact plane boundaries


@cuda.jit(device=True)
def _searchsorted_right(arr: Any, val: float, lo: int, hi: int) -> int:
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@cuda.jit(device=True)
def _plane_time(
    z: float,
    knots: Any,
    j_lo: int,
    j_hi: int,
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
    times = knots[0]
    zs = knots[1]
    i = _searchsorted_right(zs, z, j_lo, j_hi) - 1
    if i < j_lo:
        i = j_lo
    elif i >= j_hi - 1:
        i = j_hi - 2
    dz = zs[i + 1] - zs[i]
    if dz <= 0.0:
        return times[i]
    return times[i] + (z - zs[i]) / dz * (times[i + 1] - times[i])


@cuda.jit(device=True)
def _plane_coord(
    t: float,
    knots: Any,
    n_knots: int,
    t_first: float,
    t_last: float,
    first_span: float,
    last_span: float,
) -> float:
    times = knots[0]
    zs = knots[1]
    if t < t_first:
        return (t - t_first) / first_span
    if t >= t_last:
        return zs[n_knots - 1] + (t - t_last) / last_span
    i = _searchsorted_right(times, t, 0, n_knots) - 1
    if i < 0:
        i = 0
    elif i >= n_knots - 1:
        i = n_knots - 2
    dt = times[i + 1] - times[i]
    if dt <= 0.0:
        return zs[i]
    return zs[i] + (t - times[i]) / dt * (zs[i + 1] - zs[i])


@cuda.jit(device=True)
def _two_tap(coord: float) -> tuple[int, Any, Any]:
    i = int(math.floor(coord))  # noqa: RUF046 - Numba CUDA floor returns float unless cast
    f = coord - float32(i)
    return i, float32(1.0) - f, f


@cuda.jit(device=True)
def _skew_shift(g0: float, g1: float, g2: float, u: int, v: int) -> int:
    return int(math.floor(g0 * u + g1 * v + g2))  # noqa: RUF046


@cuda.jit
def _cuda_splat_pixels(
    frame: Any,
    t0: Any,
    t1: Any,
    knots: Any,
    n_planes: float,
    t_first: float,
    t_last: float,
    first_span: float,
    last_span: float,
    m: Any,
    g: Any,
    ks: Any,
    has_keystone: bool,
    total: Any,
    weight: Any,
) -> None:
    x, y = cuda.grid(2)  # type: ignore[misc]
    height, width = frame.shape
    if y >= height or x >= width:
        return
    t_start = t0[y]
    t_end = t1[y]
    if not (t_end > t_start):
        return

    n_slots, out_h, out_w = total.shape
    n_knots = knots.shape[1]
    g0, g1, g2 = g[0], g[1], g[2]

    z0 = _plane_coord(t_start, knots, n_knots, t_first, t_last, first_span, last_span)
    z1 = _plane_coord(t_end, knots, n_knots, t_first, t_last, first_span, last_span)
    lo_z = z0 if z0 >= 0.0 else 0.0  # noqa: FURB136 - avoid Numba CUDA ol_max overload bug
    hi_z = z1 if z1 <= n_planes else n_planes  # noqa: FURB136
    if hi_z <= lo_z:
        return
    zs = knots[1]
    j_lo = _searchsorted_right(zs, lo_z, 0, n_knots) - 1
    if j_lo < 0:  # noqa: PLR1730 - avoid Numba CUDA overload issues
        j_lo = 0
    j_hi = _searchsorted_right(zs, hi_z, j_lo, n_knots) + 1
    if j_hi > n_knots:  # noqa: PLR1730
        j_hi = n_knots
    if j_hi < j_lo + 2:
        j_hi = j_lo + 2 if j_lo + 2 <= n_knots else n_knots  # noqa: FURB136
    inv_duration = 1.0 / (t_end - t_start)

    val = float32(frame[y, x])
    yf = float32(y)
    xf = float32(x)
    if has_keystone:
        uk = float32(ks[0] * yf + ks[1])
        vk = float32(ks[2] * xf + ks[3])
        uk2 = float32(uk * uk)
        ukvk = float32(uk * vk)
        vk2 = float32(vk * vk)
        yf = float32(yf + ks[4] * uk2 + ks[5] * ukvk + ks[6] * vk2)
        xf = float32(xf + ks[7] * uk2 + ks[8] * ukvk + ks[9] * vk2)
    offset = float32(m[0, 0] * yf + m[0, 1] * xf + m[0, 3])
    m1_base = float32(m[1, 0] * yf + m[1, 1] * xf + m[1, 3])
    m2_base = float32(m[2, 0] * yf + m[2, 1] * xf + m[2, 3])
    m12 = float32(m[1, 2])
    m22 = float32(m[2, 2])
    k = int(math.floor(lo_z + float(offset)))  # noqa: RUF046
    while k < hi_z + float(offset):
        k_lo = k - float(offset)
        k_hi = k + 1.0 - float(offset)
        lo = lo_z if lo_z >= k_lo else k_lo  # noqa: FURB136
        hi = hi_z if hi_z <= k_hi else k_hi  # noqa: FURB136
        if hi - lo > _MIN_PLANE_OVERLAP:
            t_lo = (
                t_start
                if lo == z0
                else _plane_time(lo, knots, j_lo, j_hi, n_planes, t_first, t_last, first_span, last_span)
            )
            t_hi = (
                t_end
                if hi == z1
                else _plane_time(hi, knots, j_lo, j_hi, n_planes, t_first, t_last, first_span, last_span)
            )
            w = float32((t_hi - t_lo) * inv_duration)
            d = float32(0.5 * (lo + hi) + float(offset) - (k + 0.5))
            iu, wu0, wu1 = _two_tap(float32(m1_base + m12 * d))
            iv, wv0, wv1 = _two_tap(float32(m2_base + m22 * d))
            for du in range(2):
                uu = iu + du
                wu = (wu0 if du == 0 else wu1) * w
                if wu <= float32(0.0) or uu < 0 or uu >= out_h:
                    continue
                for dv in range(2):
                    vv = iv + dv
                    wv = wu * (wv0 if dv == 0 else wv1)
                    if wv <= float32(0.0) or vv < 0 or vv >= out_w:
                        continue
                    slot = (k - _skew_shift(g0, g1, g2, uu, vv)) % n_slots
                    cuda.atomic.add(total, (slot, uu, vv), float32(wv * val))  # type: ignore[attr-defined]
                    cuda.atomic.add(weight, (slot, uu, vv), float32(wv))  # type: ignore[attr-defined]
        k += 1


@cuda.jit
def _cuda_close_slot(
    total: Any,
    weight: Any,
    j: int,
    g: Any,
    first_plane: int,
    out: Any,
    n_out: int,
    cval: float,
    rint: bool,
    lo_val: float,
    hi_val: float,
) -> None:
    v, u = cuda.grid(2)  # type: ignore[misc]
    n_slots, out_h, out_w = total.shape
    if u >= out_h or v >= out_w:
        return
    ring = out.shape[0]
    slot = j % n_slots
    p = j + _skew_shift(g[0], g[1], g[2], u, v) - first_plane
    if 0 <= p < n_out:
        w = float(weight[slot, u, v])
        value = float(total[slot, u, v]) / w if w > 0.0 else cval
        if rint:
            value = math.floor(value + 0.5) if value >= 0.0 else math.ceil(value - 0.5)
            if value < lo_val:
                value = lo_val
            elif value > hi_val:
                value = hi_val
        out[p % ring, u, v] = value
    total[slot, u, v] = 0.0
    weight[slot, u, v] = 0.0


def _mapping_skew(m: np.ndarray) -> np.ndarray:
    """Compute ``(g_u, g_v, g_0)`` matching ``OutputMapping.skew``, guarding zero shear."""
    along = m[0, :2]
    if not along.any():
        return np.zeros(3, dtype=np.float64)
    t_yx = np.linalg.solve(m[1:3, :2].T, along)
    return np.array([t_yx[0], t_yx[1], m[0, 3] - t_yx @ m[1:3, 3]], dtype=np.float64)


def _device_array(shape: int | tuple[int, ...], dtype: Any) -> Any:
    return cuda.device_array(shape, dtype=dtype)


class CudaPlaneAccumulator:
    """GPU-resident weighted-mean accumulation of S1 frames into C1 planes."""

    def __init__(
        self,
        knots: np.ndarray,
        matrix: np.ndarray,
        in_shape: tuple[int, int],
        out_shape: tuple[int, int, int],
        *,
        first_plane: int = 0,
        dtype: np.dtype | type = np.uint16,
        cval: float = 0.0,
        light_range: tuple[np.ndarray, np.ndarray] | None = None,
        ttl_s: np.ndarray | None = None,
        keystone: np.ndarray | None = None,
    ) -> None:
        n_out, out_h, out_w = out_shape
        self.out_shape = out_shape
        self.first_plane = first_plane
        self.n_out = n_out
        self.dtype = np.dtype(dtype)
        self.rint, self._lo_val, self._hi_val = _int_bounds(self.dtype)
        self.cval = float(cval)

        m = np.ascontiguousarray(matrix, dtype=np.float64)
        k = np.ascontiguousarray(knots, dtype=np.float64)
        g = _mapping_skew(m)
        self._g_host = g

        us = np.array([0, out_h - 1], dtype=np.float64)
        vs = np.array([0, out_w - 1], dtype=np.float64)
        shifts = np.floor(g[0] * us[:, None] + g[1] * vs[None, :] + g[2]).astype(np.int64)
        self._max_shift = int(shifts.max())
        self._min_shift = int(shifts.min())
        self._margin = math.ceil(abs(g[0]) + abs(g[1])) + 2
        self._n_planes = float(k[1, -1])
        self._n_planes_int = int(ttl_s.shape[0] - 1) if ttl_s is not None else round(self._n_planes)
        self._t_first = float(k[0, 0])
        self._t_last = float(k[0, -1])
        self._ttl: np.ndarray | None = np.ascontiguousarray(ttl_s, dtype=np.float64) if ttl_s is not None else None

        # Size the slot ring from light_range identically to CPU PlaneAccumulator so wide exposures never wrap.
        if light_range is not None:
            z_first, z_last = light_range
            if z_first.size == 0:
                slot_cap = 1
            else:
                first_s, last_s = self._slot_range(z_first, z_last)
                still_open = np.minimum.accumulate(first_s[::-1])[::-1]
                slot_cap = max(1, int(np.max(np.maximum.accumulate(last_s) - still_open)) + 1)
        else:
            slot_cap = 16
        ring_cap = max(8, self._max_shift - self._min_shift + 4)

        self._knots_host = k
        self._first_span = float(k[0, np.searchsorted(k[1], 1.0, side="left")] - k[0, 0])
        self._last_span = float(k[0, -1] - k[0, np.searchsorted(k[1], k[1, -1] - 1.0, side="left")])

        self._d_knots: Any = cuda.to_device(k)
        self._d_m: Any = cuda.to_device(np.ascontiguousarray(m, dtype=np.float32))
        self._d_g: Any = cuda.to_device(g)
        self._has_keystone = keystone is not None
        ks_arr = (
            np.zeros(10, dtype=np.float32) if keystone is None else np.ascontiguousarray(keystone, dtype=np.float32)
        )
        self._d_ks: Any = cuda.to_device(ks_arr)
        self._d_total: Any = _device_array((slot_cap, out_h, out_w), dtype=np.float32)
        self._d_weight: Any = _device_array((slot_cap, out_h, out_w), dtype=np.float32)
        self._d_total[:] = 0.0
        self._d_weight[:] = 0.0
        self._d_out: Any = _device_array((ring_cap, out_h, out_w), dtype=self.dtype)

        h, w = in_shape
        self._in_shape = in_shape
        self._d_frame: Any = _device_array((h, w), dtype=self.dtype)
        self._d_t0: Any = _device_array(h, dtype=np.float64)
        self._d_t1: Any = _device_array(h, dtype=np.float64)
        self._host_staging: tuple[Any, ...] = ()

        self._stream = cuda.stream()
        self._slot_cap = slot_cap
        self.n_slots = slot_cap
        self._ring_cap = ring_cap
        self.open_planes = ring_cap
        self._next_close_j = min(first_plane - self._max_shift, -self._margin)
        self._end_j = first_plane + n_out - 1 - self._min_shift
        self._next_emit_p = 0

        self._splat_block = (32, 8)
        self._splat_grid = ((w + 31) // 32, (h + 7) // 8)
        self._close_grid = ((out_w + 31) // 32, (out_h + 7) // 8)
        self.coverage = np.zeros((self._n_planes_int, h), dtype=np.float64)

    def release_device_buffers(self) -> None:
        """Release all CUDA device allocations owned by this accumulator."""
        self._host_staging = ()
        for attr in (
            "_d_knots",
            "_d_m",
            "_d_g",
            "_d_ks",
            "_d_total",
            "_d_weight",
            "_d_out",
            "_d_frame",
            "_d_t0",
            "_d_t1",
        ):
            setattr(self, attr, None)
        flush_gpu_deallocations()

    def _slot_range(self, z_first: np.ndarray, z_last: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        first = np.floor(np.clip(z_first, 0.0, self._n_planes)) - self._margin
        last = np.ceil(np.clip(z_last, 0.0, self._n_planes)) + self._margin
        return first, last

    def _emit_ready(self) -> Iterator[np.ndarray]:
        pending: list[np.ndarray] = []
        while self._next_emit_p < self.n_out:
            p_abs = self.first_plane + self._next_emit_p
            needed_j = p_abs - self._min_shift
            if needed_j >= self._next_close_j:
                break
            pending.append(self._d_out[self._next_emit_p % self._ring_cap].copy_to_host(stream=self._stream))
            self._next_emit_p += 1
        if pending:
            self._stream.synchronize()
            yield from pending

    def _close_through(self, stop_j: int) -> None:
        while self._next_close_j <= stop_j and self._next_close_j <= self._end_j:
            _cuda_close_slot[self._close_grid, self._splat_block, self._stream](  # type: ignore[index]
                self._d_total,
                self._d_weight,
                self._next_close_j,
                self._d_g,
                self.first_plane,
                self._d_out,
                self.n_out,
                self.cval,
                self.rint,
                self._lo_val,
                self._hi_val,
            )
            self._next_close_j += 1

    def _plane_coords_host(self, t: np.ndarray) -> np.ndarray:
        times, zs = self._knots_host[0], self._knots_host[1]
        z = np.interp(t, times, zs)
        lo_mask = t < times[0]
        if np.any(lo_mask):
            z[lo_mask] = (t[lo_mask] - times[0]) / self._first_span
        hi_mask = t >= times[-1]
        if np.any(hi_mask):
            z[hi_mask] = zs[-1] + (t[hi_mask] - times[-1]) / self._last_span
        return z

    def _close_and_emit(self, stop_j: int) -> Iterator[np.ndarray]:
        end_j = min(stop_j, self._end_j)
        while self._next_close_j <= end_j:
            if self._next_emit_p < self.n_out:
                # Never write past `_next_emit_p + ring_cap - 1` before draining `_d_out` to the host.
                safe_j = (self._next_emit_p + self.first_plane) - self._max_shift + self._ring_cap - 1
                chunk_end = min(end_j, max(self._next_close_j, safe_j))
            else:
                chunk_end = end_j
            self._close_through(chunk_end)
            yield from self._emit_ready()

    def close_before(self, z_lo: float) -> Iterator[np.ndarray]:
        if math.isfinite(z_lo):
            first, _ = self._slot_range(np.array(float(z_lo)), np.array(float(z_lo)))
            safe_j = min(int(first) - 1, self._end_j)
        else:
            safe_j = self._end_j
        if safe_j >= self._next_close_j:
            return self._close_and_emit(safe_j)
        return iter(())

    def add(self, frame: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> None:
        if frame.shape != self._in_shape or t0.shape != (frame.shape[0],) or t1.shape != t0.shape:
            raise ValueError(f"frame {frame.shape} and row times {t0.shape}, {t1.shape} do not match the mapping")
        frame_c = np.ascontiguousarray(frame)
        if self._d_frame.dtype != frame_c.dtype:
            self._stream.synchronize()
            self._d_frame = _device_array(self._in_shape, dtype=frame_c.dtype)
        t0_c = np.ascontiguousarray(t0, dtype=np.float64)
        t1_c = np.ascontiguousarray(t1, dtype=np.float64)
        z_bounds = self._plane_coords_host(np.array([float(np.min(t0_c)), float(np.max(t1_c))], dtype=np.float64))
        first, last = self._slot_range(np.array(float(z_bounds[0])), np.array(float(z_bounds[1])))
        if first < self._next_close_j or last >= self._next_close_j + self._slot_cap:
            raise ValueError(
                f"Frame reaches slots {first:.0f}..{last:.0f}, outside the open slots "
                f"{self._next_close_j}..{self._next_close_j + self._slot_cap - 1}; frames must arrive in time order"
            )

        # Keep host staging buffers alive until the next frame upload/sync so async H2D copies never read freed memory.
        self._host_staging = (frame_c, t0_c, t1_c)
        self._d_frame.copy_to_device(frame_c, stream=self._stream)
        self._d_t0.copy_to_device(t0_c, stream=self._stream)
        self._d_t1.copy_to_device(t1_c, stream=self._stream)

        _cuda_splat_pixels[self._splat_grid, self._splat_block, self._stream](  # type: ignore[index]
            self._d_frame,
            self._d_t0,
            self._d_t1,
            self._d_knots,
            self._n_planes,
            self._t_first,
            self._t_last,
            self._first_span,
            self._last_span,
            self._d_m,
            self._d_g,
            self._d_ks,
            self._has_keystone,
            self._d_total,
            self._d_weight,
        )
        if self._ttl is not None:
            _accumulate_coverage(self.coverage, t0_c, t1_c, self._ttl)

    def close_all(self) -> Iterator[np.ndarray]:
        try:
            yield from self._close_and_emit(self._end_j)
        finally:
            self.release_device_buffers()
