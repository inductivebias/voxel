"""CUDA-accelerated PlaneAccumulator for free-run resampling in ome-zarr-writer."""

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from numba import cuda, float32


def gpu_resample_available() -> bool:
    """Return True when a CUDA device is usable via numba.cuda."""
    try:
        return bool(cuda.is_available() and len(cuda.gpus) > 0)
    except Exception:
        return False


@cuda.jit(device=True)
def _searchsorted_left(arr: Any, val: float) -> int:
    lo = 0
    hi = arr.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@cuda.jit(device=True)
def _searchsorted_right(arr: Any, val: float) -> int:
    lo = 0
    hi = arr.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@cuda.jit(device=True)
def _end_spans(knots: Any) -> tuple[float, float]:
    times = knots[0]
    zs = knots[1]
    n = times.shape[0]
    j1 = _searchsorted_left(zs, 1.0)
    jl = _searchsorted_left(zs, zs[n - 1] - 1.0)
    return times[j1] - times[0], times[n - 1] - times[jl]


@cuda.jit(device=True)
def _plane_coordinate(t: float, knots: Any) -> float:
    times = knots[0]
    zs = knots[1]
    n = times.shape[0]
    if t < times[0]:
        first, _ = _end_spans(knots)
        return (t - times[0]) / first
    if t >= times[n - 1]:
        _, last = _end_spans(knots)
        return zs[n - 1] + (t - times[n - 1]) / last
    i = _searchsorted_right(times, t) - 1
    return zs[i] + (t - times[i]) / (times[i + 1] - times[i]) * (zs[i + 1] - zs[i])


@cuda.jit(device=True)
def _plane_time(z: float, knots: Any) -> float:
    times = knots[0]
    zs = knots[1]
    n = times.shape[0]
    if z <= 0.0:
        first, _ = _end_spans(knots)
        return times[0] + z * first
    if z >= zs[n - 1]:
        _, last = _end_spans(knots)
        return times[n - 1] + (z - zs[n - 1]) * last
    i = _searchsorted_right(zs, z) - 1
    dz = zs[i + 1] - zs[i]
    if dz <= 0.0:
        return times[i]
    return times[i] + (z - zs[i]) / dz * (times[i + 1] - times[i])


@cuda.jit(device=True)
def _two_tap(coord: float) -> tuple[int, float, float]:
    i = int(math.floor(coord))  # noqa: RUF046 - Numba CUDA floor returns float unless cast
    f = coord - i
    return i, 1.0 - f, f


@cuda.jit(device=True)
def _skew_shift(g0: float, g1: float, g2: float, u: int, v: int) -> int:
    return int(math.floor(g0 * u + g1 * v + g2))  # noqa: RUF046


@cuda.jit
def _cuda_compute_row_pieces(
    t0: Any,
    t1: Any,
    z0_arr: Any,
    z1_arr: Any,
    knots: Any,
    m: Any,
    g: Any,
    n_slots: int,
    out_h: int,
    out_count: Any,
    out_slot: Any,
    out_uu: Any,
    out_iv: Any,
    out_w0: Any,
    out_w1: Any,
) -> None:
    y = cuda.grid(1)  # type: ignore[misc]
    height = t0.shape[0]
    if y >= height:
        return
    t_start = t0[y]
    t_end = t1[y]
    if not (t_end > t_start):
        out_count[y] = 0
        return

    n_planes = knots[1, knots.shape[1] - 1]
    z0 = z0_arr[y]
    z1 = z1_arr[y]
    lo_z = z0 if z0 >= 0.0 else 0.0  # noqa: FURB136 - avoid Numba CUDA ol_max overload bug
    hi_z = z1 if z1 <= n_planes else n_planes  # noqa: FURB136
    inv_duration = 1.0 / (t_end - t_start)

    offset = m[0, 0] * y + m[0, 3]
    k = int(math.floor(lo_z + offset))  # noqa: RUF046
    max_items = out_slot.shape[1]
    idx = 0
    g0, g1, g2 = g[0], g[1], g[2]
    while k < hi_z + offset and idx < max_items:
        k_lo = k - offset
        k_hi = k + 1.0 - offset
        lo = lo_z if lo_z >= k_lo else k_lo  # noqa: FURB136
        hi = hi_z if hi_z <= k_hi else k_hi  # noqa: FURB136
        if hi > lo:
            t_lo = t_start if lo == z0 else _plane_time(lo, knots)
            t_hi = t_end if hi == z1 else _plane_time(hi, knots)
            w = (t_hi - t_lo) * inv_duration
            d = 0.5 * (lo + hi) + offset - (k + 0.5)
            iu, wu0, wu1 = _two_tap(m[1, 0] * y + m[1, 2] * d + m[1, 3])
            iv, wv0, wv1 = _two_tap(m[2, 0] * y + m[2, 2] * d + m[2, 3])
            for du in range(2):
                uu = iu + du
                wu = (wu0 if du == 0 else wu1) * w
                if wu <= 0.0 or uu < 0 or uu >= out_h or idx >= max_items:
                    continue
                slot = (k - _skew_shift(g0, g1, g2, uu, 0)) % n_slots
                out_slot[y, idx] = slot
                out_uu[y, idx] = uu
                out_iv[y, idx] = iv
                out_w0[y, idx] = float32(wu * wv0)
                out_w1[y, idx] = float32(wu * wv1)
                idx += 1
        k += 1
    out_count[y] = idx


@cuda.jit
def _cuda_splat_uniform_rows(
    frame: Any,
    row_count: Any,
    row_slot: Any,
    row_uu: Any,
    row_iv: Any,
    row_w0: Any,
    row_w1: Any,
    total: Any,
    weight: Any,
) -> None:
    x, y = cuda.grid(2)  # type: ignore[misc]
    height, width = frame.shape
    if y >= height or x >= width:
        return
    count = row_count[y]
    if count <= 0:
        return
    val = float32(frame[y, x])
    out_w = total.shape[2]
    for i in range(count):
        slot = row_slot[y, i]
        uu = row_uu[y, i]
        iv = row_iv[y, i]
        w0 = row_w0[y, i]
        w1 = row_w1[y, i]
        v0 = x + iv
        if w0 > 0.0 and 0 <= v0 < out_w:
            cuda.atomic.add(total, (slot, uu, v0), float32(w0 * val))  # type: ignore[attr-defined]
            cuda.atomic.add(weight, (slot, uu, v0), float32(w0))  # type: ignore[attr-defined]
        v1 = v0 + 1
        if w1 > 0.0 and 0 <= v1 < out_w:
            cuda.atomic.add(total, (slot, uu, v1), float32(w1 * val))  # type: ignore[attr-defined]
            cuda.atomic.add(weight, (slot, uu, v1), float32(w1))  # type: ignore[attr-defined]


@cuda.jit
def _cuda_splat_pixels(
    frame: Any,
    t0: Any,
    t1: Any,
    z0_arr: Any,
    z1_arr: Any,
    knots: Any,
    m: Any,
    g: Any,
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
    n_planes = knots[1, knots.shape[1] - 1]
    g0, g1, g2 = g[0], g[1], g[2]

    z0 = z0_arr[y]
    z1 = z1_arr[y]
    lo_z = z0 if z0 >= 0.0 else 0.0  # noqa: FURB136
    hi_z = z1 if z1 <= n_planes else n_planes  # noqa: FURB136
    inv_duration = 1.0 / (t_end - t_start)

    val = float(frame[y, x])
    offset = m[0, 0] * y + m[0, 1] * x + m[0, 3]
    k = int(math.floor(lo_z + offset))  # noqa: RUF046
    while k < hi_z + offset:
        k_lo = k - offset
        k_hi = k + 1.0 - offset
        lo = lo_z if lo_z >= k_lo else k_lo  # noqa: FURB136
        hi = hi_z if hi_z <= k_hi else k_hi  # noqa: FURB136
        if hi > lo:
            t_lo = t_start if lo == z0 else _plane_time(lo, knots)
            t_hi = t_end if hi == z1 else _plane_time(hi, knots)
            w = (t_hi - t_lo) * inv_duration
            d = 0.5 * (lo + hi) + offset - (k + 0.5)
            iu, wu0, wu1 = _two_tap(m[1, 0] * y + m[1, 1] * x + m[1, 2] * d + m[1, 3])
            iv, wv0, wv1 = _two_tap(m[2, 0] * y + m[2, 1] * x + m[2, 2] * d + m[2, 3])
            for du in range(2):
                uu = iu + du
                wu = (wu0 if du == 0 else wu1) * w
                if wu <= 0.0 or uu < 0 or uu >= out_h:
                    continue
                for dv in range(2):
                    vv = iv + dv
                    wv = wu * (wv0 if dv == 0 else wv1)
                    if wv <= 0.0 or vv < 0 or vv >= out_w:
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
            out[p % ring, u, v] = math.floor(value + 0.5) if value >= 0.0 else math.ceil(value - 0.5)
        else:
            out[p % ring, u, v] = value
    total[slot, u, v] = 0.0
    weight[slot, u, v] = 0.0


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
    ) -> None:
        n_out, out_h, out_w = out_shape
        self.out_shape = out_shape
        self.first_plane = first_plane
        self.n_out = n_out
        self.dtype = np.dtype(dtype)
        self.rint = np.issubdtype(self.dtype, np.integer)
        self.cval = float(cval)

        m = np.ascontiguousarray(matrix, dtype=np.float64)
        k = np.ascontiguousarray(knots, dtype=np.float64)
        # Same slot geometry as CPU PlaneAccumulator
        # g = mapping coefficients for shift(u, v) = floor(g0*u + g1*v + g2)
        a_mat = m[1:3, 0:2]
        c_vec = m[0, 0:2]
        t_yx = np.linalg.solve(a_mat.T, c_vec)
        g = np.array(
            [t_yx[0], t_yx[1], m[0, 3] - t_yx[0] * m[1, 3] - t_yx[1] * m[2, 3]],
            dtype=np.float64,
        )
        self._g_host = g

        # Slot capacity only needs to cover one exposure's Z' span + skew margin (~8-16 slots)
        slot_cap = 16

        us = np.array([0, out_h - 1], dtype=np.float64)
        vs = np.array([0, out_w - 1], dtype=np.float64)
        shifts = np.floor(g[0] * us[:, None] + g[1] * vs[None, :] + g[2]).astype(np.int64)
        self._max_shift = int(shifts.max())
        self._min_shift = int(shifts.min())
        self._margin = math.ceil(abs(g[0]) + abs(g[1])) + 2
        ring_cap = max(8, self._max_shift - self._min_shift + 4)

        self._knots_host = k
        self._d_knots = cuda.to_device(k)
        self._d_m = cuda.to_device(m)
        self._d_g = cuda.to_device(g)
        self._d_total = _device_array((slot_cap, out_h, out_w), dtype=np.float32)
        self._d_weight = _device_array((slot_cap, out_h, out_w), dtype=np.float32)
        self._d_total[:] = 0.0
        self._d_weight[:] = 0.0
        self._d_out = _device_array((ring_cap, out_h, out_w), dtype=self.dtype)

        h, w = in_shape
        self._d_frame = _device_array((h, w), dtype=self.dtype)
        self._d_t0 = _device_array(h, dtype=np.float64)
        self._d_t1 = _device_array(h, dtype=np.float64)
        self._d_z0 = _device_array(h, dtype=np.float64)
        self._d_z1 = _device_array(h, dtype=np.float64)
        self._first_span = float(k[0, np.searchsorted(k[1], 1.0, side="left")] - k[0, 0])
        self._last_span = float(k[0, -1] - k[0, np.searchsorted(k[1], k[1, -1] - 1.0, side="left")])

        self._stream = cuda.stream()
        self._slot_cap = slot_cap
        self.n_slots = slot_cap
        self._ring_cap = ring_cap
        self.open_planes = ring_cap
        self._next_close_j = min(first_plane - self._max_shift, -self._margin)
        self._end_j = first_plane + n_out - 1 - self._min_shift
        self._next_emit_p = 0
        self._n_planes = float(k[1, -1])

        self._uniform_rows = bool(
            abs(m[0, 1]) < 1e-12 and abs(m[1, 1]) < 1e-12 and abs(m[2, 1] - 1.0) < 1e-9 and abs(g[1]) < 1e-12
        )
        if self._uniform_rows:
            max_items = 24
            self._d_row_count = _device_array(h, dtype=np.int32)
            self._d_row_slot = _device_array((h, max_items), dtype=np.int32)
            self._d_row_uu = _device_array((h, max_items), dtype=np.int32)
            self._d_row_iv = _device_array((h, max_items), dtype=np.int32)
            self._d_row_w0 = _device_array((h, max_items), dtype=np.float32)
            self._d_row_w1 = _device_array((h, max_items), dtype=np.float32)
            self._row_grid = (h + 127) // 128

        self._splat_block = (32, 8)
        self._splat_grid = ((w + 31) // 32, (h + 7) // 8)
        self._close_grid = ((out_w + 31) // 32, (out_h + 7) // 8)
        self.coverage = np.zeros((int(self._n_planes), h), dtype=np.float64)

    def _emit_ready(self) -> Iterator[np.ndarray]:
        while self._next_emit_p < self.n_out:
            p_abs = self.first_plane + self._next_emit_p
            needed_j = p_abs - self._min_shift
            if needed_j >= self._next_close_j:
                break
            plane = self._d_out[self._next_emit_p % self._ring_cap].copy_to_host(stream=self._stream)
            self._stream.synchronize()
            yield plane
            self._next_emit_p += 1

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

    def close_before(self, z_lo: float) -> Iterator[np.ndarray]:
        safe_j = math.floor(float(z_lo)) - self._margin
        if safe_j >= self._next_close_j:
            self._close_through(safe_j)
            return self._emit_ready()
        return iter(())

    def add(self, frame: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> None:
        t0_c = np.ascontiguousarray(t0, dtype=np.float64)
        t1_c = np.ascontiguousarray(t1, dtype=np.float64)
        z0_c = self._plane_coords_host(t0_c)
        z1_c = self._plane_coords_host(t1_c)

        self._d_frame.copy_to_device(np.ascontiguousarray(frame), stream=self._stream)
        self._d_t0.copy_to_device(t0_c, stream=self._stream)
        self._d_t1.copy_to_device(t1_c, stream=self._stream)
        self._d_z0.copy_to_device(z0_c, stream=self._stream)
        self._d_z1.copy_to_device(z1_c, stream=self._stream)

        if self._uniform_rows:
            _cuda_compute_row_pieces[self._row_grid, 128, self._stream](  # type: ignore[index]
                self._d_t0,
                self._d_t1,
                self._d_z0,
                self._d_z1,
                self._d_knots,
                self._d_m,
                self._d_g,
                self._slot_cap,
                self.out_shape[1],
                self._d_row_count,
                self._d_row_slot,
                self._d_row_uu,
                self._d_row_iv,
                self._d_row_w0,
                self._d_row_w1,
            )
            _cuda_splat_uniform_rows[self._splat_grid, self._splat_block, self._stream](  # type: ignore[index]
                self._d_frame,
                self._d_row_count,
                self._d_row_slot,
                self._d_row_uu,
                self._d_row_iv,
                self._d_row_w0,
                self._d_row_w1,
                self._d_total,
                self._d_weight,
            )
        else:
            _cuda_splat_pixels[self._splat_grid, self._splat_block, self._stream](  # type: ignore[index]
                self._d_frame,
                self._d_t0,
                self._d_t1,
                self._d_z0,
                self._d_z1,
                self._d_knots,
                self._d_m,
                self._d_g,
                self._d_total,
                self._d_weight,
            )

    def close_all(self) -> Iterator[np.ndarray]:
        self._close_through(self._end_j)
        return self._emit_ready()

    def add_frame(self, frame: np.ndarray, t0: np.ndarray, t1: np.ndarray) -> Iterator[np.ndarray]:
        self.add(frame, t0, t1)
        return self.close_before(float(self._plane_coords_host(np.atleast_1d(float(t0.min())))[0]))

    def close(self) -> Iterator[np.ndarray]:
        return self.close_all()
