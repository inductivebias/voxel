"""CUDA-accelerated PlaneAccumulator for free-run resampling in ome-zarr-writer."""

import math
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
from numba import cuda, float32

from ome_zarr_writer.preprocess import PreprocessConfig, _cuda_bin_dispatch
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
def _cuda_prep_row_bounds(
    t0: Any,
    t1: Any,
    knots: Any,
    n_knots: int,
    n_planes: float,
    t_first: float,
    t_last: float,
    first_span: float,
    last_span: float,
    out_z0: Any,
    out_z1: Any,
    out_jlo: Any,
    out_jhi: Any,
) -> None:
    """Compute per-row `(z0, z1, j_lo, j_hi)` once per row instead of once per pixel (~1500x fewer searches)."""
    y = cuda.grid(1)  # type: ignore[misc]
    if y >= t0.shape[0]:
        return
    t_start = t0[y]
    t_end = t1[y]
    if not (t_end > t_start):
        out_z0[y] = 0.0
        out_z1[y] = 0.0
        out_jlo[y] = 0
        out_jhi[y] = 0
        return
    z0 = _plane_coord(t_start, knots, n_knots, t_first, t_last, first_span, last_span)
    z1 = _plane_coord(t_end, knots, n_knots, t_first, t_last, first_span, last_span)
    lo_z = z0 if z0 >= 0.0 else 0.0  # noqa: FURB136
    hi_z = z1 if z1 <= n_planes else n_planes  # noqa: FURB136
    out_z0[y] = z0
    out_z1[y] = z1
    if hi_z <= lo_z:
        out_jlo[y] = 0
        out_jhi[y] = 0
        return
    zs = knots[1]
    j_lo = _searchsorted_right(zs, lo_z, 0, n_knots) - 1
    if j_lo < 0:  # noqa: PLR1730
        j_lo = 0
    j_hi = _searchsorted_right(zs, hi_z, j_lo, n_knots) + 1
    if j_hi > n_knots:  # noqa: PLR1730
        j_hi = n_knots
    if j_hi < j_lo + 2:
        j_hi = j_lo + 2 if j_lo + 2 <= n_knots else n_knots  # noqa: FURB136
    out_jlo[y] = j_lo
    out_jhi[y] = j_hi


@cuda.jit
def _cuda_splat_pixels(
    frame: Any,
    t0: Any,
    t1: Any,
    row_z0: Any,
    row_z1: Any,
    row_jlo: Any,
    row_jhi: Any,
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

    z0 = row_z0[y]
    z1 = row_z1[y]
    lo_z = z0 if z0 >= 0.0 else 0.0  # noqa: FURB136 - avoid Numba CUDA ol_max overload bug
    hi_z = z1 if z1 <= n_planes else n_planes  # noqa: FURB136
    if hi_z <= lo_z:
        return
    j_lo = int(row_jlo[y])
    j_hi = int(row_jhi[y])
    n_slots, out_h, out_w = total.shape
    g0, g1, g2 = g[0], g[1], g[2]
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
def _cuda_gather_splat_stage(
    frame: Any,
    t0: Any,
    t1: Any,
    row_z0: Any,
    row_z1: Any,
    row_jlo: Any,
    row_jhi: Any,
    knots: Any,
    n_planes: float,
    t_first: float,
    t_last: float,
    first_span: float,
    last_span: float,
    src_r: Any,
    src_c: Any,
    src_off: Any,
    g: Any,
    total: Any,
    weight: Any,
) -> None:
    """Zero-atomic gather splat for stage-frame mappings (`m[1, 2] == m[2, 2] == 0`).

    Each thread owns one output pixel `(u, v)` exclusively, bilinearly samples the binned
    frame at its precomputed inverse-affine + inverse-keystone sensor coordinate `(r, c)`,
    and accumulates with plain non-atomic additions.
    """
    v, u = cuda.grid(2)  # type: ignore[misc]
    n_slots, out_h, out_w = total.shape
    if u >= out_h or v >= out_w:
        return
    rf = src_r[u, v]
    cf = src_c[u, v]
    h, w_in = frame.shape
    if rf < float32(0.0) or rf > float32(h - 1) or cf < float32(0.0) or cf > float32(w_in - 1):
        return
    r0 = int(math.floor(rf))  # noqa: RUF046
    c0 = int(math.floor(cf))  # noqa: RUF046
    r1 = r0 + 1 if r0 + 1 < h else r0
    c1 = c0 + 1 if c0 + 1 < w_in else c0
    fr = rf - float32(r0)
    fc = cf - float32(c0)
    v00 = float32(frame[r0, c0])
    v01 = float32(frame[r0, c1])
    v10 = float32(frame[r1, c0])
    v11 = float32(frame[r1, c1])
    val = (v00 * (float32(1.0) - fc) + v01 * fc) * (float32(1.0) - fr) + (v10 * (float32(1.0) - fc) + v11 * fc) * fr

    ry = int(math.floor(rf + float32(0.5)))  # noqa: RUF046
    if ry < 0:
        ry = 0
    elif ry >= h:
        ry = h - 1
    t_start = t0[ry]
    t_end = t1[ry]
    if not (t_end > t_start):
        return
    z0 = row_z0[ry]
    z1 = row_z1[ry]
    lo_z = z0 if z0 >= 0.0 else 0.0  # noqa: FURB136
    hi_z = z1 if z1 <= n_planes else n_planes  # noqa: FURB136
    if hi_z <= lo_z:
        return
    j_lo = int(row_jlo[ry])
    j_hi = int(row_jhi[ry])
    inv_duration = 1.0 / (t_end - t_start)
    offset = float(src_off[u, v])
    skew_s = _skew_shift(g[0], g[1], g[2], u, v)

    k = int(math.floor(lo_z + offset))  # noqa: RUF046
    while k < hi_z + offset:
        k_lo = k - offset
        k_hi = k + 1.0 - offset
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
            slot = (k - skew_s) % n_slots
            total[slot, u, v] += float32(w * val)
            weight[slot, u, v] += w
        k += 1


def _build_stage_gather_lut(
    m: np.ndarray,
    out_shape: tuple[int, int, int],
    keystone: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Precompute `(src_r, src_c, src_off)` float32 LUTs for zero-atomic stage-frame gather, or None."""
    if abs(float(m[1, 2])) > 1e-12 or abs(float(m[2, 2])) > 1e-12:
        return None
    sub = m[1:3, 0:2]
    if abs(float(np.linalg.det(sub))) <= 1e-12:
        return None
    inv = np.linalg.inv(sub)
    _, out_h, out_w = out_shape
    us = np.arange(out_h, dtype=np.float64)[:, None] - float(m[1, 3])
    vs = np.arange(out_w, dtype=np.float64)[None, :] - float(m[2, 3])
    rw = inv[0, 0] * us + inv[0, 1] * vs
    cw = inv[1, 0] * us + inv[1, 1] * vs
    off = float(m[0, 0]) * rw + float(m[0, 1]) * cw + float(m[0, 3])
    if keystone is not None:
        ks = np.asarray(keystone, dtype=np.float64)
        r = rw.copy()
        c = cw.copy()
        for _ in range(4):
            uk = ks[0] * r + ks[1]
            vk = ks[2] * c + ks[3]
            r = rw - (ks[4] * uk * uk + ks[5] * uk * vk + ks[6] * vk * vk)
            c = cw - (ks[7] * uk * uk + ks[8] * uk * vk + ks[9] * vk * vk)
    else:
        r, c = rw, cw
    return (
        np.ascontiguousarray(r, dtype=np.float32),
        np.ascontiguousarray(c, dtype=np.float32),
        np.ascontiguousarray(off, dtype=np.float32),
    )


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
        self._d_z0: Any = _device_array(h, dtype=np.float64)
        self._d_z1: Any = _device_array(h, dtype=np.float64)
        self._d_jlo: Any = _device_array(h, dtype=np.int32)
        self._d_jhi: Any = _device_array(h, dtype=np.int32)
        self._row_grid = (h + 127) // 128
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
            "_d_z0",
            "_d_z1",
            "_d_jlo",
            "_d_jhi",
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

        _cuda_prep_row_bounds[self._row_grid, 128, self._stream](  # type: ignore[index]
            self._d_t0,
            self._d_t1,
            self._d_knots,
            self._d_knots.shape[1],
            self._n_planes,
            self._t_first,
            self._t_last,
            self._first_span,
            self._last_span,
            self._d_z0,
            self._d_z1,
            self._d_jlo,
            self._d_jhi,
        )
        _cuda_splat_pixels[self._splat_grid, self._splat_block, self._stream](  # type: ignore[index]
            self._d_frame,
            self._d_t0,
            self._d_t1,
            self._d_z0,
            self._d_z1,
            self._d_jlo,
            self._d_jhi,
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


class StreamingCudaResampler:
    """In-flight GPU pipeline: raw frame -> GPU pre-filter/binning -> GPU affine+keystone splat -> C1 planes.

    Encoder knots stream in incrementally via :meth:`append_encoder_trace` as the DAQ drains aligned
    sample blocks, so raw frames never hit disk or leave the GPU between preprocessing and resampling.
    """

    def __init__(
        self,
        raw_shape: tuple[int, int],
        matrix: np.ndarray,
        out_shape: tuple[int, int, int],
        *,
        first_plane: int,
        n_planes: int,
        first_boundary: float,
        plane_spacing: float,
        direction: Literal[1, -1] = 1,
        planned_speed: float = 100.0,
        exposure_s: float = 0.001,
        preprocess: PreprocessConfig | None = None,
        row_delay_s: np.ndarray | None = None,
        delta_s: float = 0.0,
        dtype: np.dtype | type = np.uint16,
        cval: float = 0.0,
        keystone: np.ndarray | None = None,
        initial_knot_cap: int = 131_072,
    ) -> None:
        raw_h, raw_w = raw_shape
        prep = preprocess if preprocess is not None else PreprocessConfig()
        self._preprocess = prep
        self._raw_shape = (raw_h, raw_w)
        binned_h = max(1, raw_h // prep.bin_y)
        binned_w = max(1, raw_w // prep.bin_x)
        self._binned_shape = (binned_h, binned_w)

        n_out, out_h, out_w = out_shape
        self.out_shape = out_shape
        self.first_plane = first_plane
        self.n_out = n_out
        self.n_planes = int(n_planes)
        self.dtype = np.dtype(dtype)
        self.rint, self._lo_val, self._hi_val = _int_bounds(self.dtype)
        self.cval = float(cval)

        self._first_boundary = float(first_boundary)
        self._plane_spacing = float(plane_spacing)
        self._direction = 1 if direction >= 0 else -1
        self._nominal_span = float(plane_spacing) / max(float(planned_speed), 1e-6)
        self._delta_s = float(delta_s)
        self._row_delay_s = (
            np.zeros(binned_h, dtype=np.float64)
            if row_delay_s is None
            else np.ascontiguousarray(row_delay_s, dtype=np.float64)
        )
        if self._row_delay_s.shape != (binned_h,):
            raise ValueError(f"row_delay_s shape {self._row_delay_s.shape} != ({binned_h},)")
        self._max_row_delay = float(np.max(self._row_delay_s)) if self._row_delay_s.size else 0.0

        m = np.ascontiguousarray(matrix, dtype=np.float64)
        g = _mapping_skew(m)
        self._g_host = g
        us = np.array([0, out_h - 1], dtype=np.float64)
        vs = np.array([0, out_w - 1], dtype=np.float64)
        shifts = np.floor(g[0] * us[:, None] + g[1] * vs[None, :] + g[2]).astype(np.int64)
        self._max_shift = int(shifts.max())
        self._min_shift = int(shifts.min())
        self._margin = math.ceil(abs(g[0]) + abs(g[1])) + 2

        frame_span = math.ceil(
            (float(exposure_s) + self._max_row_delay) * max(float(planned_speed), 1e-6) / plane_spacing
        )
        slot_cap = max(16, 2 * self._margin + frame_span + 16)
        ring_cap = max(8, self._max_shift - self._min_shift + 4)
        self._slot_cap = slot_cap
        self.n_slots = slot_cap
        self._ring_cap = ring_cap
        self.open_planes = ring_cap

        self._stream = cuda.stream()
        self._has_keystone = keystone is not None
        self._has_spatial_op = prep.has_spatial_op
        self._init_device_buffers(m, g, keystone, max(64, int(initial_knot_cap)))

        self._n_knots = 0
        self._peak_along = -math.inf
        self._prev_raw_t: float | None = None
        self._prev_raw_z: float | None = None
        self._started = False
        self._finished = False
        self._latest_enc_t = -math.inf
        self._t_first = 0.0
        self._t_last = 0.0
        self._first_span = self._nominal_span
        self._last_span = self._nominal_span

        self._next_close_j = min(first_plane - self._max_shift, -self._margin)
        self._end_j = first_plane + n_out - 1 - self._min_shift
        self._next_emit_p = 0

        self._splat_block = (32, 8)
        self._splat_grid = ((binned_w + 31) // 32, (binned_h + 7) // 8)
        self._close_grid = ((out_w + 31) // 32, (out_h + 7) // 8)
        self._row_grid = (binned_h + 127) // 128
        self._emit_batch = min(16, max(1, ring_cap // 4))
        self.frames_used = 0
        self.frames_skipped_window = 0

    def _init_device_buffers(self, m: np.ndarray, g: np.ndarray, keystone: np.ndarray | None, cap: int) -> None:
        _, out_h, out_w = self.out_shape
        raw_h, raw_w = self._raw_shape
        binned_h, binned_w = self._binned_shape
        self._d_m: Any = cuda.to_device(np.ascontiguousarray(m, dtype=np.float32))
        self._d_g: Any = cuda.to_device(g)
        ks_arr = (
            np.zeros(10, dtype=np.float32) if keystone is None else np.ascontiguousarray(keystone, dtype=np.float32)
        )
        self._d_ks: Any = cuda.to_device(ks_arr)
        self._d_total: Any = _device_array((self._slot_cap, out_h, out_w), dtype=np.float32)
        self._d_weight: Any = _device_array((self._slot_cap, out_h, out_w), dtype=np.float32)
        self._d_total[:] = 0.0
        self._d_weight[:] = 0.0
        self._d_out: Any = _device_array((self._ring_cap, out_h, out_w), dtype=self.dtype)
        self._d_raw: Any = _device_array((1, raw_h, raw_w), dtype=self.dtype)
        if self._has_spatial_op:
            self._d_binned_3d: Any = _device_array((1, binned_h, binned_w), dtype=self.dtype)
            self._d_binned: Any = self._d_binned_3d[0]
        else:
            self._d_binned_3d = self._d_raw
            self._d_binned = self._d_raw[0]
        self._d_t0: Any = _device_array(binned_h, dtype=np.float64)
        self._d_t1: Any = _device_array(binned_h, dtype=np.float64)
        self._d_z0: Any = _device_array(binned_h, dtype=np.float64)
        self._d_z1: Any = _device_array(binned_h, dtype=np.float64)
        self._d_jlo: Any = _device_array(binned_h, dtype=np.int32)
        self._d_jhi: Any = _device_array(binned_h, dtype=np.int32)
        lut = _build_stage_gather_lut(m, self.out_shape, keystone)
        self._use_gather = lut is not None
        if lut is not None:
            self._d_src_r: Any = cuda.to_device(lut[0])
            self._d_src_c: Any = cuda.to_device(lut[1])
            self._d_src_off: Any = cuda.to_device(lut[2])
        else:
            self._d_src_r = None
            self._d_src_c = None
            self._d_src_off = None
        self._host_staging: tuple[Any, ...] = ()
        # Reserve 1 extra trailing slot for a live flat-hold tail point when encoder pauses mid-sweep.
        self._knot_cap = cap
        self._knots_host = np.empty((2, cap), dtype=np.float64)
        self._d_knots: Any = _device_array((2, cap), dtype=np.float64)

    @property
    def latest_encoder_time_s(self) -> float:
        return self._latest_enc_t

    def release_device_buffers(self) -> None:
        """Release all CUDA device allocations owned by this streaming resampler."""
        self._host_staging = ()
        for attr in (
            "_d_knots",
            "_d_m",
            "_d_g",
            "_d_ks",
            "_d_total",
            "_d_weight",
            "_d_out",
            "_d_raw",
            "_d_binned_3d",
            "_d_binned",
            "_d_t0",
            "_d_t1",
            "_d_z0",
            "_d_z1",
            "_d_jlo",
            "_d_jhi",
            "_d_src_r",
            "_d_src_c",
            "_d_src_off",
        ):
            setattr(self, attr, None)
        flush_gpu_deallocations()

    def _ensure_knot_capacity(self, needed: int) -> None:
        if needed + 1 <= self._knot_cap:
            return
        new_cap = self._knot_cap
        while new_cap < needed + 1:
            new_cap *= 2
        new_host = np.empty((2, new_cap), dtype=np.float64)
        if self._n_knots:
            new_host[:, : self._n_knots] = self._knots_host[:, : self._n_knots]
        self._stream.synchronize()
        new_dev = _device_array((2, new_cap), dtype=np.float64)
        if self._n_knots:
            new_dev[0, : self._n_knots].copy_to_device(new_host[0, : self._n_knots], stream=self._stream)
            new_dev[1, : self._n_knots].copy_to_device(new_host[1, : self._n_knots], stream=self._stream)
        self._knots_host = new_host
        self._d_knots = new_dev
        self._knot_cap = new_cap

    def _extract_window_knots(self, new_t: np.ndarray, new_z: np.ndarray) -> tuple[list[float], list[float]]:
        out_t: list[float] = []
        out_z: list[float] = []
        n_planes_f = float(self.n_planes)
        for tk, zk in zip(new_t.tolist(), new_z.tolist(), strict=True):
            if self._finished:
                break
            if not self._started:
                if zk < 0.0:
                    self._prev_raw_t, self._prev_raw_z = tk, zk
                    continue
                if zk == 0.0 or self._prev_raw_t is None or self._prev_raw_z is None:
                    t0 = tk if zk == 0.0 else tk - zk * self._nominal_span
                else:
                    t0 = self._prev_raw_t + (0.0 - self._prev_raw_z) / (zk - self._prev_raw_z) * (tk - self._prev_raw_t)
                self._started, self._t_first = True, t0
                out_t.append(t0)
                out_z.append(0.0)
                self._prev_raw_t, self._prev_raw_z = t0, 0.0
                if zk <= 0.0:
                    continue
            prev_t = out_t[-1] if out_t else (self._knots_host[0, self._n_knots - 1] if self._n_knots else -math.inf)
            prev_z = out_z[-1] if out_z else (self._knots_host[1, self._n_knots - 1] if self._n_knots else 0.0)
            if zk >= n_planes_f:
                t_end = prev_t + (n_planes_f - prev_z) / (zk - prev_z) * (tk - prev_t) if zk > prev_z else tk
                if t_end > prev_t:
                    out_t.append(t_end)
                    out_z.append(n_planes_f)
                self._t_last, self._finished = t_end, True
                break
            if tk > prev_t:
                out_t.append(tk)
                out_z.append(zk)
            self._prev_raw_t, self._prev_raw_z = tk, zk
        return out_t, out_z

    def _update_end_spans(self, new_n: int) -> None:
        n_planes_f = float(self.n_planes)
        zs = self._knots_host[1, :new_n]
        ts = self._knots_host[0, :new_n]
        if zs[new_n - 1] >= 1.0:
            j1 = int(np.searchsorted(zs, 1.0, side="left"))
            if j1 > 0:
                t1 = float(np.interp(1.0, zs[j1 - 1 : j1 + 1], ts[j1 - 1 : j1 + 1]))
                if t1 > self._t_first:
                    self._first_span = t1 - self._t_first
        if self._finished and new_n >= 2:
            jl = int(np.searchsorted(zs, n_planes_f - 1.0, side="left"))
            if jl > 0:
                tl = float(np.interp(n_planes_f - 1.0, zs[jl - 1 : jl + 1], ts[jl - 1 : jl + 1]))
                if self._t_last > tl:
                    self._last_span = self._t_last - tl

    def append_encoder_trace(self, enc_t_s: np.ndarray, enc_um: np.ndarray) -> None:
        """Stream new encoder trace points `(t_s, um)` into the monotone GPU knot table."""
        t_arr = np.asarray(enc_t_s, dtype=np.float64)
        p_arr = np.asarray(enc_um, dtype=np.float64)
        if t_arr.size == 0:
            return
        finite = np.isfinite(t_arr) & np.isfinite(p_arr)
        if not np.all(finite):
            t_arr, p_arr = t_arr[finite], p_arr[finite]
            if t_arr.size == 0:
                return
        self._latest_enc_t = max(self._latest_enc_t, float(t_arr[-1]))
        if self._finished:
            return

        along = self._direction * p_arr
        running = np.maximum.accumulate(np.maximum(along, self._peak_along))
        keep = np.empty(running.size, dtype=bool)
        keep[0] = running[0] > self._peak_along
        if running.size > 1:
            keep[1:] = running[1:] > running[:-1]
        self._peak_along = float(running[-1])
        if not np.any(keep):
            return

        new_z = (running[keep] - self._direction * self._first_boundary) / self._plane_spacing
        out_t, out_z = self._extract_window_knots(t_arr[keep], new_z)
        if not out_t:
            return
        old_n = self._n_knots
        new_n = old_n + len(out_t)
        self._ensure_knot_capacity(new_n)
        self._knots_host[0, old_n:new_n] = out_t
        self._knots_host[1, old_n:new_n] = out_z
        self._d_knots[0, old_n:new_n].copy_to_device(self._knots_host[0, old_n:new_n], stream=self._stream)
        self._d_knots[1, old_n:new_n].copy_to_device(self._knots_host[1, old_n:new_n], stream=self._stream)
        self._n_knots = new_n
        self._update_end_spans(new_n)

    def _plane_coord_host(self, t: float) -> float:
        n = self._n_knots
        if n == 0:
            return -1.0
        times = self._knots_host[0, :n]
        zs = self._knots_host[1, :n]
        if t < self._t_first:
            return (t - self._t_first) / self._first_span
        if self._finished and t >= self._t_last:
            return float(self.n_planes) + (t - self._t_last) / self._last_span
        if t >= times[n - 1]:
            return float(zs[n - 1])
        return float(np.interp(t, times, zs))

    def _slot_range_scalar(self, z_lo: float, z_hi: float) -> tuple[int, int]:
        n_planes_f = float(self.n_planes)
        first = math.floor(max(0.0, min(z_lo, n_planes_f))) - self._margin
        last = math.ceil(max(0.0, min(z_hi, n_planes_f))) + self._margin
        return first, last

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

    def _emit_ready(self, *, force: bool = False) -> Iterator[np.ndarray]:
        ready = 0
        p = self._next_emit_p
        while p < self.n_out:
            needed_j = (self.first_plane + p) - self._min_shift
            if needed_j >= self._next_close_j:
                break
            ready += 1
            p += 1
        if ready == 0 or (not force and ready < self._emit_batch):
            return
        pending: list[np.ndarray] = []
        for _ in range(ready):
            pending.append(self._d_out[self._next_emit_p % self._ring_cap].copy_to_host(stream=self._stream))
            self._next_emit_p += 1
        self._stream.synchronize()
        yield from pending

    def _close_and_emit(self, stop_j: int, *, force_emit: bool = False) -> Iterator[np.ndarray]:
        end_j = min(stop_j, self._end_j)
        while self._next_close_j <= end_j:
            if self._next_emit_p < self.n_out:
                safe_j = (self._next_emit_p + self.first_plane) - self._max_shift + self._ring_cap - 1
                chunk_end = min(end_j, max(self._next_close_j, safe_j))
                must_drain = force_emit or chunk_end < end_j
            else:
                chunk_end = end_j
                must_drain = force_emit
            self._close_through(chunk_end)
            yield from self._emit_ready(force=must_drain)

    def splat_raw_frame(self, raw_frame: np.ndarray, frame_start_s: float, frame_end_s: float) -> Iterator[np.ndarray]:
        """Upload one raw frame, run fused GPU filter+bin and splat, and yield any finished C1 planes."""
        if raw_frame.shape != self._raw_shape:
            raise ValueError(f"raw_frame shape {raw_frame.shape} != expected {self._raw_shape}")
        if not (math.isfinite(frame_start_s) and math.isfinite(frame_end_s) and frame_end_s > frame_start_s):
            self.frames_skipped_window += 1
            return

        t0_min = frame_start_s + self._delta_s
        t1_max = frame_end_s + self._delta_s + self._max_row_delay
        if not self._started or self._n_knots == 0 or t1_max <= self._t_first:
            self.frames_skipped_window += 1
            return
        if self._finished and t0_min >= self._t_last:
            self.frames_skipped_window += 1
            yield from self._close_and_emit(self._end_j)
            return

        z_lo = self._plane_coord_host(t0_min)
        z_hi = self._plane_coord_host(t1_max)
        if z_hi <= 0.0 or z_lo >= float(self.n_planes):
            self.frames_skipped_window += 1
            if z_lo >= float(self.n_planes):
                yield from self._close_and_emit(self._end_j)
            return

        # Close completed slots strictly below this frame BEFORE splatting so the slot ring never wraps.
        first_slot, last_slot = self._slot_range_scalar(z_lo, z_hi)
        if first_slot - 1 >= self._next_close_j:
            yield from self._close_and_emit(first_slot - 1)
        if first_slot < self._next_close_j or last_slot >= self._next_close_j + self._slot_cap:
            raise ValueError(
                f"Frame reaches slots {first_slot}..{last_slot}, outside open slots "
                f"{self._next_close_j}..{self._next_close_j + self._slot_cap - 1}"
            )

        # Ensure live knot table covers up to t1_max with a flat-hold tail point if encoder hasn't ticked past it.
        eff_n_knots = self._n_knots
        t_last_arg = self._t_last if self._finished else float(self._knots_host[0, eff_n_knots - 1])
        if not self._finished and self._latest_enc_t > t_last_arg:
            hold_t = max(self._latest_enc_t, t1_max)
            hold_z = float(self._knots_host[1, eff_n_knots - 1])
            self._knots_host[0, eff_n_knots] = hold_t
            self._knots_host[1, eff_n_knots] = hold_z
            self._d_knots[0, eff_n_knots : eff_n_knots + 1].copy_to_device(
                self._knots_host[0, eff_n_knots : eff_n_knots + 1], stream=self._stream
            )
            self._d_knots[1, eff_n_knots : eff_n_knots + 1].copy_to_device(
                self._knots_host[1, eff_n_knots : eff_n_knots + 1], stream=self._stream
            )
            eff_n_knots += 1
            t_last_arg = hold_t

        frame_c = np.ascontiguousarray(raw_frame)
        t0 = np.ascontiguousarray(frame_start_s + self._delta_s + self._row_delay_s, dtype=np.float64)
        t1 = np.ascontiguousarray(frame_end_s + self._delta_s + self._row_delay_s, dtype=np.float64)
        self._host_staging = (frame_c, t0, t1)
        self._d_raw[0].copy_to_device(frame_c, stream=self._stream)
        if self._has_spatial_op:
            prep = self._preprocess
            _cuda_bin_dispatch(
                self._d_raw,
                self._d_binned_3d,
                1,
                self._binned_shape[0],
                self._binned_shape[1],
                prep.bin_y,
                prep.bin_x,
                prep.pre_filter,
                prep.filter_size,
                prep.bin_mode,
                prep.highpass_add,
                self.dtype,
                stream=self._stream,
            )
        self._d_t0.copy_to_device(t0, stream=self._stream)
        self._d_t1.copy_to_device(t1, stream=self._stream)
        _cuda_prep_row_bounds[self._row_grid, 128, self._stream](  # type: ignore[index]
            self._d_t0,
            self._d_t1,
            self._d_knots,
            eff_n_knots,
            float(self.n_planes),
            self._t_first,
            t_last_arg,
            self._first_span,
            self._last_span,
            self._d_z0,
            self._d_z1,
            self._d_jlo,
            self._d_jhi,
        )
        if self._use_gather:
            _cuda_gather_splat_stage[self._close_grid, self._splat_block, self._stream](  # type: ignore[index]
                self._d_binned,
                self._d_t0,
                self._d_t1,
                self._d_z0,
                self._d_z1,
                self._d_jlo,
                self._d_jhi,
                self._d_knots,
                float(self.n_planes),
                self._t_first,
                t_last_arg,
                self._first_span,
                self._last_span,
                self._d_src_r,
                self._d_src_c,
                self._d_src_off,
                self._d_g,
                self._d_total,
                self._d_weight,
            )
        else:
            _cuda_splat_pixels[self._splat_grid, self._splat_block, self._stream](  # type: ignore[index]
                self._d_binned,
                self._d_t0,
                self._d_t1,
                self._d_z0,
                self._d_z1,
                self._d_jlo,
                self._d_jhi,
                self._d_knots,
                float(self.n_planes),
                self._t_first,
                t_last_arg,
                self._first_span,
                self._last_span,
                self._d_m,
                self._d_g,
                self._d_ks,
                self._has_keystone,
                self._d_total,
                self._d_weight,
            )
        self.frames_used += 1

    def close_all(self) -> Iterator[np.ndarray]:
        """Flush all remaining open slots/planes and release GPU memory."""
        try:
            yield from self._close_and_emit(self._end_j, force_emit=True)
            yield from self._emit_ready(force=True)
        finally:
            self.release_device_buffers()
