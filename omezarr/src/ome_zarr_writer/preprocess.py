# pyright: reportArgumentType=false
"""2D spatial pre-filtering and rectangular binning (CPU & CUDA)."""

import logging
import math
import threading
import warnings
from typing import Any

import numba
import numpy as np
from numba import cuda, prange
from numba.core.errors import NumbaPerformanceWarning
from pydantic import ConfigDict, Field
from vxlib.schema import SparseModel

from ome_zarr_writer.dataset import BinningMode, PreFilterType

logging.getLogger("numba.cuda.cudadrv.driver").setLevel(logging.WARNING)

_PREFILTER_TO_CODE: dict[PreFilterType, int] = {
    PreFilterType.NONE: 0,
    PreFilterType.MEAN: 1,
    PreFilterType.GAUSSIAN: 2,
    PreFilterType.MEDIAN: 3,
    PreFilterType.HIGHPASS: 4,
}
_BINMODE_TO_CODE: dict[BinningMode, int] = {
    BinningMode.MEAN: 0,
    BinningMode.MEDIAN: 1,
    BinningMode.SUM: 2,
    BinningMode.MAX: 3,
    BinningMode.NEAREST: 4,
}
_THREADS_3D = (32, 8, 1)


class PreprocessConfig(SparseModel):
    """Frozen preprocessing & binning parameters shared across writer, slot, and GPU workspace."""

    model_config = ConfigDict(frozen=True)

    bin_y: int = Field(default=1, ge=1, le=16)
    bin_x: int = Field(default=1, ge=1, le=16)
    pre_filter: PreFilterType = PreFilterType.NONE
    filter_size: int = Field(default=3, ge=3, le=5)
    bin_mode: BinningMode = BinningMode.MEAN
    highpass_add: float = 100.0

    @property
    def has_spatial_op(self) -> bool:
        return self.bin_y > 1 or self.bin_x > 1 or self.pre_filter != PreFilterType.NONE

    def to_metadata(self) -> dict[str, Any] | None:
        if not self.has_spatial_op:
            return None
        meta: dict[str, Any] = {}
        if self.bin_y > 1 or self.bin_x > 1:
            meta.update(bin_y=self.bin_y, bin_x=self.bin_x, bin_mode=self.bin_mode.value)
        if self.pre_filter != PreFilterType.NONE:
            meta.update(pre_filter=self.pre_filter.value, filter_size=self.filter_size)
            if self.pre_filter == PreFilterType.HIGHPASS:
                meta["highpass_add"] = self.highpass_add
        return meta or None


def _dtype_int_bounds(dt: np.dtype) -> tuple[int, float]:
    if dt.kind in ("u", "i"):
        return 1, float(np.iinfo(dt).max)
    return 0, float("inf")


def _grid_3d(z: int, y: int, x: int) -> tuple[int, int, int]:
    tx, ty, tz = _THREADS_3D
    return (math.ceil(x / tx), math.ceil(y / ty), math.ceil(z / tz))


def _cuda_ready(use_gpu: bool | None) -> bool:
    if use_gpu is False:
        return False
    try:
        return bool(cuda.is_available() and len(cuda.gpus) > 0)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Scalar & device helpers shared by CPU and CUDA kernels
# ---------------------------------------------------------------------------


def _make_base_ops(jit_dec: Any) -> tuple[Any, Any, Any]:
    @jit_dec
    def _clamp(idx: int, hi: int) -> int:
        if idx < 0:
            return 0
        return hi - 1 if idx >= hi else idx

    @jit_dec
    def _sort_f32(buf: Any, count: int) -> None:
        for i in range(1, count):
            key = buf[i]
            j = i - 1
            while j >= 0 and buf[j] > key:
                buf[j + 1] = buf[j]
                j -= 1
            buf[j + 1] = key

    @jit_dec
    def _gauss_w(offset: int, filter_size: int) -> float:
        a = -offset if offset < 0 else offset
        if filter_size == 3:
            return 2.0 if a == 0 else 1.0
        return 6.0 if a == 0 else (4.0 if a == 1 else 1.0)

    return _clamp, _sort_f32, _gauss_w


def _make_pixel_eval(jit_dec: Any, clamp: Any, sort_f32: Any, gauss_w: Any) -> Any:
    @jit_dec
    def _eval_pixel(
        vol_in: Any,
        z: int,
        py: int,
        px: int,
        filter_mode: int,
        filter_size: int,
        highpass_add: float,
        med_buf: Any,
    ) -> float:
        if filter_mode == 0:
            return float(vol_in[z, py, px])
        _, y_in, x_in = vol_in.shape
        radius = filter_size // 2
        if filter_mode == 1:
            acc = 0.0
            for ky in range(-radius, radius + 1):
                sy = clamp(py + ky, y_in)
                for kx in range(-radius, radius + 1):
                    acc += float(vol_in[z, sy, clamp(px + kx, x_in)])
            return acc / float(filter_size * filter_size)
        if filter_mode in (2, 4):
            w1d = 4.0 if filter_size == 3 else 16.0
            acc = 0.0
            for ky in range(-radius, radius + 1):
                sy = clamp(py + ky, y_in)
                wy = gauss_w(ky, filter_size)
                for kx in range(-radius, radius + 1):
                    acc += float(vol_in[z, sy, clamp(px + kx, x_in)]) * wy * gauss_w(kx, filter_size)
            blur = acc / (w1d * w1d)
            return blur if filter_mode == 2 else (float(vol_in[z, py, px]) - blur + highpass_add)
        idx = 0
        for ky in range(-radius, radius + 1):
            sy = clamp(py + ky, y_in)
            for kx in range(-radius, radius + 1):
                med_buf[idx] = np.float32(vol_in[z, sy, clamp(px + kx, x_in)])
                idx += 1
        sort_f32(med_buf, idx)
        return float(med_buf[idx // 2])

    return _eval_pixel


def _make_block_reducer(jit_dec: Any) -> Any:
    clamp, sort_f32, gauss_w = _make_base_ops(jit_dec)
    eval_pixel = _make_pixel_eval(jit_dec, clamp, sort_f32, gauss_w)

    @jit_dec
    def _reduce_block(
        vol_in: Any,
        z: int,
        yo: int,
        xo: int,
        bin_y: int,
        bin_x: int,
        filter_mode: int,
        filter_size: int,
        bin_mode: int,
        highpass_add: float,
        is_int: int,
        max_val: float,
        med_buf: Any,
        bin_buf: Any,
    ) -> float:
        dy0 = (bin_y - 1) // 2 if bin_mode == 4 else 0
        dy1 = dy0 + 1 if bin_mode == 4 else bin_y
        dx0 = (bin_x - 1) // 2 if bin_mode == 4 else 0
        dx1 = dx0 + 1 if bin_mode == 4 else bin_x
        block_sum = 0.0
        block_max = -1e30
        b_count = 0
        for dy in range(dy0, dy1):
            for dx in range(dx0, dx1):
                val = eval_pixel(
                    vol_in, z, yo * bin_y + dy, xo * bin_x + dx, filter_mode, filter_size, highpass_add, med_buf
                )
                block_sum += val
                if val > block_max:  # noqa: PLR1730
                    block_max = val
                if bin_mode == 1 and b_count < bin_buf.shape[0]:
                    bin_buf[b_count] = np.float32(val)
                    b_count += 1
        if bin_mode == 0:
            res = block_sum / float(bin_y * bin_x)
        elif bin_mode == 1:
            sort_f32(bin_buf, b_count)
            mid = b_count // 2
            res = float(bin_buf[mid]) if b_count % 2 == 1 else 0.5 * (float(bin_buf[mid - 1]) + float(bin_buf[mid]))
        elif bin_mode == 3:
            res = block_max
        else:
            res = block_sum
        if is_int == 1:
            r = math.floor(res + 0.5)
            return 0.0 if r < 0.0 else (max_val if r > max_val else r)  # noqa: FURB136
        return res

    return _reduce_block


_cpu_reduce_block = _make_block_reducer(numba.njit)
_cuda_reduce_block = _make_block_reducer(cuda.jit(device=True, fastmath=True))


@cuda.jit(fastmath=True)
def _cuda_mean_bin_kernel(
    vol_in: Any,
    vol_out: Any,
    bin_y: int,
    bin_x: int,
    is_int: int,
    max_val: float,
) -> None:
    """Fast scalar-only mean-binning kernel without local-memory scratch arrays."""
    xo, yo, z = cuda.grid(3)  # type: ignore[misc]
    z_out, y_out, x_out = vol_out.shape
    if z >= z_out or yo >= y_out or xo >= x_out:
        return
    y0 = yo * bin_y
    x0 = xo * bin_x
    acc = numba.float32(0.0)
    for dy in range(bin_y):
        for dx in range(bin_x):
            acc += numba.float32(vol_in[z, y0 + dy, x0 + dx])
    res = acc / numba.float32(bin_y * bin_x)
    if is_int == 1:
        r = math.floor(res + numba.float32(0.5))
        max_f = numba.float32(max_val)
        res = numba.float32(0.0) if r < numba.float32(0.0) else (max_f if r > max_f else r)  # noqa: FURB136
    vol_out[z, yo, xo] = res


@cuda.jit(fastmath=True)
def _cuda_sum_bin_kernel(
    vol_in: Any,
    vol_out: Any,
    bin_y: int,
    bin_x: int,
    is_int: int,
    max_val: float,
) -> None:
    """Fast scalar-only sum-binning kernel without local-memory scratch arrays."""
    xo, yo, z = cuda.grid(3)  # type: ignore[misc]
    z_out, y_out, x_out = vol_out.shape
    if z >= z_out or yo >= y_out or xo >= x_out:
        return
    y0 = yo * bin_y
    x0 = xo * bin_x
    if is_int == 1:
        acc_u = numba.uint64(0)
        for dy in range(bin_y):
            for dx in range(bin_x):
                acc_u += numba.uint64(vol_in[z, y0 + dy, x0 + dx])
        max_u = numba.uint64(max_val)
        vol_out[z, yo, xo] = max_u if acc_u > max_u else acc_u  # noqa: FURB136
    else:
        acc_f = numba.float32(0.0)
        for dy in range(bin_y):
            for dx in range(bin_x):
                acc_f += numba.float32(vol_in[z, y0 + dy, x0 + dx])
        vol_out[z, yo, xo] = acc_f


@cuda.jit(device=True, inline=True)
def _cuda_median9_f32(  # noqa: C901 - optimal 19-CAS median-of-9 sorting network
    p0: float,
    p1: float,
    p2: float,
    p3: float,
    p4: float,
    p5: float,
    p6: float,
    p7: float,
    p8: float,
) -> Any:
    """Register-only optimal 19-CAS median-of-9 network (zero local memory)."""
    if p1 > p2:
        p1, p2 = p2, p1
    if p4 > p5:
        p4, p5 = p5, p4
    if p7 > p8:
        p7, p8 = p8, p7
    if p0 > p1:
        p0, p1 = p1, p0
    if p3 > p4:
        p3, p4 = p4, p3
    if p6 > p7:
        p6, p7 = p7, p6
    if p1 > p2:
        p1, p2 = p2, p1
    if p4 > p5:
        p4, p5 = p5, p4
    if p7 > p8:
        p7, p8 = p8, p7
    if p0 > p3:
        p0, p3 = p3, p0
    if p5 > p8:
        p5, p8 = p8, p5
    if p4 > p7:
        p4, p7 = p7, p4
    if p3 > p6:
        p3, p6 = p6, p3
    if p1 > p4:
        p1, p4 = p4, p1
    if p2 > p5:
        p2, p5 = p5, p2
    if p4 > p7:
        p4, p7 = p7, p4
    if p4 > p2:
        p4, p2 = p2, p4
    if p6 > p4:
        p6, p4 = p4, p6
    if p4 > p2:
        p4, p2 = p2, p4
    return p4


@cuda.jit(fastmath=True)
def _cuda_median3_bin_kernel(
    vol_in: Any,
    vol_out: Any,
    bin_y: int,
    bin_x: int,
    is_sum: int,
    is_int: int,
    max_val: float,
) -> None:
    """Fast register-only 3x3 median pre-filter + SUM/MEAN binning kernel."""
    xo, yo, z = cuda.grid(3)  # type: ignore[misc]
    z_out, y_out, x_out = vol_out.shape
    if z >= z_out or yo >= y_out or xo >= x_out:
        return
    y_in = vol_in.shape[1]
    x_in = vol_in.shape[2]
    y_last = y_in - 1
    x_last = x_in - 1
    y0 = yo * bin_y
    x0 = xo * bin_x
    acc = numba.float32(0.0)
    for dy in range(bin_y):
        py = y0 + dy
        ym = 0 if py == 0 else py - 1
        yp = y_last if py >= y_last else py + 1
        for dx in range(bin_x):
            px = x0 + dx
            xm = 0 if px == 0 else px - 1
            xp = x_last if px >= x_last else px + 1
            med = _cuda_median9_f32(
                numba.float32(vol_in[z, ym, xm]),
                numba.float32(vol_in[z, ym, px]),
                numba.float32(vol_in[z, ym, xp]),
                numba.float32(vol_in[z, py, xm]),
                numba.float32(vol_in[z, py, px]),
                numba.float32(vol_in[z, py, xp]),
                numba.float32(vol_in[z, yp, xm]),
                numba.float32(vol_in[z, yp, px]),
                numba.float32(vol_in[z, yp, xp]),
            )
            acc += med
    res = acc if is_sum == 1 else acc / numba.float32(bin_y * bin_x)
    if is_int == 1:
        r = math.floor(res + numba.float32(0.5))
        max_f = numba.float32(max_val)
        res = numba.float32(0.0) if r < numba.float32(0.0) else (max_f if r > max_f else r)  # noqa: FURB136
    vol_out[z, yo, xo] = res


@cuda.jit(fastmath=True)
def _cuda_prefilter_and_bin_kernel(
    vol_in: Any,
    vol_out: Any,
    bin_y: int,
    bin_x: int,
    filter_mode: int,
    filter_size: int,
    bin_mode: int,
    highpass_add: float,
    is_int: int,
    max_val: float,
) -> None:
    xo, yo, z = cuda.grid(3)  # type: ignore[misc]
    z_out, y_out, x_out = vol_out.shape
    if z >= z_out or yo >= y_out or xo >= x_out:
        return
    med_buf = cuda.local.array(25, numba.float32)  # type: ignore[misc]
    bin_buf = cuda.local.array(256, numba.float32)  # type: ignore[misc]  # supports up to 16x16 binning
    vol_out[z, yo, xo] = _cuda_reduce_block(
        vol_in,
        z,
        yo,
        xo,
        bin_y,
        bin_x,
        filter_mode,
        filter_size,
        bin_mode,
        highpass_add,
        is_int,
        max_val,
        med_buf,
        bin_buf,
    )


@numba.njit(parallel=True, cache=True)
def _cpu_prefilter_and_bin_kernel(
    vol_in: np.ndarray,
    vol_out: np.ndarray,
    bin_y: int,
    bin_x: int,
    filter_mode: int,
    filter_size: int,
    bin_mode: int,
    highpass_add: float,
    is_int: int,
    max_val: float,
) -> None:
    z_out, y_out, x_out = vol_out.shape
    for z in prange(z_out):
        med_buf = np.empty(25, dtype=np.float32)
        bin_buf = np.empty(max(64, bin_y * bin_x), dtype=np.float32)
        for yo in range(y_out):
            for xo in range(x_out):
                vol_out[z, yo, xo] = _cpu_reduce_block(
                    vol_in,
                    z,
                    yo,
                    xo,
                    bin_y,
                    bin_x,
                    filter_mode,
                    filter_size,
                    bin_mode,
                    highpass_add,
                    is_int,
                    max_val,
                    med_buf,
                    bin_buf,
                )


# ---------------------------------------------------------------------------
# Public host & device-dispatch entry points
# ---------------------------------------------------------------------------


_preprocess_lock = threading.Lock()
_d_in_cache: dict[np.dtype, Any] = {}
_d_out_cache: dict[np.dtype, Any] = {}


def _get_cached_device_buf(cache: dict[np.dtype, Any], shape: tuple[int, int, int], dtype: np.dtype) -> Any:
    """Return a reusable device array at least ``shape`` (avoids per-batch cuMemAlloc/cuMemFree)."""
    dt = np.dtype(dtype)
    buf = cache.get(dt)
    if buf is None or buf.shape[0] < shape[0] or buf.shape[1] < shape[1] or buf.shape[2] < shape[2]:
        new_shape = (
            max(shape[0], buf.shape[0] if buf is not None else 0),
            max(shape[1], buf.shape[1] if buf is not None else 0),
            max(shape[2], buf.shape[2] if buf is not None else 0),
        )
        buf = cuda.device_array(new_shape, dtype=dt)
        cache[dt] = buf
    return buf[: shape[0], : shape[1], : shape[2]]


def _cuda_bin_dispatch(
    d_in: Any,
    d_out: Any,
    z: int,
    y_out: int,
    x_out: int,
    bin_y: int,
    bin_x: int,
    pf: PreFilterType,
    filter_size: int,
    bm: BinningMode,
    highpass_add: float,
    dtype: np.dtype,
) -> None:
    is_int, max_val_f = _dtype_int_bounds(dtype)
    grid = _grid_3d(z, y_out, x_out)
    if pf is PreFilterType.NONE and bm is BinningMode.MEAN:
        _cuda_mean_bin_kernel[grid, _THREADS_3D](d_in, d_out, bin_y, bin_x, is_int, max_val_f)  # type: ignore[index]
    elif pf is PreFilterType.NONE and bm is BinningMode.SUM:
        _cuda_sum_bin_kernel[grid, _THREADS_3D](d_in, d_out, bin_y, bin_x, is_int, max_val_f)  # type: ignore[index]
    elif pf is PreFilterType.MEDIAN and filter_size == 3 and bm in (BinningMode.MEAN, BinningMode.SUM):
        _cuda_median3_bin_kernel[grid, _THREADS_3D](  # type: ignore[index]
            d_in, d_out, bin_y, bin_x, 1 if bm is BinningMode.SUM else 0, is_int, max_val_f
        )
    else:
        _cuda_prefilter_and_bin_kernel[grid, _THREADS_3D](  # type: ignore[index]
            d_in,
            d_out,
            bin_y,
            bin_x,
            _PREFILTER_TO_CODE[pf],
            filter_size,
            _BINMODE_TO_CODE[bm],
            float(highpass_add),
            is_int,
            max_val_f,
        )


def filter_and_bin_volume(
    vol: np.ndarray,
    *,
    bin_y: int = 1,
    bin_x: int = 1,
    pre_filter: PreFilterType | str = PreFilterType.NONE,
    filter_size: int = 3,
    bin_mode: BinningMode | str = BinningMode.MEAN,
    highpass_add: float = 100.0,
    use_gpu: bool | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a 2D spatial pre-filter and rectangular ``(bin_y, bin_x)`` reduction to a 3D volume ``(Z, Y, X)``."""
    pf = PreFilterType(pre_filter) if not isinstance(pre_filter, PreFilterType) else pre_filter
    bm = BinningMode(bin_mode) if not isinstance(bin_mode, BinningMode) else bin_mode
    if bin_y < 1 or bin_x < 1:
        raise ValueError(f"bin_y and bin_x must be >= 1, got ({bin_y}, {bin_x})")
    if filter_size not in (3, 5):
        raise ValueError(f"filter_size must be 3 or 5, got {filter_size}")
    if bin_y == 1 and bin_x == 1 and pf == PreFilterType.NONE:
        if out is not None:
            np.copyto(out, vol)
            return out
        return vol
    z, y_in, x_in = vol.shape
    y_out, x_out = y_in // bin_y, x_in // bin_x
    if y_out < 1 or x_out < 1:
        raise ValueError(f"Input shape {(y_in, x_in)} is smaller than bin factors {(bin_y, bin_x)}")
    if out is None:
        out = np.empty((z, y_out, x_out), dtype=vol.dtype)
    elif out.shape != (z, y_out, x_out):
        raise ValueError(f"out shape {out.shape} does not match expected {(z, y_out, x_out)}")
    args = (
        int(bin_y),
        int(bin_x),
        _PREFILTER_TO_CODE[pf],
        int(filter_size),
        _BINMODE_TO_CODE[bm],
        float(highpass_add),
        *_dtype_int_bounds(vol.dtype),
    )
    if _cuda_ready(use_gpu):
        vol_c = np.ascontiguousarray(vol)
        with _preprocess_lock, warnings.catch_warnings():
            warnings.simplefilter("ignore", NumbaPerformanceWarning)
            d_in = _get_cached_device_buf(_d_in_cache, (z, y_in, x_in), vol_c.dtype)
            d_out = _get_cached_device_buf(_d_out_cache, (z, y_out, x_out), vol_c.dtype)
            d_in.copy_to_device(vol_c)
            _cuda_bin_dispatch(
                d_in,
                d_out,
                z,
                y_out,
                x_out,
                int(bin_y),
                int(bin_x),
                pf,
                int(filter_size),
                bm,
                float(highpass_add),
                vol_c.dtype,
            )
            d_out.copy_to_host(out)
        return out
    _cpu_prefilter_and_bin_kernel(np.ascontiguousarray(vol), out, *args)
    return out


def filter_and_bin_2d(
    frame: np.ndarray,
    *,
    bin_y: int = 1,
    bin_x: int = 1,
    pre_filter: PreFilterType | str = PreFilterType.NONE,
    filter_size: int = 3,
    bin_mode: BinningMode | str = BinningMode.MEAN,
    highpass_add: float = 100.0,
    use_gpu: bool | None = None,
) -> np.ndarray:
    """Apply a 2D spatial pre-filter and rectangular ``(bin_y, bin_x)`` reduction to a 2D frame ``(Y, X)``."""
    pf = PreFilterType(pre_filter) if not isinstance(pre_filter, PreFilterType) else pre_filter
    bm = BinningMode(bin_mode) if not isinstance(bin_mode, BinningMode) else bin_mode
    if bin_y == 1 and bin_x == 1 and pf == PreFilterType.NONE:
        return frame
    return filter_and_bin_volume(
        np.ascontiguousarray(frame).reshape((1, *frame.shape)),
        bin_y=bin_y,
        bin_x=bin_x,
        pre_filter=pf,
        filter_size=filter_size,
        bin_mode=bm,
        highpass_add=highpass_add,
        use_gpu=use_gpu,
    )[0]
