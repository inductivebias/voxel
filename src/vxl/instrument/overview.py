"""Standalone continuous 2D overview sweep and shared sweep/OME-Zarr primitives."""

import asyncio
import contextlib
import json
import logging
import math
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tensorstore as ts

from vxl.devices.camera.base import TriggerMode
from vxl.devices.daq.recording import FreeRunArm
from vxl.instrument.free_run import match_frames
from vxl.preview.protocol import PreviewFrame

_cuda: Any
try:
    from numba import cuda as _cuda

    logging.getLogger("numba.cuda.cudadrv.driver").setLevel(logging.WARNING)
    _HAS_CUDA = bool(_cuda.is_available() and len(_cuda.gpus) > 0)
except Exception:
    _cuda = None
    _HAS_CUDA = False

if _HAS_CUDA:

    @_cuda.jit
    def _splat_frame_2d_kernel(
        frame: Any,
        sum_grid: Any,
        wgt_grid: Any,
        c0: float,
        r0: float,
        base_xg: float,
        base_yg: float,
        dxg_dc: float,
        dxg_dr: float,
        dyg_dc: float,
        dyg_dr: float,
    ) -> None:
        r, c = _cuda.grid(2)
        h, w = frame.shape
        if r >= h or c >= w:
            return
        xg = base_xg + dxg_dc * (c - c0) + dxg_dr * (r - r0)
        yg = base_yg + dyg_dc * (c - c0) + dyg_dr * (r - r0)
        ix0, iy0 = int(math.floor(xg)), int(math.floor(yg))  # noqa: RUF046
        fx, fy = xg - ix0, yg - iy0
        val = float(frame[r, c])
        ny, nx = sum_grid.shape
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            iy = iy0 + dy
            if 0 <= iy < ny:
                for dx, wx in ((0, 1.0 - fx), (1, fx)):
                    ix = ix0 + dx
                    wgt = wy * wx
                    if 0 <= ix < nx and wgt > 0.0:
                        _cuda.atomic.add(sum_grid, (iy, ix), val * wgt)
                        _cuda.atomic.add(wgt_grid, (iy, ix), wgt)


@dataclass(frozen=True)
class AxisMotionSnapshot:
    """Saved motion limits for one stage axis."""

    speed: float | None
    acceleration: float | None
    ramptime_ms: float | None


async def _get_axis_prop(axis: Any, name: str) -> float | None:
    if hasattr(axis, "props"):
        with contextlib.suppress(Exception):
            val = await axis.props.get_value(name)
            return float(val) if val is not None else None
    if name == "speed" and hasattr(axis, "get_speed"):
        with contextlib.suppress(Exception):
            val = await axis.get_speed()
            return float(val) if val is not None else None
    return None


async def capture_axis_motion(axis: Any) -> AxisMotionSnapshot:
    """Snapshot `(speed, acceleration, ramptime_ms)` of one stage axis."""
    return AxisMotionSnapshot(
        speed=await _get_axis_prop(axis, "speed"),
        acceleration=await _get_axis_prop(axis, "acceleration"),
        ramptime_ms=await _get_axis_prop(axis, "ramptime_ms"),
    )


async def set_axis_motion(
    axis: Any, *, speed: float | None = None, acceleration: float | None = None, ramptime_ms: float | None = None
) -> None:
    """Update motion parameters supported by ``axis``, suppressing unsupported properties."""
    if hasattr(axis, "props"):
        for key, val in (("speed", speed), ("acceleration", acceleration), ("ramptime_ms", ramptime_ms)):
            if val is not None:
                with contextlib.suppress(Exception):
                    await axis.props.set(**{key: val})
    elif speed is not None and hasattr(axis, "set_speed"):
        await axis.set_speed(speed)


@contextlib.asynccontextmanager
async def saved_stage_motion(stage: Any) -> AsyncIterator[dict[str, AxisMotionSnapshot]]:
    """Capture X/Y/Z axis motion settings on entry and always restore them on exit."""
    prev = {name: await capture_axis_motion(getattr(stage, name)) for name in ("x", "y", "z")}
    try:
        yield prev
    finally:
        for name, snap in prev.items():
            await set_axis_motion(
                getattr(stage, name), speed=snap.speed, acceleration=snap.acceleration, ramptime_ms=snap.ramptime_ms
            )


@contextlib.asynccontextmanager
async def active_lasers(lasers: Sequence[Any]) -> AsyncIterator[None]:
    """Enable all lasers on entry and always disable them on exit."""
    try:
        for laser in lasers:
            await (laser.enable_laser_output() if hasattr(laser, "enable_laser_output") else laser.enable_output())
        yield
    finally:
        await asyncio.gather(
            *(
                laser.disable_laser_output() if hasattr(laser, "disable_laser_output") else laser.disable_output()
                for laser in lasers
            ),
            return_exceptions=True,
        )


@contextlib.asynccontextmanager
async def preview_subscriptions(cameras: Mapping[str, Any], on_frame: Callable[[str, Any], Any]) -> AsyncIterator[None]:
    """Start preview and subscribe ``on_frame(ch_id, frame)`` for every camera, always cleaning up."""
    unsubscribes: list[Callable[[], None]] = []
    started_cams: list[Any] = []
    try:
        for ch_id, cam in cameras.items():
            await cam.start_preview(TriggerMode.OFF)
            started_cams.append(cam)

            async def _cb(frame: Any, _cid: str = ch_id) -> None:
                res = on_frame(_cid, frame)
                if asyncio.iscoroutine(res):
                    await res

            if hasattr(cam, "subscribe"):
                unsubscribes.append(cam.subscribe("preview", _cb))
            elif hasattr(cam, "preview_frames"):
                unsubscribes.append(cam.preview_frames.subscribe(_cb))
        yield
    finally:
        for unsub in unsubscribes:
            with contextlib.suppress(Exception):
                unsub()
        if started_cams:
            await asyncio.gather(*(cam.stop_preview() for cam in started_cams), return_exceptions=True)


def decode_frame(frame: Any) -> np.ndarray:
    """Decode a packed ``PreviewFrame`` or return a NumPy view of a raw frame object."""
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return PreviewFrame.from_packed(frame).decode()
    return np.asarray(getattr(frame, "data", frame))


async def poll_axis_trace(
    axis: Any,
    stop_flag: asyncio.Event,
    trace_t: list[float],
    trace_p: list[float],
    *,
    interval_s: float = 0.015,
    on_tick: Callable[[float, float], None] | None = None,
) -> None:
    """Poll ``axis.get_position()`` into ``(trace_t, trace_p)`` until ``stop_flag`` is set."""
    while not stop_flag.is_set():
        if hasattr(axis, "get_position"):
            with contextlib.suppress(Exception):
                pos = float(await axis.get_position())
                now_t = time.monotonic()
                trace_t.append(now_t)
                trace_p.append(pos)
                if on_tick is not None:
                    on_tick(now_t, pos)
        await asyncio.sleep(interval_s)


async def clamp_axis_span(
    axis: Any, lo_req: float, hi_req: float, *, margin_um: float = 0.0, name: str = "x"
) -> tuple[float, float]:
    """Clamp ``[lo_req - margin_um, hi_req + margin_um]`` to ``axis`` limits and validate non-empty."""
    lower = float(await axis.get_lower_limit()) if hasattr(axis, "get_lower_limit") else -1e9
    upper = float(await axis.get_upper_limit()) if hasattr(axis, "get_upper_limit") else 1e9
    lo, hi = max(lower, min(lo_req, hi_req) - margin_um), min(upper, max(lo_req, hi_req) + margin_um)
    if lo > hi:
        raise ValueError(f"Requested {name} range ({lo_req}, {hi_req}) lies outside stage limits ({lower}, {upper})")
    return lo, hi


async def move_abs_cancellable(axis: Any, pos: float, cancel_event: asyncio.Event | None) -> None:
    """Move ``axis`` to ``pos``, calling ``axis.halt()`` immediately if ``cancel_event`` fires mid-move."""
    if cancel_event is None:
        await axis.move_abs(pos, wait=True)
        return
    if cancel_event.is_set():
        return
    move_task = asyncio.create_task(axis.move_abs(pos, wait=True))
    wait_cancel = asyncio.create_task(cancel_event.wait())
    try:
        await asyncio.wait({move_task, wait_cancel}, return_when=asyncio.FIRST_COMPLETED)
        if cancel_event.is_set() and not move_task.done():
            if hasattr(axis, "halt"):
                with contextlib.suppress(Exception):
                    await axis.halt()
            move_task.cancel()
            with contextlib.suppress(BaseException):
                await move_task
        else:
            await move_task
    finally:
        if not wait_cancel.done():
            wait_cancel.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await wait_cancel


def write_ome_zarr_4d(
    grid: np.ndarray,
    *,
    target: Path,
    scale_zyx: tuple[float, float, float],
    origin_zyx: tuple[float, float, float],
    extra_attrs: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write a 2D ``(Y, X)`` or 4D ``(C, Z, Y, X)`` array as an OME-Zarr v0.6 store."""
    if not target.name.endswith(".ome.zarr"):
        target = target.with_name(f"{target.name}.ome.zarr")
    arr = np.asarray(grid)
    if arr.ndim == 2:
        arr = arr[None, None, :, :]
    elif arr.ndim != 4:
        raise ValueError(f"write_ome_zarr_4d expects 2D or 4D array, got shape {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        dtype_str, arr = "float32", arr.astype(np.float32, copy=False)
    elif arr.dtype == np.uint16:
        dtype_str = "uint16"
    else:
        dtype_str, arr = "uint8", arr.astype(np.uint8, copy=False)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        store = ts.open(
            {
                "driver": "zarr3",
                "kvstore": {"driver": "file", "path": str(tmp_dir / "0")},
                "metadata": {
                    "shape": list(arr.shape),
                    "data_type": dtype_str,
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(arr.shape)}},
                    "dimension_names": ["c", "z", "y", "x"],
                },
                "create": True,
                "delete_existing": True,
            }
        ).result()
        store[...].write(arr).result()

        axes = [{"name": "c", "type": "channel"}] + [
            {"name": ax, "type": "space", "unit": "micrometer"} for ax in ("z", "y", "x")
        ]
        tforms = [
            {"type": "scale", "scale": [1.0, *map(float, scale_zyx)]},
            {"type": "translation", "translation": [0.0, *map(float, origin_zyx)]},
        ]
        attrs: dict[str, Any] = {
            **(extra_attrs or {}),
            "ome": {
                "version": "0.6",
                "multiscales": [
                    {
                        "coordinateSystems": [{"name": "physical", "axes": axes}],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {
                                        "type": "sequence",
                                        "input": {"path": "0"},
                                        "output": {"name": "physical"},
                                        "transformations": tforms,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        }
        (tmp_dir / "zarr.json").write_text(
            json.dumps({"zarr_format": 3, "node_type": "group", "attributes": attrs}, indent=2), encoding="utf-8"
        )
        if target.exists():
            shutil.rmtree(target)
        tmp_dir.replace(target)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return target


@dataclass(frozen=True)
class CameraOverviewGeometry:
    """Optical sampling geometry of one camera for 2D overview projection."""

    pixel_size_um: tuple[float, float] | None = None
    frame_area_um: tuple[float, float] | None = None
    readout_time_s: float = 0.0


@dataclass(frozen=True)
class OverviewConfig:
    """Parameters for a continuous laser-on 2D overview acquisition."""

    x_range_um: tuple[float, float]
    y_positions_um: tuple[float, ...]
    y_step_um: float
    z_um: float
    serpentine: bool = True
    speed_um_s: float = 10000.0
    acceleration_um_s2: float = 6000.0
    ramptime_ms: float = 50.0
    pixel_um: float = 10.0
    pixel_x_um: float | None = None
    pixel_y_um: float | None = None
    y_fov_um: float = 624.0
    sheet_angle_deg: float = 90.0
    sheet_axis: Literal["x", "y"] = "y"
    compensate_rolling_shutter: bool = False
    camera_geometry: Mapping[str, CameraOverviewGeometry] | None = None

    @property
    def resolved_pixel_xy(self) -> tuple[float, float]:
        return (
            float(self.pixel_x_um if self.pixel_x_um is not None else self.pixel_um),
            float(self.pixel_y_um if self.pixel_y_um is not None else self.pixel_um),
        )


OverviewRowCallback = Callable[[int, int, float], None]


class _OverviewAccumulator:
    """Single-pass GPU (with vectorized CPU fallback) bilinear splatting accumulator on a `(Y, X)` grid."""

    def __init__(
        self,
        *,
        x_lo: float,
        x_hi: float,
        y_lo: float,
        y_hi: float,
        y_fov_um: float,
        pixel_x_um: float,
        pixel_y_um: float,
        sheet_angle_deg: float = 90.0,
        sheet_axis: Literal["x", "y"] = "y",
        compensate_rolling_shutter: bool = False,
        geometry: CameraOverviewGeometry | None = None,
    ) -> None:
        if pixel_x_um <= 0 or pixel_y_um <= 0:
            raise ValueError(f"pixel sizes must be positive, got ({pixel_x_um}, {pixel_y_um})")
        self.x_lo, self.x_hi, self.y_lo, self.y_fov_um = x_lo, x_hi, y_lo, y_fov_um
        self.pixel_x_um, self.pixel_y_um = pixel_x_um, pixel_y_um
        self.cos_theta = math.cos(math.radians(sheet_angle_deg))
        self.sheet_axis = sheet_axis
        self.compensate_rolling_shutter = compensate_rolling_shutter
        self.geometry = geometry
        self.n_y = max(1, math.ceil((y_hi - y_lo) / pixel_y_um))
        self.n_x = max(1, math.ceil((x_hi - x_lo) / pixel_x_um))
        self._seen_uint16 = False
        self._use_gpu = _HAS_CUDA
        if self._use_gpu:
            self._d_sum: Any = _cuda.to_device(np.zeros((self.n_y, self.n_x), dtype=np.float32))
            self._d_wgt: Any = _cuda.to_device(np.zeros((self.n_y, self.n_x), dtype=np.float32))
            self._d_frame: Any = None
            self._d_frame_sig: tuple[tuple[int, int], np.dtype[Any]] | None = None
            self._stream = _cuda.stream()
        else:
            self.sum_grid = np.zeros((self.n_y, self.n_x), dtype=np.float32)
            self.cnt_grid = np.zeros((self.n_y, self.n_x), dtype=np.float32)

    @property
    def native_dtype(self) -> Literal["uint8", "uint16"]:
        return "uint16" if self._seen_uint16 else "uint8"

    def close(self) -> None:
        if self._use_gpu:
            self._d_sum = self._d_wgt = self._d_frame = self._d_frame_sig = None

    def _frame_affine(self, h: int, w: int, *, v_um_s: float = 0.0) -> tuple[float, float, float, float, float, float]:
        if self.geometry is not None and self.geometry.frame_area_um is not None:
            dx_um, dy_um = self.geometry.frame_area_um[0] / max(w, 1), self.geometry.frame_area_um[1] / max(h, 1)
        elif self.geometry is not None and self.geometry.pixel_size_um is not None:
            dx_um, dy_um = self.geometry.pixel_size_um
        else:
            dx_um = dy_um = self.y_fov_um / max(w if self.sheet_axis == "y" else h, 1)
        c0, r0 = 0.5 * (w - 1), 0.5 * (h - 1)
        readout_s = self.geometry.readout_time_s if (self.geometry and self.compensate_rolling_shutter) else 0.0
        roll_dxg_dr = ((readout_s / max(h, 1)) * v_um_s) / self.pixel_x_um if readout_s > 0.0 else 0.0
        if self.sheet_axis == "y":
            return (c0, r0, 0.0, (dy_um * self.cos_theta) / self.pixel_x_um + roll_dxg_dr, dx_um / self.pixel_y_um, 0.0)
        return (c0, r0, (dx_um * self.cos_theta) / self.pixel_x_um, roll_dxg_dr, 0.0, dy_um / self.pixel_y_um)

    def warmup(self) -> None:
        if not self._use_gpu:
            return
        dummy = _cuda.to_device(np.zeros((1, 1), dtype=np.uint16), stream=self._stream)
        _splat_kernel: Any = _splat_frame_2d_kernel
        _splat_kernel[(1, 1), (1, 1), self._stream](
            dummy, self._d_sum, self._d_wgt, 0.0, 0.0, -1000.0, -1000.0, 0.0, 0.0, 0.0, 0.0
        )
        self._stream.synchronize()

    def splat_batch(
        self,
        y_um: float,
        x_samples: Sequence[tuple[float, np.ndarray] | tuple[float, np.ndarray, float]],
        *,
        sync: bool = False,
    ) -> None:
        if not x_samples:
            self.sync() if sync else None
            return
        base_yg = (y_um - self.y_lo) / self.pixel_y_um
        n_cells = self.n_y * self.n_x
        for item in x_samples:
            x_um, frame = item[0], item[1]
            v_um_s = float(item[2]) if len(item) >= 3 else 0.0
            arr = np.ascontiguousarray(frame)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.size == 0:
                continue
            if arr.dtype.itemsize > 1:
                self._seen_uint16 = True
            h, w = arr.shape
            c0, r0, dxg_dc, dxg_dr, dyg_dc, dyg_dr = self._frame_affine(h, w, v_um_s=v_um_s)
            base_xg = (x_um - self.x_lo) / self.pixel_x_um
            if self._use_gpu:
                sig = ((h, w), arr.dtype)
                if self._d_frame is None or self._d_frame_sig != sig:
                    self._d_frame = _cuda.device_array((h, w), dtype=arr.dtype)  # type: ignore[arg-type]
                    self._d_frame_sig = sig
                self._d_frame.copy_to_device(arr, stream=self._stream)
                blocks = ((h + 15) // 16, (w + 15) // 16)
                _splat_kernel: Any = _splat_frame_2d_kernel
                _splat_kernel[blocks, (16, 16), self._stream](
                    self._d_frame, self._d_sum, self._d_wgt, c0, r0, base_xg, base_yg, dxg_dc, dxg_dr, dyg_dc, dyg_dr
                )
            else:
                f_arr = arr.astype(np.float32, copy=False)
                rr, cc = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
                xg = (
                    np.float32(base_xg)
                    + np.float32(dxg_dc) * (cc - np.float32(c0))
                    + np.float32(dxg_dr) * (rr - np.float32(r0))
                )
                yg = (
                    np.float32(base_yg)
                    + np.float32(dyg_dc) * (cc - np.float32(c0))
                    + np.float32(dyg_dr) * (rr - np.float32(r0))
                )
                ix0, iy0 = np.floor(xg).astype(np.int64), np.floor(yg).astype(np.int64)
                fx, fy = xg - ix0, yg - iy0
                sum_flat, cnt_flat = self.sum_grid.ravel(), self.cnt_grid.ravel()
                for dy, wy in ((0, np.float32(1.0) - fy), (1, fy)):
                    iy = iy0 + dy
                    for dx, wx in ((0, np.float32(1.0) - fx), (1, fx)):
                        ix, wgt = ix0 + dx, wy * wx
                        valid = (iy >= 0) & (iy < self.n_y) & (ix >= 0) & (ix < self.n_x) & (wgt > 0.0)
                        if np.any(valid):
                            flat_idx, wv = iy[valid] * self.n_x + ix[valid], wgt[valid]
                            sum_flat += np.bincount(flat_idx, weights=f_arr[valid] * wv, minlength=n_cells).astype(
                                np.float32
                            )
                            cnt_flat += np.bincount(flat_idx, weights=wv, minlength=n_cells).astype(np.float32)
        if sync:
            self.sync()

    def sync(self) -> None:
        if self._use_gpu:
            self._stream.synchronize()

    def add_strip(self, y_um: float, x_samples: Sequence[tuple[float, np.ndarray]]) -> None:
        self.splat_batch(y_um, x_samples, sync=True)

    @staticmethod
    def _normalize(sum_grid: np.ndarray, cnt_grid: np.ndarray, dtype: Literal["uint8", "uint16"]) -> np.ndarray:
        out = np.zeros(sum_grid.shape, dtype=np.float32)
        mask = cnt_grid > 0
        out[mask] = sum_grid[mask] / cnt_grid[mask]
        return np.clip(np.round(out), 0, 65535 if dtype == "uint16" else 255).astype(
            np.uint16 if dtype == "uint16" else np.uint8
        )

    def to_array_and_counts(self, *, dtype: Literal["uint8", "uint16"] = "uint8") -> tuple[np.ndarray, np.ndarray]:
        if self._use_gpu:
            self._stream.synchronize()
            sum_grid, cnt_grid = self._d_sum.copy_to_host(), self._d_wgt.copy_to_host()
        else:
            sum_grid, cnt_grid = self.sum_grid, self.cnt_grid
        return self._normalize(sum_grid, cnt_grid, dtype), cnt_grid.astype(np.float32)

    def to_live_preview(self, max_dim: int = 2048, *, dtype: Literal["uint8", "uint16"] = "uint8") -> np.ndarray:
        step = max(1, math.ceil(max(self.n_y, self.n_x) / max_dim)) if max_dim > 0 else 1
        if self._use_gpu:
            self._stream.synchronize()
            sum_grid, cnt_grid = self._d_sum[::step, ::step].copy_to_host(), self._d_wgt[::step, ::step].copy_to_host()
        else:
            sum_grid, cnt_grid = self.sum_grid[::step, ::step], self.cnt_grid[::step, ::step]
        return self._normalize(sum_grid, cnt_grid, dtype)

    def to_uint8_and_counts(self) -> tuple[np.ndarray, np.ndarray]:
        return self.to_array_and_counts(dtype="uint8")

    def to_uint8(self) -> np.ndarray:
        return self.to_array_and_counts(dtype="uint8")[0]


def _live_snapshot_paths(target: Path) -> tuple[Path, Path]:
    if not target.name.endswith(".ome.zarr"):
        target = target.with_name(f"{target.name}.ome.zarr")
    stem = target.name.removesuffix(".ome.zarr")
    return target.with_name(f"{stem}.live.npy"), target.with_name(f"{stem}.live.json")


def write_live_overview_snapshot(
    grid_2d: np.ndarray,
    *,
    target: Path,
    x_lo: float,
    y_lo: float,
    z_um: float,
    z_step: float,
    pixel_x_um: float,
    pixel_y_um: float,
    row_idx: int,
    total: int,
    max_dim: int = 2048,
) -> None:
    """Atomically write a downsampled `.live.npy` + `.live.json` preview preserving exact stage bounds."""
    import cv2  # noqa: PLC0415

    h, w = grid_2d.shape
    if h == 0 or w == 0:
        return
    if max_dim > 0 and max(h, w) > max_dim:
        factor = max_dim / float(max(h, w))
        new_w, new_h = max(1, round(w * factor)), max(1, round(h * factor))
        small = cv2.resize(grid_2d, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        new_h, new_w, small = h, w, grid_2d

    live_npy, live_json = _live_snapshot_paths(target)
    live_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = live_npy.with_name(f".{live_npy.name}.tmp")
    with tmp_npy.open("wb") as f:
        np.save(f, small)
    tmp_npy.replace(live_npy)

    meta = {
        "name": target.name.removesuffix(".ome.zarr"),
        "dtype": str(grid_2d.dtype),
        "shape": [1, 1, int(new_h), int(new_w)],
        "scale": [1.0, float(z_step), float((h * pixel_y_um) / new_h), float((w * pixel_x_um) / new_w)],
        "translation": [0.0, float(z_um), float(y_lo), float(x_lo)],
        "z_positions": [float(z_um)],
        "row_idx": int(row_idx),
        "total": int(total),
        "modified_at": time.time(),
    }
    tmp_json = live_json.with_name(f".{live_json.name}.tmp")
    tmp_json.write_text(json.dumps(meta), encoding="utf-8")
    tmp_json.replace(live_json)


def remove_live_overview_snapshot(target: Path) -> None:
    """Remove `.live.npy`, `.live.json`, and any temporary snapshot siblings."""
    live_npy, live_json = _live_snapshot_paths(target)
    for p in (
        live_json,
        live_npy,
        live_json.with_name(f".{live_json.name}.tmp"),
        live_npy.with_name(f".{live_npy.name}.tmp"),
    ):
        with contextlib.suppress(OSError):
            p.unlink(missing_ok=True)


_write_live_overview_snapshot = write_live_overview_snapshot
_remove_live_overview_snapshot = remove_live_overview_snapshot


async def _emit_row_live_snapshots(
    grids: Mapping[str, _OverviewAccumulator],
    *,
    targets: Mapping[str, Path],
    x_lo: float,
    y_lo: float,
    z_um: float,
    z_step: float,
    px_x_um: float,
    px_y_um: float,
    row_idx: int,
    total: int,
    dtype_fn: Callable[[_OverviewAccumulator], Literal["uint8", "uint16"]],
    on_preview: Callable[[str, np.ndarray], None] | None = None,
) -> None:
    for ch_id, grid in grids.items():
        snap_img = grid.to_live_preview(max_dim=2048, dtype=dtype_fn(grid))
        if on_preview is not None:
            on_preview(ch_id, snap_img)
        snap_h, snap_w = snap_img.shape
        await asyncio.to_thread(
            write_live_overview_snapshot,
            snap_img,
            target=targets[ch_id],
            x_lo=x_lo,
            y_lo=y_lo,
            z_um=z_um,
            z_step=z_step,
            pixel_x_um=(grid.n_x * px_x_um) / max(snap_w, 1),
            pixel_y_um=(grid.n_y * px_y_um) / max(snap_h, 1),
            row_idx=row_idx,
            total=total,
        )


async def _finalize_overview_outputs(
    grids: Mapping[str, _OverviewAccumulator],
    *,
    targets: Mapping[str, Path],
    cfg: OverviewConfig,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    px_x_um: float,
    px_y_um: float,
    timing_rows: Mapping[str, list[dict[str, Any]]],
    dtype_fn: Callable[[_OverviewAccumulator], Literal["uint8", "uint16"]],
    source: str | None = None,
) -> dict[str, Path]:
    written: dict[str, Path] = {}
    scale = (float(cfg.y_fov_um), float(px_y_um), float(px_x_um))
    origin = (float(cfg.z_um), float(y_lo), float(x_lo))
    for ch_id, grid in grids.items():
        img, counts = grid.to_array_and_counts(dtype=dtype_fn(grid))
        written[ch_id] = await asyncio.to_thread(
            write_ome_zarr_4d, img, target=targets[ch_id], scale_zyx=scale, origin_zyx=origin
        )
        remove_live_overview_snapshot(targets[ch_id])
        stem = targets[ch_id].name.removesuffix(".ome.zarr")
        await asyncio.to_thread(
            write_ome_zarr_4d,
            counts,
            target=targets[ch_id].with_name(f"{stem}.counts.ome.zarr"),
            scale_zyx=scale,
            origin_zyx=origin,
        )
        timing_payload: dict[str, Any] = {
            "channel": ch_id,
            **({"source": source} if source is not None else {}),
            "x_lo": float(x_lo),
            "x_hi": float(x_hi),
            "y_lo": float(y_lo),
            "y_hi": float(y_hi),
            "pixel_x_um": float(px_x_um),
            "pixel_y_um": float(px_y_um),
            "speed_um_s": float(cfg.speed_um_s),
            "acceleration_um_s2": float(cfg.acceleration_um_s2),
            "rows": timing_rows[ch_id],
        }
        await asyncio.to_thread(
            targets[ch_id].with_name(f"{stem}.timing.json").write_text, json.dumps(timing_payload), encoding="utf-8"
        )
    return written


def _make_grids(
    ch_ids: Sequence[str],
    *,
    cfg: OverviewConfig,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    px_x_um: float,
    px_y_um: float,
) -> dict[str, _OverviewAccumulator]:
    return {
        ch_id: _OverviewAccumulator(
            x_lo=x_lo,
            x_hi=x_hi,
            y_lo=y_lo,
            y_hi=y_hi,
            y_fov_um=cfg.y_fov_um,
            pixel_x_um=px_x_um,
            pixel_y_um=px_y_um,
            sheet_angle_deg=cfg.sheet_angle_deg,
            sheet_axis=cfg.sheet_axis,
            compensate_rolling_shutter=cfg.compensate_rolling_shutter,
            geometry=cfg.camera_geometry.get(ch_id) if cfg.camera_geometry else None,
        )
        for ch_id in ch_ids
    }


def _pick_serpentine_span(cur_x: float, x_lo: float, x_hi: float, serpentine: bool) -> tuple[float, float]:
    return (x_hi, x_lo) if (serpentine and abs(cur_x - x_hi) < abs(cur_x - x_lo)) else (x_lo, x_hi)


async def run_overview_pass(  # noqa: C901, PLR0915
    *,
    stage: Any,
    cameras: Mapping[str, Any],
    lasers: Sequence[Any],
    cfg: OverviewConfig,
    targets: Mapping[str, Path],
    on_row: OverviewRowCallback | None = None,
    on_preview: Callable[[str, np.ndarray], None] | None = None,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Path]:
    """Sweep ``cfg.y_positions_um`` with lasers held on and write one 2D overview OME-Zarr per channel."""
    if not cameras or not cfg.y_positions_um:
        raise ValueError("run_overview_pass requires at least one camera and one Y row")

    x_lo, x_hi = await clamp_axis_span(stage.x, cfg.x_range_um[0], cfg.x_range_um[1], name="x")
    await clamp_axis_span(stage.y, min(cfg.y_positions_um), max(cfg.y_positions_um), name="y")
    await clamp_axis_span(stage.z, cfg.z_um, cfg.z_um, name="z")
    y_lo, y_hi = min(cfg.y_positions_um) - 0.5 * cfg.y_fov_um, max(cfg.y_positions_um) + 0.5 * cfg.y_fov_um
    px_x_um, px_y_um = cfg.resolved_pixel_xy
    grids = _make_grids(
        list(cameras), cfg=cfg, x_lo=x_lo, x_hi=x_hi, y_lo=y_lo, y_hi=y_hi, px_x_um=px_x_um, px_y_um=px_y_um
    )

    active = False
    row_frames: dict[str, list[tuple[float, np.ndarray]]] = {ch_id: [] for ch_id in cameras}
    timing_rows: dict[str, list[dict[str, Any]]] = {ch_id: [] for ch_id in cameras}

    def _on_frame(ch_id: str, frame: Any) -> None:
        if active:
            row_frames[ch_id].append((time.monotonic(), decode_frame(frame)))

    finished_ok = False
    async with contextlib.AsyncExitStack() as stack:
        for grid in grids.values():
            grid.warmup()
            stack.callback(grid.close)
        prev_x = (await stack.enter_async_context(saved_stage_motion(stage)))["x"]
        await stack.enter_async_context(preview_subscriptions(cameras, _on_frame))
        await stack.enter_async_context(active_lasers(lasers))

        try:
            await move_abs_cancellable(stage.z, cfg.z_um, cancel_event)
            total = len(cfg.y_positions_um)
            for idx, y_um in enumerate(cfg.y_positions_um, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    break
                cur_x = await stage.x.get_position() if hasattr(stage.x, "get_position") else x_lo
                start_x, end_x = _pick_serpentine_span(cur_x, x_lo, x_hi, cfg.serpentine)

                await set_axis_motion(
                    stage.x, speed=prev_x.speed, acceleration=prev_x.acceleration, ramptime_ms=prev_x.ramptime_ms
                )
                await asyncio.gather(
                    move_abs_cancellable(stage.y, y_um, cancel_event),
                    move_abs_cancellable(stage.x, start_x, cancel_event),
                )
                if cancel_event is not None and cancel_event.is_set():
                    break
                await set_axis_motion(
                    stage.x, speed=cfg.speed_um_s, acceleration=cfg.acceleration_um_s2, ramptime_ms=cfg.ramptime_ms
                )
                for buf in row_frames.values():
                    buf.clear()

                enc_t, enc_x = [time.monotonic()], [start_x]
                row_frame_t: dict[str, list[float]] = {ch_id: [] for ch_id in cameras}
                row_frame_x: dict[str, list[float]] = {ch_id: [] for ch_id in cameras}

                def _flush_ready(
                    cutoff_t: float,
                    *,
                    final: bool = False,
                    _et: list[float] = enc_t,
                    _ex: list[float] = enc_x,
                    _sx: float = start_x,
                    _ex_end: float = end_x,
                    _y: float = y_um,
                    _rft: dict[str, list[float]] = row_frame_t,
                    _rfx: dict[str, list[float]] = row_frame_x,
                ) -> None:
                    if len(_et) < 2 and not final:
                        return
                    et, ex = np.asarray(_et, dtype=np.float64), np.asarray(_ex, dtype=np.float64)
                    t0_f, span_f = float(et[0]), max(float(et[-1] - et[0]), 1e-6)
                    use_enc_now = et.size >= 2 and et[-1] > et[0]
                    for ch_id, buf in row_frames.items():
                        if not buf:
                            grids[ch_id].sync() if final else None
                            continue
                        ready_items = list(buf) if final else [(tf, arr) for tf, arr in buf if tf <= cutoff_t]
                        buf[:] = [] if final else [(tf, arr) for tf, arr in buf if tf > cutoff_t]
                        ready: list[tuple[float, np.ndarray, float]] = []
                        if ready_items:
                            tfs = np.fromiter((tf for tf, _ in ready_items), dtype=np.float64, count=len(ready_items))
                            if use_enc_now:
                                x_arr = np.interp(tfs, et, ex)
                                ks = np.clip(np.searchsorted(et, tfs, side="right") - 1, 0, et.size - 2)
                                v_arr = (ex[ks + 1] - ex[ks]) / np.maximum(et[ks + 1] - et[ks], 1e-6)
                            else:
                                x_arr = _sx + np.clip((tfs - t0_f) / span_f, 0.0, 1.0) * (_ex_end - _sx)
                                v_arr = np.full(tfs.shape, (_ex_end - _sx) / span_f, dtype=np.float64)
                            _rft[ch_id].extend(tfs.tolist())
                            _rfx[ch_id].extend(x_arr.tolist())
                            ready = [
                                (xu, farr, vi)
                                for (_, farr), xu, vi in zip(ready_items, x_arr.tolist(), v_arr.tolist(), strict=True)
                                if x_lo <= xu <= x_hi
                            ]
                        if ready or final:
                            grids[ch_id].splat_batch(_y, ready, sync=final)

                stop_poll = asyncio.Event()
                poll_task = asyncio.create_task(
                    poll_axis_trace(
                        stage.x, stop_poll, enc_t, enc_x, on_tick=lambda t, _p: _flush_ready(t, final=False)
                    )
                )
                active = True
                try:
                    await move_abs_cancellable(stage.x, end_x, cancel_event)
                finally:
                    active = False
                    stop_poll.set()
                    await poll_task
                final_x = (
                    float(await stage.x.get_position())
                    if (cancel_event is not None and cancel_event.is_set() and hasattr(stage.x, "get_position"))
                    else end_x
                )
                enc_t.append(time.monotonic())
                enc_x.append(final_x)

                use_enc = len(enc_t) >= 4 and (enc_t[-2] > enc_t[0])
                _flush_ready(enc_t[-1], final=True)
                enc_step = max(1, len(enc_t) // 1000)
                for ch_id in cameras:
                    timing_rows[ch_id].append(
                        {
                            "row_idx": idx,
                            "y_um": float(y_um),
                            "start_x": float(start_x),
                            "end_x": float(end_x),
                            "use_enc": bool(use_enc),
                            "enc_t_total": len(enc_t),
                            "enc_t": [float(v) for v in enc_t[::enc_step]],
                            "enc_x": [float(v) for v in enc_x[::enc_step]],
                            "frame_t": row_frame_t[ch_id],
                            "frame_x": row_frame_x[ch_id],
                        }
                    )
                await _emit_row_live_snapshots(
                    grids,
                    targets=targets,
                    x_lo=x_lo,
                    y_lo=y_lo,
                    z_um=cfg.z_um,
                    z_step=cfg.y_fov_um,
                    px_x_um=px_x_um,
                    px_y_um=px_y_um,
                    row_idx=idx,
                    total=total,
                    dtype_fn=lambda g: g.native_dtype,
                    on_preview=on_preview,
                )
                if on_row is not None:
                    on_row(idx, total, y_um)
            finished_ok = True
        finally:
            if not finished_ok:
                for ch_id in grids:
                    remove_live_overview_snapshot(targets[ch_id])

        return await _finalize_overview_outputs(
            grids,
            targets=targets,
            cfg=cfg,
            x_lo=x_lo,
            x_hi=x_hi,
            y_lo=y_lo,
            y_hi=y_hi,
            px_x_um=px_x_um,
            px_y_um=px_y_um,
            timing_rows=timing_rows,
            dtype_fn=lambda g: g.native_dtype,
        )


async def run_daq_overview_pass(  # noqa: C901, PLR0915
    *,
    stage: Any,
    channels: Mapping[str, tuple[str, Any]],
    lasers: Sequence[Any],
    recorder: Any,
    storage: Any,
    tmp_base_subpath: Any,
    tmp_base_dir: Path,
    cfg: OverviewConfig,
    targets: Mapping[str, Path],
    exposure_s_by_cam: Mapping[str, float],
    magnification_by_cam: Mapping[str, float],
    on_row: OverviewRowCallback | None = None,
    on_preview: Callable[[str, np.ndarray], None] | None = None,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Path]:
    """Run a laser-on 2D overview using the free-run DAQ hardware encoder + ``open_stack`` (zero polling)."""
    from ome_zarr_writer import Compression, ScaleLevel, WriterSettings  # noqa: PLC0415

    from vxl.devices.camera.base import CaptureState  # noqa: PLC0415

    if not cfg.y_positions_um:
        raise ValueError("run_daq_overview_pass requires at least one Y row")
    info = await stage.x.get_continuous_scan_info()
    if info is None:
        raise RuntimeError("stage x axis has no continuous scan encoder info")
    edge_spacing = float(info.edge_spacing)
    x4_step = edge_spacing / 4.0

    x_lo, x_hi = await clamp_axis_span(stage.x, cfg.x_range_um[0], cfg.x_range_um[1], name="x")
    await clamp_axis_span(stage.y, min(cfg.y_positions_um), max(cfg.y_positions_um), name="y")
    await clamp_axis_span(stage.z, cfg.z_um, cfg.z_um, name="z")
    y_lo, y_hi = min(cfg.y_positions_um) - 0.5 * cfg.y_fov_um, max(cfg.y_positions_um) + 0.5 * cfg.y_fov_um
    px_x_um, px_y_um = cfg.resolved_pixel_xy
    plane_spacing_q = max(x4_step, round(px_x_um / x4_step) * x4_step)

    grids = _make_grids(
        list(channels), cfg=cfg, x_lo=x_lo, x_hi=x_hi, y_lo=y_lo, y_hi=y_hi, px_x_um=px_x_um, px_y_um=px_y_um
    )
    tmp_settings = WriterSettings(
        max_level=ScaleLevel.L0,
        shard_z_chunks=1,
        batch_z_shards=1,
        compression=Compression.NONE,
        skip_empty_chunks=False,
        use_gpu=False,
        live_resample=False,
    )
    timing_rows: dict[str, list[dict[str, Any]]] = {ch_id: [] for ch_id in channels}

    finished_ok = False
    async with contextlib.AsyncExitStack() as stack:
        for grid in grids.values():
            grid.warmup()
            stack.callback(grid.close)
        prev_x = (await stack.enter_async_context(saved_stage_motion(stage)))["x"]
        await stack.enter_async_context(active_lasers(lasers))

        try:
            await move_abs_cancellable(stage.z, cfg.z_um, cancel_event)
            total = len(cfg.y_positions_um)
            for idx, y_um in enumerate(cfg.y_positions_um, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    break
                cur_x = await stage.x.get_position() if hasattr(stage.x, "get_position") else x_lo
                start_x, end_x = _pick_serpentine_span(cur_x, x_lo, x_hi, cfg.serpentine)

                await set_axis_motion(
                    stage.x, speed=prev_x.speed, acceleration=prev_x.acceleration, ramptime_ms=prev_x.ramptime_ms
                )
                await asyncio.gather(
                    move_abs_cancellable(stage.y, y_um, cancel_event),
                    move_abs_cancellable(stage.x, start_x, cancel_event),
                )
                if cancel_event is not None and cancel_event.is_set():
                    break

                dist = abs(end_x - start_x)
                direction: Literal[1, -1] = 1 if end_x >= start_x else -1
                n_planes = max(1, round(dist / plane_spacing_q))
                d_ramp = (cfg.speed_um_s * cfg.speed_um_s) / max(cfg.acceleration_um_s2, 1.0)
                est_sweep_s = (
                    (dist - d_ramp) / cfg.speed_um_s + 2.0 * cfg.speed_um_s / cfg.acceleration_um_s2
                    if dist >= d_ramp
                    else 2.0 * math.sqrt(dist / max(cfg.acceleration_um_s2, 1.0))
                )
                max_frames_map = {
                    cam_id: max(
                        64,
                        math.ceil((est_sweep_s + 2.0) / max(exposure_s_by_cam.get(cam_id, 0.001), 0.0005) * 1.35) + 128,
                    )
                    for cam_id, _ in channels.values()
                }
                expose_out_map = {
                    cam_id: float(exposure_s_by_cam.get(cam_id, 0.001)) for cam_id, _ in channels.values()
                }
                origin = await stage.x.get_position()
                use_hw_scan = hasattr(stage.x, "prepare_continuous_scan") and hasattr(stage.x, "start_continuous_scan")
                prepared_hw = window_armed = opened = row_ok = False
                row_subpath = tmp_base_subpath / f".ov_tmp_{idx:04d}"
                row_dir = tmp_base_dir / f".ov_tmp_{idx:04d}"
                try:
                    if use_hw_scan:
                        prepared = await stage.x.prepare_continuous_scan(float(start_x), float(cfg.speed_um_s))
                        origin = float(prepared["origin"])
                        prepared_hw = True
                        if getattr(info, "window_available", False) and hasattr(stage.x, "arm_scan_window"):
                            enc_pos = float(prepared.get("encoder_position", start_x))
                            span = (end_x - enc_pos) * direction
                            if span <= 0.0:
                                raise RuntimeError(
                                    f"overview scan window is empty: pos={enc_pos}, end={end_x}, dir={direction}"
                                )
                            pad = min(max(1.0, min(10.0, dist * 0.05)), span * 0.25)
                            await stage.x.arm_scan_window(
                                float(enc_pos + direction * pad), float(end_x - direction * pad)
                            )
                            window_armed = True
                    else:
                        await set_axis_motion(
                            stage.x,
                            speed=cfg.speed_um_s,
                            acceleration=cfg.acceleration_um_s2,
                            ramptime_ms=cfg.ramptime_ms,
                        )
                    await recorder.arm_free_run(
                        FreeRunArm(
                            filter_s=0.0,
                            origin=float(origin),
                            edge_spacing=edge_spacing,
                            speed=float(cfg.speed_um_s),
                            plane_spacing=float(plane_spacing_q),
                            first_boundary=float(start_x),
                            n_planes=n_planes,
                            direction=direction,
                            ttl_line=None,
                            max_frames=max_frames_map,
                            expose_out_s=expose_out_map,
                            max_trace_entries=2 * math.ceil(dist / x4_step) + 100_000,
                        )
                    )
                    await asyncio.gather(
                        *(
                            cam.open_stack(
                                storage=storage,
                                subpath=row_subpath / f"{ch_id}.ome.zarr",
                                num_frames=max_frames_map[cam_id],
                                z_step=float(plane_spacing_q),
                                magnification=float(magnification_by_cam[cam_id]),
                                settings=tmp_settings,
                                voxel_size_yx=None,
                                channel_label=ch_id,
                                channel_color="FFFFFF",
                            )
                            for ch_id, (cam_id, cam) in channels.items()
                        )
                    )
                    opened = True
                    await asyncio.gather(
                        *(cam.begin_batch(max_frames_map[cam_id], TriggerMode.OFF) for cam_id, cam in channels.values())
                    )
                    await recorder.mark_motion()
                    if use_hw_scan:
                        await stage.x.start_continuous_scan(float(end_x))
                        deadline_move = asyncio.get_running_loop().time() + est_sweep_s + 30.0
                        while await stage.x.continuous_scan_moving():
                            if asyncio.get_running_loop().time() > deadline_move:
                                raise TimeoutError("overview continuous scan exceeded expected duration")
                            await asyncio.sleep(0.05)
                    else:
                        await stage.x.move_abs(end_x, wait=True)
                    row_ok = True
                finally:
                    with contextlib.suppress(Exception):
                        await asyncio.gather(
                            *(cam.stop_batch() for _, cam in channels.values()), return_exceptions=True
                        )
                    deadline = asyncio.get_running_loop().time() + 10.0
                    while asyncio.get_running_loop().time() < deadline:
                        states = await asyncio.gather(
                            *(cam.capture_state() for _, cam in channels.values()), return_exceptions=True
                        )
                        if all(s is CaptureState.DONE or isinstance(s, BaseException) for s in states):
                            break
                        await asyncio.sleep(0.02)
                    if not row_ok and opened:
                        with contextlib.suppress(Exception):
                            await asyncio.gather(
                                *(cam.close_stack() for _, cam in channels.values()), return_exceptions=True
                            )
                        opened = False
                    if window_armed and hasattr(stage.x, "disarm_scan_window"):
                        with contextlib.suppress(Exception):
                            await stage.x.disarm_scan_window()
                    if prepared_hw:
                        with contextlib.suppress(Exception):
                            await stage.x.reset_continuous_scan()

                try:
                    recording = await recorder.finish_free_run(10.0)
                    numbers_by_ch = {ch_id: await cam.frame_numbers() for ch_id, (_, cam) in channels.items()}
                finally:
                    if opened:
                        await asyncio.gather(
                            *(cam.close_stack() for _, cam in channels.values()), return_exceptions=True
                        )

                enc_t = np.asarray(recording.encoder_t_s, dtype=np.float64)
                enc_x = np.asarray(recording.encoder_position, dtype=np.float64)
                has_enc = enc_t.size >= 2 and (enc_t[-1] > enc_t[0])
                enc_step = max(1, enc_t.size // 1000)

                for ch_id, (cam_id, _cam) in channels.items():
                    nums = numbers_by_ch[ch_id]
                    f_starts = match_frames(
                        recording.exposure_s.get(cam_id, []), nums.numbers, expose_out_s=expose_out_map[cam_id]
                    ).frame_start_s
                    zarr_path = row_dir / f"{ch_id}.ome.zarr" / "0"
                    frame_t_list: list[float] = []
                    frame_x_list: list[float] = []
                    if zarr_path.exists() and len(f_starts) > 0 and has_enc:
                        store = ts.open(
                            {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(zarr_path)}}
                        ).result()
                        ndim = len(store.shape)
                        z_axis = 0 if ndim == 3 else (1 if ndim == 4 else 2)
                        n_stored = min(int(store.shape[z_axis]), len(f_starts))
                        for k0 in range(0, n_stored, 128):
                            k1 = min(n_stored, k0 + 128)
                            slc = (slice(k0, k1), slice(None), slice(None))
                            block = np.asarray(
                                store[slc if ndim == 3 else ((0, *slc) if ndim == 4 else (0, 0, *slc))].read().result()
                            )
                            batch: list[tuple[float, np.ndarray, float]] = []
                            for offset in range(k1 - k0):
                                t_exp = float(f_starts[k0 + offset])
                                if not math.isfinite(t_exp):
                                    continue
                                x_um = float(np.interp(t_exp, enc_t, enc_x))
                                t_lo_v, t_hi_v = (
                                    max(float(enc_t[0]), t_exp - 0.005),
                                    min(float(enc_t[-1]), t_exp + 0.005),
                                )
                                v_inst = (
                                    float(
                                        (np.interp(t_hi_v, enc_t, enc_x) - np.interp(t_lo_v, enc_t, enc_x))
                                        / (t_hi_v - t_lo_v)
                                    )
                                    if t_hi_v > t_lo_v
                                    else 0.0
                                )
                                frame_t_list.append(t_exp)
                                frame_x_list.append(x_um)
                                if x_lo <= x_um <= x_hi:
                                    batch.append((x_um, block[offset], v_inst))
                            if batch:
                                grids[ch_id].splat_batch(y_um, batch, sync=False)
                        grids[ch_id].sync()

                    timing_rows[ch_id].append(
                        {
                            "row_idx": idx,
                            "source": "daq_free_run",
                            "y_um": float(y_um),
                            "start_x": float(start_x),
                            "end_x": float(end_x),
                            "use_enc": bool(has_enc),
                            "enc_t_total": int(enc_t.size),
                            "enc_t": [float(v) for v in enc_t[::enc_step]],
                            "enc_x": [float(v) for v in enc_x[::enc_step]],
                            "frame_t": frame_t_list,
                            "frame_x": frame_x_list,
                        }
                    )

                await asyncio.to_thread(shutil.rmtree, row_dir, True)
                await _emit_row_live_snapshots(
                    grids,
                    targets=targets,
                    x_lo=x_lo,
                    y_lo=y_lo,
                    z_um=cfg.z_um,
                    z_step=cfg.y_fov_um,
                    px_x_um=px_x_um,
                    px_y_um=px_y_um,
                    row_idx=idx,
                    total=total,
                    dtype_fn=lambda _g: "uint16",
                    on_preview=on_preview,
                )
                if on_row is not None:
                    on_row(idx, total, y_um)
            finished_ok = True
        finally:
            if not finished_ok:
                for ch_id in grids:
                    remove_live_overview_snapshot(targets[ch_id])
            with contextlib.suppress(Exception):
                await recorder.abort()

        return await _finalize_overview_outputs(
            grids,
            targets=targets,
            cfg=cfg,
            x_lo=x_lo,
            x_hi=x_hi,
            y_lo=y_lo,
            y_hi=y_hi,
            px_x_um=px_x_um,
            px_y_um=px_y_um,
            timing_rows=timing_rows,
            dtype_fn=lambda _g: "uint16",
            source="daq_free_run",
        )
