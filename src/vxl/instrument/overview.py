"""Standalone continuous 2D overview sweep (multi-camera, lasers held on, exact pixel_um grid)."""

import asyncio
import contextlib
import json
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tensorstore as ts

from vxl.devices.camera.base import TriggerMode
from vxl.devices.daq.recording import FreeRunArm
from vxl.instrument.free_run import match_frames
from vxl.instrument.scout import _capture_axis_motion, _decode_frame, _set_axis_motion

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
        dc = c - c0
        dr = r - r0
        xg = base_xg + dxg_dc * dc + dxg_dr * dr
        yg = base_yg + dyg_dc * dc + dyg_dr * dr
        ix0 = int(math.floor(xg))  # noqa: RUF046
        iy0 = int(math.floor(yg))  # noqa: RUF046
        fx = xg - ix0
        fy = yg - iy0
        val = float(frame[r, c])
        ny, nx = sum_grid.shape

        w00 = (1.0 - fy) * (1.0 - fx)
        w01 = (1.0 - fy) * fx
        w10 = fy * (1.0 - fx)
        w11 = fy * fx

        if 0 <= iy0 < ny and 0 <= ix0 < nx and w00 > 0.0:
            _cuda.atomic.add(sum_grid, (iy0, ix0), val * w00)
            _cuda.atomic.add(wgt_grid, (iy0, ix0), w00)
        if 0 <= iy0 < ny and 0 <= ix0 + 1 < nx and w01 > 0.0:
            _cuda.atomic.add(sum_grid, (iy0, ix0 + 1), val * w01)
            _cuda.atomic.add(wgt_grid, (iy0, ix0 + 1), w01)
        if 0 <= iy0 + 1 < ny and 0 <= ix0 < nx and w10 > 0.0:
            _cuda.atomic.add(sum_grid, (iy0 + 1, ix0), val * w10)
            _cuda.atomic.add(wgt_grid, (iy0 + 1, ix0), w10)
        if 0 <= iy0 + 1 < ny and 0 <= ix0 + 1 < nx and w11 > 0.0:
            _cuda.atomic.add(sum_grid, (iy0 + 1, ix0 + 1), val * w11)
            _cuda.atomic.add(wgt_grid, (iy0 + 1, ix0 + 1), w11)


@dataclass(frozen=True)
class CameraOverviewGeometry:
    """Optical sampling geometry of one camera for 2D overview projection.

    Prefer ``frame_area_um=(stage_w_um, stage_h_um)`` so per-frame pixel size is
    derived from ``frame_area_um / (frame_w, frame_h)`` and automatically tracks
    hardware binning, GPU binning, and preview downscaling.
    """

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
        """Return `(pixel_x_um, pixel_y_um)` for the output 2D grid."""
        return (
            float(self.pixel_x_um if self.pixel_x_um is not None else self.pixel_um),
            float(self.pixel_y_um if self.pixel_y_um is not None else self.pixel_um),
        )


OverviewRowCallback = Callable[[int, int, float], None]


class _OverviewAccumulator:
    """Single-pass GPU (with CPU fallback) bilinear splatting accumulator on a `(Y, X)` grid."""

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
        self.x_lo = x_lo
        self.x_hi = x_hi
        self.y_lo = y_lo
        self.y_fov_um = y_fov_um
        self.pixel_x_um = pixel_x_um
        self.pixel_y_um = pixel_y_um
        self.cos_theta = math.cos(math.radians(sheet_angle_deg))
        self.sheet_axis = sheet_axis
        self.compensate_rolling_shutter = compensate_rolling_shutter
        self.geometry = geometry
        self.n_y = max(1, math.ceil((y_hi - y_lo) / pixel_y_um))
        self.n_x = max(1, math.ceil((x_hi - x_lo) / pixel_x_um))
        self._use_gpu = _HAS_CUDA
        if self._use_gpu:
            self._d_sum = _cuda.to_device(np.zeros((self.n_y, self.n_x), dtype=np.float32))
            self._d_wgt = _cuda.to_device(np.zeros((self.n_y, self.n_x), dtype=np.float32))
            self._d_frame: Any = None
            self._d_frame_sig: tuple[tuple[int, int], np.dtype[Any]] | None = None
            self._stream = _cuda.stream()
        else:
            self.sum_grid = np.zeros((self.n_y, self.n_x), dtype=np.float64)
            self.cnt_grid = np.zeros((self.n_y, self.n_x), dtype=np.float64)

    def _frame_affine(self, h: int, w: int, *, v_um_s: float = 0.0) -> tuple[float, float, float, float, float, float]:
        """Return `(c0, r0, dxg_dc, dxg_dr, dyg_dc, dyg_dr)` for a `(h, w)` camera frame."""
        if self.geometry is not None and self.geometry.frame_area_um is not None:
            dx_um = self.geometry.frame_area_um[0] / max(w, 1)
            dy_um = self.geometry.frame_area_um[1] / max(h, 1)
        elif self.geometry is not None and self.geometry.pixel_size_um is not None:
            dx_um, dy_um = self.geometry.pixel_size_um
        elif self.sheet_axis == "y":
            dx_um = self.y_fov_um / max(w, 1)
            dy_um = dx_um
        else:
            dy_um = self.y_fov_um / max(h, 1)
            dx_um = dy_um
        c0 = 0.5 * (w - 1)
        r0 = 0.5 * (h - 1)
        readout_s = (
            self.geometry.readout_time_s if (self.geometry is not None and self.compensate_rolling_shutter) else 0.0
        )
        # Shift each row r by its rolling-shutter time offset (r - r0) * (readout_s / h) * v_um_s along stage X.
        roll_dxg_dr = ((readout_s / max(h, 1)) * v_um_s) / self.pixel_x_um if readout_s > 0.0 else 0.0
        if self.sheet_axis == "y":
            # Camera rows (r) lie along the tilted light sheet -> stage X * cos(theta);
            # camera cols (c) span stage Y.
            return (c0, r0, 0.0, (dy_um * self.cos_theta) / self.pixel_x_um + roll_dxg_dr, dx_um / self.pixel_y_um, 0.0)
        # Camera cols (c) lie along the tilted light sheet -> stage X * cos(theta);
        # camera rows (r) span stage Y.
        return (c0, r0, (dx_um * self.cos_theta) / self.pixel_x_um, roll_dxg_dr, 0.0, dy_um / self.pixel_y_um)

    def warmup(self) -> None:
        """Pre-compile the CUDA kernel before enabling lasers (out-of-bounds so grids stay untouched)."""
        if not self._use_gpu:
            return
        dummy = _cuda.to_device(np.zeros((1, 1), dtype=np.uint16), stream=self._stream)
        _splat_kernel: Any = _splat_frame_2d_kernel
        _splat_kernel[(1, 1), (1, 1), self._stream](
            dummy, self._d_sum, self._d_wgt, 0.0, 0.0, -1000.0, -1000.0, 0.0, 0.0, 0.0, 0.0
        )
        self._stream.synchronize()

    def splat_batch(  # noqa: C901
        self,
        y_um: float,
        x_samples: Sequence[tuple[float, np.ndarray] | tuple[float, np.ndarray, float]],
        *,
        sync: bool = False,
    ) -> None:
        """Transform and bilinearly splat `(x_um, frame[, v_um_s])` items; async on GPU unless `sync=True`."""
        if not x_samples:
            if sync and self._use_gpu:
                self._stream.synchronize()
            return
        base_yg = (y_um - self.y_lo) / self.pixel_y_um
        if self._use_gpu:
            threads = (16, 16)
            for item in x_samples:
                x_um, frame = item[0], item[1]
                v_um_s = float(item[2]) if len(item) >= 3 else 0.0
                arr = (
                    frame
                    if (isinstance(frame, np.ndarray) and frame.flags.c_contiguous)
                    else np.ascontiguousarray(frame)
                )
                if arr.ndim == 1:
                    arr = arr[None, :]
                h, w = arr.shape
                if h == 0 or w == 0:
                    continue
                sig = ((h, w), arr.dtype)
                if self._d_frame is None or self._d_frame_sig != sig:
                    self._d_frame = _cuda.device_array((h, w), dtype=arr.dtype)  # type: ignore[arg-type]
                    self._d_frame_sig = sig
                self._d_frame.copy_to_device(arr, stream=self._stream)
                c0, r0, dxg_dc, dxg_dr, dyg_dc, dyg_dr = self._frame_affine(h, w, v_um_s=v_um_s)
                base_xg = (x_um - self.x_lo) / self.pixel_x_um
                blocks = ((h + threads[0] - 1) // threads[0], (w + threads[1] - 1) // threads[1])
                _splat_kernel: Any = _splat_frame_2d_kernel
                _splat_kernel[blocks, threads, self._stream](
                    self._d_frame,
                    self._d_sum,
                    self._d_wgt,
                    c0,
                    r0,
                    base_xg,
                    base_yg,
                    dxg_dc,
                    dxg_dr,
                    dyg_dc,
                    dyg_dr,
                )
            if sync:
                self._stream.synchronize()
            return

        # CPU fallback (identical bilinear splat math)
        for item in x_samples:
            x_um, frame = item[0], item[1]
            v_um_s = float(item[2]) if len(item) >= 3 else 0.0
            arr = np.asarray(frame, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            h, w = arr.shape
            if h == 0 or w == 0:
                continue
            c0, r0, dxg_dc, dxg_dr, dyg_dc, dyg_dr = self._frame_affine(h, w, v_um_s=v_um_s)
            base_xg = (x_um - self.x_lo) / self.pixel_x_um
            rr, cc = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
            dc = cc - c0
            dr = rr - r0
            xg = base_xg + dxg_dc * dc + dxg_dr * dr
            yg = base_yg + dyg_dc * dc + dyg_dr * dr
            ix0 = np.floor(xg).astype(np.int64)
            iy0 = np.floor(yg).astype(np.int64)
            fx = xg - ix0
            fy = yg - iy0
            for dy, wy in ((0, 1.0 - fy), (1, fy)):
                iy = iy0 + dy
                for dx, wx in ((0, 1.0 - fx), (1, fx)):
                    ix = ix0 + dx
                    wgt = wy * wx
                    valid = (iy >= 0) & (iy < self.n_y) & (ix >= 0) & (ix < self.n_x) & (wgt > 0.0)
                    if np.any(valid):
                        np.add.at(self.sum_grid, (iy[valid], ix[valid]), arr[valid] * wgt[valid])
                        np.add.at(self.cnt_grid, (iy[valid], ix[valid]), wgt[valid])

    def sync(self) -> None:
        """Wait for any queued GPU splats on this accumulator's stream."""
        if self._use_gpu:
            self._stream.synchronize()

    def add_strip(
        self,
        y_um: float,
        x_samples: Sequence[tuple[float, np.ndarray]],
    ) -> None:
        """Transform and bilinearly splat every `(r, c, t)` camera pixel onto the 2D `(Y, X)` grid."""
        self.splat_batch(y_um, x_samples, sync=True)

    def to_array_and_counts(self, *, dtype: Literal["uint8", "uint16"] = "uint8") -> tuple[np.ndarray, np.ndarray]:
        """Return `(image, weights_float32)` of shape `(Y, X)`; unobserved pixels remain 0."""
        if self._use_gpu:
            self._stream.synchronize()
            sum_grid = self._d_sum.copy_to_host()
            cnt_grid = self._d_wgt.copy_to_host()
        else:
            sum_grid = self.sum_grid
            cnt_grid = self.cnt_grid
        out = np.zeros((self.n_y, self.n_x), dtype=np.float64)
        mask = cnt_grid > 0
        out[mask] = sum_grid[mask] / cnt_grid[mask]
        hi = 65535 if dtype == "uint16" else 255
        np_dtype = np.uint16 if dtype == "uint16" else np.uint8
        return np.clip(np.round(out), 0, hi).astype(np_dtype), cnt_grid.astype(np.float32)

    def to_uint8_and_counts(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(image_uint8, weights_float32)` of shape `(Y, X)`; unobserved pixels remain 0."""
        return self.to_array_and_counts(dtype="uint8")

    def to_uint8(self) -> np.ndarray:
        """Return `(Y, X)` uint8 image; unobserved pixels remain 0."""
        img, _ = self.to_array_and_counts(dtype="uint8")
        return img


def _live_snapshot_paths(target: Path) -> tuple[Path, Path]:
    """Return `(live_npy_path, live_json_path)` sibling files for in-progress overview display."""
    if not target.name.endswith(".ome.zarr"):
        target = target.with_name(f"{target.name}.ome.zarr")
    stem = target.name.removesuffix(".ome.zarr")
    return target.with_name(f"{stem}.live.npy"), target.with_name(f"{stem}.live.json")


def _write_live_overview_snapshot(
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
        new_w = max(1, round(w * factor))
        new_h = max(1, round(h * factor))
        small = cv2.resize(grid_2d, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        new_h, new_w = h, w
        small = grid_2d
    live_px_x = (w * pixel_x_um) / new_w
    live_px_y = (h * pixel_y_um) / new_h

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
        "scale": [1.0, float(z_step), float(live_px_y), float(live_px_x)],
        "translation": [0.0, float(z_um), float(y_lo), float(x_lo)],
        "z_positions": [float(z_um)],
        "row_idx": int(row_idx),
        "total": int(total),
        "modified_at": time.time(),
    }
    tmp_json = live_json.with_name(f".{live_json.name}.tmp")
    tmp_json.write_text(json.dumps(meta), encoding="utf-8")
    tmp_json.replace(live_json)


def _remove_live_overview_snapshot(target: Path) -> None:
    live_npy, live_json = _live_snapshot_paths(target)
    for p in (
        live_json,
        live_npy,
        live_json.with_name(f".{live_json.name}.tmp"),
        live_npy.with_name(f".{live_npy.name}.tmp"),
    ):
        with contextlib.suppress(OSError):
            p.unlink(missing_ok=True)


def _write_2d_overview_zarr(
    grid_2d: np.ndarray,
    *,
    target: Path,
    x_lo: float,
    y_lo: float,
    z_um: float,
    z_step: float,
    pixel_x_um: float,
    pixel_y_um: float,
) -> Path:
    """Write a 2D `(Y, X)` array as a 4D `(1, 1, Y, X)` OME-Zarr v0.6 store."""
    if not target.name.endswith(".ome.zarr"):
        target = target.with_name(f"{target.name}.ome.zarr")
    grid = grid_2d[None, None, :, :]
    if np.issubdtype(grid.dtype, np.floating):
        dtype_str = "float32"
    elif grid.dtype == np.uint16:
        dtype_str = "uint16"
    else:
        dtype_str = "uint8"
    target.mkdir(parents=True, exist_ok=True)
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": str(target / "0")},
            "metadata": {
                "shape": list(grid.shape),
                "data_type": dtype_str,
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(grid.shape)}},
                "dimension_names": ["c", "z", "y", "x"],
            },
            "create": True,
            "delete_existing": True,
        }
    ).result()
    store[...].write(grid).result()

    root_meta = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "ome": {
                "version": "0.6",
                "multiscales": [
                    {
                        "coordinateSystems": [
                            {
                                "name": "physical",
                                "axes": [
                                    {"name": "c", "type": "channel"},
                                    {"name": "z", "type": "space", "unit": "micrometer"},
                                    {"name": "y", "type": "space", "unit": "micrometer"},
                                    {"name": "x", "type": "space", "unit": "micrometer"},
                                ],
                            }
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {
                                        "type": "sequence",
                                        "input": {"path": "0"},
                                        "output": {"name": "physical"},
                                        "transformations": [
                                            {"type": "scale", "scale": [1.0, z_step, pixel_y_um, pixel_x_um]},
                                            {"type": "translation", "translation": [0.0, z_um, y_lo, x_lo]},
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        },
    }
    (target / "zarr.json").write_text(json.dumps(root_meta, indent=2), encoding="utf-8")
    return target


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
    """Sweep `cfg.y_positions_um` with lasers held on and write one 2D overview OME-Zarr per channel."""
    del on_preview
    if not cameras:
        raise ValueError("run_overview_pass requires at least one camera")
    if not cfg.y_positions_um:
        raise ValueError("run_overview_pass requires at least one Y row")

    lower_x = await stage.x.get_lower_limit() if hasattr(stage.x, "get_lower_limit") else -1e9
    upper_x = await stage.x.get_upper_limit() if hasattr(stage.x, "get_upper_limit") else 1e9
    x_lo = max(lower_x, min(cfg.x_range_um))
    x_hi = min(upper_x, max(cfg.x_range_um))
    y_lo = min(cfg.y_positions_um) - 0.5 * cfg.y_fov_um
    y_hi = max(cfg.y_positions_um) + 0.5 * cfg.y_fov_um

    px_x_um, px_y_um = cfg.resolved_pixel_xy
    grids: dict[str, _OverviewAccumulator] = {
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
        for ch_id in cameras
    }

    active = False
    row_frames: dict[str, list[tuple[float, np.ndarray]]] = {ch_id: [] for ch_id in cameras}
    timing_rows: dict[str, list[dict[str, Any]]] = {ch_id: [] for ch_id in cameras}
    unsubscribes: list[Callable[[], None]] = []

    def _make_handler(ch_id: str) -> Callable[[Any], Any]:
        async def _on_frame(frame: Any) -> None:
            if not active:
                return
            arr = _decode_frame(frame)
            row_frames[ch_id].append((time.monotonic(), arr))

        return _on_frame

    prev_x = await _capture_axis_motion(stage.x)
    prev_y = await _capture_axis_motion(stage.y)
    prev_z = await _capture_axis_motion(stage.z)
    # Keep Y and Z at normal fast positioning speeds; only throttle X during the sweep itself.

    # Pre-warm CUDA kernel while lasers are still off so row 1 doesn't pay JIT compile time.
    for grid in grids.values():
        grid.warmup()

    for ch_id, cam in cameras.items():
        await cam.start_preview(TriggerMode.OFF)
        handler = _make_handler(ch_id)
        if hasattr(cam, "subscribe"):
            unsubscribes.append(cam.subscribe("preview", handler))
        elif hasattr(cam, "preview_frames"):
            unsubscribes.append(cam.preview_frames.subscribe(handler))

    for laser in lasers:
        if hasattr(laser, "enable_laser_output"):
            await laser.enable_laser_output()
        else:
            await laser.enable_output()

    async def _poll_x(stop_flag: asyncio.Event, enc_t: list[float], enc_x: list[float]) -> None:
        while not stop_flag.is_set():
            if hasattr(stage.x, "get_position"):
                with contextlib.suppress(Exception):
                    pos = float(await stage.x.get_position())
                    enc_t.append(time.monotonic())
                    enc_x.append(pos)
            await asyncio.sleep(0.015)

    finished_ok = False
    try:
        await stage.z.move_abs(cfg.z_um, wait=True)
        total = len(cfg.y_positions_um)
        for idx, y_um in enumerate(cfg.y_positions_um, start=1):
            if cancel_event is not None and cancel_event.is_set():
                break
            cur_x = await stage.x.get_position() if hasattr(stage.x, "get_position") else x_lo
            if cfg.serpentine:
                start_x, end_x = (x_lo, x_hi) if abs(cur_x - x_lo) <= abs(cur_x - x_hi) else (x_hi, x_lo)
            else:
                start_x, end_x = x_lo, x_hi

            # Position to (y_um, start_x) at normal fast stage speed, then switch X to sweep speed.
            await _set_axis_motion(
                stage.x, speed=prev_x.speed, acceleration=prev_x.acceleration, ramptime_ms=prev_x.ramptime_ms
            )
            await asyncio.gather(stage.y.move_abs(y_um, wait=True), stage.x.move_abs(start_x, wait=True))
            await _set_axis_motion(
                stage.x, speed=cfg.speed_um_s, acceleration=cfg.acceleration_um_s2, ramptime_ms=cfg.ramptime_ms
            )
            for buf in row_frames.values():
                buf.clear()

            enc_t = [time.monotonic()]
            enc_x = [start_x]
            row_frame_t: dict[str, list[float]] = {ch_id: [] for ch_id in cameras}
            row_frame_x: dict[str, list[float]] = {ch_id: [] for ch_id in cameras}

            def _flush_ready(
                cutoff_t: float,
                *,
                final: bool = False,
                _enc_t: list[float] = enc_t,
                _enc_x: list[float] = enc_x,
                _start_x: float = start_x,
                _end_x: float = end_x,
                _y_um: float = y_um,
                _row_frame_t: dict[str, list[float]] = row_frame_t,
                _row_frame_x: dict[str, list[float]] = row_frame_x,
            ) -> None:
                if len(_enc_t) < 2 and not final:
                    return
                t0_f, t1_f = _enc_t[0], _enc_t[-1]
                span_f = max(t1_f - t0_f, 1e-6)
                use_enc_now = len(_enc_t) >= 2 and (_enc_t[-1] > _enc_t[0])
                for ch_id, buf in row_frames.items():
                    if not buf:
                        if final:
                            grids[ch_id].sync()
                        continue
                    ready: list[tuple[float, np.ndarray, float]] = []
                    keep: list[tuple[float, np.ndarray]] = []
                    for tf, frame_arr in buf:
                        if final or tf <= cutoff_t:
                            if use_enc_now:
                                x_um = float(np.interp(tf, _enc_t, _enc_x))
                                k = int(np.searchsorted(_enc_t, tf, side="right")) - 1
                                k = max(0, min(k, len(_enc_t) - 2))
                                v_inst = (_enc_x[k + 1] - _enc_x[k]) / max(_enc_t[k + 1] - _enc_t[k], 1e-6)
                            else:
                                x_um = _start_x + max(0.0, min(1.0, (tf - t0_f) / span_f)) * (_end_x - _start_x)
                                v_inst = (_end_x - _start_x) / span_f
                            _row_frame_t[ch_id].append(float(tf))
                            _row_frame_x[ch_id].append(x_um)
                            if x_lo <= x_um <= x_hi:
                                ready.append((x_um, frame_arr, v_inst))
                        else:
                            keep.append((tf, frame_arr))
                    buf[:] = keep
                    if ready or final:
                        grids[ch_id].splat_batch(_y_um, ready, sync=final)

            async def _poll_and_flush(
                stop_flag: asyncio.Event,
                _enc_t: list[float] = enc_t,
                _enc_x: list[float] = enc_x,
            ) -> None:
                while not stop_flag.is_set():
                    if hasattr(stage.x, "get_position"):
                        with contextlib.suppress(Exception):
                            pos = float(await stage.x.get_position())
                            now_t = time.monotonic()
                            _enc_t.append(now_t)
                            _enc_x.append(pos)
                            _flush_ready(now_t, final=False)
                    await asyncio.sleep(0.015)

            stop_poll = asyncio.Event()
            poll_task = asyncio.create_task(_poll_and_flush(stop_poll))
            active = True
            try:
                await stage.x.move_abs(end_x, wait=True)
            finally:
                active = False
                stop_poll.set()
                await poll_task
            enc_t.append(time.monotonic())
            enc_x.append(end_x)

            use_enc = len(enc_t) >= 4 and (enc_t[-2] > enc_t[0])
            _flush_ready(enc_t[-1], final=True)
            for ch_id in cameras:
                timing_rows[ch_id].append(
                    {
                        "row_idx": idx,
                        "y_um": float(y_um),
                        "start_x": float(start_x),
                        "end_x": float(end_x),
                        "use_enc": bool(use_enc),
                        "enc_t": [float(v) for v in enc_t],
                        "enc_x": [float(v) for v in enc_x],
                        "frame_t": row_frame_t[ch_id],
                        "frame_x": row_frame_x[ch_id],
                    }
                )
                snap_img, _ = grids[ch_id].to_array_and_counts(dtype="uint8")
                await asyncio.to_thread(
                    _write_live_overview_snapshot,
                    snap_img,
                    target=targets[ch_id],
                    x_lo=x_lo,
                    y_lo=y_lo,
                    z_um=cfg.z_um,
                    z_step=cfg.y_fov_um,
                    pixel_x_um=px_x_um,
                    pixel_y_um=px_y_um,
                    row_idx=idx,
                    total=total,
                )

            if on_row is not None:
                on_row(idx, total, y_um)
        finished_ok = True
    finally:
        if not finished_ok:
            for ch_id in grids:
                _remove_live_overview_snapshot(targets[ch_id])
        active = False
        for unsub in unsubscribes:
            unsub()
        await asyncio.gather(
            *(
                laser.disable_laser_output() if hasattr(laser, "disable_laser_output") else laser.disable_output()
                for laser in lasers
            ),
            return_exceptions=True,
        )
        await asyncio.gather(*(cam.stop_preview() for cam in cameras.values()), return_exceptions=True)
        await _set_axis_motion(
            stage.x, speed=prev_x.speed, acceleration=prev_x.acceleration, ramptime_ms=prev_x.ramptime_ms
        )
        await _set_axis_motion(
            stage.y, speed=prev_y.speed, acceleration=prev_y.acceleration, ramptime_ms=prev_y.ramptime_ms
        )
        await _set_axis_motion(
            stage.z, speed=prev_z.speed, acceleration=prev_z.acceleration, ramptime_ms=prev_z.ramptime_ms
        )

    written: dict[str, Path] = {}
    for ch_id, grid in grids.items():
        img, counts = grid.to_uint8_and_counts()
        written[ch_id] = await asyncio.to_thread(
            _write_2d_overview_zarr,
            img,
            target=targets[ch_id],
            x_lo=x_lo,
            y_lo=y_lo,
            z_um=cfg.z_um,
            z_step=cfg.y_fov_um,
            pixel_x_um=px_x_um,
            pixel_y_um=px_y_um,
        )
        _remove_live_overview_snapshot(targets[ch_id])
        counts_name = targets[ch_id].name.removesuffix(".ome.zarr") + ".counts.ome.zarr"
        await asyncio.to_thread(
            _write_2d_overview_zarr,
            counts,
            target=targets[ch_id].with_name(counts_name),
            x_lo=x_lo,
            y_lo=y_lo,
            z_um=cfg.z_um,
            z_step=cfg.y_fov_um,
            pixel_x_um=px_x_um,
            pixel_y_um=px_y_um,
        )
        timing_path = targets[ch_id].with_name(targets[ch_id].name.removesuffix(".ome.zarr") + ".timing.json")
        timing_payload = {
            "channel": ch_id,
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
        await asyncio.to_thread(timing_path.write_text, json.dumps(timing_payload))
    return written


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
    """Run a laser-on 2D overview using the free-run DAQ hardware encoder + ``open_stack`` (zero polling).

    Each row captures raw frames via ``open_stack`` / ``begin_batch(TriggerMode.OFF)`` while the
    NI DAQ records every ``0.025 µm`` X4 encoder transition and ``Expose Out`` rising edge.
    Frames are matched 1-to-1 by hardware frame number, interpolated against the hardware encoder
    trace, and splatted onto a persistent GPU ``(sum, weight)`` grid at ``(pixel_x_um, pixel_y_um)``.
    Outputs are ``uint16`` (no 255 clipping), plus ``*.counts.ome.zarr`` and ``*.timing.json``.
    """
    import shutil  # noqa: PLC0415

    from ome_zarr_writer import Compression, ScaleLevel, WriterSettings  # noqa: PLC0415

    from vxl.devices.camera.base import CaptureState  # noqa: PLC0415

    if not cfg.y_positions_um:
        raise ValueError("run_daq_overview_pass requires at least one Y row")

    info = await stage.x.get_continuous_scan_info()
    if info is None:
        raise RuntimeError("stage x axis has no continuous scan encoder info")
    edge_spacing = float(info.edge_spacing)
    x4_step = edge_spacing / 4.0

    lower_x = await stage.x.get_lower_limit() if hasattr(stage.x, "get_lower_limit") else -1e9
    upper_x = await stage.x.get_upper_limit() if hasattr(stage.x, "get_upper_limit") else 1e9
    x_lo = max(lower_x, min(cfg.x_range_um))
    x_hi = min(upper_x, max(cfg.x_range_um))
    y_lo = min(cfg.y_positions_um) - 0.5 * cfg.y_fov_um
    y_hi = max(cfg.y_positions_um) + 0.5 * cfg.y_fov_um
    px_x_um, px_y_um = cfg.resolved_pixel_xy
    plane_spacing_q = max(x4_step, round(px_x_um / x4_step) * x4_step)

    grids: dict[str, _OverviewAccumulator] = {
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
        for ch_id in channels
    }
    for grid in grids.values():
        grid.warmup()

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

    prev_x = await _capture_axis_motion(stage.x)
    prev_y = await _capture_axis_motion(stage.y)
    prev_z = await _capture_axis_motion(stage.z)

    for laser in lasers:
        if hasattr(laser, "enable_laser_output"):
            await laser.enable_laser_output()
        else:
            await laser.enable_output()

    finished_ok = False
    try:
        await stage.z.move_abs(cfg.z_um, wait=True)
        total = len(cfg.y_positions_um)
        for idx, y_um in enumerate(cfg.y_positions_um, start=1):
            if cancel_event is not None and cancel_event.is_set():
                break
            cur_x = await stage.x.get_position() if hasattr(stage.x, "get_position") else x_lo
            if cfg.serpentine:
                start_x, end_x = (x_lo, x_hi) if abs(cur_x - x_lo) <= abs(cur_x - x_hi) else (x_hi, x_lo)
            else:
                start_x, end_x = x_lo, x_hi

            await _set_axis_motion(
                stage.x, speed=prev_x.speed, acceleration=prev_x.acceleration, ramptime_ms=prev_x.ramptime_ms
            )
            await asyncio.gather(stage.y.move_abs(y_um, wait=True), stage.x.move_abs(start_x, wait=True))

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
            expose_out_map = {cam_id: float(exposure_s_by_cam.get(cam_id, 0.001)) for cam_id, _ in channels.values()}
            origin = await stage.x.get_position()
            use_hw_scan = hasattr(stage.x, "prepare_continuous_scan") and hasattr(stage.x, "start_continuous_scan")
            prepared_hw = False
            window_armed = False
            row_subpath = tmp_base_subpath / f".ov_tmp_{idx:04d}"
            row_dir = tmp_base_dir / f".ov_tmp_{idx:04d}"
            opened = False
            row_ok = False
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
                        win_start = enc_pos + direction * pad
                        win_end = end_x - direction * pad
                        await stage.x.arm_scan_window(float(win_start), float(win_end))
                        window_armed = True
                else:
                    await _set_axis_motion(
                        stage.x, speed=cfg.speed_um_s, acceleration=cfg.acceleration_um_s2, ramptime_ms=cfg.ramptime_ms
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
                    await asyncio.gather(*(cam.stop_batch() for _, cam in channels.values()), return_exceptions=True)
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
                    await asyncio.gather(*(cam.close_stack() for _, cam in channels.values()), return_exceptions=True)
                    opened = False

            enc_t = np.asarray(recording.encoder_t_s, dtype=np.float64)
            enc_x = np.asarray(recording.encoder_position, dtype=np.float64)
            has_enc = enc_t.size >= 2 and (enc_t[-1] > enc_t[0])
            enc_step = max(1, enc_t.size // 1000)

            for ch_id, (cam_id, _cam) in channels.items():
                nums = numbers_by_ch[ch_id]
                times = match_frames(
                    recording.exposure_s.get(cam_id, []), nums.numbers, expose_out_s=expose_out_map[cam_id]
                )
                f_starts = times.frame_start_s
                zarr_path = row_dir / f"{ch_id}.ome.zarr" / "0"
                frame_t_list: list[float] = []
                frame_x_list: list[float] = []
                if zarr_path.exists() and len(f_starts) > 0 and has_enc:
                    store = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(zarr_path)}}).result()
                    ndim = len(store.shape)
                    z_axis = 0 if ndim == 3 else (1 if ndim == 4 else 2)
                    n_stored = min(int(store.shape[z_axis]), len(f_starts))
                    chunk_sz = 128
                    for k0 in range(0, n_stored, chunk_sz):
                        k1 = min(n_stored, k0 + chunk_sz)
                        if ndim == 3:
                            block = np.asarray(store[k0:k1, :, :].read().result())
                        elif ndim == 4:
                            block = np.asarray(store[0, k0:k1, :, :].read().result())
                        else:
                            block = np.asarray(store[0, 0, k0:k1, :, :].read().result())
                        batch: list[tuple[float, np.ndarray, float]] = []
                        for offset in range(k1 - k0):
                            t_exp = float(f_starts[k0 + offset])
                            if not math.isfinite(t_exp):
                                continue
                            x_um = float(np.interp(t_exp, enc_t, enc_x))
                            t_lo_v = max(float(enc_t[0]), t_exp - 0.005)
                            t_hi_v = min(float(enc_t[-1]), t_exp + 0.005)
                            dt_v = t_hi_v - t_lo_v
                            v_inst = (
                                float((np.interp(t_hi_v, enc_t, enc_x) - np.interp(t_lo_v, enc_t, enc_x)) / dt_v)
                                if dt_v > 0.0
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
            for ch_id, grid in grids.items():
                snap_img, _ = grid.to_array_and_counts(dtype="uint16")
                if on_preview is not None:
                    on_preview(ch_id, snap_img)
                await asyncio.to_thread(
                    _write_live_overview_snapshot,
                    snap_img,
                    target=targets[ch_id],
                    x_lo=x_lo,
                    y_lo=y_lo,
                    z_um=cfg.z_um,
                    z_step=cfg.y_fov_um,
                    pixel_x_um=px_x_um,
                    pixel_y_um=px_y_um,
                    row_idx=idx,
                    total=total,
                )
            if on_row is not None:
                on_row(idx, total, y_um)
        finished_ok = True
    finally:
        if not finished_ok:
            for ch_id in grids:
                _remove_live_overview_snapshot(targets[ch_id])
        with contextlib.suppress(Exception):
            await recorder.abort()
        await asyncio.gather(
            *(
                laser.disable_laser_output() if hasattr(laser, "disable_laser_output") else laser.disable_output()
                for laser in lasers
            ),
            return_exceptions=True,
        )
        await _set_axis_motion(
            stage.x, speed=prev_x.speed, acceleration=prev_x.acceleration, ramptime_ms=prev_x.ramptime_ms
        )
        await _set_axis_motion(
            stage.y, speed=prev_y.speed, acceleration=prev_y.acceleration, ramptime_ms=prev_y.ramptime_ms
        )
        await _set_axis_motion(
            stage.z, speed=prev_z.speed, acceleration=prev_z.acceleration, ramptime_ms=prev_z.ramptime_ms
        )

    written: dict[str, Path] = {}
    for ch_id, grid in grids.items():
        img, counts = grid.to_array_and_counts(dtype="uint16")
        written[ch_id] = await asyncio.to_thread(
            _write_2d_overview_zarr,
            img,
            target=targets[ch_id],
            x_lo=x_lo,
            y_lo=y_lo,
            z_um=cfg.z_um,
            z_step=cfg.y_fov_um,
            pixel_x_um=px_x_um,
            pixel_y_um=px_y_um,
        )
        _remove_live_overview_snapshot(targets[ch_id])
        counts_name = targets[ch_id].name.removesuffix(".ome.zarr") + ".counts.ome.zarr"
        await asyncio.to_thread(
            _write_2d_overview_zarr,
            counts,
            target=targets[ch_id].with_name(counts_name),
            x_lo=x_lo,
            y_lo=y_lo,
            z_um=cfg.z_um,
            z_step=cfg.y_fov_um,
            pixel_x_um=px_x_um,
            pixel_y_um=px_y_um,
        )
        timing_path = targets[ch_id].with_name(targets[ch_id].name.removesuffix(".ome.zarr") + ".timing.json")
        timing_payload = {
            "channel": ch_id,
            "source": "daq_free_run",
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
        await asyncio.to_thread(timing_path.write_text, json.dumps(timing_payload))
    return written
