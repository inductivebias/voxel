"""Standalone continuous 2D overview sweep (multi-camera, lasers held on, exact pixel_um grid)."""

import asyncio
import contextlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tensorstore as ts

from vxl.devices.camera.base import TriggerMode
from vxl.instrument.scout import _capture_axis_motion, _decode_frame, _set_axis_motion

try:
    from numba import cuda as _cuda

    _HAS_CUDA = bool(_cuda.is_available() and len(_cuda.gpus) > 0)
except Exception:
    _cuda = None  # type: ignore[assignment]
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

    def _frame_affine(self, h: int, w: int) -> tuple[float, float, float, float, float, float]:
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
        if self.sheet_axis == "y":
            # Camera rows (r) lie along the tilted light sheet -> stage X * cos(theta);
            # camera cols (c) span stage Y.
            return (c0, r0, 0.0, (dy_um * self.cos_theta) / self.pixel_x_um, dx_um / self.pixel_y_um, 0.0)
        # Camera cols (c) lie along the tilted light sheet -> stage X * cos(theta);
        # camera rows (r) span stage Y.
        return (c0, r0, (dx_um * self.cos_theta) / self.pixel_x_um, 0.0, 0.0, dy_um / self.pixel_y_um)

    def add_strip(
        self,
        y_um: float,
        x_samples: Sequence[tuple[float, np.ndarray]],
    ) -> None:
        """Transform and bilinearly splat every `(r, c, t)` camera pixel onto the 2D `(Y, X)` grid."""
        if not x_samples:
            return
        base_yg = (y_um - self.y_lo) / self.pixel_y_um
        if self._use_gpu:
            threads = (16, 16)
            for x_um, frame in x_samples:
                arr = np.ascontiguousarray(frame)
                if arr.ndim == 1:
                    arr = arr[None, :]
                h, w = arr.shape
                if h == 0 or w == 0:
                    continue
                sig = ((h, w), arr.dtype)
                if self._d_frame is None or self._d_frame_sig != sig:
                    self._d_frame = _cuda.device_array((h, w), dtype=arr.dtype)
                    self._d_frame_sig = sig
                self._d_frame.copy_to_device(arr, stream=self._stream)
                c0, r0, dxg_dc, dxg_dr, dyg_dc, dyg_dr = self._frame_affine(h, w)
                base_xg = (x_um - self.x_lo) / self.pixel_x_um
                blocks = ((h + threads[0] - 1) // threads[0], (w + threads[1] - 1) // threads[1])
                _splat_frame_2d_kernel[blocks, threads, self._stream](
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
            self._stream.synchronize()
            return

        # CPU fallback (identical bilinear splat math)
        for x_um, frame in x_samples:
            arr = np.asarray(frame, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            h, w = arr.shape
            if h == 0 or w == 0:
                continue
            c0, r0, dxg_dc, dxg_dr, dyg_dc, dyg_dr = self._frame_affine(h, w)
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

    def to_uint8_and_counts(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(image_uint8, weights_float32)` of shape `(Y, X)`; unobserved pixels remain 0."""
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
        return np.clip(np.round(out), 0, 255).astype(np.uint8), cnt_grid.astype(np.float32)

    def to_uint8(self) -> np.ndarray:
        """Return `(Y, X)` uint8 image; unobserved pixels remain 0."""
        img, _ = self.to_uint8_and_counts()
        return img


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
    dtype_str = "float32" if np.issubdtype(grid.dtype, np.floating) else "uint8"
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
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Path]:
    """Sweep `cfg.y_positions_um` with lasers held on and write one 2D overview OME-Zarr per channel."""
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
            geometry=cfg.camera_geometry.get(ch_id) if cfg.camera_geometry else None,
        )
        for ch_id in cameras
    }

    active = False
    row_frames: dict[str, list[tuple[float, np.ndarray]]] = {ch_id: [] for ch_id in cameras}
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
    await _set_axis_motion(
        stage.x, speed=cfg.speed_um_s, acceleration=cfg.acceleration_um_s2, ramptime_ms=cfg.ramptime_ms
    )
    await _set_axis_motion(
        stage.y, speed=cfg.speed_um_s, acceleration=cfg.acceleration_um_s2, ramptime_ms=cfg.ramptime_ms
    )
    await _set_axis_motion(
        stage.z,
        speed=min(cfg.speed_um_s, 3000.0),
        acceleration=cfg.acceleration_um_s2,
        ramptime_ms=cfg.ramptime_ms,
    )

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

            await asyncio.gather(stage.y.move_abs(y_um, wait=True), stage.x.move_abs(start_x, wait=True))
            for buf in row_frames.values():
                buf.clear()

            enc_t = [time.monotonic()]
            enc_x = [start_x]
            stop_poll = asyncio.Event()
            poll_task = asyncio.create_task(_poll_x(stop_poll, enc_t, enc_x))
            active = True
            try:
                await stage.x.move_abs(end_x, wait=True)
            finally:
                active = False
                stop_poll.set()
                await poll_task
            enc_t.append(time.monotonic())
            enc_x.append(end_x)

            t0, t1 = enc_t[0], enc_t[-1]
            span_t = max(t1 - t0, 1e-6)
            use_enc = len(enc_t) >= 4 and (enc_t[-2] > enc_t[0])
            for ch_id, buf in row_frames.items():
                x_samples: list[tuple[float, np.ndarray]] = []
                for tf, frame_arr in buf:
                    x_um = (
                        float(np.interp(tf, enc_t, enc_x))
                        if use_enc
                        else start_x + max(0.0, min(1.0, (tf - t0) / span_t)) * (end_x - start_x)
                    )
                    if x_lo <= x_um <= x_hi:
                        x_samples.append((x_um, frame_arr))
                grids[ch_id].add_strip(y_um, x_samples)

            if on_row is not None:
                on_row(idx, total, y_um)
    finally:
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
    return written
