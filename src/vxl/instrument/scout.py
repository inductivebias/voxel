"""Continuous no-Zarr scout runner with 3-axis gentle motion, encoder tracking, edge-following, and Z probing."""

import asyncio
import contextlib
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorstore as ts

from vxl.devices.camera.base import TriggerMode
from vxl.instrument.roi_planner import (
    ScoutSample,
    TissueEnvelope,
    build_envelope,
    detect_tissue_samples,
    summarize_scout_frame,
)
from vxl.preview.protocol import PreviewFrame


@dataclass(frozen=True)
class ScoutConfig:
    """Parameters for a gentle, encoder-tracked continuous scout sweep."""

    x_range_um: tuple[float, float] = (20000.0, 130000.0)
    y_range_um: tuple[float, float] = (20000.0, 82000.0)
    y_step_um: float = 4000.0
    coarse_y_step_um: float = 8000.0
    edge_band_um: float = 2000.0
    adaptive: bool = False
    edge_follow: bool = True
    z_positions_um: tuple[float, ...] = (16300.0,)
    z_probe_points: int = 9
    z_probe_span_um: float = 3000.0
    speed_um_s: float = 5000.0
    acceleration_um_s2: float = 2500.0
    ramptime_ms: float = 50.0
    ramp_margin_um: float = 0.0
    snr_threshold: float = 6.0
    min_delta: float = 3.0
    min_run_length: int = 2
    y_fov_um: float = 624.0
    x_step_um: float = 200.0
    y_pixel_um: float | None = None
    skip_snr: bool = False


RowCallback = Callable[[int, int, float, float, list[ScoutSample]], None]
LiveSampleCallback = Callable[[ScoutSample, np.ndarray | None], None]


class LiveOverviewGrid:
    """Incremental vectorized `(Y, X)` accumulator for live and offline strip-profile splatting."""

    def __init__(
        self,
        *,
        x_range_um: tuple[float, float],
        y_range_um: tuple[float, float],
        y_fov_um: float,
        y_step_um: float,
        x_step_um: float = 200.0,
        y_pixel_um: float | None = None,
    ) -> None:
        self.x_lo, self.x_hi = x_range_um
        self.y_lo, self.y_hi = y_range_um
        self.y_fov_um = y_fov_um
        self.y_step_um = y_step_um
        self.x_step_um = x_step_um
        self.ov_y_step = (
            float(y_pixel_um) if y_pixel_um is not None and y_pixel_um > 0 else min(100.0, max(32.0, y_step_um / 16.0))
        )
        self.band_um = max(y_fov_um, y_step_um)
        self.n_y = max(1, math.ceil((self.y_hi - self.y_lo + self.band_um) / self.ov_y_step))
        self.n_x = max(1, math.ceil((self.x_hi - self.x_lo) / x_step_um))
        self.span_px = max(1, round(self.band_um / self.ov_y_step))
        self._dst_u = np.linspace(0.0, 1.0, self.span_px)
        self.sum_grid = np.zeros((self.n_y, self.n_x), dtype=np.float64)
        self.cnt_grid = np.zeros((self.n_y, self.n_x), dtype=np.float64)

    def add_profile(self, sx: float, sy: float, prof: np.ndarray) -> None:
        """Splat one 1D Stage-Y profile at `(sx, sy)` into the grid."""
        ix = int((sx - self.x_lo) / self.x_step_um)
        if not (0 <= ix < self.n_x) or prof.size == 0:
            return
        iy0 = round((sy - 0.5 * (self.band_um - self.y_fov_um) - self.y_lo) / self.ov_y_step)
        resampled = np.interp(self._dst_u, np.linspace(0.0, 1.0, prof.size), prof.astype(np.float64))
        src_start = max(0, -iy0)
        dst_start = max(0, iy0)
        dst_end = min(self.n_y, iy0 + self.span_px)
        count = dst_end - dst_start
        if count <= 0:
            return
        self.sum_grid[dst_start:dst_end, ix] += resampled[src_start : src_start + count]
        self.cnt_grid[dst_start:dst_end, ix] += 1.0

    def to_uint8(self) -> np.ndarray:
        """Return the current `(Y, X)` uint8 overview image."""
        merged = np.divide(self.sum_grid, np.maximum(self.cnt_grid, 1.0))
        return np.clip(np.round(merged), 0, 255).astype(np.uint8)


def splat_strip_profiles(
    strip_profiles: Sequence[tuple[float, float, np.ndarray]],
    *,
    x_range_um: tuple[float, float],
    y_range_um: tuple[float, float],
    y_fov_um: float,
    y_step_um: float,
    x_step_um: float = 200.0,
    y_pixel_um: float | None = None,
) -> tuple[np.ndarray, float]:
    """Splat 1D Stage-Y strip profiles into a 2D uint8 `(Y, X)` overview image and return `(grid_2d, y_step_out)`."""
    acc = LiveOverviewGrid(
        x_range_um=x_range_um,
        y_range_um=y_range_um,
        y_fov_um=y_fov_um,
        y_step_um=y_step_um,
        x_step_um=x_step_um,
        y_pixel_um=y_pixel_um,
    )
    for sx, sy, prof in strip_profiles:
        acc.add_profile(sx, sy, prof)
    return acc.to_uint8(), acc.ov_y_step


@dataclass(frozen=True)
class _AxisMotionSnapshot:
    speed: float | None
    acceleration: float | None
    ramptime_ms: float | None


async def _get_prop(axis: Any, name: str) -> float | None:
    if hasattr(axis, "props"):
        try:
            val = await axis.props.get_value(name)
            return float(val) if val is not None else None
        except Exception:
            return None
    if name == "speed" and hasattr(axis, "get_speed"):
        try:
            val = await axis.get_speed()
            return float(val) if val is not None else None
        except Exception:
            return None
    return None


async def _capture_axis_motion(axis: Any) -> _AxisMotionSnapshot:
    return _AxisMotionSnapshot(
        speed=await _get_prop(axis, "speed"),
        acceleration=await _get_prop(axis, "acceleration"),
        ramptime_ms=await _get_prop(axis, "ramptime_ms"),
    )


async def _set_axis_motion(
    axis: Any,
    *,
    speed: float | None = None,
    acceleration: float | None = None,
    ramptime_ms: float | None = None,
) -> None:
    if hasattr(axis, "props"):
        updates: dict[str, Any] = {}
        if speed is not None:
            updates["speed"] = speed
        if acceleration is not None:
            updates["acceleration"] = acceleration
        if ramptime_ms is not None:
            updates["ramptime_ms"] = ramptime_ms
        for key, val in updates.items():
            # Some axes (e.g. non-Zaber Z or simulated axes) may not expose ramptime_ms.
            with contextlib.suppress(Exception):
                await axis.props.set(**{key: val})
    elif speed is not None and hasattr(axis, "set_speed"):
        await axis.set_speed(speed)


def _decode_frame(frame: Any) -> np.ndarray:
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return PreviewFrame.from_packed(frame).decode()
    return np.asarray(getattr(frame, "data", frame))


def write_overview_omezarr(
    samples: Sequence[ScoutSample],
    *,
    cfg: ScoutConfig,
    target: Path,
    x_step_um: float | None = None,
    y_pixel_um: float | None = None,
    strip_profiles: Sequence[tuple[float, float, np.ndarray]] | None = None,
) -> Path:
    """Write a 2D/3D OME-Zarr v3 overview with stage-um physical coordinates.

    When ``strip_profiles`` (``(x_um, y_um, profile_1d_along_stage_y)``) are provided,
    builds a continuous anatomical 2D `(Stage Y, Stage X)` overview by splatting each
    frame's 1D Stage-Y profile across ``cfg.y_fov_um``. Otherwise falls back to a
    `(Z, Y, X)` `p99` sample grid.
    """
    if not target.name.endswith(".ome.zarr"):
        target = target.with_name(f"{target.name}.ome.zarr")
    x_lo, x_hi = cfg.x_range_um
    y_lo, y_hi = cfg.y_range_um
    eff_x_step = cfg.x_step_um if x_step_um is None else x_step_um
    eff_y_pixel = cfg.y_pixel_um if y_pixel_um is None else y_pixel_um

    if strip_profiles:
        grid_2d, y_step_out = splat_strip_profiles(
            strip_profiles,
            x_range_um=cfg.x_range_um,
            y_range_um=cfg.y_range_um,
            y_fov_um=cfg.y_fov_um,
            y_step_um=cfg.y_step_um,
            x_step_um=eff_x_step,
            y_pixel_um=eff_y_pixel,
        )
        grid = grid_2d[None, None, :, :]
        z_step = cfg.y_fov_um
    else:
        n_z = max(1, len(cfg.z_positions_um))
        n_y = int(np.floor((y_hi - y_lo) / cfg.y_step_um + 1e-9)) + 1
        n_x = max(1, math.ceil((x_hi - x_lo) / eff_x_step))
        z_step = abs(cfg.z_positions_um[1] - cfg.z_positions_um[0]) if n_z > 1 else 624.0
        y_step_out = cfg.y_step_um

        grid = np.zeros((1, n_z, n_y, n_x), dtype=np.uint8)
        z_map = {z: i for i, z in enumerate(cfg.z_positions_um)}
        for s in samples:
            iz = z_map.get(s.z_um, 0)
            if not (0 <= iz < n_z):
                continue
            iy = round((s.y_um - y_lo) / cfg.y_step_um)
            ix = int((s.x_um - x_lo) / eff_x_step)
            if 0 <= iy < n_y and 0 <= ix < n_x:
                val = max(0, min(255, round(s.p99)))
                grid[0, iz, iy, ix] = max(int(grid[0, iz, iy, ix]), val)

    target.mkdir(parents=True, exist_ok=True)
    arr_dir = target / "0"
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": str(arr_dir)},
            "metadata": {
                "shape": list(grid.shape),
                "data_type": "uint8",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(grid.shape)}},
                "dimension_names": ["c", "z", "y", "x"],
            },
            "create": True,
            "delete_existing": True,
        }
    ).result()
    store[...].write(grid).result()

    z0 = cfg.z_positions_um[0] if cfg.z_positions_um else 0.0
    scout_attrs: dict[str, Any] = {
        "z_positions_um": [float(z) for z in cfg.z_positions_um],
    }
    if samples:
        hits = detect_tissue_samples(
            samples,
            snr_threshold=cfg.snr_threshold,
            min_delta=cfg.min_delta,
            min_run_length=cfg.min_run_length,
        )
        if hits:
            with contextlib.suppress(ValueError):
                env = build_envelope(hits, y_step_um=cfg.y_step_um, spacing_um=eff_x_step)
                scout_attrs["envelope_y_um"] = [float(y) for y in env.y_positions_um]
                scout_attrs["envelope_z_bounds_um"] = [[float(za), float(zb)] for za, zb in env.z_bounds_um]
                scout_attrs["z_tilt_slope_xz"] = float(env.z_tilt_slope_xz)
                scout_attrs["z_tilt_slope_yz"] = float(env.z_tilt_slope_yz)

    root_meta = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "voxel_scout": scout_attrs,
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
                                            {"type": "scale", "scale": [1.0, z_step, y_step_out, eff_x_step]},
                                            {
                                                "type": "translation",
                                                "translation": [0.0, z0, y_lo, x_lo],
                                            },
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


async def run_continuous_scout(  # noqa: C901, PLR0915
    *,
    stage: Any,
    camera: Any,
    lasers: Sequence[Any],
    cfg: ScoutConfig,
    on_row: RowCallback | None = None,
    on_live: LiveSampleCallback | None = None,
    on_warning: Callable[[str], None] | None = None,
    cancel_event: asyncio.Event | None = None,
    strip_profiles_out: list[tuple[float, float, np.ndarray]] | None = None,
) -> tuple[list[ScoutSample], TissueEnvelope | None]:
    """Sweep tissue gently with 3-axis motion limits, encoder polling, edge-following, and Z probing."""
    x_lo, x_hi = cfg.x_range_um
    y_lo, y_hi = cfg.y_range_um
    n_y = int(np.floor((y_hi - y_lo) / cfg.y_step_um + 1e-9)) + 1
    fine_ys = [y_lo + i * cfg.y_step_um for i in range(n_y)]

    lower_x = await stage.x.get_lower_limit()
    upper_x = await stage.x.get_upper_limit()
    lower_z = await stage.z.get_lower_limit() if hasattr(stage.z, "get_lower_limit") else -1e9
    upper_z = await stage.z.get_upper_limit() if hasattr(stage.z, "get_upper_limit") else 1e9

    def _clamped_pass(a: float, b: float) -> tuple[float, float]:
        return max(lower_x, a - cfg.ramp_margin_um), min(upper_x, b + cfg.ramp_margin_um)

    samples: list[ScoutSample] = []
    active_mode: str | None = None
    row_frames: list[tuple[float, np.ndarray]] = []

    async def _on_frame(frame: Any) -> None:
        if active_mode is None:
            return
        arr = _decode_frame(frame)
        if cfg.skip_snr and active_mode == "x" and arr.ndim == 2:
            # Reduce to 1D immediately so we don't retain hundreds of 2D frames or run percentiles.
            row_frames.append((time.monotonic(), np.max(arr, axis=0).astype(np.float32)))
        else:
            row_frames.append((time.monotonic(), arr))

    # Capture and enforce gentle motion envelope on ALL THREE axes BEFORE the first move.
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

    await camera.start_preview(TriggerMode.OFF)
    if hasattr(camera, "subscribe"):
        unsubscribe = camera.subscribe("preview", _on_frame)
    elif hasattr(camera, "preview_frames"):
        unsubscribe = camera.preview_frames.subscribe(_on_frame)
    else:
        unsubscribe = None
    for laser in lasers:
        if hasattr(laser, "enable_laser_output"):
            await laser.enable_laser_output()
        else:
            await laser.enable_output()

    sweep_count = 0

    def _cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    async def _poll_axis(
        axis: Any,
        stop_flag: asyncio.Event,
        trace_t: list[float],
        trace_p: list[float],
        on_tick: Callable[[float], None] | None = None,
    ) -> None:
        while not stop_flag.is_set():
            if hasattr(axis, "get_position"):
                with contextlib.suppress(Exception):
                    pos = float(await axis.get_position())
                    trace_p.append(pos)
                    trace_t.append(time.monotonic())
                    if on_tick is not None:
                        on_tick(pos)
            await asyncio.sleep(0.015)

    async def _sweep_span(y_um: float, z_um: float, sx: float, ex: float, total_est: int) -> list[ScoutSample]:
        nonlocal sweep_count, active_mode
        if _cancelled():
            return []
        px0, px1 = _clamped_pass(sx, ex)
        cur_x = await stage.x.get_position() if hasattr(stage.x, "get_position") else px0
        start_x, end_x = (px0, px1) if abs(cur_x - px0) <= abs(cur_x - px1) else (px1, px0)
        await asyncio.gather(
            stage.y.move_abs(y_um, wait=True),
            stage.x.move_abs(start_x, wait=True),
            stage.z.move_abs(z_um, wait=True),
        )

        row_frames.clear()
        live_idx = 0

        def _flush_live(x_now: float) -> None:
            nonlocal live_idx
            if on_live is None:
                return
            while live_idx < len(row_frames):
                _, arr = row_frames[live_idx]
                live_idx += 1
                if x_lo <= x_now <= x_hi:
                    sample = summarize_scout_frame(arr, x_um=x_now, y_um=y_um, z_um=z_um)
                    prof = np.max(arr, axis=0).astype(np.float32) if arr.ndim == 2 else None
                    on_live(sample, prof)

        enc_t: list[float] = [time.monotonic()]
        enc_x: list[float] = [start_x]
        stop_poll = asyncio.Event()
        poll_task = asyncio.create_task(_poll_axis(stage.x, stop_poll, enc_t, enc_x, _flush_live if on_live else None))
        active_mode = "xy"
        try:
            await stage.x.move_abs(end_x, wait=True)
        finally:
            active_mode = None
            stop_poll.set()
            await poll_task
        enc_t.append(time.monotonic())
        enc_x.append(end_x)

        t0, t1 = enc_t[0], enc_t[-1]
        span_t = max(t1 - t0, 1e-6)
        use_encoder = len(enc_t) >= 4 and (enc_t[-2] > enc_t[0])

        row_samples: list[ScoutSample] = []
        for tf, arr in row_frames:
            if use_encoder:
                x_um = float(np.interp(tf, enc_t, enc_x))
            else:
                frac = max(0.0, min(1.0, (tf - t0) / span_t))
                x_um = start_x + frac * (end_x - start_x)
            if x_lo <= x_um <= x_hi:
                if cfg.skip_snr:
                    if strip_profiles_out is not None:
                        prof = arr if arr.ndim == 1 else np.max(arr, axis=0).astype(np.float32)
                        strip_profiles_out.append((x_um, y_um, prof))
                else:
                    row_samples.append(summarize_scout_frame(arr, x_um=x_um, y_um=y_um, z_um=z_um))
                    if strip_profiles_out is not None and arr.ndim == 2:
                        # MIP across Zarr y (Z_cam = axis 0) preserves bright tissue features on 1D Stage-Y profile.
                        strip_profiles_out.append((x_um, y_um, np.max(arr, axis=0).astype(np.float32)))
        samples.extend(row_samples)
        sweep_count += 1
        if on_row is not None:
            on_row(sweep_count, total_est, y_um, z_um, row_samples)
        return row_samples

    async def _sweep_z_at(px: float, py: float, z_a: float, z_b: float) -> list[ScoutSample]:
        """Sweep Z from `z_a` to `z_b` at `(px, py)` and return summarized Z samples."""
        nonlocal active_mode
        await asyncio.gather(
            stage.y.move_abs(py, wait=True),
            stage.x.move_abs(px, wait=True),
            stage.z.move_abs(z_a, wait=True),
        )
        row_frames.clear()
        enc_t = [time.monotonic()]
        enc_z = [z_a]
        stop_poll = asyncio.Event()
        poll_task = asyncio.create_task(_poll_axis(stage.z, stop_poll, enc_t, enc_z))
        active_mode = "z"
        try:
            await stage.z.move_abs(z_b, wait=True)
        finally:
            active_mode = None
            stop_poll.set()
            await poll_task
        enc_t.append(time.monotonic())
        enc_z.append(z_b)
        z_samples = [
            summarize_scout_frame(arr, x_um=px, y_um=py, z_um=float(np.interp(tf, enc_t, enc_z)))
            for tf, arr in row_frames
        ]
        samples.extend(z_samples)
        return z_samples

    async def _recover_z_on_lost_tissue(
        px: float, py: float, z_center: float, half_span_um: float = 1000.0
    ) -> float | None:
        """Do a ±1 mm Z sweep at `(px, py)` when tissue is lost; return peak tissue Z or None."""
        z_a = max(lower_z, z_center - half_span_um)
        z_b = min(upper_z, z_center + half_span_um)
        if z_b <= z_a or _cancelled():
            return None
        z_samples = await _sweep_z_at(px, py, z_a, z_b)
        hits = detect_tissue_samples(
            z_samples,
            snr_threshold=cfg.snr_threshold,
            min_delta=cfg.min_delta,
            min_run_length=1,
        )
        if not hits:
            return None
        best = max(hits, key=lambda s: s.snr)
        return float(best.z_um)

    async def _probe_z_points(xy_hits: dict[float, tuple[float, float]], z_center: float) -> None:
        """Probe Z vertically at up to `cfg.z_probe_points` interior XY sites with zero XY slosh."""
        if cfg.z_probe_points <= 0 or not xy_hits or _cancelled():
            return
        ys = sorted(xy_hits)
        pick_ys = sorted({ys[0], ys[len(ys) // 2], ys[-1]})
        probe_sites: list[tuple[float, float]] = []
        for py in pick_ys:
            xl, xr = xy_hits[py]
            xc = 0.5 * (xl + xr)
            span = xr - xl
            xs = [xc] if span < 4000.0 else [xl + 0.25 * span, xc, xl + 0.75 * span]
            for px in xs:
                probe_sites.append((px, py))
        probe_sites = probe_sites[: cfg.z_probe_points]

        z_a = max(lower_z, z_center - 0.5 * cfg.z_probe_span_um)
        z_b = min(upper_z, z_center + 0.5 * cfg.z_probe_span_um)
        if z_b <= z_a:
            return
        for px, py in probe_sites:
            if _cancelled():
                break
            await _sweep_z_at(px, py, z_a, z_b)

    def _row_hits(rs: Sequence[ScoutSample]) -> tuple[float, float] | None:
        hits = detect_tissue_samples(
            rs,
            snr_threshold=cfg.snr_threshold,
            min_delta=cfg.min_delta,
            min_run_length=cfg.min_run_length,
        )
        if not hits:
            return None
        return min(s.x_um for s in hits), max(s.x_um for s in hits)

    try:
        seed_y = await stage.y.get_position() if hasattr(stage.y, "get_position") else fine_ys[0]
        seed_z = cfg.z_positions_um[0] if cfg.z_positions_um else 16300.0
        await stage.z.move_abs(seed_z, wait=True)

        if not cfg.edge_follow and not cfg.adaptive:
            # Explicit full-box raster mode (used when edge_follow=False, adaptive=False)
            total = max(1, len(cfg.z_positions_um)) * len(fine_ys)
            for z_um in cfg.z_positions_um:
                await stage.z.move_abs(z_um, wait=True)
                for y_um in fine_ys:
                    await _sweep_span(y_um, z_um, x_lo, x_hi, total)
        elif cfg.edge_follow and not cfg.adaptive:
            # Seeded edge-following across all configured Z planes (union XY bounds across Z per row)
            z_planes = tuple(max(lower_z, min(upper_z, float(z))) for z in (cfg.z_positions_um or (16300.0,)))
            total_est = len(fine_ys) * len(z_planes)

            async def _sweep_row_multi_z(
                y_um: float, planes: Sequence[float], sx: float, ex: float
            ) -> tuple[float, float] | None:
                union_xl: float | None = None
                union_xr: float | None = None
                for zu in planes:
                    if _cancelled():
                        break
                    rs = await _sweep_span(y_um, zu, sx, ex, total_est)
                    if (h := _row_hits(rs)) is not None:
                        union_xl = h[0] if union_xl is None else min(union_xl, h[0])
                        union_xr = h[1] if union_xr is None else max(union_xr, h[1])
                return None if union_xl is None or union_xr is None else (union_xl, union_xr)

            row_bounds: dict[float, tuple[float, float]] = {}
            seed_row_y = (
                min(fine_ys, key=lambda y: abs(y - seed_y)) if (y_lo <= seed_y <= y_hi) else fine_ys[len(fine_ys) // 2]
            )
            seed_hit = await _sweep_row_multi_z(seed_row_y, z_planes, x_lo, x_hi)

            if seed_hit is None:
                # Fallback: coarse search across safety box to locate first tissue row
                n_coarse = max(3, int(np.floor((y_hi - y_lo) / cfg.coarse_y_step_um + 1e-9)) + 1)
                coarse_ys = [y_lo + i * cfg.coarse_y_step_um for i in range(n_coarse)]
                for cy in coarse_ys:
                    if abs(cy - seed_row_y) < 1.0 or _cancelled():
                        continue
                    if (h := await _sweep_row_multi_z(cy, z_planes, x_lo, x_hi)) is not None:
                        row_bounds[cy] = h
                        seed_row_y = cy
                        seed_hit = h
                        break
            else:
                row_bounds[seed_row_y] = seed_hit

            if seed_hit is not None and not _cancelled():
                seed_idx = fine_ys.index(min(fine_ys, key=lambda y: abs(y - seed_row_y)))
                mid_z = 0.5 * (min(z_planes) + max(z_planes))
                for step_dir in (1, -1):
                    last_xl, last_xr = seed_hit
                    active_planes = list(z_planes)
                    idx = seed_idx + step_dir
                    while 0 <= idx < len(fine_ys) and not _cancelled():
                        ry = fine_ys[idx]
                        if ry in row_bounds:
                            last_xl, last_xr = row_bounds[ry]
                            idx += step_dir
                            continue
                        sx = max(x_lo, last_xl - cfg.edge_band_um)
                        ex = min(x_hi, last_xr + cfg.edge_band_um)
                        if (h := await _sweep_row_multi_z(ry, active_planes, sx, ex)) is not None:
                            row_bounds[ry] = h
                            last_xl, last_xr = h
                            idx += step_dir
                            continue

                        # Tissue lost across all active Z planes: check ±1 mm beyond center Z before stopping.
                        active_center = 0.5 * (min(active_planes) + max(active_planes))
                        recovered_z = await _recover_z_on_lost_tissue(0.5 * (last_xl + last_xr), ry, active_center)
                        if recovered_z is not None:
                            active_planes = [recovered_z]
                            if (h := await _sweep_row_multi_z(ry, active_planes, sx, ex)) is not None:
                                row_bounds[ry] = h
                                last_xl, last_xr = h
                                idx += step_dir
                                continue
                            if on_warning is not None:
                                on_warning(
                                    f"Tissue lost at y={ry / 1000.0:.1f} mm after ±1.0 mm Z check "
                                    f"(z={recovered_z / 1000.0:.2f} mm)"
                                )
                        elif on_warning is not None:
                            on_warning(
                                f"Tissue lost at y={ry / 1000.0:.1f} mm "
                                f"(no tissue within Z {active_center / 1000.0:.2f} ± 1.0 mm)"
                            )
                        break
                await _probe_z_points(row_bounds, mid_z)
        else:
            # 2-pass adaptive narrow-band mode
            n_coarse = int(np.floor((y_hi - y_lo) / cfg.coarse_y_step_um + 1e-9)) + 1
            coarse_ys = [y_lo + i * cfg.coarse_y_step_um for i in range(n_coarse)]
            coarse_hits: dict[float, tuple[float, float]] = {}
            for y_um in coarse_ys:
                if _cancelled():
                    break
                rs = await _sweep_span(y_um, seed_z, x_lo, x_hi, len(coarse_ys))
                if (h := _row_hits(rs)) is not None:
                    coarse_hits[y_um] = h
            if coarse_hits and not _cancelled():
                hit_ys = sorted(coarse_hits)
                y_min_hit = max(y_lo, hit_ys[0] - cfg.coarse_y_step_um)
                y_max_hit = min(y_hi, hit_ys[-1] + cfg.coarse_y_step_um)
                coarse_set = {round(y, 3) for y in coarse_ys}
                refine_ys = [
                    y for y in fine_ys if y_min_hit - 1e-3 <= y <= y_max_hit + 1e-3 and round(y, 3) not in coarse_set
                ]
                est_total = sweep_count + len(refine_ys)
                xs_l = [coarse_hits[y][0] for y in hit_ys]
                xs_r = [coarse_hits[y][1] for y in hit_ys]
                for y_um in refine_ys:
                    if _cancelled():
                        break
                    xl = float(np.interp(y_um, hit_ys, xs_l))
                    xr = float(np.interp(y_um, hit_ys, xs_r))
                    await _sweep_span(
                        y_um, seed_z, max(x_lo, xl - cfg.edge_band_um), min(x_hi, xr + cfg.edge_band_um), est_total
                    )
                await _probe_z_points(coarse_hits, seed_z)
    finally:
        active_mode = None
        if unsubscribe is not None:
            unsubscribe()
        await asyncio.gather(
            *(
                laser.disable_laser_output() if hasattr(laser, "disable_laser_output") else laser.disable_output()
                for laser in lasers
            ),
            return_exceptions=True,
        )
        await camera.stop_preview()
        await _set_axis_motion(
            stage.x, speed=prev_x.speed, acceleration=prev_x.acceleration, ramptime_ms=prev_x.ramptime_ms
        )
        await _set_axis_motion(
            stage.y, speed=prev_y.speed, acceleration=prev_y.acceleration, ramptime_ms=prev_y.ramptime_ms
        )
        await _set_axis_motion(
            stage.z, speed=prev_z.speed, acceleration=prev_z.acceleration, ramptime_ms=prev_z.ramptime_ms
        )

    if cfg.skip_snr:
        return samples, None

    detected = detect_tissue_samples(
        samples,
        snr_threshold=cfg.snr_threshold,
        min_delta=cfg.min_delta,
        min_run_length=cfg.min_run_length,
    )
    envelope = build_envelope(
        detected,
        y_step_um=cfg.y_step_um,
        spacing_um=4.0,
        x_box_um=cfg.x_range_um,
        y_box_um=cfg.y_range_um,
    )
    return samples, envelope
