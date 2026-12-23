"""Continuous no-Zarr scout runner with 3-axis gentle motion, encoder tracking, edge-following, and Z probing."""

import asyncio
import contextlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vxl.instrument.overview import (
    active_lasers,
    clamp_axis_span,
    decode_frame,
    move_abs_cancellable,
    poll_axis_trace,
    preview_subscriptions,
    saved_stage_motion,
    set_axis_motion,
    write_ome_zarr_4d,
)
from vxl.instrument.roi_planner import (
    ScoutSample,
    TissueEnvelope,
    _span_positions,
    build_envelope,
    detect_tissue_samples,
    summarize_scout_frame,
)


@dataclass(frozen=True)
class ScoutConfig:
    """Parameters for a gentle, encoder-tracked continuous scout sweep."""

    x_range_um: tuple[float, float] = (20000.0, 130000.0)
    y_range_um: tuple[float, float] = (20000.0, 82000.0)
    y_step_um: float = 4000.0
    coarse_y_step_um: float = 6000.0
    edge_band_um: float = 2000.0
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
    sheet_axis: Literal["x", "y"] = "y"
    x_step_um: float = 200.0
    y_pixel_um: float | None = None


RowCallback = Callable[[int, int, float, float, list[ScoutSample]], None]
LiveSampleCallback = Callable[[ScoutSample, np.ndarray | None], None]
StripProfile = tuple[float, float, np.ndarray] | tuple[float, float, float, np.ndarray]


class LiveOverviewGrid:
    """Incremental vectorized `(Y, X)` accumulator for live and offline strip-profile splatting."""

    def __init__(
        self,
        *,
        x_range_um: tuple[float, float],
        y_range_um: tuple[float, float],
        y_fov_um: float = 624.0,
        y_step_um: float = 4000.0,
        x_step_um: float = 200.0,
        y_pixel_um: float | None = None,
    ) -> None:
        self.x_lo, self.x_hi = x_range_um
        self.y_lo, self.y_hi = y_range_um
        self.y_fov_um = y_fov_um
        self.x_step_um = x_step_um
        self.ov_y_step = float(y_pixel_um) if y_pixel_um and y_pixel_um > 0 else min(100.0, max(32.0, y_step_um / 16.0))
        self.y_step_um = self.ov_y_step
        self.band_um = max(y_fov_um, y_step_um)
        self.n_y = max(1, math.ceil((self.y_hi - self.y_lo + self.band_um) / self.ov_y_step))
        self.n_x = max(1, math.ceil((self.x_hi - self.x_lo) / x_step_um))
        self.span_px = max(1, round(self.band_um / self.ov_y_step))
        self._dst_u = np.linspace(0.0, 1.0, self.span_px)
        self.sum_grid = np.zeros((self.n_y, self.n_x), dtype=np.float64)
        self.cnt_grid = np.zeros((self.n_y, self.n_x), dtype=np.float64)
        self._high_dynamic = False

    def add_profile(self, sx: float, sy: float, prof: np.ndarray) -> None:
        ix = int((sx - self.x_lo) / self.x_step_um)
        if not (0 <= ix < self.n_x) or prof.size == 0:
            return
        if prof.dtype.itemsize > 1 and float(np.max(prof)) > 255.0:
            self._high_dynamic = True
        iy0 = round((sy - 0.5 * (self.band_um - self.y_fov_um) - self.y_lo) / self.ov_y_step)
        resampled = np.interp(self._dst_u, np.linspace(0.0, 1.0, prof.size), prof.astype(np.float64))
        src_start, dst_start = max(0, -iy0), max(0, iy0)
        count = min(self.n_y, iy0 + self.span_px) - dst_start
        if count > 0:
            self.sum_grid[dst_start : dst_start + count, ix] += resampled[src_start : src_start + count]
            self.cnt_grid[dst_start : dst_start + count, ix] += 1.0

    def to_array(self) -> np.ndarray:
        merged = np.divide(self.sum_grid, np.maximum(self.cnt_grid, 1.0))
        if self._high_dynamic or float(merged.max(initial=0.0)) > 255.0:
            return np.clip(np.round(merged), 0, 65535).astype(np.uint16)
        return np.clip(np.round(merged), 0, 255).astype(np.uint8)

    def to_uint8(self) -> np.ndarray:
        return np.clip(np.round(np.divide(self.sum_grid, np.maximum(self.cnt_grid, 1.0))), 0, 255).astype(np.uint8)


def write_overview_omezarr(
    samples: Sequence[ScoutSample],
    *,
    cfg: ScoutConfig,
    target: Path,
    x_step_um: float | None = None,
    y_pixel_um: float | None = None,
    strip_profiles: Sequence[StripProfile] | None = None,
) -> Path:
    """Write a 4D `(1, Z, Y, X)` OME-Zarr v0.6 overview with stage-um physical coordinates."""
    x_lo, x_hi = cfg.x_range_um
    y_lo, y_hi = cfg.y_range_um
    eff_x_step = cfg.x_step_um if x_step_um is None else x_step_um
    eff_y_pixel = cfg.y_pixel_um if y_pixel_um is None else y_pixel_um
    z_planes = [float(z) for z in cfg.z_positions_um] or [0.0]
    n_z = len(z_planes)
    z_step = abs(z_planes[1] - z_planes[0]) if n_z > 1 else cfg.y_fov_um

    if strip_profiles:
        grids = [
            LiveOverviewGrid(
                x_range_um=cfg.x_range_um,
                y_range_um=cfg.y_range_um,
                y_fov_um=cfg.y_fov_um,
                y_step_um=cfg.y_step_um,
                x_step_um=eff_x_step,
                y_pixel_um=eff_y_pixel,
            )
            for _ in z_planes
        ]
        z_arr = np.asarray(z_planes, dtype=np.float64)
        for item in strip_profiles:
            if len(item) == 4:
                sx, sy, sz, prof = item
                iz = int(np.argmin(np.abs(z_arr - sz))) if n_z > 1 else 0
            else:
                sx, sy, prof = item
                iz = 0
            grids[iz].add_profile(sx, sy, prof)
        planes = [g.to_array() for g in grids]
        stack_dtype = np.uint16 if any(p.dtype == np.uint16 for p in planes) else np.uint8
        grid = np.stack([p.astype(stack_dtype, copy=False) for p in planes], axis=0)[None, :, :, :]
        y_step_out = grids[0].ov_y_step
    else:
        n_y = len(_span_positions(y_lo, y_hi, cfg.y_step_um))
        n_x = max(1, math.ceil((x_hi - x_lo) / eff_x_step))
        y_step_out = cfg.y_step_um
        use_u16 = any(s.p99 > 255.0 for s in samples)
        hi_val = 65535 if use_u16 else 255
        grid = np.zeros((1, n_z, n_y, n_x), dtype=np.uint16 if use_u16 else np.uint8)
        z_map = {z: i for i, z in enumerate(z_planes)}
        for s in samples:
            iz = z_map.get(s.z_um, 0)
            iy, ix = round((s.y_um - y_lo) / cfg.y_step_um), int((s.x_um - x_lo) / eff_x_step)
            if 0 <= iz < n_z and 0 <= iy < n_y and 0 <= ix < n_x:
                grid[0, iz, iy, ix] = max(int(grid[0, iz, iy, ix]), 0, min(hi_val, round(s.p99)))

    scout_attrs: dict[str, Any] = {"z_positions_um": [float(z) for z in cfg.z_positions_um]}
    if samples:
        hits = detect_tissue_samples(
            samples, snr_threshold=cfg.snr_threshold, min_delta=cfg.min_delta, min_run_length=cfg.min_run_length
        )
        if hits:
            with contextlib.suppress(ValueError):
                env = build_envelope(hits, y_step_um=cfg.y_step_um, spacing_um=eff_x_step)
                scout_attrs.update(
                    envelope_y_um=[float(y) for y in env.y_positions_um],
                    envelope_z_bounds_um=[[float(za), float(zb)] for za, zb in env.z_bounds_um],
                    z_tilt_slope_xz=float(env.z_tilt_slope_xz),
                    z_tilt_slope_yz=float(env.z_tilt_slope_yz),
                )
    return write_ome_zarr_4d(
        grid,
        target=target,
        scale_zyx=(float(z_step), float(y_step_out), float(eff_x_step)),
        origin_zyx=(float(z_planes[0]), float(y_lo), float(x_lo)),
        extra_attrs={"voxel_scout": scout_attrs},
    )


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
    strip_profiles_out: list[Any] | None = None,
) -> tuple[list[ScoutSample], TissueEnvelope | None]:
    """Sweep tissue gently with 3-axis motion limits, encoder polling, edge-following, and Z probing."""
    x_lo, x_hi = await clamp_axis_span(stage.x, cfg.x_range_um[0], cfg.x_range_um[1], name="x")
    y_lo, y_hi = await clamp_axis_span(stage.y, cfg.y_range_um[0], cfg.y_range_um[1], name="y")
    lower_x = float(await stage.x.get_lower_limit()) if hasattr(stage.x, "get_lower_limit") else -1e9
    upper_x = float(await stage.x.get_upper_limit()) if hasattr(stage.x, "get_upper_limit") else 1e9
    lower_z = float(await stage.z.get_lower_limit()) if hasattr(stage.z, "get_lower_limit") else -1e9
    upper_z = float(await stage.z.get_upper_limit()) if hasattr(stage.z, "get_upper_limit") else 1e9

    fine_ys = _span_positions(y_lo, y_hi, cfg.y_step_um)
    samples: list[ScoutSample] = []
    active_mode: str | None = None
    row_items: list[tuple[float, ScoutSample, np.ndarray | None]] = []

    def _on_frame(_ch_id: str, frame: Any) -> None:
        if active_mode is None:
            return
        arr = decode_frame(frame)
        stat = summarize_scout_frame(arr, x_um=0.0, y_um=0.0, z_um=0.0)
        proj_axis = 0 if cfg.sheet_axis == "y" else 1
        prof = np.max(arr, axis=proj_axis).astype(np.float32) if (active_mode == "xy" and arr.ndim == 2) else None
        row_items.append((time.monotonic(), stat, prof))

    def _cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    def _row_hits(rs: Sequence[ScoutSample]) -> tuple[float, float] | None:
        hits = detect_tissue_samples(
            rs, snr_threshold=cfg.snr_threshold, min_delta=cfg.min_delta, min_run_length=cfg.min_run_length
        )
        return (min(s.x_um for s in hits), max(s.x_um for s in hits)) if hits else None

    def _sample_at(stat: ScoutSample, x_um: float, y_um: float, z_um: float) -> ScoutSample:
        return ScoutSample(x_um=x_um, y_um=y_um, z_um=z_um, p99=stat.p99, bg_mean=stat.bg_mean, bg_std=stat.bg_std)

    sweep_count = 0

    async def _sweep_span(y_um: float, z_um: float, sx: float, ex: float, total_est: int) -> list[ScoutSample]:
        nonlocal sweep_count, active_mode
        if _cancelled():
            return []
        px0, px1 = max(lower_x, sx - cfg.ramp_margin_um), min(upper_x, ex + cfg.ramp_margin_um)
        cur_x = await stage.x.get_position() if hasattr(stage.x, "get_position") else px0
        start_x, end_x = (px0, px1) if abs(cur_x - px0) <= abs(cur_x - px1) else (px1, px0)
        await asyncio.gather(
            move_abs_cancellable(stage.y, y_um, cancel_event),
            move_abs_cancellable(stage.x, start_x, cancel_event),
            move_abs_cancellable(stage.z, z_um, cancel_event),
        )
        if _cancelled():
            return []
        row_items.clear()
        live_idx = 0

        def _flush_live(_t: float, x_now: float) -> None:
            nonlocal live_idx
            while on_live is not None and live_idx < len(row_items):
                _, stat, prof = row_items[live_idx]
                live_idx += 1
                if x_lo <= x_now <= x_hi:
                    on_live(_sample_at(stat, x_now, y_um, z_um), prof)

        enc_t, enc_x = [time.monotonic()], [start_x]
        stop_poll = asyncio.Event()
        poll_task = asyncio.create_task(
            poll_axis_trace(stage.x, stop_poll, enc_t, enc_x, on_tick=_flush_live if on_live else None)
        )
        active_mode = "xy"
        try:
            await move_abs_cancellable(stage.x, end_x, cancel_event)
        finally:
            active_mode = None
            stop_poll.set()
            await poll_task
        final_x = float(await stage.x.get_position()) if (_cancelled() and hasattr(stage.x, "get_position")) else end_x
        enc_t.append(time.monotonic())
        enc_x.append(final_x)

        t0, span_t = enc_t[0], max(enc_t[-1] - enc_t[0], 1e-6)
        use_enc = len(enc_t) >= 4 and (enc_t[-2] > enc_t[0])
        row_samples: list[ScoutSample] = []
        for tf, stat, prof in row_items:
            x_um = (
                float(np.interp(tf, enc_t, enc_x))
                if use_enc
                else start_x + max(0.0, min(1.0, (tf - t0) / span_t)) * (final_x - start_x)
            )
            if x_lo <= x_um <= x_hi:
                row_samples.append(_sample_at(stat, x_um, y_um, z_um))
                if strip_profiles_out is not None and prof is not None:
                    strip_profiles_out.append((x_um, y_um, z_um, prof))
        samples.extend(row_samples)
        sweep_count += 1
        if on_row is not None:
            on_row(sweep_count, total_est, y_um, z_um, row_samples)
        return row_samples

    async def _sweep_z_at(px: float, py: float, z_a: float, z_b: float) -> list[ScoutSample]:
        nonlocal active_mode
        await asyncio.gather(
            move_abs_cancellable(stage.y, py, cancel_event),
            move_abs_cancellable(stage.x, px, cancel_event),
            move_abs_cancellable(stage.z, z_a, cancel_event),
        )
        if _cancelled():
            return []
        row_items.clear()
        enc_t, enc_z = [time.monotonic()], [z_a]
        stop_poll = asyncio.Event()
        poll_task = asyncio.create_task(poll_axis_trace(stage.z, stop_poll, enc_t, enc_z))
        active_mode = "z"
        try:
            await move_abs_cancellable(stage.z, z_b, cancel_event)
        finally:
            active_mode = None
            stop_poll.set()
            await poll_task
        final_z = float(await stage.z.get_position()) if (_cancelled() and hasattr(stage.z, "get_position")) else z_b
        enc_t.append(time.monotonic())
        enc_z.append(final_z)
        z_samples = [_sample_at(stat, px, py, float(np.interp(tf, enc_t, enc_z))) for tf, stat, _ in row_items]
        samples.extend(z_samples)
        return z_samples

    async with contextlib.AsyncExitStack() as stack:
        await stack.enter_async_context(saved_stage_motion(stage))
        for ax, spd in ((stage.x, cfg.speed_um_s), (stage.y, cfg.speed_um_s), (stage.z, min(cfg.speed_um_s, 3000.0))):
            await set_axis_motion(ax, speed=spd, acceleration=cfg.acceleration_um_s2, ramptime_ms=cfg.ramptime_ms)
        await stack.enter_async_context(preview_subscriptions({"cam": camera}, _on_frame))
        await stack.enter_async_context(active_lasers(lasers))

        seed_y = await stage.y.get_position() if hasattr(stage.y, "get_position") else fine_ys[0]
        z_planes = tuple(max(lower_z, min(upper_z, float(z))) for z in (cfg.z_positions_um or (16300.0,)))
        await move_abs_cancellable(stage.z, z_planes[0], cancel_event)
        total_est = len(fine_ys) * len(z_planes)

        if not cfg.edge_follow:
            for z_um in z_planes:
                await move_abs_cancellable(stage.z, z_um, cancel_event)
                for y_um in fine_ys:
                    await _sweep_span(y_um, z_um, x_lo, x_hi, total_est)
        else:

            async def _sweep_row_multi_z(
                y_um: float, planes: Sequence[float], sx: float, ex: float
            ) -> tuple[float, float] | None:
                xl: float | None = None
                xr: float | None = None
                for zu in planes:
                    if _cancelled():
                        break
                    if (h := _row_hits(await _sweep_span(y_um, zu, sx, ex, total_est))) is not None:
                        xl = h[0] if xl is None else min(xl, h[0])
                        xr = h[1] if xr is None else max(xr, h[1])
                return None if xl is None or xr is None else (xl, xr)

            row_bounds: dict[float, tuple[float, float]] = {}
            seed_row_y = (
                min(fine_ys, key=lambda y: abs(y - seed_y)) if (y_lo <= seed_y <= y_hi) else fine_ys[len(fine_ys) // 2]
            )
            seed_hit = await _sweep_row_multi_z(seed_row_y, z_planes, x_lo, x_hi)
            if seed_hit is None:
                for cy in _span_positions(y_lo, y_hi, cfg.coarse_y_step_um):
                    if abs(cy - seed_row_y) < 1.0 or _cancelled():
                        continue
                    if (h := await _sweep_row_multi_z(cy, z_planes, x_lo, x_hi)) is not None:
                        row_bounds[cy] = seed_hit = h
                        seed_row_y = cy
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
                        sx, ex = max(x_lo, last_xl - cfg.edge_band_um), min(x_hi, last_xr + cfg.edge_band_um)
                        if (h := await _sweep_row_multi_z(ry, active_planes, sx, ex)) is not None:
                            row_bounds[ry] = h
                            last_xl, last_xr = h
                            idx += step_dir
                            continue
                        active_center = 0.5 * (min(active_planes) + max(active_planes))
                        z_a, z_b = max(lower_z, active_center - 1000.0), min(upper_z, active_center + 1000.0)
                        z_hits = (
                            detect_tissue_samples(
                                await _sweep_z_at(0.5 * (last_xl + last_xr), ry, z_a, z_b),
                                snr_threshold=cfg.snr_threshold,
                                min_delta=cfg.min_delta,
                                min_run_length=1,
                            )
                            if z_b > z_a and not _cancelled()
                            else []
                        )
                        if z_hits:
                            recovered_z = float(max(z_hits, key=lambda s: s.snr).z_um)
                            active_planes = [recovered_z]
                            if (h := await _sweep_row_multi_z(ry, active_planes, sx, ex)) is not None:
                                row_bounds[ry] = h
                                last_xl, last_xr = h
                                idx += step_dir
                                continue
                            if on_warning is not None:
                                on_warning(
                                    f"Tissue lost at y={ry / 1e3:.1f} mm after ±1.0 mm Z check "
                                    f"(z={recovered_z / 1e3:.2f} mm)"
                                )
                        elif on_warning is not None:
                            on_warning(
                                f"Tissue lost at y={ry / 1e3:.1f} mm "
                                f"(no tissue within Z {active_center / 1e3:.2f} ± 1.0 mm)"
                            )
                        break

                if cfg.z_probe_points > 0 and row_bounds and not _cancelled():
                    ys = sorted(row_bounds)
                    sites: list[tuple[float, float]] = []
                    for py in sorted({ys[0], ys[len(ys) // 2], ys[-1]}):
                        xl, xr = row_bounds[py]
                        span = xr - xl
                        xs = (
                            [0.5 * (xl + xr)]
                            if span < 4000.0
                            else [xl + 0.25 * span, 0.5 * (xl + xr), xl + 0.75 * span]
                        )
                        sites.extend((px, py) for px in xs)
                    z_a, z_b = (
                        max(lower_z, mid_z - 0.5 * cfg.z_probe_span_um),
                        min(upper_z, mid_z + 0.5 * cfg.z_probe_span_um),
                    )
                    if z_b > z_a:
                        for px, py in sites[: cfg.z_probe_points]:
                            if _cancelled():
                                break
                            await _sweep_z_at(px, py, z_a, z_b)

    detected = detect_tissue_samples(
        samples, snr_threshold=cfg.snr_threshold, min_delta=cfg.min_delta, min_run_length=cfg.min_run_length
    )
    if not detected:
        return samples, None
    return samples, build_envelope(
        detected, y_step_um=cfg.y_step_um, spacing_um=4.0, x_box_um=(x_lo, x_hi), y_box_um=(y_lo, y_hi)
    )
