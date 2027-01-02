"""Decoupled on-disk C1 live preview monitor for Straight-to-GPU free-run acquisitions.

During Straight-to-GPU capture, camera subprocesses stream raw frames straight into GPU resampling
and ``OMEZarrWriter`` with camera-side preview disabled (``on_plane=None``) so GPU compute and
compression never compete with preview encoding or lockstep frame leases.

Instead, this lightweight CPU monitor polls flushed batch progress (``writer_metrics``) at ~5 Hz
and plays smoothly through each newly flushed common ``stage_x_um`` window at ``24 Hz``:

- Tracks only contiguously flushed batches (``flushing.ended is not None and flushing.error is None``).
- Computes the physical scan-axis interval flushed to disk by *every* active channel (handling both
  forward ``+X`` and reverse ``-X`` serpentine passes), so faster cameras never drift ahead of
  slower cameras.
- Reads all active channels' matched 2D slices concurrently in a worker thread pool using a bounded
  TensorStore ``cache_pool`` (so planes inside the same Zarr chunk decode once and serve in < 10 ms),
  preferring the coarsest pyramid level whose width is still >= preview target width.
- Emits all active channels together at the exact same ``stage_x_um``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import numpy as np
import tensorstore as ts

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from vxl.devices.camera.handle import CameraHandle
    from vxl.devices.camera.live_resample import LiveResamplePlan

logger = logging.getLogger(__name__)

_EPS_UM = 1e-6
DEFAULT_TARGET_HZ = 24.0
DEFAULT_METRICS_INTERVAL_S = 0.2


def plane_stage_x_um(plan: LiveResamplePlan, iz: int) -> float:
    """Return the physical scan-axis coordinate (um) of C1 plane index ``iz``."""
    oz = float(plan.c1_origin[0]) if plan.c1_origin is not None else 0.0
    ds = float(plan.plane_spacing)
    if plan.reverse_pass:
        x_high = 2.0 * float(plan.source_z_um) + float(plan.n_planes) * ds - oz
        return x_high - float(iz) * ds
    return oz + float(iz) * ds


def stage_x_to_plane_index(plan: LiveResamplePlan, stage_x_um: float) -> int:
    """Map a physical scan-axis coordinate (um) to the nearest C1 plane index."""
    oz = float(plan.c1_origin[0]) if plan.c1_origin is not None else 0.0
    ds = float(plan.plane_spacing)
    if ds <= 0:
        return 0
    if plan.reverse_pass:
        x_high = 2.0 * float(plan.source_z_um) + float(plan.n_planes) * ds - oz
        return round((x_high - stage_x_um) / ds)
    return round((stage_x_um - oz) / ds)


def _metric_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _batch_flushed_ok(batch: Any) -> bool:
    flushing = _metric_field(batch, "flushing")
    if flushing is None:
        return False
    return _metric_field(flushing, "ended") is not None and _metric_field(flushing, "error") is None


def flushed_plane_count(metrics: Sequence[Any], *, batch_z: int, total_planes: int) -> int:
    """Return the contiguous prefix of L0 C1 planes safely flushed to disk according to ``writer_metrics``.

    ``CameraController.writer_metrics`` returns up to the last 64 started batches in increasing
    ``batch_idx`` order. Any batch below the window's minimum ``batch_idx`` has already been
    harvested and flushed; within the window we advance contiguously through batches whose
    ``flushing.ended`` is set without error.
    """
    if not metrics or batch_z <= 0 or total_planes <= 0:
        return 0
    by_idx: dict[int, Any] = {}
    for item in metrics:
        idx = _metric_field(item, "batch_idx")
        if idx is not None:
            by_idx[int(idx)] = item
    if not by_idx:
        return 0

    min_idx = min(by_idx)
    planes = min(total_planes, min_idx * batch_z) if min_idx > 0 else 0
    idx = min_idx
    while (batch := by_idx.get(idx)) is not None and _batch_flushed_ok(batch):
        collected = int(_metric_field(batch, "collected_frames", 0) or 0)
        expected = int(_metric_field(batch, "expected_frames", batch_z) or batch_z)
        count = collected if collected > 0 else expected
        planes = min(total_planes, idx * batch_z + count)
        idx += 1
    return max(0, planes)


def _available_planes(
    plans: Mapping[str, LiveResamplePlan],
    flushed_planes: Mapping[str, int],
) -> dict[str, int] | None:
    if not plans:
        return None
    avail: dict[str, int] = {}
    for ch_id, plan in plans.items():
        n = min(int(flushed_planes.get(ch_id, 0)), int(plan.c1_shape[0]))
        if n <= 0:
            return None
        avail[ch_id] = n
    return avail


def _uses_physical_coords(plans: Mapping[str, LiveResamplePlan]) -> bool:
    return all(plan.c1_origin is not None and plan.plane_spacing > 0 for plan in plans.values())


def common_flushed_range(
    plans: Mapping[str, LiveResamplePlan],
    flushed_planes: Mapping[str, int],
) -> tuple[float, float, bool] | None:
    """Return ``(x_start, x_end, reverse)`` for the physical scan range flushed by all active channels.

    In a forward pass (``reverse=False``), ``x_start <= x_end`` and playback moves upward from
    ``x_start`` toward ``x_end``. In a reverse serpentine pass (``reverse=True``), ``x_start >= x_end``
    and playback moves downward from ``x_start`` toward ``x_end``. Falls back to plane indices
    ``(0.0, min_planes - 1, False)`` when any channel lacks a physical ``c1_origin``.
    """
    avail = _available_planes(plans, flushed_planes)
    if avail is None:
        return None
    if not _uses_physical_coords(plans):
        return 0.0, float(min(avail.values()) - 1), False

    reverse = any(plan.reverse_pass for plan in plans.values())
    starts = {ch_id: plane_stage_x_um(plan, 0) for ch_id, plan in plans.items()}
    ends = {ch_id: plane_stage_x_um(plan, avail[ch_id] - 1) for ch_id, plan in plans.items()}
    if reverse:
        x_start = min(starts.values())
        x_end = max(ends.values())
        if x_end > x_start + _EPS_UM:
            return None
        return x_start, x_end, True
    x_start = max(starts.values())
    x_end = min(ends.values())
    if x_end < x_start - _EPS_UM:
        return None
    return x_start, x_end, False


def _map_stage_x_to_planes(
    plans: Mapping[str, LiveResamplePlan],
    avail: Mapping[str, int],
    stage_x_um: float,
) -> dict[str, int]:
    if not _uses_physical_coords(plans):
        idx = round(stage_x_um)
        return {ch_id: max(0, min(idx, avail[ch_id] - 1)) for ch_id in plans}
    return {
        ch_id: max(0, min(stage_x_to_plane_index(plan, stage_x_um), avail[ch_id] - 1)) for ch_id, plan in plans.items()
    }


def select_common_planes(
    plans: Mapping[str, LiveResamplePlan],
    flushed_planes: Mapping[str, int],
    *,
    last_stage_x: float | None = None,
) -> tuple[float, dict[str, int]] | None:
    """Choose the newest physical ``stage_x_um`` covered by all active channels' flushed planes.

    Returns ``(stage_x_um, {channel_id: iz})`` when every active channel has at least one flushed
    plane overlapping a common physical position that has advanced past ``last_stage_x``, or
    ``None`` if no new synchronized position is available yet.
    """
    avail = _available_planes(plans, flushed_planes)
    if avail is None:
        return None
    span = common_flushed_range(plans, flushed_planes)
    if span is None:
        return None
    _, x_end, reverse = span
    if last_stage_x is not None:
        if reverse and x_end >= last_stage_x - _EPS_UM:
            return None
        if not reverse and x_end <= last_stage_x + _EPS_UM:
            return None
    return x_end, _map_stage_x_to_planes(plans, avail, x_end)


def advance_playback_cursor(
    plans: Mapping[str, LiveResamplePlan],
    flushed_planes: Mapping[str, int],
    *,
    cursor_x: float | None,
    dt_s: float,
    batch_z: int,
    playback_speed_um_s: float | None = None,
    target_hz: float = DEFAULT_TARGET_HZ,
) -> tuple[float, dict[str, int]] | None:
    """Advance a smooth playback cursor through the common flushed window using buffer-level pacing.

    - Starts at the beginning of the first flushed batch (bounded to at most one batch behind the
      frontier ``x_end``) so playback immediately streams smoothly through all flushed planes.
    - Uses ``playback_speed_um_s`` (the measured frontier arrival velocity from the slowest active
      camera) when provided, falling back to ``planned_speed``, and smoothly modulates speed around
      a ``0.75 * batch`` cushion: gently slowing as runway dips low so playback doesn't burst and
      stall between shard flushes, and accelerating if runway grows beyond one batch.
    - Returns ``None`` when no common flushed planes exist or the cursor has already reached
      ``x_end`` while waiting for the next shard to flush.
    """
    avail = _available_planes(plans, flushed_planes)
    if avail is None:
        return None
    span = common_flushed_range(plans, flushed_planes)
    if span is None:
        return None
    x_start, x_end, reverse = span

    use_physical = _uses_physical_coords(plans)
    ds = min(float(plan.plane_spacing) for plan in plans.values()) if use_physical else 1.0
    batch_span = max(ds, float(max(1, batch_z)) * ds)
    planned_speed = max(float(plan.planned_speed) for plan in plans.values()) if use_physical else 0.0
    base_speed = playback_speed_um_s if (playback_speed_um_s is not None and playback_speed_um_s > 0) else planned_speed
    step_dt = max(0.0, min(float(dt_s), 0.25))

    if cursor_x is None:
        x_next = min(x_start, x_end + batch_span) if reverse else max(x_start, x_end - batch_span)
        return x_next, _map_stage_x_to_planes(plans, avail, x_next)

    remaining = (cursor_x - x_end) if reverse else (x_end - cursor_x)
    if remaining <= _EPS_UM:
        return None

    nominal_step = base_speed * step_dt if base_speed > 0 else max(1.0, batch_span / max(1.0, target_hz))
    target_buffer = max(ds, 0.75 * batch_span)
    pace_scale = max(0.25, min(2.5, remaining / target_buffer))
    step = min(remaining, nominal_step * pace_scale)
    if step <= _EPS_UM:
        return None

    x_next = (cursor_x - step) if reverse else (cursor_x + step)
    return x_next, _map_stage_x_to_planes(plans, avail, x_next)


class _ZarrPlaneReader:
    """Caches opened Zarr v3 ``tensorstore`` handles + bounded chunk cache for fast 24 Hz CPU reads."""

    def __init__(
        self,
        *,
        pass_dir: Path,
        batch_z: int,
        target_width: int = 1024,
        cache_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self._pass_dir = pass_dir
        self._batch_z = max(1, int(batch_z))
        self._target_width = max(1, int(target_width))
        self._context: Any | None = ts.Context({"cache_pool": {"total_bytes_limit": max(0, int(cache_bytes))}})
        # channel_id -> (tensorstore_array, z_scale_factor)
        self._stores: dict[str, tuple[Any, int]] = {}

    def close(self) -> None:
        self._stores.clear()
        self._context = None

    def _open_channel(self, channel_id: str) -> tuple[Any, int] | None:
        cached = self._stores.get(channel_id)
        if cached is not None:
            return cached
        zarr_root = self._pass_dir / f"{channel_id}.ome.zarr"
        if not zarr_root.is_dir():
            return None

        best_level = 0
        best_factor = 1
        for level in range(8):
            level_dir = zarr_root / str(level)
            meta_path = level_dir / "zarr.json"
            if not meta_path.is_file():
                if level == 0:
                    return None
                break
            factor = 1 << level
            if level > 0 and self._batch_z % factor != 0:
                break
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                shape = meta.get("shape")
                if not isinstance(shape, list) or len(shape) != 4:
                    break
                width = int(shape[3])
            except Exception:
                break
            if level == 0 or width >= self._target_width:
                best_level = level
                best_factor = factor
            else:
                break

        level_dir = zarr_root / str(best_level)
        try:
            open_kwargs: dict[str, Any] = {}
            if self._context is not None:
                open_kwargs["context"] = self._context
            store = ts.open(
                {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(level_dir)}},
                **open_kwargs,
            ).result()
        except Exception:
            logger.debug("Decoupled C1 preview could not open %s yet", level_dir, exc_info=True)
            return None
        entry = (store, best_factor)
        self._stores[channel_id] = entry
        return entry

    def read_plane(self, channel_id: str, iz_l0: int) -> np.ndarray | None:
        entry = self._open_channel(channel_id)
        if entry is None:
            return None
        store, factor = entry
        try:
            z_dim = int(store.shape[1])
            if z_dim <= 0:
                return None
            iz_lvl = max(0, min(iz_l0 // factor, z_dim - 1))
            plane = np.asarray(store[0, iz_lvl, :, :].read().result())
        except Exception:
            logger.debug(
                "Decoupled C1 preview transient read failure on %s plane %d",
                channel_id,
                iz_l0,
                exc_info=True,
            )
            return None
        if plane.ndim != 2 or not plane.size:
            return None
        return plane


class C1LivePreviewMonitor:
    """Background task playing synchronized on-disk C1 Zarr slices across active channels at 24 Hz."""

    def __init__(
        self,
        *,
        pass_dir: Path,
        plans: Mapping[str, LiveResamplePlan],
        cameras: Mapping[str, CameraHandle],
        batch_z: int,
        emit_frame: Callable[[str, np.ndarray], None],
        target_hz: float = DEFAULT_TARGET_HZ,
        metrics_interval_s: float = DEFAULT_METRICS_INTERVAL_S,
        target_width: int = 1024,
    ) -> None:
        self._plans = dict(plans)
        self._cameras = dict(cameras)
        self._batch_z = max(1, int(batch_z))
        self._emit_frame = emit_frame
        self._target_hz = max(1.0, float(target_hz))
        self._frame_interval_s = 1.0 / self._target_hz
        self._metrics_interval_s = max(0.05, float(metrics_interval_s))
        cache_mb = min(1024, max(256, 256 * max(1, len(self._plans))))
        self._reader = _ZarrPlaneReader(
            pass_dir=pass_dir,
            batch_z=self._batch_z,
            target_width=target_width,
            cache_bytes=cache_mb * 1024 * 1024,
        )
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=len(self._plans), thread_name_prefix="c1-preview")
            if len(self._plans) > 1
            else None
        )
        self._flushed: dict[str, int] = dict.fromkeys(self._plans, 0)
        self._started_t = time.monotonic()
        self._last_metrics_t = float("-inf")
        self._last_tick_t: float | None = None
        self._last_x_end: float | None = None
        self._last_x_end_t = self._started_t
        self._measured_speed: float | None = None
        self._cursor_x: float | None = None
        self._last_iz: dict[str, int] | None = None
        self._at_frontier = True
        self._task: asyncio.Task[None] | None = None

    @property
    def last_stage_x(self) -> float | None:
        return self._cursor_x

    def start(self) -> None:
        if self._task is None and self._plans:
            self._started_t = time.monotonic()
            self._last_x_end_t = self._started_t
            self._task = asyncio.create_task(self._run(), name="c1-live-preview-monitor")

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        self._reader.close()

    async def _refresh_flushed(self) -> bool:
        ch_ids = list(self._plans)
        results = await asyncio.gather(
            *(self._cameras[ch_id].props.get_value("writer_metrics") for ch_id in ch_ids),
            return_exceptions=True,
        )
        updated: dict[str, int] = {}
        for ch_id, res in zip(ch_ids, results, strict=True):
            if isinstance(res, BaseException) or not isinstance(res, (list, tuple)):
                return False
            updated[ch_id] = flushed_plane_count(
                res,
                batch_z=self._batch_z,
                total_planes=int(self._plans[ch_id].c1_shape[0]),
            )
        self._flushed = updated
        self._last_metrics_t = time.monotonic()
        self._update_measured_speed(self._last_metrics_t)
        return True

    def _update_measured_speed(self, now: float) -> None:
        """Track the slowest active camera's actual on-disk flush velocity via an EMA."""
        span = common_flushed_range(self._plans, self._flushed)
        if span is None:
            return
        x_start, x_end, _ = span
        planned = max((float(plan.planned_speed) for plan in self._plans.values()), default=0.0)
        lo = 0.05 * planned if planned > 0 else 1.0
        hi = 2.0 * planned if planned > 0 else 1e6
        if self._last_x_end is None:
            dx = abs(x_end - x_start)
            dt_f = max(0.05, now - self._started_t)
            if dx > _EPS_UM:
                self._measured_speed = max(lo, min(hi, dx / dt_f))
            self._last_x_end = x_end
            self._last_x_end_t = now
            return
        dx = abs(x_end - self._last_x_end)
        if dx <= _EPS_UM:
            return
        dt_f = max(0.05, now - self._last_x_end_t)
        inst = max(lo, min(hi, dx / dt_f))
        self._measured_speed = inst if self._measured_speed is None else (0.6 * self._measured_speed + 0.4 * inst)
        self._last_x_end = x_end
        self._last_x_end_t = now

    async def step(self, *, dt_s: float | None = None, force_metrics_refresh: bool = False) -> bool:
        """Run one playback tick; returns True if a synchronized multi-channel preview set was emitted."""
        if not self._plans:
            return False
        now = time.monotonic()
        need_refresh = (
            force_metrics_refresh or self._at_frontier or (now - self._last_metrics_t) >= self._metrics_interval_s
        )
        if need_refresh and not await self._refresh_flushed():
            return False

        elapsed = (
            self._frame_interval_s
            if dt_s is None and self._last_tick_t is None
            else (now - self._last_tick_t if dt_s is None and self._last_tick_t is not None else float(dt_s or 0.0))
        )
        selected = advance_playback_cursor(
            self._plans,
            self._flushed,
            cursor_x=self._cursor_x,
            dt_s=elapsed,
            batch_z=self._batch_z,
            playback_speed_um_s=self._measured_speed,
            target_hz=self._target_hz,
        )
        if selected is None:
            self._at_frontier = True
            self._last_tick_t = now
            return False

        self._at_frontier = False
        self._last_tick_t = now
        stage_x_um, iz_by_ch = selected
        if iz_by_ch == self._last_iz:
            self._cursor_x = stage_x_um
            return False

        emitted = await asyncio.to_thread(self._read_and_emit, iz_by_ch)
        if emitted:
            self._cursor_x = stage_x_um
            self._last_iz = iz_by_ch
        return emitted

    def _read_and_emit(self, iz_by_ch: Mapping[str, int]) -> bool:
        frames: dict[str, np.ndarray] = {}
        if self._pool is not None and len(iz_by_ch) > 1:
            futures = {ch_id: self._pool.submit(self._reader.read_plane, ch_id, iz) for ch_id, iz in iz_by_ch.items()}
            for ch_id, fut in futures.items():
                plane = fut.result()
                if plane is None:
                    return False
                frames[ch_id] = plane
        else:
            for ch_id, iz in iz_by_ch.items():
                plane = self._reader.read_plane(ch_id, iz)
                if plane is None:
                    return False
                frames[ch_id] = plane

        for ch_id, plane in frames.items():
            with suppress(Exception):
                self._emit_frame(ch_id, plane)
        return True

    async def _run(self) -> None:
        next_tick = time.monotonic()
        while True:
            try:
                await self.step()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Decoupled C1 live preview tick failed", exc_info=True)
            now = time.monotonic()
            next_tick = max(now, next_tick + self._frame_interval_s)
            await asyncio.sleep(next_tick - now)


async def emit_final_c1_preview(
    *,
    pass_dir: Path,
    plans: Mapping[str, LiveResamplePlan],
    planes_written: Mapping[str, int],
    batch_z: int,
    emit_frame: Callable[[str, np.ndarray], None],
    target_width: int = 1024,
) -> bool:
    """Read and emit one final synchronized C1 plane across all active channels after stack close."""
    selected = select_common_planes(plans, planes_written)
    if selected is None:
        return False
    _, iz_by_ch = selected
    reader = _ZarrPlaneReader(pass_dir=pass_dir, batch_z=batch_z, target_width=target_width, cache_bytes=0)

    def _read_and_emit() -> bool:
        try:
            frames: dict[str, np.ndarray] = {}
            for ch_id, iz in iz_by_ch.items():
                plane = reader.read_plane(ch_id, iz)
                if plane is None:
                    return False
                frames[ch_id] = plane
            for ch_id, plane in frames.items():
                with suppress(Exception):
                    emit_frame(ch_id, plane)
            return True
        finally:
            reader.close()

    try:
        return await asyncio.to_thread(_read_and_emit)
    except Exception:
        logger.debug("Final decoupled C1 preview emission failed", exc_info=True)
        return False
