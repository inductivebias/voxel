"""Decoupled on-disk C1 live preview monitor for Straight-to-GPU free-run acquisitions.

During Straight-to-GPU capture, camera subprocesses stream raw frames straight into GPU resampling
and ``OMEZarrWriter`` with camera-side preview disabled (``on_plane=None``) so GPU compute and
compression never compete with preview encoding or lockstep frame leases.

Instead, this lightweight CPU monitor polls flushed batch progress (``writer_metrics``) for all
active channels, finds the newest physical scan-axis coordinate ``stage_x_um`` already flushed to
disk by *every* active channel, reads that single 2D slice per channel from the on-disk Zarr v3
store (in a worker thread, choosing the coarsest pyramid level whose width is still >= preview
target width), and emits all channels together.
"""

from __future__ import annotations

import asyncio
import json
import logging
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
    if not plans:
        return None
    avail: dict[str, int] = {}
    for ch_id, plan in plans.items():
        n = min(int(flushed_planes.get(ch_id, 0)), int(plan.c1_shape[0]))
        if n <= 0:
            return None
        avail[ch_id] = n

    use_physical = all(plan.c1_origin is not None and plan.plane_spacing > 0 for plan in plans.values())
    if not use_physical:
        iz_common = min(avail.values()) - 1
        if iz_common < 0:
            return None
        pos = float(iz_common)
        if last_stage_x is not None and pos <= last_stage_x + _EPS_UM:
            return None
        return pos, dict.fromkeys(plans, iz_common)

    reverse = any(plan.reverse_pass for plan in plans.values())
    starts = {ch_id: plane_stage_x_um(plan, 0) for ch_id, plan in plans.items()}
    ends = {ch_id: plane_stage_x_um(plan, avail[ch_id] - 1) for ch_id, plan in plans.items()}

    if reverse:
        low_bound = max(ends.values())
        high_bound = min(starts.values())
        if low_bound > high_bound + _EPS_UM:
            return None
        x_common = low_bound
        if last_stage_x is not None and x_common >= last_stage_x - _EPS_UM:
            return None
    else:
        low_bound = max(starts.values())
        high_bound = min(ends.values())
        if high_bound < low_bound - _EPS_UM:
            return None
        x_common = high_bound
        if last_stage_x is not None and x_common <= last_stage_x + _EPS_UM:
            return None

    iz_by_ch: dict[str, int] = {}
    for ch_id, plan in plans.items():
        iz = stage_x_to_plane_index(plan, x_common)
        iz_by_ch[ch_id] = max(0, min(iz, avail[ch_id] - 1))
    return x_common, iz_by_ch


class _ZarrPlaneReader:
    """Caches opened Zarr v3 ``tensorstore`` handles for fast single-plane CPU reads."""

    def __init__(self, *, pass_dir: Path, batch_z: int, target_width: int = 1024) -> None:
        self._pass_dir = pass_dir
        self._batch_z = max(1, int(batch_z))
        self._target_width = max(1, int(target_width))
        # channel_id -> (tensorstore_array, z_scale_factor)
        self._stores: dict[str, tuple[Any, int]] = {}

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
            store = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(level_dir)}}).result()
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
    """Background task polling on-disk C1 Zarr stores to emit synchronized multi-channel previews."""

    def __init__(
        self,
        *,
        pass_dir: Path,
        plans: Mapping[str, LiveResamplePlan],
        cameras: Mapping[str, CameraHandle],
        batch_z: int,
        emit_frame: Callable[[str, np.ndarray], None],
        poll_interval_s: float = 0.25,
        target_width: int = 1024,
    ) -> None:
        self._plans = dict(plans)
        self._cameras = dict(cameras)
        self._batch_z = max(1, int(batch_z))
        self._emit_frame = emit_frame
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._reader = _ZarrPlaneReader(pass_dir=pass_dir, batch_z=self._batch_z, target_width=target_width)
        self._last_stage_x: float | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def last_stage_x(self) -> float | None:
        return self._last_stage_x

    def start(self) -> None:
        if self._task is None and self._plans:
            self._task = asyncio.create_task(self._run(), name="c1-live-preview-monitor")

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def step(self) -> bool:
        """Run one poll cycle; returns True if a synchronized multi-channel preview set was emitted."""
        if not self._plans:
            return False
        ch_ids = list(self._plans)
        results = await asyncio.gather(
            *(self._cameras[ch_id].props.get_value("writer_metrics") for ch_id in ch_ids),
            return_exceptions=True,
        )
        flushed: dict[str, int] = {}
        for ch_id, res in zip(ch_ids, results, strict=True):
            if isinstance(res, BaseException) or not isinstance(res, (list, tuple)):
                return False
            flushed[ch_id] = flushed_plane_count(
                res,
                batch_z=self._batch_z,
                total_planes=int(self._plans[ch_id].c1_shape[0]),
            )

        selected = select_common_planes(self._plans, flushed, last_stage_x=self._last_stage_x)
        if selected is None:
            return False
        stage_x_um, iz_by_ch = selected
        emitted = await asyncio.to_thread(self._read_and_emit, iz_by_ch)
        if emitted:
            self._last_stage_x = stage_x_um
        return emitted

    def _read_and_emit(self, iz_by_ch: Mapping[str, int]) -> bool:
        frames: dict[str, np.ndarray] = {}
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
        while True:
            try:
                await self.step()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Decoupled C1 live preview poll cycle failed", exc_info=True)
            await asyncio.sleep(self._poll_interval_s)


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
    reader = _ZarrPlaneReader(pass_dir=pass_dir, batch_z=batch_z, target_width=target_width)

    def _read_and_emit() -> bool:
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

    try:
        return await asyncio.to_thread(_read_and_emit)
    except Exception:
        logger.debug("Final decoupled C1 preview emission failed", exc_info=True)
        return False
