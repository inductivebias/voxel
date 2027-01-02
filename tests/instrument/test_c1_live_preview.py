"""Tests for decoupled on-disk C1 live preview synchronization and 24 Hz playback."""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import pytest
from ome_zarr_writer import (
    Compression,
    Dtype,
    OMEZarrWriter,
    ScaleLevel,
    UIVec3D,
    UVec3D,
    Vec3D,
    WriterConfig,
)
from ome_zarr_writer.storage import Local
from ome_zarr_writer.writer import BatchMetrics, Timing

from vxl.devices.camera.live_resample import LiveResamplePlan
from vxl.instrument.c1_live_preview import (
    C1LivePreviewMonitor,
    advance_playback_cursor,
    emit_final_c1_preview,
    flushed_plane_count,
    plane_stage_x_um,
    select_common_planes,
    stage_x_to_plane_index,
)

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np


def _make_plan(
    *,
    c1_shape: tuple[int, int, int] = (512, 32, 64),
    c1_origin: tuple[float, float, float] | None = (1000.0, 0.0, 0.0),
    plane_spacing: float = 1.0,
    planned_speed: float = 166.7,
    direction: int = 1,
    reverse_pass: bool = False,
    source_z_um: float = 1000.0,
    n_planes: int = 500,
) -> LiveResamplePlan:
    return LiveResamplePlan(
        matrix=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        c1_shape=c1_shape,
        c1_voxel_size=(plane_spacing, 0.5, 0.5),
        c1_origin=c1_origin,
        first_plane=0,
        n_planes=n_planes,
        first_boundary=source_z_um,
        plane_spacing=plane_spacing,
        direction=1 if direction >= 0 else -1,
        planned_speed=planned_speed,
        exposure_s=0.001,
        reverse_pass=reverse_pass,
        source_z_um=source_z_um,
    )


def _metric_dict(
    batch_idx: int,
    *,
    expected: int = 128,
    collected: int = 128,
    flushed: bool = True,
    error: str | None = None,
) -> dict[str, Any]:
    now = datetime.now(tz=UTC).isoformat()
    return {
        "batch_idx": batch_idx,
        "expected_frames": expected,
        "collected_frames": collected,
        "flushing": {
            "started": now if flushed or error else None,
            "ended": now if flushed else None,
            "error": error,
        },
    }


def test_flushed_plane_count_contiguous_and_sliding_window() -> None:
    assert flushed_plane_count([], batch_z=128, total_planes=500) == 0

    # Batch 0 collecting/flushing -> 0 safe planes.
    assert flushed_plane_count([_metric_dict(0, flushed=False)], batch_z=128, total_planes=500) == 0

    # Batch 0 done, batch 1 still flushing, batch 2 somehow done -> stops at batch 0!
    metrics = [
        _metric_dict(0, flushed=True),
        _metric_dict(1, flushed=False),
        _metric_dict(2, flushed=True),
    ]
    assert flushed_plane_count(metrics, batch_z=128, total_planes=500) == 128

    # Errored flush does not count as safe.
    assert (
        flushed_plane_count(
            [_metric_dict(0, flushed=True), _metric_dict(1, flushed=True, error="disk full")],
            batch_z=128,
            total_planes=500,
        )
        == 128
    )

    # Partial final batch uses collected_frames and clamps to total_planes.
    assert (
        flushed_plane_count(
            [
                _metric_dict(0, flushed=True),
                _metric_dict(1, flushed=True),
                _metric_dict(2, expected=44, collected=44, flushed=True),
            ],
            batch_z=128,
            total_planes=300,
        )
        == 300
    )

    # BatchMetrics objects (not just dicts) are handled identically.
    now = datetime.now(tz=UTC)
    bm = BatchMetrics(
        batch_idx=0,
        expected_frames=64,
        collected_frames=64,
        flushing=Timing(started=now, ended=now),
    )
    assert flushed_plane_count([bm], batch_z=64, total_planes=200) == 64

    # Rolling 64-batch window where min_idx > 0 counts batches < min_idx as already harvested.
    window = [_metric_dict(10, flushed=True), _metric_dict(11, flushed=False)]
    assert flushed_plane_count(window, batch_z=128, total_planes=10_000) == 11 * 128


def test_select_common_planes_forward_syncs_asymmetric_cameras() -> None:
    # Mirrors real lm-1 dual-camera origins where camera_1 finishes faster than camera_2.
    plan_1 = _make_plan(c1_shape=(1112, 32, 64), c1_origin=(135043.71, 4793.7, 39947.1))
    plan_2 = _make_plan(c1_shape=(1129, 32, 64), c1_origin=(135045.19, 4781.9, 39866.6))
    plans = {"ch1": plan_1, "ch2": plan_2}

    # Waiting when ch2 has nothing flushed yet.
    assert select_common_planes(plans, {"ch1": 128, "ch2": 0}) is None

    # ch1 is 2 full batches ahead of ch2 -> ch1 must pull back to match ch2's stage_x_um!
    sel = select_common_planes(plans, {"ch1": 384, "ch2": 128})
    assert sel is not None
    x_common, iz = sel
    x1 = plane_stage_x_um(plan_1, iz["ch1"])
    x2 = plane_stage_x_um(plan_2, iz["ch2"])
    assert abs(x1 - x_common) <= 0.51
    assert abs(x2 - x_common) <= 0.51
    assert abs(x1 - x2) <= 0.51
    assert iz["ch2"] == 127
    assert iz["ch1"] == 128  # NOT 383!

    # Re-polling with ch1 still advancing alone does not re-emit (x_common unchanged).
    assert select_common_planes(plans, {"ch1": 512, "ch2": 128}, last_stage_x=x_common) is None

    # Once ch2 flushes batch 1, x_common advances cleanly.
    sel2 = select_common_planes(plans, {"ch1": 512, "ch2": 256}, last_stage_x=x_common)
    assert sel2 is not None
    assert sel2[0] > x_common
    assert abs(plane_stage_x_um(plan_1, sel2[1]["ch1"]) - plane_stage_x_um(plan_2, sel2[1]["ch2"])) <= 0.51


def test_select_common_planes_reverse_serpentine_pass() -> None:
    plan_1 = _make_plan(
        c1_shape=(1000, 32, 64),
        c1_origin=(135043.7, 0.0, 0.0),
        direction=-1,
        reverse_pass=True,
        source_z_um=135000.0,
        n_planes=1000,
    )
    plan_2 = _make_plan(
        c1_shape=(1000, 32, 64),
        c1_origin=(135045.2, 0.0, 0.0),
        direction=-1,
        reverse_pass=True,
        source_z_um=135000.0,
        n_planes=1000,
    )
    plans = {"ch1": plan_1, "ch2": plan_2}

    # Verify plane_stage_x_um decreases with iz and round-trips through stage_x_to_plane_index.
    x0 = plane_stage_x_um(plan_1, 0)
    x50 = plane_stage_x_um(plan_1, 50)
    assert x50 == pytest.approx(x0 - 50.0)
    assert stage_x_to_plane_index(plan_1, x50) == 50

    sel1 = select_common_planes(plans, {"ch1": 256, "ch2": 128})
    assert sel1 is not None
    x_common1, iz1 = sel1
    assert abs(plane_stage_x_um(plan_1, iz1["ch1"]) - plane_stage_x_um(plan_2, iz1["ch2"])) <= 0.51

    # No movement while ch2 stays at 128.
    assert select_common_planes(plans, {"ch1": 384, "ch2": 128}, last_stage_x=x_common1) is None

    # Moves downward in stage_x when ch2 flushes next batch.
    sel2 = select_common_planes(plans, {"ch1": 384, "ch2": 256}, last_stage_x=x_common1)
    assert sel2 is not None
    assert sel2[0] < x_common1
    assert abs(plane_stage_x_um(plan_1, sel2[1]["ch1"]) - plane_stage_x_um(plan_2, sel2[1]["ch2"])) <= 0.51


def test_select_common_planes_uncalibrated_fallback() -> None:
    plan_1 = _make_plan(c1_shape=(200, 16, 16), c1_origin=None)
    plan_2 = _make_plan(c1_shape=(200, 16, 16), c1_origin=None)
    sel = select_common_planes({"ch1": plan_1, "ch2": plan_2}, {"ch1": 128, "ch2": 64})
    assert sel == (63.0, {"ch1": 63, "ch2": 63})
    assert select_common_planes({"ch1": plan_1, "ch2": plan_2}, {"ch1": 192, "ch2": 64}, last_stage_x=63.0) is None


def test_advance_playback_cursor_streams_smoothly_through_flushed_batches() -> None:
    # Forward pass: 166.7 um/s at 24 Hz (~6.95 um per frame) across a 128-plane flushed batch.
    plan_1 = _make_plan(c1_shape=(1000, 32, 64), c1_origin=(135043.7, 0.0, 0.0), planned_speed=166.7)
    plan_2 = _make_plan(c1_shape=(1000, 32, 64), c1_origin=(135045.2, 0.0, 0.0), planned_speed=166.7)
    plans = {"ch1": plan_1, "ch2": plan_2}
    dt = 1.0 / 24.0

    cursor: float | None = None
    xs: list[float] = []
    for _ in range(80):
        step = advance_playback_cursor(plans, {"ch1": 384, "ch2": 128}, cursor_x=cursor, dt_s=dt, batch_z=128)
        if step is None:
            break
        cursor, iz = step
        xs.append(cursor)
        assert abs(plane_stage_x_um(plan_1, iz["ch1"]) - plane_stage_x_um(plan_2, iz["ch2"])) <= 0.51

    # Buffer-level pacing smoothly stretches as runway gets low (no burst+freeze), strictly increasing.
    assert len(xs) >= 20
    assert all(b > a for a, b in pairwise(xs))
    # Once caught up to the end of batch 0, returns None until ch2 flushes batch 1.
    assert advance_playback_cursor(plans, {"ch1": 384, "ch2": 128}, cursor_x=cursor, dt_s=dt, batch_z=128) is None

    # Reverse pass streams smoothly downward too.
    rplan_1 = _make_plan(
        c1_shape=(1000, 32, 64),
        c1_origin=(135043.7, 0.0, 0.0),
        planned_speed=166.7,
        direction=-1,
        reverse_pass=True,
        source_z_um=135000.0,
        n_planes=1000,
    )
    rplan_2 = _make_plan(
        c1_shape=(1000, 32, 64),
        c1_origin=(135045.2, 0.0, 0.0),
        planned_speed=166.7,
        direction=-1,
        reverse_pass=True,
        source_z_um=135000.0,
        n_planes=1000,
    )
    rcursor: float | None = None
    rxs: list[float] = []
    for _ in range(80):
        rstep = advance_playback_cursor(
            {"ch1": rplan_1, "ch2": rplan_2}, {"ch1": 256, "ch2": 128}, cursor_x=rcursor, dt_s=dt, batch_z=128
        )
        if rstep is None:
            break
        rcursor, riz = rstep
        rxs.append(rcursor)
        assert abs(plane_stage_x_um(rplan_1, riz["ch1"]) - plane_stage_x_um(rplan_2, riz["ch2"])) <= 0.51
    assert len(rxs) >= 20
    assert all(b < a for a, b in pairwise(rxs))

    # Measured slower flush speed (e.g. 68 um/s vs 166.7 um/s planned) paces smoothly across batch arrivals
    # with zero stalls between 64-plane batches arriving every 0.94 s.
    slow_plans = {
        "ch1": _make_plan(c1_shape=(512, 32, 64), c1_origin=(1000.0, 0.0, 0.0), planned_speed=166.7),
        "ch2": _make_plan(c1_shape=(512, 32, 64), c1_origin=(1001.5, 0.0, 0.0), planned_speed=166.7),
    }
    scursor: float | None = None
    emitted_count = 0
    for batch_k in range(1, 6):
        flushed = {"ch1": batch_k * 64, "ch2": batch_k * 64}
        for _ in range(22):  # ~0.92 s of 24 Hz ticks per batch
            sstep = advance_playback_cursor(
                slow_plans, flushed, cursor_x=scursor, dt_s=dt, batch_z=64, playback_speed_um_s=68.0
            )
            assert sstep is not None, "PLL buffer pacing must not run dry and stall between steady batches"
            scursor, _ = sstep
            emitted_count += 1
    assert emitted_count == 5 * 22


class _FakeProps:
    def __init__(self, metrics_fn: Any) -> None:
        self._metrics_fn = metrics_fn

    async def get_value(self, name: str) -> Any:
        assert name == "writer_metrics"
        return self._metrics_fn()


class _FakeCamera:
    def __init__(self, metrics_fn: Any) -> None:
        self.props = _FakeProps(metrics_fn)


def _write_test_c1_zarr(
    target: Path,
    *,
    shape: tuple[int, int, int],
    origin_x: float,
    max_level: ScaleLevel = ScaleLevel.L0,
) -> int:
    """Write a real Zarr v3 store where every plane iz encodes round(origin_x + iz) in its pixels."""
    nz, ny, nx = shape
    cfg = WriterConfig(
        volume_shape=UIVec3D(z=nz, y=ny, x=nx),
        voxel_size=UVec3D(z=1.0, y=0.5, x=0.5),
        dtype=Dtype.UINT16,
        batch_z_shards=1,
        shard_z_chunks=1,
        max_level=max_level,
        compression=Compression.NONE,
        use_gpu=False,
        origin=Vec3D(z=origin_x, y=0.0, x=0.0),
    )
    writer = OMEZarrWriter()
    writer.begin_stack(cfg, Local(target=target), sizer=lambda _: 2)
    try:
        for iz in range(nz):
            val = round(origin_x + iz)
            with writer.new_frame() as slot:
                slot.fill(val)
    finally:
        writer.end_stack()
        writer.close()
    return cfg.batch_z


@pytest.mark.asyncio
async def test_monitor_streams_synchronized_on_disk_c1_planes_at_24hz(tmp_path: Path) -> None:
    batch_z = _write_test_c1_zarr(
        tmp_path / "ch1.ome.zarr",
        shape=(192, 32, 64),
        origin_x=1000.0,
        max_level=ScaleLevel.L0,
    )
    batch_z_2 = _write_test_c1_zarr(
        tmp_path / "ch2.ome.zarr",
        shape=(192, 32, 128),
        origin_x=1002.0,
        max_level=ScaleLevel.L1,
    )
    assert batch_z == batch_z_2

    plan_1 = _make_plan(c1_shape=(192, 32, 64), c1_origin=(1000.0, 0.0, 0.0), planned_speed=160.0, n_planes=192)
    plan_2 = _make_plan(c1_shape=(192, 32, 128), c1_origin=(1002.0, 0.0, 0.0), planned_speed=160.0, n_planes=192)

    state = {"m1": [_metric_dict(0, expected=batch_z, collected=batch_z, flushed=True)], "m2": []}
    emitted: list[tuple[str, int, tuple[int, int]]] = []

    def _emit(ch_id: str, plane: np.ndarray) -> None:
        emitted.append((ch_id, int(plane[0, 0]), plane.shape))

    monitor = C1LivePreviewMonitor(
        pass_dir=tmp_path,
        plans={"ch1": plan_1, "ch2": plan_2},
        cameras={
            "ch1": _FakeCamera(lambda: state["m1"]),  # type: ignore[dict-item]
            "ch2": _FakeCamera(lambda: state["m2"]),  # type: ignore[dict-item]
        },
        batch_z=batch_z,
        emit_frame=_emit,
        target_hz=24.0,
        target_width=64,  # Allows ch2 (width 128 -> L1 width 64) to read pyramid L1!
    )

    try:
        # ch2 not flushed yet -> nothing emitted.
        assert await monitor.step(dt_s=1.0 / 24.0) is False
        assert emitted == []

        # ch1 races ahead to 3 batches while ch2 finishes batch 0 -> monitor plays smoothly through batch 0!
        state["m1"] = [_metric_dict(i, expected=batch_z, collected=batch_z, flushed=True) for i in range(3)]
        state["m2"] = [_metric_dict(0, expected=batch_z, collected=batch_z, flushed=True)]
        frames_emitted = 0
        for _ in range(40):
            if await monitor.step(dt_s=1.0 / 24.0):
                frames_emitted += 1
        assert frames_emitted >= 8  # Smooth multi-frame playback through batch 0, NOT a single 1 Hz jump!
        assert len(emitted) == 2 * frames_emitted
        # Every paired dual-channel emission matches in physical stage_x_um (within L1 1-plane rounding).
        for i in range(0, len(emitted), 2):
            ch_a, val_a, shape_a = emitted[i]
            ch_b, val_b, shape_b = emitted[i + 1]
            pair = {ch_a: (val_a, shape_a), ch_b: (val_b, shape_b)}
            assert pair["ch1"][1] == (32, 64)
            assert pair["ch2"][1] == (16, 64)
            assert abs(pair["ch1"][0] - pair["ch2"][0]) <= 1
        # Caught up to the end of batch 0 (1002 + batch_z - 1), next tick holds without emitting.
        for _ in range(40):
            if not await monitor.step(dt_s=1.0 / 24.0):
                break
        assert await monitor.step(dt_s=1.0 / 24.0) is False
    finally:
        await monitor.stop()

    # Transient RPC error from a camera never raises out of step().
    def _boom() -> Any:
        raise RuntimeError("transient rpc hiccup")

    failing_monitor = C1LivePreviewMonitor(
        pass_dir=tmp_path,
        plans={"ch1": plan_1},
        cameras={"ch1": _FakeCamera(_boom)},  # type: ignore[dict-item]
        batch_z=batch_z,
        emit_frame=_emit,
    )
    try:
        assert await failing_monitor.step(dt_s=1.0 / 24.0) is False
    finally:
        await failing_monitor.stop()

    # emit_final_c1_preview emits the final synchronized end-of-strip plane across both channels.
    final_emitted: list[tuple[str, int]] = []
    ok = await emit_final_c1_preview(
        pass_dir=tmp_path,
        plans={"ch1": plan_1, "ch2": plan_2},
        planes_written={"ch1": 192, "ch2": 192},
        batch_z=batch_z,
        emit_frame=lambda ch_id, plane: final_emitted.append((ch_id, int(plane[0, 0]))),
        target_width=1024,
    )
    assert ok is True
    assert dict(final_emitted) == {"ch1": 1191, "ch2": 1191}
