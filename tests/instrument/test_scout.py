"""Unit tests for the continuous no-Zarr scout runner."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorstore as ts

from vxl.instrument.scout import ScoutConfig, run_continuous_scout, write_overview_omezarr


class _FakeSignal:
    def __init__(self) -> None:
        self._cb: Any = None

    def subscribe(self, cb: Any) -> Any:
        self._cb = cb
        return lambda: setattr(self, "_cb", None)

    async def emit(self, frame: np.ndarray) -> None:
        if self._cb is not None:
            res = self._cb(frame)
            if hasattr(res, "__await__"):
                await res


class _FakeAxis:
    def __init__(self, lo: float = 0.0, hi: float = 150000.0, speed: float = 5000.0) -> None:
        self.pos = lo
        self.lo = lo
        self.hi = hi
        self.speed = speed
        self.moves: list[float] = []

    async def get_position(self) -> float:
        return self.pos

    async def get_lower_limit(self) -> float:
        return self.lo

    async def get_upper_limit(self) -> float:
        return self.hi

    async def get_speed(self) -> float:
        return self.speed

    async def set_speed(self, speed: float) -> None:
        self.speed = speed

    async def move_abs(self, target: float, *, wait: bool = False) -> None:
        del wait
        self.pos = target
        self.moves.append(target)


class _FakeStage:
    def __init__(self, camera: "_FakeCamera") -> None:
        self.x = _FakeXAxis(camera)
        self.y = _FakeAxis()
        self.z = _FakeAxis()


class _FakeXAxis(_FakeAxis):
    def __init__(self, camera: "_FakeCamera") -> None:
        super().__init__()
        self._camera = camera

    async def move_abs(self, target: float, *, wait: bool = False) -> None:
        start = self.pos
        await super().move_abs(target, wait=wait)
        if abs(target - start) > 20000.0:
            # Emit 10 frames across the sweep; middle 4 have bright tissue.
            for i in range(10):
                frame = np.full((16, 16), 20, dtype=np.uint8)
                if 3 <= i <= 6:
                    frame[4:12, 4:12] = 90
                await self._camera.preview_frames.emit(frame)


class _FakeCamera:
    def __init__(self) -> None:
        self.preview_frames = _FakeSignal()
        self.started = 0
        self.stopped = 0

    async def start_preview(self, *_args: Any) -> str:
        self.started += 1
        return "preview"

    async def stop_preview(self) -> None:
        self.stopped += 1


@dataclass
class _FakeLaser:
    enabled: int = 0
    disabled: int = 0

    async def enable_output(self) -> None:
        self.enabled += 1

    async def disable_output(self) -> None:
        self.disabled += 1


@pytest.mark.asyncio
async def test_run_continuous_scout_serpentine_no_restart(tmp_path: Path) -> None:
    cam = _FakeCamera()
    stage = _FakeStage(cam)
    laser = _FakeLaser()
    cfg = ScoutConfig(
        x_range_um=(20000.0, 130000.0),
        y_range_um=(20000.0, 26000.0),
        y_step_um=3000.0,
        z_positions_um=(16000.0,),
        speed_um_s=16667.0,
        edge_follow=False,
        ramp_margin_um=0.0,
        min_run_length=2,
    )
    rows_seen: list[int] = []
    samples, env = await run_continuous_scout(
        stage=stage,
        camera=cam,
        lasers=[laser],
        cfg=cfg,
        on_row=lambda idx, _total, _y, _z, _rs: rows_seen.append(idx),
    )

    # Preview & laser enabled/disabled exactly once across all 3 serpentine rows
    assert cam.started == 1
    assert cam.stopped == 1
    assert laser.enabled == 1
    assert laser.disabled == 1
    assert stage.x.speed == 5000.0  # restored
    assert rows_seen == [1, 2, 3]
    assert len(samples) == 30
    assert env is not None
    assert env.y_positions_um == (20000.0, 23000.0, 26000.0)

    out_zarr = write_overview_omezarr(samples, cfg=cfg, target=tmp_path / "overview", x_step_um=1000.0)
    assert (out_zarr / "zarr.json").exists()
    arr = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(out_zarr / "0")}}).result()
    assert arr.shape == (1, 1, 3, 110)


@pytest.mark.asyncio
async def test_run_continuous_scout_edge_follow_and_three_axis_limits(tmp_path: Path) -> None:
    cam = _FakeCamera()
    stage = _FakeStage(cam)
    stage.x.speed = 30000.0
    stage.y.speed = 25000.0
    stage.z.speed = 15000.0
    stage.y.pos = 23000.0
    laser = _FakeLaser()
    cfg = ScoutConfig(
        x_range_um=(20000.0, 130000.0),
        y_range_um=(20000.0, 26000.0),
        y_step_um=3000.0,
        z_positions_um=(16000.0,),
        speed_um_s=5000.0,
        edge_follow=True,
        z_probe_points=3,
        min_run_length=2,
    )
    rows_seen: list[float] = []
    strip_profiles: list[tuple[float, float, np.ndarray]] = []
    samples, _env = await run_continuous_scout(
        stage=stage,
        camera=cam,
        lasers=[laser],
        cfg=cfg,
        on_row=lambda _idx, _total, y, _z, _rs: rows_seen.append(y),
        strip_profiles_out=strip_profiles,
    )
    assert stage.x.speed == 30000.0
    assert stage.y.speed == 25000.0
    assert stage.z.speed == 15000.0
    assert 23000.0 in rows_seen
    assert len(samples) > 0
    assert len(strip_profiles) == len(samples)
    out = write_overview_omezarr(samples, cfg=cfg, target=tmp_path / "ov", strip_profiles=strip_profiles)
    assert (out / "zarr.json").is_file()


@pytest.mark.asyncio
async def test_run_continuous_scout_empty_detection_returns_none() -> None:
    cam = _FakeCamera()
    stage = _FakeStage(cam)
    laser = _FakeLaser()
    cfg = ScoutConfig(
        x_range_um=(20000.0, 130000.0),
        y_range_um=(20000.0, 26000.0),
        y_step_um=3000.0,
        z_positions_um=(16000.0,),
        edge_follow=True,
        snr_threshold=9999.0,
        min_delta=9999.0,
    )
    samples, env = await run_continuous_scout(stage=stage, camera=cam, lasers=[laser], cfg=cfg)
    assert len(samples) > 0
    assert env is None


def test_write_overview_omezarr_preserves_multi_z_planes_and_uint16(tmp_path: Path) -> None:
    cfg = ScoutConfig(
        x_range_um=(0.0, 1000.0),
        y_range_um=(0.0, 1000.0),
        y_step_um=500.0,
        y_fov_um=500.0,
        x_step_um=200.0,
        z_positions_um=(10000.0, 11000.0),
    )
    prof_z0 = np.full(16, 400, dtype=np.uint16)
    prof_z1 = np.full(16, 1200, dtype=np.uint16)
    out = write_overview_omezarr(
        [],
        cfg=cfg,
        target=tmp_path / "multi_z",
        strip_profiles=[(300.0, 200.0, 10000.0, prof_z0), (500.0, 700.0, 11000.0, prof_z1)],
    )
    arr = np.asarray(
        ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(out / "0")}}).result().read().result()
    )
    assert arr.dtype == np.uint16
    assert arr.shape[0] == 1
    assert arr.shape[1] == 2
    assert int(arr[0, 0].max()) == 400
    assert int(arr[0, 1].max()) == 1200


@pytest.mark.asyncio
async def test_run_continuous_scout_cancel_halts_x_mid_row_and_projects_sheet_axis() -> None:
    cam = _FakeCamera()
    stage = _FakeStage(cam)
    laser = _FakeLaser()
    halted: list[float] = []
    cancel_event = asyncio.Event()

    async def _slow_move_abs(pos: float, *, wait: bool = True) -> None:
        del wait
        # Simulate a slow X sweep across the 80 mm row and fire cancel_event mid-row once active
        if abs(pos - stage.x.pos) > 50000.0:
            stage.x.pos = float(stage.x.pos + 5000.0)
            await cam.preview_frames.emit(np.full((12, 20), 500, dtype=np.uint16))
            await asyncio.sleep(0.02)
            cancel_event.set()
            await asyncio.sleep(5.0)
        stage.x.pos = float(pos)

    async def _halt() -> None:
        halted.append(stage.x.pos)

    stage.x.move_abs = _slow_move_abs  # type: ignore[method-assign]
    stage.x.halt = _halt  # type: ignore[attr-defined]

    strip_profiles: list[tuple[float, float, float, np.ndarray]] = []
    cfg = ScoutConfig(
        x_range_um=(20000.0, 100000.0),
        y_range_um=(20000.0, 24000.0),
        y_step_um=4000.0,
        z_positions_um=(16000.0,),
        z_probe_points=0,
        sheet_axis="x",
    )
    t0 = asyncio.get_running_loop().time()
    await run_continuous_scout(
        stage=stage,
        camera=cam,
        lasers=[laser],
        cfg=cfg,
        cancel_event=cancel_event,
        strip_profiles_out=strip_profiles,
    )
    elapsed = asyncio.get_running_loop().time() - t0
    assert elapsed < 1.0, "cancel_event must halt mid-row instead of waiting 5s for move_abs"
    assert len(halted) == 1
    assert len(strip_profiles) >= 1
    assert strip_profiles[0][3].shape == (12,)
