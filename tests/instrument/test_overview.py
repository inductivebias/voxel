"""Tests for standalone continuous 2D overview acquisition (`run_overview_pass`)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorstore as ts

from vxl.instrument.overview import OverviewConfig, run_overview_pass


class _FakeAxis:
    def __init__(self, initial: float = 0.0) -> None:
        self.pos = initial
        self.speed = 1000.0
        self.acceleration = 1000.0
        self.ramptime_ms = 0.0
        self.moves: list[float] = []

    async def get_position(self) -> float:
        return self.pos

    async def get_lower_limit(self) -> float:
        return 0.0

    async def get_upper_limit(self) -> float:
        return 200_000.0

    async def move_abs(self, target: float, *, wait: bool = True) -> None:
        del wait
        self.moves.append(target)
        self.pos = target


class _FakeLaser:
    def __init__(self) -> None:
        self.enables = 0
        self.disables = 0

    async def enable_laser_output(self) -> None:
        self.enables += 1

    async def disable_laser_output(self) -> None:
        self.disables += 1


class _FakeCamera:
    def __init__(self) -> None:
        self._callbacks: list = []
        self.previews_started = 0
        self.previews_stopped = 0

    async def start_preview(self, _mode: object) -> None:
        self.previews_started += 1

    async def stop_preview(self) -> None:
        self.previews_stopped += 1

    def subscribe(self, _topic: str, cb):
        self._callbacks.append(cb)
        return lambda: self._callbacks.remove(cb)

    async def emit(self, arr: np.ndarray) -> None:
        for cb in list(self._callbacks):
            await cb(arr)


async def test_run_overview_pass_keeps_lasers_on_and_writes_10um_zarr(tmp_path: Path) -> None:
    x_axis = _FakeAxis(1000.0)
    y_axis = _FakeAxis(500.0)
    z_axis = _FakeAxis(16000.0)
    cam = _FakeCamera()
    laser = _FakeLaser()

    orig_move = x_axis.move_abs

    async def _sweep_with_frames(target: float, *, wait: bool = True) -> None:
        start = x_axis.pos
        if abs(target - start) > 10.0:
            for frac, val in ((0.1, 180), (0.5, 190), (0.9, 200)):
                x_axis.pos = start + frac * (target - start)
                await cam.emit(np.full((64, 128), val, dtype=np.uint8))
        await orig_move(target, wait=wait)

    x_axis.move_abs = _sweep_with_frames  # type: ignore[method-assign]

    stage = SimpleNamespace(x=x_axis, y=y_axis, z=z_axis)
    cfg = OverviewConfig(
        x_range_um=(1000.0, 2000.0),
        y_positions_um=(500.0, 1000.0, 1500.0),
        y_step_um=500.0,
        z_um=16000.0,
        serpentine=True,
        pixel_um=10.0,
        sheet_angle_deg=62.0,
    )
    rows: list[int] = []
    out = await run_overview_pass(
        stage=stage,
        cameras={"ch0": cam},
        lasers=[laser],
        cfg=cfg,
        targets={"ch0": tmp_path / "ch0.overview.ome.zarr"},
        on_row=lambda idx, _tot, _y: rows.append(idx),
    )

    assert laser.enables == 1
    assert laser.disables == 1
    assert rows == [1, 2, 3]
    # Serpentine: row 1 1000->2000, row 2 stays at 2000->1000, row 3 stays at 1000->2000
    assert [m for m in x_axis.moves if m in (1000.0, 2000.0)] == [1000.0, 2000.0, 2000.0, 1000.0, 1000.0, 2000.0]

    zarr_dir = out["ch0"]
    meta = json.loads((zarr_dir / "zarr.json").read_text())
    assert "voxel_scout" not in meta["attributes"]
    scale = meta["attributes"]["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"][0][
        "transformations"
    ][0]["scale"]
    assert scale[2:] == [10.0, 10.0]
    ds = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(zarr_dir / "0")}}).result()
    arr = np.asarray(ds.read().result())[0, 0]
    # y_positions=(500, 1000, 1500) with y_fov_um=624 -> y_lo=188..y_hi=1812 -> 163 rows;
    # gaps don't exist here because 500 < 624, so test a sparse strip with y_step=2000 > 624:
    assert ds.shape[0] == 1
    assert ds.shape[1] == 1
    assert ds.shape[3] == 100
    nz = arr[arr > 0]
    assert nz.size > 0
    assert int(nz.min()) >= 180
    assert int(nz.max()) <= 200


async def test_overview_leaves_zero_gaps_when_y_step_exceeds_fov(tmp_path: Path) -> None:
    x_axis = _FakeAxis(1000.0)
    y_axis = _FakeAxis(1000.0)
    z_axis = _FakeAxis(16000.0)
    cam = _FakeCamera()
    laser = _FakeLaser()
    orig_move = x_axis.move_abs

    async def _sweep(target: float, *, wait: bool = True) -> None:
        start = x_axis.pos
        if abs(target - start) > 10.0:
            x_axis.pos = 0.5 * (start + target)
            await cam.emit(np.full((64, 128), 150, dtype=np.uint8))
        await orig_move(target, wait=wait)

    x_axis.move_abs = _sweep  # type: ignore[method-assign]
    cfg = OverviewConfig(
        x_range_um=(1000.0, 2000.0),
        y_positions_um=(1000.0, 3000.0),
        y_step_um=2000.0,
        z_um=16000.0,
        pixel_x_um=20.0,
        pixel_y_um=10.0,
        y_fov_um=600.0,
        sheet_angle_deg=62.0,
    )
    out = await run_overview_pass(
        stage=SimpleNamespace(x=x_axis, y=y_axis, z=z_axis),
        cameras={"ch0": cam},
        lasers=[laser],
        cfg=cfg,
        targets={"ch0": tmp_path / "sparse.overview.ome.zarr"},
    )
    arr = np.asarray(
        ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(out["ch0"] / "0")}})
        .result()
        .read()
        .result()
    )[0, 0]
    # y_lo=700, y_hi=3300 -> 260 rows; x_lo=1000, x_hi=2000 at 20um -> 50 cols; middle rows 65..195 must be 0
    assert arr.shape == (260, 50)
    assert np.all(arr[65:195, :] == 0)
    assert np.any(arr[10:50, :] == 150)
    assert np.all((arr[10:50, :] == 0) | (arr[10:50, :] == 150))
    assert np.any(arr[210:250, :] == 150)
    assert np.all((arr[210:250, :] == 0) | (arr[210:250, :] == 150))


def test_overview_sheet_axis_mapping_y_vs_x() -> None:
    """Verify sheet_axis='y' maps cols->stage Y and rows->stage X*cos(theta), and 'x' swaps them."""
    from vxl.instrument.overview import CameraOverviewGeometry, _OverviewAccumulator  # noqa: PLC0415

    # Frame is (H=20 rows, W=60 cols) at 10 um/px -> 200 um x 600 um.
    frame = np.full((20, 60), 100, dtype=np.uint8)
    geom = CameraOverviewGeometry(pixel_size_um=(10.0, 10.0))

    acc_y = _OverviewAccumulator(
        x_lo=0.0,
        x_hi=1000.0,
        y_lo=0.0,
        y_hi=1000.0,
        y_fov_um=600.0,
        pixel_x_um=10.0,
        pixel_y_um=10.0,
        sheet_angle_deg=60.0,
        sheet_axis="y",
        geometry=geom,
    )
    acc_y.add_strip(500.0, [(500.0, frame)])
    out_y = acc_y.to_uint8()
    # Cols (60 px = 600 um) span stage Y; rows (20 px * cos(60°) = 100 um) span stage X.
    nz_y = np.where(np.any(out_y > 0, axis=1))[0]
    nz_x = np.where(np.any(out_y > 0, axis=0))[0]
    assert int(nz_y[-1] - nz_y[0] + 1) >= 58
    assert int(nz_x[-1] - nz_x[0] + 1) <= 12

    acc_x = _OverviewAccumulator(
        x_lo=0.0,
        x_hi=1000.0,
        y_lo=0.0,
        y_hi=1000.0,
        y_fov_um=200.0,
        pixel_x_um=10.0,
        pixel_y_um=10.0,
        sheet_angle_deg=60.0,
        sheet_axis="x",
        geometry=geom,
    )
    acc_x.add_strip(500.0, [(500.0, frame)])
    out_x = acc_x.to_uint8()
    # Rows (20 px = 200 um) span stage Y; cols (60 px * cos(60°) = 300 um) span stage X.
    nz_y2 = np.where(np.any(out_x > 0, axis=1))[0]
    nz_x2 = np.where(np.any(out_x > 0, axis=0))[0]
    assert int(nz_y2[-1] - nz_y2[0] + 1) <= 22
    assert int(nz_x2[-1] - nz_x2[0] + 1) >= 28


def test_overview_frame_area_scales_binned_frames() -> None:
    """Verify frame_area_um / (frame_w, frame_h) automatically accounts for gpu_bin_x."""
    from vxl.instrument.overview import CameraOverviewGeometry, _OverviewAccumulator  # noqa: PLC0415

    # Full ROI is 960 um wide x 300 um tall; gpu_bin_x=3 produces a (100, 320) frame instead of (100, 960).
    binned_frame = np.full((100, 320), 120, dtype=np.uint16)
    acc = _OverviewAccumulator(
        x_lo=0.0,
        x_hi=1000.0,
        y_lo=0.0,
        y_hi=1200.0,
        y_fov_um=960.0,
        pixel_x_um=10.0,
        pixel_y_um=10.0,
        sheet_angle_deg=62.0,
        sheet_axis="y",
        geometry=CameraOverviewGeometry(frame_area_um=(960.0, 300.0)),
    )
    acc.add_strip(600.0, [(500.0, binned_frame)])
    img, counts = acc.to_uint8_and_counts()
    nz_y = np.where(np.any(img > 0, axis=1))[0]
    assert int(nz_y[-1] - nz_y[0] + 1) >= 94
    assert np.all(img[counts > 0] == 120)
    assert float(counts.max()) > 0.0


def test_overview_rolling_shutter_compensation_shifts_with_velocity_sign() -> None:
    """Verify rolling-shutter compensation shifts row destinations along X in the direction of stage velocity."""
    from vxl.instrument.overview import CameraOverviewGeometry, _OverviewAccumulator  # noqa: PLC0415

    # Frame with sheet_angle_deg=90 (cos=0) so any X spread comes purely from rolling-shutter skew.
    # 100 rows x 10 cols, readout_time_s=0.01s, v=10000 um/s -> 100 um X skew (10 px at 10 um/px).
    frame = np.full((100, 10), 200, dtype=np.uint16)
    geom = CameraOverviewGeometry(pixel_size_um=(10.0, 10.0), readout_time_s=0.01)

    acc_off = _OverviewAccumulator(
        x_lo=0.0,
        x_hi=1000.0,
        y_lo=0.0,
        y_hi=200.0,
        y_fov_um=100.0,
        pixel_x_um=10.0,
        pixel_y_um=10.0,
        sheet_angle_deg=90.0,
        sheet_axis="y",
        compensate_rolling_shutter=False,
        geometry=geom,
    )
    acc_off.splat_batch(100.0, [(500.0, frame, 10_000.0)], sync=True)
    nz_off = np.where(np.any(acc_off.to_uint8() > 0, axis=0))[0]
    assert int(nz_off[-1] - nz_off[0] + 1) <= 2

    acc_on = _OverviewAccumulator(
        x_lo=0.0,
        x_hi=1000.0,
        y_lo=0.0,
        y_hi=200.0,
        y_fov_um=100.0,
        pixel_x_um=10.0,
        pixel_y_um=10.0,
        sheet_angle_deg=90.0,
        sheet_axis="y",
        compensate_rolling_shutter=True,
        geometry=geom,
    )
    # Mark only bottom row (r=99) bright on +X vs -X to confirm velocity sign flips X offset.
    bot_frame = np.zeros((100, 10), dtype=np.uint16)
    bot_frame[99, :] = 200
    acc_on.splat_batch(100.0, [(500.0, bot_frame, 10_000.0)], sync=True)
    x_pos = float(np.mean(np.where(acc_on.to_uint8() > 0)[1]))

    acc_rev = _OverviewAccumulator(
        x_lo=0.0,
        x_hi=1000.0,
        y_lo=0.0,
        y_hi=200.0,
        y_fov_um=100.0,
        pixel_x_um=10.0,
        pixel_y_um=10.0,
        sheet_angle_deg=90.0,
        sheet_axis="y",
        compensate_rolling_shutter=True,
        geometry=geom,
    )
    acc_rev.splat_batch(100.0, [(500.0, bot_frame, -10_000.0)], sync=True)
    x_neg = float(np.mean(np.where(acc_rev.to_uint8() > 0)[1]))

    # +X moves row 99 to ~550 um (col 55), -X moves row 99 to ~450 um (col 45).
    assert x_pos > 53.0
    assert x_neg < 47.0


async def test_run_daq_overview_pass_uses_hardware_encoder_and_uint16(tmp_path: Path) -> None:
    """Verify run_daq_overview_pass matches frames via Expose Out + DAQ encoder and preserves uint16 > 255."""
    from vxl.devices.camera.base import CaptureState, FrameNumbers  # noqa: PLC0415
    from vxl.devices.daq.recording import FreeRunRecording  # noqa: PLC0415
    from vxl.instrument.overview import CameraOverviewGeometry, run_daq_overview_pass  # noqa: PLC0415

    x_axis = _FakeAxis(1000.0)
    x_axis.get_continuous_scan_info = lambda: _coro(SimpleNamespace(edge_spacing=0.1))  # type: ignore[attr-defined]
    y_axis = _FakeAxis(500.0)
    z_axis = _FakeAxis(16000.0)
    laser = _FakeLaser()

    async def _coro(val):
        return val

    class _FakeDaqCam:
        def __init__(self) -> None:
            self._zarr_0: Path | None = None

        async def open_stack(self, *, storage, subpath, **_kw) -> None:
            zarr_0 = Path(storage) / subpath / "0"
            zarr_0.mkdir(parents=True, exist_ok=True)
            self._zarr_0 = zarr_0

        async def begin_batch(self, _n: int, _mode: object) -> None:
            assert self._zarr_0 is not None
            arr = np.full((1, 4, 20, 60), 1200, dtype=np.uint16)
            store = ts.open(
                {
                    "driver": "zarr3",
                    "kvstore": {"driver": "file", "path": str(self._zarr_0)},
                    "metadata": {
                        "shape": list(arr.shape),
                        "data_type": "uint16",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(arr.shape)}},
                    },
                    "create": True,
                    "delete_existing": True,
                }
            ).result()
            store[...].write(arr).result()

        async def stop_batch(self) -> None:
            pass

        async def capture_state(self):
            return CaptureState.DONE

        async def frame_numbers(self) -> FrameNumbers:
            return FrameNumbers(numbers=[1, 2, 3, 4], source="camera")

        async def close_stack(self) -> None:
            pass

    class _FakeRecorder:
        def __init__(self) -> None:
            self.armed = 0
            self.finished = 0

        async def arm_free_run(self, _req) -> None:
            self.armed += 1

        async def mark_motion(self) -> None:
            pass

        async def finish_free_run(self, _timeout: float) -> FreeRunRecording:
            self.finished += 1
            return FreeRunRecording(
                rate_hz=100_000.0,
                samples=100_000,
                motion_sample=0,
                exposure_s={"cam0": [0.2, 0.4, 0.6, 0.8]},
                edge_counts={"cam0": 4},
                ttl_s=None,
                virtual_ttl_s=[],
                encoder_t_s=[0.0, 0.5, 1.0],
                encoder_position=[1000.0, 1500.0, 2000.0],
                readback={},
            )

        async def abort(self) -> None:
            pass

    rec = _FakeRecorder()
    cam = _FakeDaqCam()
    from pathlib import PurePosixPath  # noqa: PLC0415

    cfg = OverviewConfig(
        x_range_um=(1000.0, 2000.0),
        y_positions_um=(500.0,),
        y_step_um=500.0,
        z_um=16000.0,
        pixel_x_um=10.0,
        pixel_y_um=10.0,
        y_fov_um=600.0,
        sheet_angle_deg=62.0,
        sheet_axis="y",
        camera_geometry={"ch0": CameraOverviewGeometry(frame_area_um=(600.0, 200.0), readout_time_s=0.002)},
    )
    out = await run_daq_overview_pass(
        stage=SimpleNamespace(x=x_axis, y=y_axis, z=z_axis),
        channels={"ch0": ("cam0", cam)},
        lasers=[laser],
        recorder=rec,
        storage=tmp_path,
        tmp_base_subpath=PurePosixPath("tmp"),
        tmp_base_dir=tmp_path / "tmp",
        cfg=cfg,
        targets={"ch0": tmp_path / "daq.overview.ome.zarr"},
        exposure_s_by_cam={"cam0": 0.001},
        magnification_by_cam={"cam0": 21.6667},
    )
    assert rec.armed == 1
    assert rec.finished == 1
    assert laser.enables == 1
    assert laser.disables == 1
    assert not (tmp_path / "tmp" / ".ov_tmp_0001").exists()
    arr = np.asarray(
        ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(out["ch0"] / "0")}})
        .result()
        .read()
        .result()
    )[0, 0]
    assert arr.dtype == np.uint16
    assert int(arr.max()) == 1200
    tdata = json.loads((tmp_path / "daq.overview.timing.json").read_text())
    assert tdata["source"] == "daq_free_run"
    assert tdata["rows"][0]["frame_x"] == [1200.0, 1400.0, 1600.0, 1800.0]


async def test_run_daq_overview_pass_arms_and_disarms_scan_window(tmp_path: Path) -> None:
    """Verify Zaber scan window lifecycle: prepare -> arm -> start -> disarm -> reset (forward and reverse)."""
    from pathlib import PurePosixPath  # noqa: PLC0415

    from vxl.devices.camera.base import CaptureState, FrameNumbers  # noqa: PLC0415
    from vxl.devices.daq.recording import FreeRunRecording  # noqa: PLC0415
    from vxl.instrument.overview import CameraOverviewGeometry, run_daq_overview_pass  # noqa: PLC0415

    events: list[tuple] = []

    class _HwScanAxis(_FakeAxis):
        async def get_continuous_scan_info(self):
            return SimpleNamespace(edge_spacing=0.1, window_available=True)

        async def prepare_continuous_scan(self, start: float, speed: float):
            events.append(("prepare", start, speed))
            return {"origin": self.pos, "encoder_position": self.pos}

        async def arm_scan_window(self, start: float, end: float) -> None:
            events.append(("arm", start, end))
            if start < end:
                assert self.pos < start
            else:
                assert self.pos > start

        async def start_continuous_scan(self, target: float) -> None:
            events.append(("start", target))
            self.pos = target

        async def continuous_scan_moving(self) -> bool:
            return False

        async def disarm_scan_window(self) -> None:
            events.append(("disarm",))

        async def reset_continuous_scan(self) -> None:
            events.append(("reset",))

    class _EmptyCam:
        async def open_stack(self, **_kw) -> None:
            pass

        async def begin_batch(self, _n: int, _mode: object) -> None:
            pass

        async def stop_batch(self) -> None:
            pass

        async def capture_state(self):
            return CaptureState.DONE

        async def frame_numbers(self) -> FrameNumbers:
            return FrameNumbers(numbers=[], source="camera")

        async def close_stack(self) -> None:
            pass

    class _EmptyRecorder:
        async def arm_free_run(self, _req) -> None:
            pass

        async def mark_motion(self) -> None:
            pass

        async def finish_free_run(self, _timeout: float) -> FreeRunRecording:
            return FreeRunRecording(
                rate_hz=100_000.0,
                samples=1000,
                motion_sample=0,
                exposure_s={"cam0": []},
                edge_counts={"cam0": 0},
                ttl_s=None,
                virtual_ttl_s=[],
                encoder_t_s=[0.0, 1.0],
                encoder_position=[1000.0, 2000.0],
                readback={},
            )

        async def abort(self) -> None:
            pass

    x_axis = _HwScanAxis(1000.0)
    cfg = OverviewConfig(
        x_range_um=(1000.0, 2000.0),
        y_positions_um=(500.0, 1000.0),
        y_step_um=500.0,
        z_um=16000.0,
        serpentine=True,
        pixel_x_um=10.0,
        pixel_y_um=10.0,
        y_fov_um=600.0,
        sheet_angle_deg=62.0,
        sheet_axis="y",
        camera_geometry={"ch0": CameraOverviewGeometry(frame_area_um=(600.0, 200.0), readout_time_s=0.002)},
    )
    await run_daq_overview_pass(
        stage=SimpleNamespace(x=x_axis, y=_FakeAxis(500.0), z=_FakeAxis(16000.0)),
        channels={"ch0": ("cam0", _EmptyCam())},
        lasers=[_FakeLaser()],
        recorder=_EmptyRecorder(),
        storage=tmp_path,
        tmp_base_subpath=PurePosixPath("tmp"),
        tmp_base_dir=tmp_path / "tmp",
        cfg=cfg,
        targets={"ch0": tmp_path / "win.overview.ome.zarr"},
        exposure_s_by_cam={"cam0": 0.001},
        magnification_by_cam={"cam0": 21.6667},
    )
    kinds = [e[0] for e in events]
    assert kinds == ["prepare", "arm", "start", "disarm", "reset", "prepare", "arm", "start", "disarm", "reset"]
    # Forward row (1000 -> 2000): pad = min(10, 50) = 10 -> (1010, 1990)
    assert events[1] == ("arm", 1010.0, 1990.0)
    # Reverse serpentine row (2000 -> 1000): pad = 10 -> (1990, 1010)
    assert events[6] == ("arm", 1990.0, 1010.0)


def test_live_overview_snapshot_discovered_and_removed(tmp_path: Path) -> None:
    """Verify live `.live.npy` + `.live.json` snapshots appear via discover_scouts and shadow the final Zarr."""
    from vxl.instrument.overview import _remove_live_overview_snapshot, _write_live_overview_snapshot  # noqa: PLC0415
    from vxl.web.scouts import discover_scouts, find_scout_live_npy  # noqa: PLC0415

    vol_dir = tmp_path / "20261222-160000" / "volumes" / "000001" / "daq_single"
    target = vol_dir / "bench_camera_2.overview.ome.zarr"
    img = np.full((64, 4096), 800, dtype=np.uint16)
    _write_live_overview_snapshot(
        img,
        target=target,
        x_lo=1000.0,
        y_lo=500.0,
        z_um=16000.0,
        z_step=600.0,
        pixel_x_um=1.0,
        pixel_y_um=1.0,
        row_idx=1,
        total=3,
    )
    runs = discover_scouts([tmp_path])
    assert len(runs) == 1
    assert runs[0].live is True
    assert runs[0].name == "20261222-160000/bench_camera_2.overview"
    assert runs[0].shape == [1, 1, 32, 2048]
    assert abs(runs[0].bounds.width - 4096.0) < 1e-6
    assert abs(runs[0].bounds.height - 64.0) < 1e-6
    npy = find_scout_live_npy([tmp_path], runs[0].id)
    assert npy is not None
    assert int(np.load(npy).max()) == 800

    _remove_live_overview_snapshot(target)
    assert discover_scouts([tmp_path]) == []


async def test_run_overview_pass_preserves_uint16(tmp_path: Path) -> None:
    x_axis = _FakeAxis(1000.0)
    y_axis = _FakeAxis(500.0)
    z_axis = _FakeAxis(16000.0)
    cam = _FakeCamera()
    laser = _FakeLaser()
    orig_move = x_axis.move_abs

    async def _sweep(target: float, *, wait: bool = True) -> None:
        start = x_axis.pos
        if abs(target - start) > 10.0:
            x_axis.pos = 0.5 * (start + target)
            await cam.emit(np.full((32, 64), 1234, dtype=np.uint16))
        await orig_move(target, wait=wait)

    x_axis.move_abs = _sweep  # type: ignore[method-assign]
    previews: list[np.ndarray] = []
    cfg = OverviewConfig(
        x_range_um=(1000.0, 2000.0),
        y_positions_um=(500.0,),
        y_step_um=500.0,
        z_um=16000.0,
        pixel_um=20.0,
        y_fov_um=600.0,
    )
    out = await run_overview_pass(
        stage=SimpleNamespace(x=x_axis, y=y_axis, z=z_axis),
        cameras={"ch0": cam},
        lasers=[laser],
        cfg=cfg,
        targets={"ch0": tmp_path / "u16.overview.ome.zarr"},
        on_preview=lambda _ch, img: previews.append(img),
    )
    arr = np.asarray(
        ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(out["ch0"] / "0")}})
        .result()
        .read()
        .result()
    )[0, 0]
    assert arr.dtype == np.uint16
    assert int(arr.max()) == 1234
    assert len(previews) == 1
    assert previews[0].dtype == np.uint16
