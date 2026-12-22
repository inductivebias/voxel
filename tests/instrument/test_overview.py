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
    scale = meta["attributes"]["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["transformations"][0]["scale"]
    assert scale[2:] == [10.0, 10.0]
    ds = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(zarr_dir / "0")}}).result()
    arr = np.asarray(ds.read().result())[0, 0]
    # y_positions=(500, 1000, 1500) with y_fov_um=624 -> y_lo=188..y_hi=1812 -> 163 rows;
    # gaps don't exist here because 500 < 624, so test a sparse strip with y_step=2000 > 624:
    assert ds.shape[0] == 1 and ds.shape[1] == 1 and ds.shape[3] == 100
    nz = arr[arr > 0]
    assert nz.size > 0
    assert int(nz.min()) >= 180 and int(nz.max()) <= 200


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
    arr = np.asarray(ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(out["ch0"] / "0")}}).result().read().result())[0, 0]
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
