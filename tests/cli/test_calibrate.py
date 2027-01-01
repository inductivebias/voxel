import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from ome_zarr_writer import Dtype, ScaleLevel, UIVec3D, UVec3D, WriterConfig
from ome_zarr_writer.array.ts import TSArrayWriter
from vxl_records.tform import ACQUISITION_RECORD, RESAMPLE_RECORD

from vxl.cli.calibrate import CalibrationError, calibrate_run
from vxl.cli.main import run
from vxl.instrument.stage_camera import STRIP_LABELS

_SHAPE = (40, 64, 64)
_SHIFT_UM = 8.0
# One stored voxel in stage um along (x, y, z): frames step +x, rows -y, columns +z. A stored pixel is 2 x 2
# sensor pixels, so the sensor's pixels are half that.
_VOXEL_UM = np.array([2.0, -1.0, 1.0])
_CAMERA_TO_STAGE = [[2.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 0.5]]
_ORIGIN_UM = {"x": 5000.0, "y": 300.0, "z": 40.0}
# The stage came back from the shifts 1 um off in Y, and reported it.
_REPEAT_OFF_UM = {"y": 1.0}
_REGISTRATION = {"coarse_size": 32, "block_shape": (16, 32, 32)}


def _target(rng: np.random.Generator) -> np.ndarray:
    """A smooth random sample, 16 voxels larger than a strip each way."""
    shape = tuple(size + 32 for size in _SHAPE)
    spectrum = np.fft.rfftn(rng.normal(size=shape))
    for axis, size in enumerate(shape):
        frequency = np.fft.rfftfreq(size) if axis == 2 else np.fft.fftfreq(size)
        spectrum *= np.exp(-2.0 * (np.pi * 2.0 * frequency) ** 2).reshape([-1 if i == axis else 1 for i in range(3)])
    field = np.fft.irfftn(spectrum, s=shape, axes=range(3))
    return (1000 + 800 * field / np.abs(field).max()).astype(np.uint16)


def _write_strip(folder: Path, frames: np.ndarray, *, start_x: float, reported: dict[str, float] | None) -> None:
    """Write a pass whose camera ran from before the stage reached the scan window until after it left."""
    folder.mkdir(parents=True)
    window = frames.shape[0]
    # Six frames while the stage sped up and four while it slowed, none evenly spaced.
    positions = np.concatenate(
        [
            start_x - np.array([30.0, 30.0, 29.0, 22.0, 12.0, 4.0]),
            start_x + 2.0 * np.arange(window),
            start_x + 2.0 * window + np.array([0.0, 1.5, 2.0, 2.0]),
        ]
    )
    frames = np.concatenate([np.repeat(frames[:1], 6, axis=0), frames, np.repeat(frames[-1:], 4, axis=0)])
    store = folder / "green.ome.zarr"
    WriterConfig(
        volume_shape=UIVec3D(z=frames.shape[0], y=frames.shape[1], x=frames.shape[2]),
        voxel_size=UVec3D(z=2.0, y=1.0, x=1.0),
        dtype=Dtype.UINT16,
        max_level=ScaleLevel.L0,
    ).dataset.write_metadata(store)
    array = TSArrayWriter()
    array.open(store / "0")
    try:
        array.write_slice(0, 0, frames)
    finally:
        array.close()
    record = {
        "camera": {"id": "cam_a", "serial": "S1", "model": None, "sensor_shape_yx": [512, 512]},
        "steps": [
            {"kind": "sensor_region", "offset_yx": [8, 16], "shape_yx": [128, 128]},
            {"kind": "camera_binning", "factor_yx": [2, 2]},
            {"kind": "software_binning", "factor_yx": [1, 1]},
        ],
    }
    (store / ACQUISITION_RECORD).parent.mkdir(parents=True)
    (store / ACQUISITION_RECORD).write_text(json.dumps(record), encoding="utf-8")
    scan = {
        "mode": "free_run",
        "line_scan": {"axis": "x", "start": start_x, "end": start_x + 2.0 * window},
        "free_run": {
            "events_file": "scan_events.npz",
            "plane_spacing_um": 2.0,
            "dwell_time_ms": 10.0,
            "stage_speed_um_s": 200.0,
            "scan_axis": "x",
            "scan_direction": 1,
            "cameras": {"cam_a": {"channel": "green", "frames_delivered": frames.shape[0]}},
        },
    }
    if reported is not None:
        scan["stage_position_um"] = reported
    (folder / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    # A frame every 10 ms, exposed for 2 ms; inside the window the stage crosses 2 um in that time.
    starts = 0.01 * np.arange(frames.shape[0])
    np.savez(
        folder / "scan_events.npz",
        ttl_s=starts,
        virtual_ttl_s=starts,
        encoder_t_s=starts + 0.001,
        encoder_um=positions,
        **{
            "cam_a/frame_start_s": starts,
            "cam_a/frame_end_s": starts + 0.002,
            "cam_a/frame_number": np.arange(len(starts)),
        },
    )


def _make_run(run_dir: Path, *, record_positions: bool = True) -> Path:
    """Write a run of the five calibration strips of one target, as a free-run instrument leaves it."""
    target = _target(np.random.default_rng(seed=17))
    # In the order of STRIP_LABELS.
    shifts: list[dict[str, float]] = [{}, {"y": _SHIFT_UM}, {"z": _SHIFT_UM}, {"x": _SHIFT_UM}, {}]
    volumes = []
    for index, shift in enumerate(shifts, start=1):
        commanded = {axis: _ORIGIN_UM[axis] + shift.get(axis, 0.0) for axis in "xyz"}
        actual = {**commanded, **({a: commanded[a] + off for a, off in _REPEAT_OFF_UM.items()} if index == 5 else {})}
        # The strip shows the target from where the stage really was.
        corner = 16 + np.rint(
            [(actual[axis] - _ORIGIN_UM[axis]) / um for axis, um in zip("xyz", _VOXEL_UM, strict=True)]
        ).astype(int)
        frames = target[tuple(slice(c, c + size) for c, size in zip(corner, _SHAPE, strict=True))]
        _write_strip(
            run_dir / "volumes" / f"{index:06d}" / "single",
            frames,
            start_x=actual["x"],
            reported={**actual, "x": actual["x"] - 50.0} if record_positions else None,
        )
        volumes.append(
            {
                "task": "stage-camera-1",
                "profile": "single",
                "x": commanded["x"],
                "y": commanded["y"],
                "z_start": commanded["z"],
                "datasets": {"green": {"image_id": f"img-20261230-15301{index}-0123456789ab"}},
            }
        )
    manifest = {
        "instrument": "scope",
        "created_at": "2026-12-30T15:30:12+00:00",
        "tracker": {"acquisition_id": "acq-20261230-153012-0123456789ab"},
        "state_snapshot": {
            "plan": [{"id": "stage-camera-1", "kind": "stage_camera_calibration"}],
            "output": {"sheet_angle_deg": 45.0},
        },
        "hardware_snapshot": {"stage": {"x": "x_axis", "y": "y_axis", "z": "z_axis"}},
        "volumes": volumes,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir


@pytest.fixture(scope="module")
def calibration_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_run(tmp_path_factory.mktemp("calibration") / "run")


def test_calibrate_stage_command_writes_the_matrices_and_report_named_by_when_the_run_was_acquired(
    calibration_run: Path, tmp_path: Path
) -> None:
    stdout, stderr = io.StringIO(), io.StringIO()

    code = run(
        [
            "calibrate-stage",
            str(calibration_run),
            "-o",
            str(tmp_path),
            "--coarse-size",
            "32",
            "--block",
            "16",
            "32",
            "32",
        ],
        stdout=stdout,
        stderr=stderr,
    )

    assert (code, stderr.getvalue()) == (0, "")
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "stage-camera-20261230-153012.html",
        "stage-camera-20261230-153012.json",
    ]
    record = json.loads((tmp_path / "stage-camera-20261230-153012.json").read_text())
    assert (record["kind"], record["calibration_id"]) == ("stage_camera_calibration", "stage-camera-20261230-153012")
    assert (record["instrument"], record["task"]) == ("scope", "stage-camera-1")
    assert record["acquisition_id"] == "acq-20261230-153012-0123456789ab"
    assert record["warnings"] == []
    assert [volume["label"] for volume in record["volumes"]] == list(STRIP_LABELS)
    camera = record["cameras"]["cam_a"]
    assert camera["stored_binning_yx"] == [2, 2]
    assert np.array(camera["camera_to_stage"]) == pytest.approx(np.array(_CAMERA_TO_STAGE), abs=0.005), (
        "um per frame and per sensor pixel, from the reported positions"
    )
    assert np.array(camera["sensor_to_stage"]).shape == (3, 2)
    assert np.array(camera["sensor_to_stage"]) == pytest.approx(np.array(_CAMERA_TO_STAGE)[:, 1:3], abs=0.005)
    assert np.array(camera["camera_to_stage"])[:, 0] == pytest.approx([2.0, 0.0, 0.0], abs=1e-9), (
        "frame axis pinned identically to the encoder line"
    )
    assert np.array(camera["stage_to_camera"]) @ np.array(camera["camera_to_stage"]) == pytest.approx(np.eye(3))
    assert camera["timing_model"]["line_time_s"] == 0.0
    assert camera["timing_model"]["line_time_source"] == "default_zero"
    assert camera["timing_model"]["rolling_shutter_compensated"] is False
    assert camera["frame_step_check"]["encoder_um"] == pytest.approx(2.0)
    assert camera["frame_step_check"]["image_implied_um"] == pytest.approx(2.0, abs=0.02)
    assert camera["uncertainty"] is not None
    assert np.array(camera["uncertainty"]["sensor_to_stage_se"]).shape == (3, 2)
    assert all("block_shifts" in pair for pair in camera["pairs"])
    assert camera["geometry"]["sensor_pixel_um"] == pytest.approx({"row": 0.5, "column": 0.5}, abs=0.005)
    assert camera["nominal"] == {
        "encoder_frame_pitch_um": pytest.approx(2.0),
        "sensor_pixel_um": {"row": 0.5, "column": 0.5},
        "sheet_angle_deg": 45.0,
    }
    assert [(strip["first_frame"], strip["frames"]) for strip in camera["strips"]] == [(6, 40)] * 5, (
        "only the frames taken inside the scan window"
    )
    assert camera["strips"][3]["start_um"] == pytest.approx([5008.0, 300.0, 40.0]), "X from the encoder at that frame"
    assert len(camera["pairs"]) == 10
    assert camera["residual_max_um"] < 0.1
    assert camera["repeat_um"] == pytest.approx([0.0, 0.0, 0.0], abs=0.1), "the reported positions explain the repeat"
    assert "cam_a: 2.00" in stdout.getvalue()
    report = (tmp_path / "stage-camera-20261230-153012.html").read_text()
    assert "origin → origin_repeat" in report
    assert "pinned to encoder" in report
    assert "Timing:" in report
    assert report.count("data:image/png") == 5 + 6 + 10 * 6, (
        "a picture of every strip, all-strips expected/calculated composites, and every pair overlaid along three axes"
    )


def test_calibrate_run_without_reported_positions_uses_the_commanded_ones_and_says_so(tmp_path: Path) -> None:
    run_dir = _make_run(tmp_path / "run", record_positions=False)

    files = calibrate_run(run_dir, **_REGISTRATION)

    assert files.record == run_dir / "stage_camera" / "stage-camera-20261230-153012.json"
    record = json.loads(files.record.read_text())
    assert len(record["warnings"]) == 5
    assert "volume 000001: scan.json holds no reported stage position" in record["warnings"][0]
    assert record["volumes"][4]["reported_um"] is None
    repeat = record["cameras"]["cam_a"]["repeat_um"]
    assert repeat[1] == pytest.approx(1.0, abs=0.3), "the image saw the 1 um the commanded position does not hold"


def test_calibrate_stage_command_strip_whose_acquired_frames_were_resampled_is_refused(
    calibration_run: Path, tmp_path: Path
) -> None:
    run_dir = shutil.copytree(calibration_run, tmp_path / "run")
    resampled = run_dir / "volumes" / "000003" / "single" / "green.ome.zarr" / RESAMPLE_RECORD
    resampled.write_text("{}", encoding="utf-8")
    stderr = io.StringIO()

    code = run(["calibrate-stage", str(run_dir)], stdout=io.StringIO(), stderr=stderr)

    assert code == 1
    assert "the acquired frames were not kept" in stderr.getvalue()
    assert not (run_dir / "stage_camera").exists()


def test_calibrate_run_file_of_another_task_of_the_run_is_not_replaced(calibration_run: Path, tmp_path: Path) -> None:
    earlier = tmp_path / "stage-camera-20261230-153012.json"
    earlier.write_text(json.dumps({"task": "stage-camera-0"}), encoding="utf-8")

    with pytest.raises(CalibrationError, match="another task's calibration"):
        calibrate_run(calibration_run, output=tmp_path, **_REGISTRATION)

    assert json.loads(earlier.read_text()) == {"task": "stage-camera-0"}


def test_calibrate_stage_dual_camera_run_records_and_reports_inter_camera_offset(tmp_path: Path) -> None:
    """A 2-camera calibration run computes inter-camera offset, prints it, and renders the report section."""
    run_dir = tmp_path / "dual-run"
    target = _target(np.random.default_rng(seed=29))
    # Camera B sees the target shifted by (+4 um X, -3 um Y, +2 um Z) in stage space (2, 3, 2 stored voxels).
    cam_b_offset_um = np.array([4.0, -3.0, 2.0])
    cam_b_voxel_shift = np.rint(cam_b_offset_um / _VOXEL_UM).astype(int)  # [2, 3, 2]
    shifts: list[dict[str, float]] = [{}, {"y": _SHIFT_UM}, {"z": _SHIFT_UM}, {"x": _SHIFT_UM}, {}]
    volumes = []
    for index, shift in enumerate(shifts, start=1):
        actual = {axis: _ORIGIN_UM[axis] + shift.get(axis, 0.0) for axis in "xyz"}
        corner_a = 16 + np.rint(
            [(actual[axis] - _ORIGIN_UM[axis]) / um for axis, um in zip("xyz", _VOXEL_UM, strict=True)]
        ).astype(int)
        corner_b = corner_a + cam_b_voxel_shift
        frames_a = target[tuple(slice(c, c + size) for c, size in zip(corner_a, _SHAPE, strict=True))]
        frames_b = target[tuple(slice(c, c + size) for c, size in zip(corner_b, _SHAPE, strict=True))]

        folder = run_dir / "volumes" / f"{index:06d}" / "dual"
        folder.mkdir(parents=True)
        for ch, cam_id, frames in (("green", "cam_a", frames_a), ("red", "cam_b", frames_b)):
            store = folder / f"{ch}.ome.zarr"
            WriterConfig(
                volume_shape=UIVec3D(z=frames.shape[0], y=frames.shape[1], x=frames.shape[2]),
                voxel_size=UVec3D(z=2.0, y=1.0, x=1.0),
                dtype=Dtype.UINT16,
                max_level=ScaleLevel.L0,
            ).dataset.write_metadata(store)
            array = TSArrayWriter()
            array.open(store / "0")
            try:
                array.write_slice(0, 0, frames)
            finally:
                array.close()
            acq_rec = {
                "camera": {"id": cam_id, "serial": cam_id, "model": None, "sensor_shape_yx": [512, 512]},
                "steps": [
                    {"kind": "sensor_region", "offset_yx": [8, 16], "shape_yx": [128, 128]},
                    {"kind": "camera_binning", "factor_yx": [2, 2]},
                ],
            }
            (store / ACQUISITION_RECORD).parent.mkdir(parents=True)
            (store / ACQUISITION_RECORD).write_text(json.dumps(acq_rec), encoding="utf-8")

        n_frames = _SHAPE[0]
        starts = np.arange(n_frames, dtype=np.float64) * 0.01
        positions = actual["x"] + 2.0 * np.arange(n_frames, dtype=np.float64)
        np.savez(
            folder / "scan_events.npz",
            ttl_s=starts,
            virtual_ttl_s=starts,
            encoder_t_s=starts + 0.001,
            encoder_um=positions,
            **{
                "cam_a/frame_start_s": starts,
                "cam_a/frame_end_s": starts + 0.002,
                "cam_a/frame_number": np.arange(n_frames),
                "cam_b/frame_start_s": starts,
                "cam_b/frame_end_s": starts + 0.002,
                "cam_b/frame_number": np.arange(n_frames),
            },
        )
        scan = {
            "mode": "free_run",
            "stage_position_um": actual,
            "line_scan": {
                "axis": "x",
                "start": actual["x"],
                "end": actual["x"] + 2.0 * n_frames,
                "spacing": 2.0,
            },
            "free_run": {
                "events_file": "scan_events.npz",
                "scan_axis": "x",
                "scan_direction": 1,
                "stage_speed_um_s": 200.0,
                "dwell_time_ms": 10.0,
                "plane_spacing_um": 2.0,
                "cameras": {
                    "cam_a": {"channel": "green", "frames_delivered": n_frames},
                    "cam_b": {"channel": "red", "frames_delivered": n_frames},
                },
            },
        }
        (folder / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
        volumes.append(
            {
                "task": "stage-camera-dual",
                "profile": "dual",
                "x": actual["x"],
                "y": actual["y"],
                "z_start": actual["z"],
                "datasets": {
                    "green": {"image_id": f"img-a-{index}"},
                    "red": {"image_id": f"img-b-{index}"},
                },
            }
        )

    manifest = {
        "instrument": "scope",
        "created_at": "2026-12-31T18:00:00+00:00",
        "state_snapshot": {
            "plan": [{"id": "stage-camera-dual", "kind": "stage_camera_calibration"}],
            "output": {"sheet_angle_deg": 45.0},
        },
        "hardware_snapshot": {"stage": {"x": "x_axis", "y": "y_axis", "z": "z_axis"}},
        "volumes": volumes,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    stdout, stderr = io.StringIO(), io.StringIO()
    code = run(
        [
            "calibrate-stage",
            str(run_dir),
            "-o",
            str(tmp_path / "out"),
            "--coarse-size",
            "32",
            "--block",
            "16",
            "32",
            "32",
        ],
        stdout=stdout,
        stderr=stderr,
    )

    assert (code, stderr.getvalue()) == (0, "")
    record = json.loads((tmp_path / "out" / "stage-camera-20261231-180000.json").read_text())
    offsets = record["camera_offsets"]
    assert len(offsets) == 1
    pair = offsets[0]
    assert (pair["reference"], pair["camera"]) == ("cam_a", "cam_b")
    assert pair["strips_used"] == 5
    assert np.array(pair["offset_center_um"]) == pytest.approx(cam_b_offset_um, abs=0.2)
    assert np.array(pair["offset_origin_um"]) == pytest.approx(cam_b_offset_um, abs=0.2)
    assert float(np.max(pair["offset_scatter_um"])) < 0.2
    assert "cam_b vs cam_a: center offset" in stdout.getvalue()


def test_calibrate_run_solves_ttl_triggered_strips_without_events_npz(tmp_path: Path) -> None:
    """TTL-triggered passes (recorded encoder positions in scan.json, no scan_events.npz) calibrate cleanly."""
    run_dir = tmp_path / "triggered-run"
    target = _target(np.random.default_rng(seed=23))
    shifts: list[dict[str, float]] = [{}, {"y": _SHIFT_UM}, {"z": _SHIFT_UM}, {"x": _SHIFT_UM}, {}]
    volumes = []
    for index, shift in enumerate(shifts, start=1):
        actual = {axis: _ORIGIN_UM[axis] + shift.get(axis, 0.0) for axis in "xyz"}
        corner = 16 + np.rint(
            [(actual[axis] - _ORIGIN_UM[axis]) / um for axis, um in zip("xyz", _VOXEL_UM, strict=True)]
        ).astype(int)
        frames = target[tuple(slice(c, c + size) for c, size in zip(corner, _SHAPE, strict=True))]
        folder = run_dir / "volumes" / f"{index:06d}" / "single"
        folder.mkdir(parents=True)
        store = folder / "green.ome.zarr"
        WriterConfig(
            volume_shape=UIVec3D(z=frames.shape[0], y=frames.shape[1], x=frames.shape[2]),
            voxel_size=UVec3D(z=2.0, y=1.0, x=1.0),
            dtype=Dtype.UINT16,
            max_level=ScaleLevel.L0,
        ).dataset.write_metadata(store)
        array = TSArrayWriter()
        array.open(store / "0")
        try:
            array.write_slice(0, 0, frames)
        finally:
            array.close()
        acq_rec = {
            "camera": {"id": "cam_a", "serial": "S1", "model": "Kinetix", "sensor_shape_yx": [512, 512]},
            "steps": [
                {"kind": "sensor_region", "offset_yx": [8, 16], "shape_yx": [128, 128]},
                {"kind": "camera_binning", "factor_yx": [2, 2]},
                {"kind": "software_binning", "factor_yx": [1, 1]},
            ],
        }
        (store / ACQUISITION_RECORD).parent.mkdir(parents=True)
        (store / ACQUISITION_RECORD).write_text(json.dumps(acq_rec), encoding="utf-8")
        n_frames = frames.shape[0]
        scan = {
            "stage_position_um": actual,
            "line_scan": {
                "axis": "x",
                "mode": "triggered",
                "start": actual["x"],
                "end": actual["x"] + 2.0 * n_frames,
                "spacing": 2.0,
            },
            "plan": {"z_start": actual["x"], "z_step": 2.0, "speed": 200.0},
            "recorded": {
                "frames": {
                    "cam_a": [
                        {"frame": k, "sample": k * 100, "time_s": k * 0.01, "position": actual["x"] + 2.0 * k}
                        for k in range(n_frames)
                    ]
                }
            },
        }
        (folder / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
        volumes.append(
            {
                "task": "stage-camera-ttl",
                "profile": "single",
                "x": actual["x"],
                "y": actual["y"],
                "z_start": actual["z"],
                "datasets": {"green": {"image_id": f"img-20261231-17300{index}-0123456789ab"}},
            }
        )
    manifest = {
        "instrument": "scope",
        "created_at": "2026-12-31T17:30:00+00:00",
        "state_snapshot": {
            "plan": [{"id": "stage-camera-ttl", "kind": "stage_camera_calibration"}],
            "output": {"sheet_angle_deg": 45.0},
        },
        "hardware_snapshot": {"stage": {"x": "x_axis", "y": "y_axis", "z": "z_axis"}},
        "volumes": volumes,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    files = calibrate_run(run_dir, **_REGISTRATION)
    record = json.loads(files.record.read_text())
    assert record["scan"]["mode"] == "triggered"
    assert record["scan"]["stage_speed_um_s"] == pytest.approx(200.0)
    cam = record["cameras"]["cam_a"]
    assert np.array(cam["camera_to_stage"]) == pytest.approx(np.array(_CAMERA_TO_STAGE), abs=0.005)
    assert np.array(cam["sensor_to_stage"]) == pytest.approx(np.array(_CAMERA_TO_STAGE)[:, 1:3], abs=0.005)
    assert cam["residual_max_um"] < 0.1
