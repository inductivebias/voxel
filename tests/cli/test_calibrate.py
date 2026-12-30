import io
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from vxl_records.tform import RESAMPLE_RECORD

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


def _make_run(
    run_dir: Path,
    smooth_target: Callable[..., np.ndarray],
    write_strip: Callable[..., None],
    *,
    record_positions: bool = True,
) -> Path:
    """Write a run of the five calibration strips of one target, as a free-run instrument leaves it."""
    target = smooth_target(np.random.default_rng(seed=17), tuple(size + 32 for size in _SHAPE))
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
        write_strip(
            run_dir / "volumes" / f"{index:06d}" / "single",
            {"cam_a": ("green", frames, (8, 16))},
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
def calibration_run(
    tmp_path_factory: pytest.TempPathFactory, smooth_target: Callable[..., np.ndarray], write_strip: Callable[..., None]
) -> Path:
    return _make_run(tmp_path_factory.mktemp("calibration") / "run", smooth_target, write_strip)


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
    assert np.array(camera["stage_to_camera"]) @ np.array(camera["camera_to_stage"]) == pytest.approx(np.eye(3))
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
    assert report.count("data:image/png") == 5, "a picture of every strip"


def test_calibrate_run_without_reported_positions_uses_the_commanded_ones_and_says_so(
    tmp_path: Path, smooth_target: Callable[..., np.ndarray], write_strip: Callable[..., None]
) -> None:
    run_dir = _make_run(tmp_path / "run", smooth_target, write_strip, record_positions=False)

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
