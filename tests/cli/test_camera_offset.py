import io
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from vxl.cli.camera_offset import calibrate_cameras_run
from vxl.cli.main import run

_SHAPE = (40, 64, 64)
# cam_a: frames step +x by 2 um, sensor rows -y and sensor columns +z by 0.5 um.
_CAM_A_TO_STAGE = [[2.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 0.5]]
_REGISTRATION = {"coarse_size": 32, "block_shape": (10, 16, 16), "max_blocks": 48}


def _make_run(run_dir: Path, smooth_target: Callable[..., np.ndarray], write_strip: Callable[..., None]) -> Path:
    """Write a run of one strip that two cameras saw in one pass.

    cam_b looks 2 frames, 3 stored rows and 5 stored columns further into the target than cam_a, with its
    columns reversed. cam_a's sensor region starts at row 8, column 16; cam_b's at the sensor's first pixel.
    """
    target = smooth_target(np.random.default_rng(seed=29), tuple(size + 32 for size in _SHAPE))
    frames, rows, columns = _SHAPE
    cam_a = target[16 : 16 + frames, 16 : 16 + rows, 16 : 16 + columns]
    cam_b = target[18 : 18 + frames, 19 : 19 + rows, 21 : 21 + columns][:, :, ::-1]
    position = {"x": 5000.0, "y": 300.0, "z": 40.0}
    write_strip(
        run_dir / "volumes" / "000001" / "dual",
        {"cam_a": ("green", cam_a, (8, 16)), "cam_b": ("red", cam_b, (0, 0))},
        start_x=position["x"],
        reported={**position, "x": position["x"] - 50.0},
    )
    manifest = {
        "id": "0f1e2d3c-0000-4000-8000-000000000001",
        "instrument": "scope",
        "created_at": "2026-12-30T16:00:00+00:00",
        "tracker": {"acquisition_id": "acq-20261230-160000-0123456789ab"},
        "state_snapshot": {"plan": [{"id": "camera-offset-1", "kind": "camera_offset_calibration"}]},
        "hardware_snapshot": {"stage": {"x": "x_axis", "y": "y_axis", "z": "z_axis"}},
        "volumes": [
            {
                "task": "camera-offset-1",
                "profile": "dual",
                "x": position["x"],
                "y": position["y"],
                "z_start": position["z"],
                "datasets": {"green": {"image_id": "img-a"}, "red": {"image_id": "img-b"}},
            }
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir


@pytest.fixture(scope="module")
def dual_camera_run(
    tmp_path_factory: pytest.TempPathFactory, smooth_target: Callable[..., np.ndarray], write_strip: Callable[..., None]
) -> Path:
    return _make_run(tmp_path_factory.mktemp("cameras") / "run", smooth_target, write_strip)


def test_calibrate_cameras_command_with_a_stage_calibration_writes_each_cameras_offset_in_stage_space(
    dual_camera_run: Path, tmp_path: Path
) -> None:
    stage = tmp_path / "stage-camera-20261230-153012.json"
    stage.write_text(
        json.dumps(
            {
                "calibration_id": "stage-camera-20261230-153012",
                "cameras": {"cam_a": {"camera_to_stage": _CAM_A_TO_STAGE}},
            }
        )
    )
    stdout, stderr = io.StringIO(), io.StringIO()

    code = run(
        [
            "calibrate-cameras", str(dual_camera_run), "-o", str(tmp_path / "out"), "--stage-calibration", str(stage),
            "--coarse-size", "32", "--block", "10", "16", "16", "--max-blocks", "48",
        ],
        stdout=stdout,
        stderr=stderr,
    )  # fmt: skip

    assert (code, stderr.getvalue()) == (0, "")
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "camera-offset-20261230-160000.html",
        "camera-offset-20261230-160000.json",
    ]
    record = json.loads((tmp_path / "out" / "camera-offset-20261230-160000.json").read_text())
    assert (record["kind"], record["reference_camera"]) == ("camera_offset_calibration", "cam_a")
    assert record["stage_camera_calibration"] == "stage-camera-20261230-153012"
    assert record["run_id"] == "0f1e2d3c-0000-4000-8000-000000000001"
    assert record["warnings"] == []
    assert record["cameras"]["cam_a"]["offset_um"] == [0.0, 0.0, 0.0], "the reference camera"
    cam_b = record["cameras"]["cam_b"]
    assert (cam_b["fit"]["arrangement"], cam_b["fit"]["fitted"]) == ("rows, columns reversed", "affine")
    # In whole-sensor pixels cam_b's first stored voxel (0, 0.5, 0.5) is cam_a's stored (2, 3, 68): its sensor
    # (2, 8 + 6.5, 16 + 136.5), and cam_b's columns run backwards.
    to_reference = cam_b["to_reference"]
    assert np.array(to_reference["matrix"]) == pytest.approx(np.diag([1.0, 1.0, -1.0]), abs=0.01)
    assert to_reference["translation"] == pytest.approx([2.0, 14.0, 153.0], abs=0.4)
    assert cam_b["offset_um"] == pytest.approx(np.array(_CAM_A_TO_STAGE) @ [2.0, 14.0, 153.0], abs=0.2), (
        "both strips started together, so the offset is the shift between sensors, in stage um"
    )
    assert cam_b["camera_to_stage_difference"] is None, "cam_b has no stage calibration of its own to compare"
    assert "cam_b: offset " in stdout.getvalue()
    report = (tmp_path / "out" / "camera-offset-20261230-160000.html").read_text()
    assert report.count("data:image/png") == 1, "cam_b laid on the reference"


def test_calibrate_cameras_run_without_a_stage_calibration_writes_the_fit_alone_and_says_so(
    dual_camera_run: Path, tmp_path: Path
) -> None:
    files = calibrate_cameras_run(dual_camera_run, output=tmp_path, **_REGISTRATION)

    record = json.loads(files.record.read_text())
    assert record["stage_camera_calibration"] is None
    assert [camera["offset_um"] for camera in record["cameras"].values()] == [None, None]
    assert record["cameras"]["cam_b"]["to_reference"]["translation"] == pytest.approx([2.0, 14.0, 153.0], abs=0.4)
    assert any("no stage-to-camera calibration of the reference camera cam_a" in w for w in record["warnings"])


def test_calibrate_cameras_command_run_of_one_camera_is_refused(
    tmp_path: Path, smooth_target: Callable[..., np.ndarray], write_strip: Callable[..., None]
) -> None:
    run_dir = tmp_path / "run"
    frames = smooth_target(np.random.default_rng(seed=1), (12, 16, 16))
    write_strip(
        run_dir / "volumes" / "000001" / "single", {"cam_a": ("green", frames, (0, 0))}, start_x=0.0, reported=None
    )
    volume = {"task": "t", "profile": "single", "x": 0.0, "y": 0.0, "z_start": 0.0, "datasets": {}}
    (run_dir / "manifest.json").write_text(json.dumps({"created_at": "2026-12-30T16:00:00+00:00", "volumes": [volume]}))
    stderr = io.StringIO()

    code = run(["calibrate-cameras", str(run_dir)], stdout=io.StringIO(), stderr=stderr)

    assert code == 1
    assert "offsets need two or more" in stderr.getvalue()
