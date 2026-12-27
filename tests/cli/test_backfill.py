import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ome_zarr_writer import ScaleLevel, WriterConfig
from vxl_records.tform import ACQUISITION_RECORD, RESAMPLE_RECORD, SOURCE_ACQUISITION_RECORD
from vxlib.dtype import Dtype
from vxlib.vector import UIVec3D, UVec3D

from vxl.cli.backfill import RebuildError, backfill_run
from vxl.cli.main import run

_ACQUISITION_ID = "acq-20261222-000000-0123456789ab"
_IMAGE_ID = "img-20261222-000001-0123456789ab"
_FRAMES = 5


def _make_run(run_dir: Path, *, props: dict[str, Any] | None = None, line_time_source: str = "nominal") -> Path:
    """Write a run folder as Voxel did before it kept records in its datasets; return its one pass folder."""
    pass_dir = run_dir / "volumes" / "000001" / "single"
    pass_dir.mkdir(parents=True)
    WriterConfig(
        volume_shape=UIVec3D(z=_FRAMES, y=8, x=4),
        voxel_size=UVec3D(z=1.1, y=0.3, x=0.9),
        dtype=Dtype.UINT16,
        max_level=ScaleLevel.L0,
    ).dataset.write_metadata(pass_dir / "green.ome.zarr")
    camera_props = {"exposure_time_ms": 9.0, "sensor_mode": "Sensitivity", "binning": 2, "gpu_bin_y": 1, "gpu_bin_x": 3}
    manifest = {
        "tracker": {"acquisition_id": _ACQUISITION_ID},
        "state_snapshot": {
            "imaging": {
                "profiles": {
                    "single": {
                        "props": {"cam_a": camera_props if props is None else props},
                        "rois": {"cam_a": {"x": 0, "y": 100, "w": 24, "h": 16}},
                    }
                }
            }
        },
        "hardware_snapshot": {"nodes": {"node_a": {"devices": {"cam_a": {"init": {"serial": "S1"}}}}}},
        "volumes": [{"profile": "single", "datasets": {"green": {"image_id": _IMAGE_ID}}}],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    scan = {
        "mode": "free_run",
        "free_run": {
            "events_file": "scan_events.npz",
            "ttl_source": "virtual",
            "scan_direction": 1,
            "cameras": {
                "cam_a": {
                    "channel": "green",
                    "frames_delivered": _FRAMES,
                    "exposure_time_ms": 1.5,
                    "calibration": {
                        "delta_s": 0.0,
                        "line_time_s": 2.0e-6,
                        "readout_order": "top_down",
                        "source": "nominal",
                        "sources": {"line_time_s": line_time_source, "readout_order": "nominal"},
                    },
                }
            },
        },
        "recorded": {"cameras": {"cam_a": {"frame_number_source": "camera"}}},
    }
    (pass_dir / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    events: dict[str, Any] = {"cam_a/frame_number": np.arange(7, 7 + _FRAMES)}
    np.savez(pass_dir / "scan_events.npz", **events)
    return pass_dir


def test_backfill_run_acquired_dataset_without_a_record_gets_one_from_what_the_run_recorded(tmp_path: Path) -> None:
    pass_dir = _make_run(tmp_path)

    written = backfill_run(tmp_path, stdout=io.StringIO())

    path = pass_dir / "green.ome.zarr" / ACQUISITION_RECORD
    assert written == [path]
    record = json.loads(path.read_text())
    assert (record["image_id"], record["acquisition_id"], record["volume"]) == (_IMAGE_ID, _ACQUISITION_ID, "000001")
    assert record["camera"] == {"id": "cam_a", "serial": "S1", "model": None, "sensor_shape_yx": None}
    steps = {step["kind"]: step for step in record["steps"]}
    assert steps["sensor_region"] == {"kind": "sensor_region", "offset_yx": [100, 0], "shape_yx": [16, 24]}
    assert steps["camera_binning"]["factor_yx"] == [2, 2]
    mode = steps["camera_mode"]
    assert mode["exposure_time_ms"] == 1.5, "the exposure the pass ran with, not the profile's"
    # 16 sensor rows binned by 2 are 8 stored rows of 2 us each; the camera read its 16 rows in that time.
    assert mode["readout_time_ms"] == pytest.approx(0.016)
    assert mode["line_time_s"] == pytest.approx(1.0e-6)
    assert mode["readout_order"] is None, "top-down was taken for granted, not reported"
    frames = steps["frames_to_planes"]
    assert (frames["frame_count"], frames["first_frame_number"], frames["frame_number_source"]) == (
        _FRAMES,
        7,
        "camera",
    )
    assert (path.parent / frames["dropped_frames_in"]).resolve() == (pass_dir / "scan_events.npz").resolve()
    assert (steps["software_binning"]["factor_yx"], steps["software_binning"]["mode"]) == ([1, 3], "mean")
    assert record["rebuilt"]["from"] == ["manifest.json", "scan.json", "scan_events.npz"]
    assert record["rebuilt"]["assumed"] == ["software_binning.mode"], "the run set no binning mode"

    before = path.read_text()
    assert backfill_run(tmp_path, stdout=io.StringIO()) == [], "a record that exists is left alone"
    assert path.read_text() == before


def test_backfill_run_measured_row_time_says_nothing_about_the_readout_time(tmp_path: Path) -> None:
    pass_dir = _make_run(tmp_path, line_time_source="measured")

    backfill_run(tmp_path, stdout=io.StringIO())

    record = json.loads((pass_dir / "green.ome.zarr" / ACQUISITION_RECORD).read_text())
    mode = next(step for step in record["steps"] if step["kind"] == "camera_mode")
    assert (mode["readout_time_ms"], mode["line_time_s"]) == (None, None)


def test_backfill_run_resampled_dataset_gets_its_own_record_and_the_acquired_one(tmp_path: Path) -> None:
    pass_dir = _make_run(tmp_path)
    beside = {
        "source": "/gone/sensor-stream/green.ome.zarr",
        "image_2d": "/gone/green.2d.ome.zarr",
        "overview": None,
        "scan_json": "/gone/scan.json",
        "time_model": "encoder_trace",
        "output_frame": "stage",
        "plane_spacing_um": 1.1,
        "sheet_angle_deg": 60.0,
        # 0.3 um rows down a sheet at 60 degrees move 0.3 * cos(60 deg) / 1.1 planes each.
        "matrix": [[0.15 / 1.1, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        "calibration": {"delta_s": 0.0, "line_time_s": 2.0e-6, "readout_order": "top_down", "source": "nominal"},
        "cval": 0.0,
        "frames_skipped": [],
    }
    (pass_dir / "green.resample.json").write_text(json.dumps(beside), encoding="utf-8")

    stdout = io.StringIO()
    assert run(["backfill", str(tmp_path), "--dry-run"], stdout=stdout, stderr=io.StringIO()) == 0
    assert "would write" in stdout.getvalue()
    assert not (pass_dir / "green.ome.zarr" / RESAMPLE_RECORD).exists(), "a dry run writes nothing"
    assert run(["backfill", str(tmp_path)], stdout=io.StringIO(), stderr=io.StringIO()) == 0

    record_dir = pass_dir / "green.ome.zarr" / RESAMPLE_RECORD.parent
    resample = json.loads((record_dir / RESAMPLE_RECORD.name).read_text())
    acquired = json.loads((pass_dir / "green.ome.zarr" / SOURCE_ACQUISITION_RECORD).read_text())
    assert resample["input_image_id"] == acquired["image_id"] == _IMAGE_ID, "the manifest's ID is the acquired image's"
    assert resample["image_id"] != _IMAGE_ID
    assert (resample["source"], resample["source_record"]) == (None, SOURCE_ACQUISITION_RECORD.name)
    assert resample["stage_frame_mapping"] == beside["matrix"]
    assert resample["output_grid"]["shape"] == [_FRAMES, 8, 4]
    assert (record_dir / resample["time_model"]["events_file"]).resolve() == (pass_dir / "scan_events.npz").resolve()
    assert (record_dir / resample["scan_json"]).resolve() == (pass_dir / "scan.json").resolve()
    assert not (pass_dir / "green.ome.zarr" / ACQUISITION_RECORD).exists(), "the dataset is not the acquired one"
    # 16 x 24 sensor pixels binned 2 x 2 by the camera and 1 x 3 in software; columns are as resampled.
    assert acquired["stored"]["shape"] == [_FRAMES, 8, 4]
    assert acquired["stored"]["voxel_um"] == pytest.approx([1.1, 0.3, 0.9])


def test_backfill_run_camera_frame_resample_without_a_record_is_left_alone(tmp_path: Path) -> None:
    pass_dir = _make_run(tmp_path)
    (pass_dir / "green.resample.json").write_text(json.dumps({"output_frame": "camera"}), encoding="utf-8")
    stdout = io.StringIO()

    assert backfill_run(tmp_path, stdout=stdout) == []
    assert "not rebuilt" in stdout.getvalue()
    assert not (pass_dir / "green.ome.zarr" / "tform").exists()


def test_backfill_run_without_an_acquisition_id_raises(tmp_path: Path) -> None:
    _make_run(tmp_path)
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RebuildError, match="acq- ID"):
        backfill_run(tmp_path, stdout=io.StringIO())
