"""Tests for the compact ``tform/voxel/calibration.json`` record builder."""

from __future__ import annotations

import json

from vxl_records.tform import CALIBRATION_RECORD, SCHEMA_VERSION
from vxl_records.tform.calibration import calibration_record, calibration_record_from_optics

_SOFTWARE = {"name": "voxel", "version": "0.1.0", "commit": "abc123", "dirty": False}


def test_calibration_record_path_and_core_fields() -> None:
    assert str(CALIBRATION_RECORD) == "tform/voxel/calibration.json"
    rec = calibration_record(
        camera_id="camera_2",
        calibration_id="stage-camera-20270101-230310",
        calibration_sha256="deadbeef",
        accepted_at="2027-01-01T23:06:23+00:00",
        sensor_pixel_um={"row": 0.3176, "column": 0.2997},
        sensor_to_stage=[[0.125, -0.005], [-0.030, 0.299], [0.290, 0.006]],
        reference_camera="camera_1",
        offset_origin_um=[-83.6, -44.3, -196.8],
        offset_center_um=[9.6, 4.1, 24.6],
        offset_se_um=[0.004, 0.014, 0.024],
        optics={"o3": "olympus_20x", "tube_lens": "mamiya_200", "magnification": 21.8667},
        software=_SOFTWARE,
    )
    assert rec["schema_version"] == SCHEMA_VERSION
    assert rec["kind"] == "stage_camera_calibration"
    assert rec["calibration_id"] == "stage-camera-20270101-230310"
    assert rec["calibration_sha256"] == "deadbeef"
    assert rec["inter_camera_offset"] == {
        "reference_camera": "camera_1",
        "offset_origin_um": [-83.6, -44.3, -196.8],
        "offset_center_um": [9.6, 4.1, 24.6],
        "offset_se_um": [0.004, 0.014, 0.024],
    }
    assert rec["sensor_to_stage"] == [[0.125, -0.005], [-0.030, 0.299], [0.290, 0.006]]


def test_calibration_record_from_optics_strips_block_shifts_and_displacement_grid() -> None:
    optics = {
        "o3": "olympus_20x",
        "tube_lens": "mamiya_300",
        "magnification": 32.8,
        "measured_pixel_size_um": {"row": 0.1825, "column": 0.1738},
        "calibration_id": "stage-camera-20270101-230310",
        "calibration_sha256": "00634fa3",
        "calibration_accepted_at": "2027-01-01T23:06:24+00:00",
        "sensor_to_stage": [[0.072, -0.005], [-0.011, 0.174], [0.167, -0.001]],
        "keystone": {
            "center_yx_px": [1536.0, 2304.0],
            "scale_yx_px": [1536.0, 2304.0],
            "row_coeffs_px": [-17.5, 6.5, 1.5],
            "col_coeffs_px": [-0.1, -28.8, 13.2],
            "joint_sensor_to_stage": [[0.072, -0.005], [-0.012, 0.173], [0.167, -0.001]],
        },
    }
    # Simulate a full ~200 KB stage-camera-*.json with heavy pairs/block_shifts and 17x17 grid.
    source_calibration = {
        "cameras": {
            "camera_1": {
                "camera": {"id": "camera_1", "serial": "RBSI21626006", "model": "L5514 Pro-100G"},
                "timing_model": {"line_time_s": 0.0, "line_time_source": "default_zero", "readout_order": "top_down"},
                "uncertainty": {"sensor_pixel_se_um": {"row": 0.00016, "column": 0.00008}},
                "residual_rms_um": 0.268,
                "residual_max_um": 0.412,
                "pairs": [{"block_shifts": [[0.0, 0.0, 0.0]] * 240} for _ in range(10)],
                "strips": [{"label": "origin"}] * 5,
                "keystone": {
                    "model": "quadratic_sensor_plane",
                    "row_coeffs_se_px": [4.5, 1.5, 0.7],
                    "col_coeffs_se_px": [4.0, 1.3, 0.6],
                    "rms_with_keystone_um": 0.677,
                    "displacement_grid": {"shape_yx": [17, 17], "displacement_yx_px": [[[0.0, 0.0]] * 17] * 17},
                },
            }
        },
        "camera_offsets": [],
    }

    rec = calibration_record_from_optics(
        "camera_1",
        optics,
        source_calibration=source_calibration,
        software=_SOFTWARE,
    )
    assert rec is not None
    serialized = json.dumps(rec)
    assert len(serialized) < 3000  # Compact: < 3 KB vs ~230 KB full record!
    assert "block_shifts" not in serialized
    assert "displacement_grid" not in serialized
    assert "pairs" not in rec
    assert rec["camera"] == {"id": "camera_1", "serial": "RBSI21626006", "model": "L5514 Pro-100G"}
    assert rec["timing_model"]["line_time_source"] == "default_zero"
    assert rec["uncertainty"]["sensor_pixel_se_um"]["row"] == 0.00016
    assert rec["residual_rms_um"] == 0.268
    assert rec["keystone"]["row_coeffs_se_px"] == [4.5, 1.5, 0.7]
    assert rec["keystone"]["rms_with_keystone_um"] == 0.677


def test_calibration_record_from_optics_returns_none_when_uncalibrated() -> None:
    assert calibration_record_from_optics("camera_1", None, software=_SOFTWARE) is None
    assert calibration_record_from_optics("camera_1", {"magnification": 20.0}, software=_SOFTWARE) is None
