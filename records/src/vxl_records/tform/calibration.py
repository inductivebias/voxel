"""Compact stage-to-camera calibration record stored inside calibrated datasets under ``tform/voxel/calibration.json``.

Carries the accepted affine ``sensor_to_stage`` mapping, optional quadratic keystone parameters,
optional 3D inter-camera offset, timing model, and fit uncertainties — without the ~200 KB of raw
per-pair ``block_shifts`` — so downstream transform-tracker ingest can read everything it needs
directly from the dataset or run folder without access to the session's ``stage_camera/`` directory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import SCHEMA_VERSION

type Matrix = Sequence[Sequence[float]]

_COMPACT_KEYSTONE_KEYS = (
    "model",
    "convention",
    "units",
    "center_yx_px",
    "scale_yx_px",
    "sensor_shape_yx",
    "terms",
    "row_coeffs_px",
    "col_coeffs_px",
    "row_coeffs_se_px",
    "col_coeffs_se_px",
    "joint_sensor_to_stage",
    "joint_sensor_to_stage_se",
    "blocks_used",
    "rms_without_keystone_px",
    "rms_with_keystone_px",
    "rms_without_keystone_um",
    "rms_with_keystone_um",
    "corner_max_displacement_px",
)


def _float_matrix(raw: Any, rows: int, cols: int) -> list[list[float]] | None:
    if not (isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == rows):
        return None
    out: list[list[float]] = []
    for row in raw:
        if not (isinstance(row, Sequence) and not isinstance(row, (str, bytes)) and len(row) == cols):
            return None
        try:
            out.append([float(v) for v in row])
        except (TypeError, ValueError):
            return None
    return out


def _float_vec(raw: Any, length: int) -> list[float] | None:
    if not (isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == length):
        return None
    try:
        return [float(v) for v in raw]
    except (TypeError, ValueError):
        return None


def _compact_keystone(
    keystone: Mapping[str, Any] | None,
    source_keystone: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    if keystone is None:
        return None
    merged: dict[str, Any] = {}
    if isinstance(source_keystone, Mapping):
        for key in _COMPACT_KEYSTONE_KEYS:
            if key in source_keystone:
                merged[key] = source_keystone[key]
    for key in _COMPACT_KEYSTONE_KEYS:
        if key in keystone:
            merged[key] = keystone[key]
    return merged or None


def calibration_record(
    *,
    camera_id: str,
    calibration_id: str | None,
    calibration_sha256: str | None,
    sensor_pixel_um: Mapping[str, float] | None,
    sensor_to_stage: Matrix,
    accepted_at: str | None = None,
    keystone: Mapping[str, Any] | None = None,
    reference_camera: str | None = None,
    offset_origin_um: Sequence[float] | None = None,
    offset_center_um: Sequence[float] | None = None,
    offset_se_um: Sequence[float] | None = None,
    optics: Mapping[str, Any] | None = None,
    camera: Mapping[str, Any] | None = None,
    timing_model: Mapping[str, Any] | None = None,
    uncertainty: Mapping[str, Any] | None = None,
    residual_rms_um: float | None = None,
    residual_max_um: float | None = None,
    software: Mapping[str, str | bool | None],
) -> dict[str, Any]:
    """Assemble ``tform/voxel/calibration.json`` for one calibrated camera dataset."""
    inter_camera_offset: dict[str, Any] | None = None
    if reference_camera is not None or offset_origin_um is not None or offset_center_um is not None:
        inter_camera_offset = {
            "reference_camera": reference_camera,
            "offset_origin_um": None if offset_origin_um is None else [float(v) for v in offset_origin_um],
            "offset_center_um": None if offset_center_um is None else [float(v) for v in offset_center_um],
        }
        if offset_se_um is not None:
            inter_camera_offset["offset_se_um"] = [float(v) for v in offset_se_um]

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "stage_camera_calibration",
        "calibration_id": calibration_id,
        "calibration_sha256": calibration_sha256,
        "accepted_at": accepted_at,
        "camera_id": camera_id,
        "camera": None if camera is None else dict(camera),
        "optics": None if optics is None else dict(optics),
        "sensor_pixel_um": (
            None
            if sensor_pixel_um is None
            else {"row": float(sensor_pixel_um["row"]), "column": float(sensor_pixel_um["column"])}
        ),
        "sensor_to_stage": [[float(v) for v in row] for row in sensor_to_stage],
        "keystone": _compact_keystone(keystone),
        "inter_camera_offset": inter_camera_offset,
        "timing_model": None if timing_model is None else dict(timing_model),
        "uncertainty": None if uncertainty is None else dict(uncertainty),
        "residual_rms_um": None if residual_rms_um is None else float(residual_rms_um),
        "residual_max_um": None if residual_max_um is None else float(residual_max_um),
        "software": dict(software),
    }
    return record


def calibration_record_from_optics(
    camera_id: str,
    optics: Mapping[str, Any] | None,
    *,
    source_calibration: Mapping[str, Any] | None = None,
    camera: Mapping[str, Any] | None = None,
    software: Mapping[str, str | bool | None],
) -> dict[str, Any] | None:
    """Build ``tform/voxel/calibration.json`` from an ``optics.<camera_id>`` metadata mapping.

    Optionally enriches the record with compact fit metadata (``timing_model``, ``uncertainty``,
    ``residual_rms_um``, ``residual_max_um``, camera identity, keystone SEs, and offset SEs) from
    the full ``stage-camera-*.json`` file while stripping heavy per-pair ``block_shifts`` and
    sampled displacement grids. Returns ``None`` when ``optics`` carries no calibrated
    ``sensor_to_stage`` matrix.
    """
    if not isinstance(optics, Mapping):
        return None
    s2s = _float_matrix(optics.get("sensor_to_stage"), 3, 2)
    if s2s is None:
        return None

    source_cam: Mapping[str, Any] | None = None
    source_offset: Mapping[str, Any] | None = None
    if isinstance(source_calibration, Mapping):
        raw_cams = source_calibration.get("cameras")
        if isinstance(raw_cams, Mapping) and isinstance(raw_cams.get(camera_id), Mapping):
            source_cam = raw_cams[camera_id]
        raw_offsets = source_calibration.get("camera_offsets")
        if isinstance(raw_offsets, Sequence) and not isinstance(raw_offsets, (str, bytes)):
            for entry in raw_offsets:
                if isinstance(entry, Mapping) and entry.get("camera") == camera_id:
                    source_offset = entry
                    break

    raw_px = optics.get("measured_pixel_size_um") or optics.get("effective_pixel_size_um")
    sensor_px: dict[str, float] | None = None
    if isinstance(raw_px, Mapping) and "row" in raw_px and "column" in raw_px:
        sensor_px = {"row": float(raw_px["row"]), "column": float(raw_px["column"])}

    optics_summary = {
        key: optics[key]
        for key in ("o3", "tube_lens", "magnification", "calibration_optics_mismatch")
        if key in optics and optics[key] is not None
    }

    cam_meta: dict[str, Any] | None = None
    if isinstance(camera, Mapping):
        cam_meta = dict(camera)
    elif isinstance(source_cam, Mapping) and isinstance(source_cam.get("camera"), Mapping):
        cam_meta = {
            k: v
            for k, v in source_cam["camera"].items()
            if k in ("id", "serial", "model", "sensor_shape_yx") and v is not None
        }

    raw_ks = optics.get("keystone")
    source_ks = source_cam.get("keystone") if isinstance(source_cam, Mapping) else None
    compact_ks = _compact_keystone(
        raw_ks if isinstance(raw_ks, Mapping) else None,
        source_ks if isinstance(source_ks, Mapping) else None,
    )

    timing_model = (
        source_cam.get("timing_model")
        if isinstance(source_cam, Mapping) and isinstance(source_cam.get("timing_model"), Mapping)
        else None
    )
    uncertainty = (
        source_cam.get("uncertainty")
        if isinstance(source_cam, Mapping) and isinstance(source_cam.get("uncertainty"), Mapping)
        else None
    )
    res_rms = source_cam.get("residual_rms_um") if isinstance(source_cam, Mapping) else None
    res_max = source_cam.get("residual_max_um") if isinstance(source_cam, Mapping) else None
    offset_se = _float_vec(source_offset.get("offset_se_um"), 3) if isinstance(source_offset, Mapping) else None

    cal_id = optics.get("calibration_id")
    cal_sha = optics.get("calibration_sha256")
    accepted_at = optics.get("calibration_accepted_at")
    ref_cam = optics.get("reference_camera")

    return calibration_record(
        camera_id=camera_id,
        calibration_id=str(cal_id) if isinstance(cal_id, str) else None,
        calibration_sha256=str(cal_sha) if isinstance(cal_sha, str) else None,
        accepted_at=str(accepted_at) if isinstance(accepted_at, str) else None,
        sensor_pixel_um=sensor_px,
        sensor_to_stage=s2s,
        keystone=compact_ks,
        reference_camera=str(ref_cam) if isinstance(ref_cam, str) else None,
        offset_origin_um=_float_vec(optics.get("offset_origin_um"), 3),
        offset_center_um=_float_vec(optics.get("offset_center_um"), 3),
        offset_se_um=offset_se,
        optics=optics_summary or None,
        camera=cam_meta,
        timing_model=timing_model,
        uncertainty=uncertainty,
        residual_rms_um=float(res_rms) if isinstance(res_rms, (int, float)) else None,
        residual_max_um=float(res_max) if isinstance(res_max, (int, float)) else None,
        software=software,
    )
