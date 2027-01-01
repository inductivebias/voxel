"""Planning and provenance helpers for in-flight Straight-to-GPU free-run resampling."""

from __future__ import annotations

import datetime
import json
import math
import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ome_zarr_writer import UIVec3D, UVec3D, Vec3D, WriterSettings
from ome_zarr_writer.resample import (
    RESAMPLING_METHOD,
    CalibratedGeometry,
    KeystoneSpec,
    SourceGeometry,
    _accumulate_coverage,
    _output_geometry,
    calibrated_stage_frame_mapping,
    camera_frame_mapping,
    row_delays,
    row_light_intervals,
    shear_xz_from_angle,
)
from vxl_records import new_image_id
from vxl_records.tform import RESAMPLE_RECORD, SOURCE_ACQUISITION_RECORD
from vxl_records.tform.acquisition import acquisition_record_copy, stored_array
from vxl_records.tform.resample import resample_record

from vxl._utils.files import write_whole
from vxl._utils.software import software_version
from vxl.devices.camera.live_resample import LiveResamplePlan, LiveResampleResult
from vxl.instrument.free_run import EVENTS_FILE, FreeRunOutputs


def _relative(path: Path, start: Path) -> str:
    try:
        return Path(os.path.relpath(path, start)).as_posix()
    except ValueError:
        return path.as_posix()


def _parse_calibration(
    optics: Mapping[str, Any] | None,
    *,
    scan_axis: Literal["x", "y", "z"],
    stage_position_um: Mapping[str, float],
    first_boundary: float,
    roi_offset_yx: tuple[int, int],
    binning_yx: tuple[int, int],
    apply_keystone: bool,
) -> tuple[CalibratedGeometry | None, dict[str, Any]]:
    provenance: dict[str, Any] = {
        "geometry_source": "manual",
        "calibration_id": None,
        "calibration_sha256": None,
        "keystone_applied": False,
    }
    if not isinstance(optics, Mapping):
        return None, provenance
    raw_s2s = optics.get("sensor_to_stage")
    if not (
        isinstance(raw_s2s, Sequence)
        and len(raw_s2s) == 3
        and all(isinstance(r, Sequence) and len(r) == 2 and all(isinstance(v, int | float) for v in r) for r in raw_s2s)
    ):
        return None, provenance

    sensor_to_stage = np.array([[float(r[0]), float(r[1])] for r in raw_s2s], dtype=np.float64)
    raw_off = optics.get("offset_origin_um")
    offset_origin = (
        np.array([float(v) for v in raw_off], dtype=np.float64)
        if isinstance(raw_off, Sequence) and len(raw_off) == 3 and all(isinstance(v, int | float) for v in raw_off)
        else None
    )

    keystone_spec: KeystoneSpec | None = None
    raw_ks = optics.get("keystone") if apply_keystone else None
    if isinstance(raw_ks, Mapping):
        with suppress(KeyError, TypeError, ValueError):
            c_yx = raw_ks["center_yx_px"]
            s_yx = raw_ks["scale_yx_px"]
            r_c = raw_ks["row_coeffs_px"]
            c_c = raw_ks["col_coeffs_px"]
            j_mat = raw_ks["joint_sensor_to_stage"]
            keystone_spec = KeystoneSpec(
                center_yx_px=(float(c_yx[0]), float(c_yx[1])),
                scale_yx_px=(float(s_yx[0]), float(s_yx[1])),
                row_coeffs_px=(float(r_c[0]), float(r_c[1]), float(r_c[2])),
                col_coeffs_px=(float(c_c[0]), float(c_c[1]), float(c_c[2])),
            )
            joint_s2s = np.array([[float(r[0]), float(r[1])] for r in j_mat], dtype=np.float64)
            center_shift = (sensor_to_stage - joint_s2s) @ np.array(keystone_spec.center_yx_px, dtype=np.float64)
            offset_origin = center_shift if offset_origin is None else offset_origin + center_shift
            sensor_to_stage = joint_s2s

    stage_pos = dict(stage_position_um)
    stage_pos[scan_axis] = first_boundary
    stage_start = np.array([float(stage_pos.get(axis, 0.0)) for axis in ("x", "y", "z")], dtype=np.float64)
    provenance = {
        "geometry_source": "calibrated",
        "calibration_id": optics.get("calibration_id"),
        "calibration_sha256": optics.get("calibration_sha256"),
        "keystone_applied": keystone_spec is not None,
    }
    return (
        CalibratedGeometry(
            sensor_to_stage=sensor_to_stage,
            scan_axis=scan_axis,
            stage_start_um=stage_start,
            roi_offset_yx=roi_offset_yx,
            binning_yx=binning_yx,
            offset_origin_um=offset_origin,
            keystone=keystone_spec,
        ),
        provenance,
    )


def build_live_resample_plan(
    *,
    pass_dir: Path | None,
    channel_id: str,
    binned_shape_yx: tuple[int, int],
    raw_voxel_yx: tuple[float, float],
    roi_offset_yx: tuple[int, int],
    binning_yx: tuple[int, int],
    optics_meta: Mapping[str, Any] | None,
    stage_position_um: Mapping[str, float],
    scan_axis: Literal["x", "y", "z"],
    first_boundary: float,
    n_planes: int,
    plane_spacing: float,
    direction: Literal[1, -1],
    planned_speed: float,
    exposure_s: float,
    row_timing: Mapping[str, Any],
    output: WriterSettings,
    save_2d_image: bool,
    source_origin: Vec3D | None = None,
    source_shear_xz: float = 0.0,
    source_shear_yz: float = 0.0,
    in_stage_coordinates: bool = False,
) -> LiveResamplePlan:
    """Compute the exact C1 output mapping & geometry before capture starts for Straight-to-GPU resampling."""
    output_frame: Literal["stage", "camera"] = "stage" if output.deskew else "camera"
    binned_h, binned_w = binned_shape_yx
    cal, cal_prov = _parse_calibration(
        optics_meta,
        scan_axis=scan_axis,
        stage_position_um=stage_position_um,
        first_boundary=first_boundary,
        roi_offset_yx=roi_offset_yx,
        binning_yx=binning_yx,
        apply_keystone=output.apply_keystone,
    )

    stage_axes: tuple[str, str, str] | None = None
    src_vy = raw_voxel_yx[0] * binning_yx[0]
    src_vx = raw_voxel_yx[1] * binning_yx[1]
    s_xz, s_yz = source_shear_xz, source_shear_yz
    if cal is not None:
        a_mat = np.asarray(cal.sensor_to_stage, dtype=np.float64)
        b_mat = a_mat * np.array([[float(binning_yx[0]), float(binning_yx[1])]], dtype=np.float64)
        scan_idx = ("x", "y", "z").index(scan_axis)
        src_vy = float(np.linalg.norm(b_mat[:, 0]))
        src_vx = float(np.linalg.norm(b_mat[:, 1]))
        s_xz = float(b_mat[scan_idx, 1] / max(src_vx, 1e-12))
        s_yz = float(b_mat[scan_idx, 0] / max(src_vy, 1e-12))
    elif output.sheet_angle_deg is not None:
        tilt = shear_xz_from_angle(output.sheet_angle_deg)
        if output.sheet_axis == "y":
            s_xz, s_yz = 0.0, math.copysign(tilt, s_yz or 1.0)
        else:
            s_xz = math.copysign(tilt, s_xz or 1.0)
    eff_s_xz = -s_xz if direction == -1 else s_xz
    eff_s_yz = -s_yz if direction == -1 else s_yz
    cam_mat = camera_frame_mapping(
        (binned_h, binned_w),
        n_planes,
        pixel_size_yx=(src_vy, src_vx),
        shear_xz=eff_s_xz,
        shear_yz=eff_s_yz,
        plane_spacing=plane_spacing,
    ).matrix.tolist()

    if cal is not None and output_frame == "stage":
        mapping, origin, voxel, stage_axes = calibrated_stage_frame_mapping(
            (binned_h, binned_w),
            n_planes,
            cal,
            scan_direction=direction,
            plane_spacing=plane_spacing,
        )
        shear_xz, shear_yz = 0.0, 0.0
        stg_mat: list[list[float]] | None = mapping.matrix.tolist()
        reverse_pass = direction == -1
    else:
        src_origin = source_origin if source_origin is not None else Vec3D(z=0.0, y=0.0, x=0.0)
        anchor = SourceGeometry(UVec3D(z=plane_spacing, y=src_vy, x=src_vx), src_origin, s_xz, s_yz)
        geom = SourceGeometry(anchor.voxel_size, anchor.origin, eff_s_xz, eff_s_yz)
        mapping, voxel, origin, shear_xz, shear_yz = _output_geometry(
            geom,
            UIVec3D(z=n_planes, y=binned_h, x=binned_w),
            n_planes,
            output_frame=output_frame,
            plane_spacing=plane_spacing,
            voxel_size_yx=None,
            anchor_source=anchor,
        )
        stg_mat = mapping.matrix.tolist() if output_frame == "stage" else None
        reverse_pass = (in_stage_coordinates or cal is not None) and direction == -1
        if output_frame == "camera":
            cal_prov = {**cal_prov, "keystone_applied": False}

    raw_readout = str(row_timing.get("readout_order") or "top_down")
    readout_order: Literal["top_down", "bottom_up", "center_out"] = (
        raw_readout if raw_readout in ("top_down", "bottom_up", "center_out") else "top_down"
    )
    line_time_s = float(row_timing.get("line_time_s") or 0.0) if output.compensate_rolling_shutter else 0.0
    delta_s = float(row_timing.get("delta_s") or 0.0)
    row_timing_source = str(row_timing.get("source") or "nominal")

    image_2d_target = str(pass_dir / f"{channel_id}.2d.ome.zarr") if (save_2d_image and pass_dir is not None) else None
    overview_target = (
        str(pass_dir / f"{channel_id}.overview.ome.zarr") if (save_2d_image and pass_dir is not None) else None
    )

    return LiveResamplePlan(
        matrix=mapping.matrix.tolist(),
        keystone_coeffs=None if mapping.keystone is None else mapping.keystone.tolist(),
        c1_shape=mapping.out_shape,
        c1_voxel_size=(float(voxel.z), float(voxel.y), float(voxel.x)),
        c1_origin=None if origin is None else (float(origin.z), float(origin.y), float(origin.x)),
        c1_shear_xz=float(shear_xz),
        c1_shear_yz=float(shear_yz),
        first_plane=int(mapping.first_plane),
        n_planes=int(n_planes),
        first_boundary=float(first_boundary),
        plane_spacing=float(plane_spacing),
        direction=direction,
        planned_speed=float(planned_speed),
        exposure_s=float(exposure_s),
        delta_s=delta_s,
        line_time_s=line_time_s,
        readout_order=readout_order,
        cval=0.0,
        save_2d_image=save_2d_image,
        overview_pixel_um=1.0,
        overview_drop_axis="y" if scan_axis == "x" else "z",
        image_2d_target=image_2d_target,
        overview_target=overview_target,
        reverse_pass=reverse_pass,
        output_frame=output_frame,
        camera_frame_matrix=cam_mat,
        stage_frame_matrix=stg_mat,
        geometry_source=str(cal_prov["geometry_source"]),
        calibration_id=cal_prov["calibration_id"],
        calibration_sha256=cal_prov["calibration_sha256"],
        keystone_applied=bool(cal_prov["keystone_applied"]),
        stage_axes=stage_axes,
        row_timing_source=row_timing_source,
        raw_voxel_yx=raw_voxel_yx,
    )


def write_direct_resample_records(
    *,
    pass_dir: Path,
    channel_id: str,
    camera_id: str,
    plan: LiveResamplePlan,
    result: LiveResampleResult,
    outputs: FreeRunOutputs,
    dtype_str: str,
) -> None:
    """Write ``*.coverage.npz``, ``*.resample.json``, and C1 ``tform/voxel/`` records after direct-GPU capture."""
    c1_dir = pass_dir / f"{channel_id}.ome.zarr"
    ttl_s = np.asarray(outputs.events["ttl_s"], dtype=np.float64)
    f_start = np.asarray(outputs.events[f"{camera_id}/frame_start_s"], dtype=np.float64)
    f_end = np.asarray(outputs.events[f"{camera_id}/frame_end_s"], dtype=np.float64)
    n_planes = max(0, ttl_s.size - 1)
    binned_h = int(result.source_shape_zyx[1])
    coverage = np.zeros((n_planes, binned_h), dtype=np.float64)
    if n_planes > 0 and binned_h > 0:
        delays = row_delays(binned_h, plan.line_time_s, plan.readout_order)
        for s_t, e_t in zip(f_start.tolist(), f_end.tolist(), strict=True):
            if math.isfinite(s_t) and math.isfinite(e_t) and e_t > s_t:
                t0, t1 = row_light_intervals(s_t, e_t, delays, plan.delta_s)
                _accumulate_coverage(coverage, t0, t1, ttl_s)
    np.savez(pass_dir / f"{channel_id}.coverage.npz", coverage=coverage.astype(np.float32))

    gaps = [int(k) for k in np.flatnonzero(np.any(coverage == 0.0, axis=1))] if coverage.size else []
    cam_block = (outputs.block.get("cameras") or {}).get(camera_id) or {}
    dropped_nums = outputs.events.get(f"{camera_id}/dropped_frame_number")
    dropped_list = [] if dropped_nums is None else [int(n) for n in dropped_nums.tolist()]
    valid_exp = f_end - f_start
    finite_exp = valid_exp[np.isfinite(valid_exp) & (valid_exp > 0)]
    max_exp = float(finite_exp.max()) if finite_exp.size else 0.0
    short_planes = (
        [int(k) for k in np.flatnonzero(np.diff(ttl_s) < max_exp)] if (ttl_s.size >= 2 and max_exp > 0.0) else []
    )

    beside: dict[str, Any] = {
        "source": None,
        "image_2d": result.image_2d_target,
        "overview": result.overview_target,
        "scan_json": str(pass_dir / "scan.json"),
        "camera_id": camera_id,
        "channel": channel_id,
        "time_model": "encoder_trace",
        "direct_gpu_resample": True,
        "plane_spacing_um": plan.plane_spacing,
        "n_planes": plan.n_planes,
        "output_frame": plan.output_frame,
        "sheet_angle_deg": None,
        "geometry_source": plan.geometry_source,
        "calibration_id": plan.calibration_id,
        "calibration_sha256": plan.calibration_sha256,
        "keystone_applied": plan.keystone_applied,
        "stage_axes": list(plan.stage_axes) if plan.stage_axes is not None else None,
        "matrix": plan.matrix,
        "first_plane": plan.first_plane,
        "c1_shape": list(plan.c1_shape),
        "calibration": {
            "delta_s": plan.delta_s,
            "line_time_s": plan.line_time_s,
            "readout_order": plan.readout_order,
            "source": plan.row_timing_source,
        },
        "cval": plan.cval,
        "frames_delivered": int(cam_block.get("frames_delivered", result.source_shape_zyx[0])),
        "frames_used": result.frames_used,
        "frames_skipped": result.frames_skipped,
        "frames_dropped": int(cam_block.get("frames_dropped", len(dropped_list))),
        "dropped_frame_numbers": dropped_list,
        "planes_with_gaps": gaps,
        "planes_shorter_than_exposure": short_planes,
        "open_slots": result.open_slots,
        "open_planes": result.open_planes,
    }
    write_whole(pass_dir / f"{channel_id}.resample.json", f"{json.dumps(beside, indent=2)}\n")

    if c1_dir.exists():
        image_id = new_image_id(datetime.datetime.now(tz=datetime.UTC))
        record_dir = (c1_dir / RESAMPLE_RECORD).parent
        events_file = _relative((pass_dir / EVENTS_FILE).resolve(), record_dir)
        located: dict[str, str | None] = {
            "source": None,
            "scan_json": _relative((pass_dir / "scan.json").resolve(), record_dir),
            "source_record": None if result.acquisition_record_dict is None else SOURCE_ACQUISITION_RECORD.name,
            "image_2d": (
                None
                if result.image_2d_target is None
                else _relative(Path(result.image_2d_target).resolve(), record_dir)
            ),
            "overview": (
                None
                if result.overview_target is None
                else _relative(Path(result.overview_target).resolve(), record_dir)
            ),
        }
        record = resample_record(
            image_id=image_id,
            input_image_id=(
                None if result.acquisition_record_dict is None else result.acquisition_record_dict.get("image_id")
            ),
            ttl_source=str(outputs.block.get("ttl_source", "virtual")),
            between_ttls="encoder_trace",
            events_file=events_file,
            scan_direction=plan.direction,
            delta_s=plan.delta_s,
            line_time_s=plan.line_time_s,
            readout_order=plan.readout_order,
            row_timing_source=plan.row_timing_source,
            camera_frame_mapping=plan.camera_frame_matrix,
            stage_frame_mapping=plan.stage_frame_matrix,
            output_frame=plan.output_frame,
            resampling_method=RESAMPLING_METHOD,
            fill=plan.cval,
            grid_shape=list(plan.c1_shape),
            grid_voxel_um=list(plan.c1_voxel_size),
            grid_origin_um=None if plan.c1_origin is None else list(plan.c1_origin),
            grid_shear_xz=plan.c1_shear_xz,
            grid_shear_yz=plan.c1_shear_yz,
            grid_dtype=dtype_str,
            frames_skipped=result.frames_skipped,
            software=software_version(),
            beside={**beside, **located},
        )
        write_whole(c1_dir / RESAMPLE_RECORD, f"{json.dumps(record, indent=2)}\n")
        if result.acquisition_record_dict is not None:
            source_record = acquisition_record_copy(
                result.acquisition_record_dict,
                dropped_frames_in=events_file,
                stored=stored_array(result.source_shape_zyx, result.source_voxel_zyx),
            )
            write_whole(c1_dir / SOURCE_ACQUISITION_RECORD, f"{json.dumps(source_record, indent=2)}\n")
