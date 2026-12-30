"""``vxl calibrate-cameras``: solve the offsets between cameras from one strip that every camera saw.

Fits each camera's strip to the first camera's from the pictures alone and writes
``camera-offset-<date>-<time>.json`` and ``.html``, named by when the run was acquired. Given a
stage-to-camera calibration, each camera also gets its offset in stage space. See
`vxl.instrument.camera_offset` for the model.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from vxl._utils.software import software_version
from vxl.instrument.calibration_report import render_camera_offset_report
from vxl.instrument.camera_offset import apply, camera_offset, fit_cameras, sensor_coordinates
from vxl.instrument.stage_camera import STAGE_AXES, as_json

from .calibrate import (
    CalibrationError,
    CalibrationFiles,
    CameraStrip,
    Strip,
    camera_strip,
    load_manifest,
    load_strips,
    record_header,
    unreported_positions,
    write_calibration,
)

RECORD_KIND = "camera_offset_calibration"
DEFAULT_OUTPUT = "camera_offset"
_MODEL = (
    "sample position (stage um) = strip start position + camera_to_stage @ (frame, sensor_row, sensor_column) "
    "+ offset_um; sensor rows and columns count from the whole sensor's first pixel, and the reference "
    "camera's offset is zero"
)


def _stage_matrices(stage_calibration: Path | None) -> tuple[str | None, dict[str, np.ndarray]]:
    """The ID of a stage-to-camera calibration file and each camera's ``camera_to_stage`` in it."""
    if stage_calibration is None:
        return None, {}
    try:
        record = json.loads(stage_calibration.read_text(encoding="utf-8"))
        return record["calibration_id"], {
            camera_id: np.array(camera["camera_to_stage"]) for camera_id, camera in record["cameras"].items()
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CalibrationError(f"{stage_calibration} is not a stage-to-camera calibration: {error}") from error


def _start(camera: CameraStrip) -> np.ndarray:
    return np.array([camera.position_um[axis] for axis in STAGE_AXES])


def calibrate_cameras_run(
    run_dir: Path,
    *,
    output: Path | None = None,
    task: str | None = None,
    stage_calibration: Path | None = None,
    coarse_size: int = 96,
    block_shape: tuple[int, int, int] = (32, 128, 128),
    max_blocks: int = 24,
) -> CalibrationFiles:
    """Solve the offsets between the cameras of one task of a run and write them.

    Each profile's first strip of the task is used, so cameras in one profile are compared within a pass and
    cameras in different profiles across passes at one position. The first camera is the reference.

    Args:
        run_dir: Run folder holding ``manifest.json`` and ``volumes/``.
        output: Folder for the calibration file and its report (default: ``<run_dir>/camera_offset``).
        task: The task whose strips hold the target (default: the run's only task).
        stage_calibration: A stage-to-camera calibration file, for offsets in stage space. Without one, or
            without the reference camera in it, only the camera-to-camera fits are written.
        coarse_size: Largest side, in voxels, of the binned strips that are fitted first.
        block_shape: Shape, in the reference camera's stored voxels, of the full-resolution blocks.
        max_blocks: Most blocks matched per camera.

    Raises:
        CalibrationError: The run lacks the strips or frames the calibration needs, or holds one camera only.
    """
    manifest = load_manifest(run_dir)
    task, strips = load_strips(run_dir, manifest, task)
    first: dict[str, Strip] = {}
    for strip in strips:
        first.setdefault(strip.scan.directory.name, strip)
    used = list(first.values())
    seen: dict[str, tuple[Strip, CameraStrip]] = {}
    for strip in used:
        for camera_id in strip.scan.cameras:
            if camera_id not in seen:
                seen[camera_id] = (strip, camera_strip(strip, camera_id))
    if len(seen) < 2:
        raise CalibrationError(f"task '{task}' has frames from {len(seen)} camera; offsets need two or more")
    warnings = unreported_positions(used)
    stage_id, to_stage = _stage_matrices(stage_calibration)
    reference_id, (_, reference) = next(iter(seen.items()))
    if reference_id not in to_stage:
        warnings.append(
            f"no stage-to-camera calibration of the reference camera {reference_id}, so no offsets in stage space"
        )
    registration = {"coarse_size": coarse_size, "block_shape": block_shape, "max_blocks": max_blocks}
    reference_sensor = sensor_coordinates(reference.binning_yx, reference.region_offset_yx)
    reference_step = (abs(reference.line.pitch_um), *reference.pixel_um)
    cameras: dict[str, Any] = {}
    overlays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for camera_id, (strip, camera) in seen.items():
        entry: dict[str, Any] = {
            "channel": camera.channel,
            "camera": None if camera.record is None else camera.record.get("camera"),
            "sensor_region": camera.sensor_region,
            "stored_binning_yx": list(camera.binning_yx),
            "strip": camera.entry(strip),
        }
        cameras[camera_id] = entry
        if camera.record is None:
            warnings.append(f"{camera_id}: no acquisition record in its dataset, so its sensor region is unknown")
        if camera_id == reference_id:
            entry["offset_um"] = np.zeros(3) if reference_id in to_stage else None
            continue
        fit = fit_cameras(
            reference.frames,
            camera.frames,
            reference_step,
            (abs(camera.line.pitch_um), *camera.pixel_um),
            **registration,
        )
        overlays[camera_id] = fit.overlay
        if fit.fitted != "affine":
            warnings.append(f"{camera_id}: too few blocks to fit more than a shift, so nominal voxel sizes stand in")
        sensor = sensor_coordinates(camera.binning_yx, camera.region_offset_yx)
        to_reference = reference_sensor @ fit.to_reference @ np.linalg.inv(sensor)
        entry["to_reference"] = {"matrix": to_reference[:3, :3], "translation": to_reference[:3, 3]}
        entry["fit"] = {
            "arrangement": fit.arrangement,
            "fitted": fit.fitted,
            "blocks": fit.blocks,
            "residual_um": fit.residual * reference_step,
            "peak": fit.peak,
        }
        entry["offset_um"] = entry["camera_to_stage_difference"] = None
        if reference_id in to_stage:
            entry["offset_um"], entry["camera_to_stage_difference"] = camera_offset(
                to_reference,
                apply(sensor, (np.array(camera.frames.shape) - 1) / 2),
                reference_start_um=_start(reference),
                start_um=_start(camera),
                reference_to_stage=to_stage[reference_id],
                to_stage=to_stage.get(camera_id),
            )
    record = as_json(
        {
            **record_header(manifest, run_dir, task, kind=RECORD_KIND, prefix="camera-offset", model=_MODEL),
            "reference_camera": reference_id,
            "stage_camera_calibration": stage_id if reference_id in to_stage else None,
            "registration": registration,
            "cameras": cameras,
            "warnings": warnings,
            "software": software_version(),
        }
    )
    return write_calibration(record, render_camera_offset_report(record, overlays), output or run_dir / DEFAULT_OUTPUT)


def describe_offsets(record: Mapping[str, Any]) -> list[str]:
    """One line per camera of a camera-offset record."""
    lines = []
    for camera_id, camera in record["cameras"].items():
        offset = camera.get("offset_um")
        where = "no stage offset" if offset is None else "offset " + ", ".join(f"{v:.3f}" for v in offset) + " um"
        fit = camera.get("fit")
        how = "reference" if fit is None else f"{fit['arrangement']}, {fit['fitted']} fit on {fit['blocks']} blocks"
        lines.append(f"{camera_id}: {where} ({how})")
    return lines


def run_calibrate_cameras(
    run_dir: Path,
    *,
    output: Path | None,
    task: str | None,
    stage_calibration: Path | None,
    coarse_size: int,
    block_shape: tuple[int, int, int],
    max_blocks: int,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """CLI entry point; returns the process exit code."""
    try:
        files = calibrate_cameras_run(
            run_dir,
            output=output,
            task=task,
            stage_calibration=stage_calibration,
            coarse_size=coarse_size,
            block_shape=block_shape,
            max_blocks=max_blocks,
        )
    except (CalibrationError, OSError) as error:
        stderr.write(f"{error}\n")
        return 1
    record = json.loads(files.record.read_text(encoding="utf-8"))
    stdout.writelines(f"{line}\n" for line in describe_offsets(record))
    stdout.writelines(f"warning: {warning}\n" for warning in record["warnings"])
    stdout.write(f"wrote {files.record}\nwrote {files.report}\n")
    return 0
