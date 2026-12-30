"""``vxl calibrate-stage``: solve the stage-to-camera calibration from a run of shifted strips.

Reads the acquired frames of every strip of one task, registers each pair of strips per camera, and writes
``stage-camera-<date>-<time>.json`` with the matrices and ``.html`` with the report, named by when the run was
acquired. See `vxl.instrument.stage_camera` for the model.
"""

import datetime
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from ome_zarr_writer.array.ts import TSArrayReader
from ome_zarr_writer.dataset import OmeZarrDataset
from vxl_records.tform import ACQUISITION_RECORD, RESAMPLE_RECORD

from vxl._utils.files import write_whole
from vxl._utils.software import software_version
from vxl.instrument.calibration_report import render_stage_camera_report
from vxl.instrument.stage_camera import (
    CAMERA_AXES,
    STAGE_AXES,
    STRIP_LABELS,
    CameraVolume,
    FrameLine,
    as_json,
    calibrate_camera,
    describe,
    frame_line,
)

from .resample import CameraEvents, FreeRunPass, load_free_run_pass

RECORD_KIND = "stage_camera_calibration"
SCHEMA_VERSION = 1
DEFAULT_OUTPUT = "stage_camera"
_MODEL = (
    "sample position (stage um) = strip start position + camera_to_stage @ (frame, sensor_row, sensor_column); "
    "frames count from a strip's first frame inside its scan window, and its start position is the reported "
    "stage position at that frame"
)


class CalibrationError(ValueError):
    """The run does not hold what a calibration needs."""


@dataclass(frozen=True)
class CalibrationFiles:
    """A written calibration: its ID, the record file and the report beside it."""

    calibration_id: str
    record: Path
    report: Path


class _StoredFrames:
    """Frames ``first`` to ``last`` (exclusive) of an acquired dataset, read a block at a time."""

    def __init__(self, store: Path, first: int, last: int) -> None:
        self._reader = TSArrayReader(store / "0")
        self._first = first
        self.shape = (last - first, *self._reader.shape[-2:])

    def __getitem__(self, key: tuple[slice, ...], /) -> np.ndarray:
        frames, rows, columns = key
        start, stop, _ = frames.indices(self.shape[0])
        return self._reader.read_block(slice(self._first + start, self._first + stop), rows, columns)


@dataclass(frozen=True)
class Strip:
    """One strip of the task: its label, volume folder and pass, and what the run recorded of its position.

    ``window_um`` is the scan axis range the strip was planned over; the stage runs up to it and on past it.
    """

    label: str
    volume: str
    scan: FreeRunPass
    commanded_um: dict[str, float]
    reported_um: dict[str, float] | None
    window_um: tuple[float, float] | None
    image_ids: Mapping[str, Any]


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _planned_strips(manifest: Mapping[str, Any], task: str) -> bool:
    """Whether the run's snapshot of its plan holds ``task`` as a stage-to-camera calibration."""
    plan = _mapping(manifest.get("state_snapshot")).get("plan") or []
    return any(_mapping(entry).get("id") == task and _mapping(entry).get("kind") == RECORD_KIND for entry in plan)


def load_manifest(run_dir: Path) -> dict[str, Any]:
    """Read a run folder's ``manifest.json``."""
    try:
        return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CalibrationError(f"{run_dir} has no readable manifest.json: {error}") from error


def load_strips(run_dir: Path, manifest: Mapping[str, Any], task: str | None) -> tuple[str, list[Strip]]:
    """The strips of ``task``, or of the run's only task, in acquisition order, with the task's name."""
    volumes = [(index, _mapping(volume)) for index, volume in enumerate(manifest.get("volumes") or [], start=1)]
    tasks = sorted({str(volume.get("task")) for _, volume in volumes})
    if task is None:
        if len(tasks) != 1:
            raise CalibrationError(f"the run holds tasks {tasks}; name the calibration's with --task")
        task = tasks[0]
    chosen = [(index, volume) for index, volume in volumes if volume.get("task") == task]
    # A task made as a calibration holds the planned strips in order; any other is labelled by its folders.
    planned = _planned_strips(manifest, task) and len(chosen) == len(STRIP_LABELS)
    strips = []
    for order, (index, volume) in enumerate(chosen):
        name = f"{index:06d}"
        folder = run_dir / "volumes" / name / str(volume["profile"])
        try:
            scan = load_free_run_pass(folder)
        except (OSError, ValueError, KeyError) as error:
            raise CalibrationError(f"volume {name} has no readable free-run pass: {error}") from error
        recorded = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
        reported, line_scan = recorded.get("stage_position_um"), _mapping(recorded.get("line_scan"))
        low, high = line_scan.get("start"), line_scan.get("end")
        strips.append(
            Strip(
                label=STRIP_LABELS[order] if planned else name,
                volume=name,
                scan=scan,
                commanded_um={"x": float(volume["x"]), "y": float(volume["y"]), "z": float(volume["z_start"])},
                reported_um={axis: float(reported[axis]) for axis in STAGE_AXES} if reported else None,
                window_um=None if low is None or high is None else (float(low), float(high)),
                image_ids={
                    channel: _mapping(d).get("image_id") for channel, d in _mapping(volume.get("datasets")).items()
                },
            )
        )
    return task, strips


def _frames_store(folder: Path, channel: str) -> Path:
    """The dataset holding the frames as the camera delivered them."""
    kept = folder / "sensor-stream" / f"{channel}.ome.zarr"
    store = kept if kept.is_dir() else folder / f"{channel}.ome.zarr"
    if not store.is_dir():
        raise CalibrationError(f"{folder} holds no dataset for channel {channel}")
    if (store / RESAMPLE_RECORD).exists():
        raise CalibrationError(
            f"{store} holds resampled planes and the acquired frames were not kept; "
            "acquire the calibration with live resampling off or the sensor stream kept"
        )
    return store


def _sensor_to_store(store: Path) -> tuple[tuple[int, int], Mapping[str, Any] | None]:
    """How many sensor rows and columns one stored pixel spans, and the dataset's acquisition record if any."""
    path = store / ACQUISITION_RECORD
    if not path.exists():
        return (1, 1), None
    record = json.loads(path.read_text(encoding="utf-8"))
    rows, columns = 1, 1
    for step in record.get("steps") or []:
        if step.get("kind") in ("camera_binning", "software_binning"):
            rows, columns = rows * int(step["factor_yx"][0]), columns * int(step["factor_yx"][1])
    return (rows, columns), record


def _frame_positions(scan: FreeRunPass, camera: CameraEvents) -> np.ndarray:
    """The encoder's position along the scan at the middle of each stored frame's exposure; NaN when untimed."""
    with np.load(scan.events_path) as events:
        if "encoder_t_s" not in events or len(events["encoder_t_s"]) < 2:
            raise CalibrationError(f"{scan.events_path} holds no encoder trace")
        times, positions = events["encoder_t_s"], events["encoder_um"]
    middle = (camera.frame_start_s + camera.frame_end_s) / 2 + camera.delta_s
    return np.interp(middle, times, positions, left=np.nan, right=np.nan)


@dataclass(frozen=True)
class CameraStrip:
    """One camera's frames of one strip, and where they were taken.

    ``frames`` are the stored frames ``first`` to ``last`` (exclusive): those taken inside the scan window.
    ``line`` is the line through their positions along the scan, ``position_um`` the reported stage position
    at the first of them, ``binning_yx`` and ``region_offset_yx`` how stored pixels lie on the sensor, and
    ``pixel_um`` the stored pixel's nominal size. ``record`` is the dataset's acquisition record, if any.
    """

    channel: str
    frames: _StoredFrames
    first: int
    last: int
    line: FrameLine
    position_um: dict[str, float]
    binning_yx: tuple[int, int]
    region_offset_yx: tuple[int, int]
    pixel_um: tuple[float, float]
    record: Mapping[str, Any] | None

    @property
    def sensor_region(self) -> Mapping[str, Any] | None:
        steps = [] if self.record is None else self.record.get("steps") or []
        return next((step for step in steps if step.get("kind") == "sensor_region"), None)

    def entry(self, strip: Strip) -> dict[str, Any]:
        """What a calibration file says of these frames."""
        return {
            "label": strip.label,
            "volume": strip.volume,
            "image_id": strip.image_ids.get(self.channel),
            "start_um": [self.position_um[axis] for axis in STAGE_AXES],
            "frame_pitch_um": self.line.pitch_um,
            "frame_position_rms_um": self.line.rms_um,
            "first_frame": self.first,
            "frames": self.last - self.first,
        }


def camera_strip(strip: Strip, camera_id: str) -> CameraStrip:
    """Open ``camera_id``'s frames of ``strip`` and place them from what the pass recorded."""
    if (events := strip.scan.cameras.get(camera_id)) is None:
        raise CalibrationError(f"volume {strip.volume} has no frames from {camera_id}")
    store = _frames_store(strip.scan.directory, events.channel)
    binning, record = _sensor_to_store(store)
    positions = _frame_positions(strip.scan, events)
    # The camera also runs while the stage speeds up and slows down, where frames are not evenly spaced.
    low, high = strip.window_um or (-np.inf, np.inf)
    inside = np.flatnonzero((positions >= low) & (positions < high))
    if inside.size < 2:
        raise CalibrationError(f"volume {strip.volume} has no {camera_id} frames inside its scan window")
    first, last = int(inside[0]), int(inside[-1]) + 1
    line = frame_line(np.arange(last - first), positions[first:last])
    voxel = OmeZarrDataset.read_metadata(store).voxel_size
    found = CameraStrip(
        channel=events.channel,
        frames=_StoredFrames(store, first, last),
        first=first,
        last=last,
        line=line,
        position_um={**(strip.reported_um or strip.commanded_um), strip.scan.scan_axis: line.start_um},
        binning_yx=binning,
        region_offset_yx=(0, 0),
        pixel_um=(voxel.y, voxel.x),
        record=record,
    )
    region = found.sensor_region
    return found if region is None else replace(found, region_offset_yx=tuple(int(v) for v in region["offset_yx"]))


def unreported_positions(strips: Sequence[Strip]) -> list[str]:
    """A warning for each strip whose pass kept no reported stage position."""
    return [
        f"volume {strip.volume}: scan.json holds no reported stage position, so the commanded one stands in"
        for strip in strips
        if strip.reported_um is None
    ]


def _calibrate_camera(
    camera_id: str, strips: Sequence[Strip], nominal_angle: object, registration: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[str]]:
    warnings: list[str] = []
    found = [camera_strip(strip, camera_id) for strip in strips]
    record, binning = found[-1].record, found[-1].binning_yx
    volumes = [
        CameraVolume(
            label=strip.label,
            frames=camera.frames,
            position_um=np.array([camera.position_um[axis] for axis in STAGE_AXES]),
            binning=(1.0, float(camera.binning_yx[0]), float(camera.binning_yx[1])),
        )
        for strip, camera in zip(strips, found, strict=True)
    ]
    entries = [camera.entry(strip) for strip, camera in zip(strips, found, strict=True)]
    if record is None:
        warnings.append(
            f"{camera_id}: no acquisition record in its datasets, so stored pixels are taken as sensor pixels"
        )
    result = calibrate_camera(volumes, **registration)
    solution = result.solution
    for pair in result.pairs:
        if not pair["blocks"]:
            warnings.append(f"{camera_id}: {pair['a']} → {pair['b']} rests on the binned strips alone; no block agreed")
    lengths = np.linalg.norm(solution.residual_um, axis=1)
    repeat = next(
        (pair for pair in result.pairs if (pair["a"], pair["b"]) == (STRIP_LABELS[0], STRIP_LABELS[-1])), None
    )
    events = strips[0].scan.cameras[camera_id]
    return (
        {
            "channel": events.channel,
            "camera": None if record is None else record.get("camera"),
            "sensor_region": found[0].sensor_region,
            "stored_binning_yx": list(binning),
            "line_time_s": events.line_time_s,
            "readout_order": events.readout_order,
            "camera_to_stage": solution.camera_to_stage,
            "stage_to_camera": solution.stage_to_camera,
            "geometry": describe(solution.camera_to_stage, scan_axis=strips[0].scan.scan_axis),
            "nominal": {
                "encoder_frame_pitch_um": abs(float(np.mean([entry["frame_pitch_um"] for entry in entries]))),
                "sensor_pixel_um": {
                    "row": found[0].pixel_um[0] / binning[0],
                    "column": found[0].pixel_um[1] / binning[1],
                },
                "sheet_angle_deg": nominal_angle if isinstance(nominal_angle, int | float) else None,
            },
            "strips": entries,
            "pairs": result.pairs,
            "residual_rms_um": float(np.sqrt(np.mean(lengths**2))),
            "residual_max_um": float(lengths.max()),
            # What the image saw between the first strip and its repeat that the reported positions do not hold.
            "repeat_um": None if repeat is None else -repeat["residual_um"],
        },
        result.previews,
        warnings,
    )


def record_header(
    manifest: Mapping[str, Any], run_dir: Path, task: str, *, kind: str, prefix: str, model: str
) -> dict[str, Any]:
    """The start of a calibration file: its ID, named by when the run was acquired, and where it came from."""
    acquired = datetime.datetime.fromisoformat(str(manifest["created_at"]))
    hardware = _mapping(manifest.get("hardware_snapshot"))
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "calibration_id": f"{prefix}-{acquired:%Y%m%d-%H%M%S}",
        "acquired_at": acquired.isoformat(),
        "analyzed_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
        "instrument": manifest.get("instrument"),
        "acquisition_id": _mapping(manifest.get("tracker")).get("acquisition_id"),
        "run_id": manifest.get("id"),
        "run": run_dir.name,
        "task": task,
        "model": model,
        "stage": {"axes": list(STAGE_AXES), "unit": "micrometer", "devices": _mapping(hardware.get("stage"))},
        "camera_axes": list(CAMERA_AXES),
    }


def write_calibration(record: Mapping[str, Any], report: str, out_dir: Path) -> CalibrationFiles:
    """Write a calibration file and its report into ``out_dir``, named by the record's ID."""
    calibration_id = record["calibration_id"]
    files = CalibrationFiles(calibration_id, out_dir / f"{calibration_id}.json", out_dir / f"{calibration_id}.html")
    earlier = json.loads(files.record.read_text(encoding="utf-8")) if files.record.exists() else None
    if earlier is not None and earlier.get("task") != record["task"]:
        # The ID names the run, so a second calibration task of one run would replace the first's file.
        raise CalibrationError(f"{files.record} holds another task's calibration; give this one its own --output")
    write_whole(files.record, f"{json.dumps(record, indent=2)}\n")
    write_whole(files.report, report)
    return files


def calibrate_run(
    run_dir: Path,
    *,
    output: Path | None = None,
    task: str | None = None,
    coarse_size: int = 160,
    block_shape: tuple[int, int, int] = (64, 256, 256),
    max_blocks: int = 12,
) -> CalibrationFiles:
    """Solve the stage-to-camera calibration from the strips of one task of a run and write it.

    Args:
        run_dir: Run folder holding ``manifest.json`` and ``volumes/``.
        output: Folder for the calibration file and its report (default: ``<run_dir>/stage_camera``).
        task: The task whose volumes are the strips (default: the run's only task).
        coarse_size: Largest side, in voxels, of the binned strips registered first.
        block_shape: Shape, in stored voxels, of the full-resolution blocks that refine each registration.
        max_blocks: Most blocks used per pair of strips.

    Raises:
        CalibrationError: The run lacks the strips, frames or positions the calibration needs.
    """
    manifest = load_manifest(run_dir)
    task, strips = load_strips(run_dir, manifest, task)
    if len({strip.scan.directory.name for strip in strips}) != 1:
        raise CalibrationError(f"task '{task}' needs strips of exactly one profile")
    if len(strips) < 4:
        raise CalibrationError(f"task '{task}' has {len(strips)} strips; a calibration needs at least 4")
    scan = strips[0].scan
    if len({(strip.scan.scan_axis, strip.scan.scan_direction) for strip in strips}) != 1:
        raise CalibrationError("the strips were not all scanned along one axis in one direction")
    warnings = unreported_positions(strips)
    registration = {"coarse_size": coarse_size, "block_shape": block_shape, "max_blocks": max_blocks}
    state = _mapping(manifest.get("state_snapshot"))
    cameras: dict[str, Any] = {}
    previews: dict[str, dict[str, np.ndarray]] = {}
    try:
        for camera_id in scan.cameras:
            cameras[camera_id], previews[camera_id], found = _calibrate_camera(
                camera_id, strips, _mapping(state.get("output")).get("sheet_angle_deg"), registration
            )
            warnings += found
    except ValueError as error:
        raise CalibrationError(str(error)) from error

    record = as_json(
        {
            **record_header(manifest, run_dir, task, kind=RECORD_KIND, prefix="stage-camera", model=_MODEL),
            "scan": {
                "axis": scan.scan_axis,
                "direction": scan.scan_direction,
                "stage_speed_um_s": scan.free_run.get("stage_speed_um_s"),
                "dwell_time_ms": scan.free_run.get("dwell_time_ms"),
                "plane_spacing_um": scan.free_run.get("plane_spacing_um"),
            },
            "volumes": [
                {
                    "label": strip.label,
                    "volume": strip.volume,
                    "commanded_um": strip.commanded_um,
                    "reported_um": strip.reported_um,
                }
                for strip in strips
            ],
            "registration": registration,
            "cameras": cameras,
            "warnings": warnings,
            "software": software_version(),
        }
    )
    return write_calibration(record, render_stage_camera_report(record, previews), output or run_dir / DEFAULT_OUTPUT)


def run_calibrate_stage(
    run_dir: Path,
    *,
    output: Path | None,
    task: str | None,
    coarse_size: int,
    block_shape: tuple[int, int, int],
    max_blocks: int,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """CLI entry point; returns the process exit code."""
    try:
        files = calibrate_run(
            run_dir, output=output, task=task, coarse_size=coarse_size, block_shape=block_shape, max_blocks=max_blocks
        )
    except (CalibrationError, OSError) as error:
        stderr.write(f"{error}\n")
        return 1
    record = json.loads(files.record.read_text(encoding="utf-8"))
    for camera_id, camera in record["cameras"].items():
        geometry = camera["geometry"]
        stdout.write(
            f"{camera_id}: {geometry['frame_pitch_um']:.4f} um/frame, "
            f"{geometry['sensor_pixel_um']['row']:.4f} x {geometry['sensor_pixel_um']['column']:.4f} um/pixel, "
            f"sheet {geometry['sheet_angle_deg']:.2f} deg, residual {camera['residual_rms_um']:.3f} um RMS\n"
        )
    stdout.writelines(f"warning: {warning}\n" for warning in record["warnings"])
    stdout.write(f"wrote {files.record}\nwrote {files.report}\n")
    return 0
