"""``vxl calibrate-stage``: solve the stage-to-camera calibration from a run of shifted strips.

Reads the acquired frames of every strip of one task, registers each pair of strips per camera, and writes
``stage-camera-<date>-<time>.json`` with the matrices and ``.html`` with the report, named by when the run was
acquired. See `vxl.instrument.stage_camera` for the model.
"""

import datetime
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from ome_zarr_writer.array.ts import TSArrayReader
from ome_zarr_writer.dataset import OmeZarrDataset
from vxl_records.tform import ACQUISITION_RECORD, RESAMPLE_RECORD

from vxl._utils.files import write_whole
from vxl._utils.software import software_version
from vxl.instrument.stage_camera import (
    CAMERA_AXES,
    STAGE_AXES,
    STRIP_LABELS,
    CameraCalibration,
    CameraPairOffset,
    CameraVolume,
    PairPictures,
    TimingModel,
    as_json,
    calibrate_camera,
    describe,
    frame_line,
    nominal_camera_to_stage,
    solve_camera_offset,
)
from vxl.instrument.stage_camera_report import render_report

from .resample import CameraEvents, FreeRunPass, load_free_run_pass

logger = logging.getLogger(__name__)

RECORD_KIND = "stage_camera_calibration"
SCHEMA_VERSION = 1
DEFAULT_OUTPUT = "stage_camera"
_MODEL = (
    "sample position (stage um) = strip start position + camera_to_stage @ (frame, sensor_row, sensor_column); "
    "frames count from a strip's first frame inside its scan window, and its start position is the reported "
    "stage position at that frame"
)


class CalibrationError(ValueError):
    """The run does not hold what a stage-to-camera calibration needs."""


@dataclass(frozen=True)
class CalibrationFiles:
    """A written calibration: its ID, the record file, the report beside it, and solved camera results."""

    calibration_id: str
    record: Path
    report: Path
    results: Mapping[str, CameraCalibration] = field(default_factory=dict)
    channels: Mapping[str, str] = field(default_factory=dict)
    camera_offsets: tuple[CameraPairOffset, ...] = ()


class _StoredFrames:
    """Frames ``first`` to ``last`` (exclusive) of an acquired dataset, read a block at a time."""

    def __init__(self, store: Path, first: int, last: int, cache_bytes: int) -> None:
        # The blocks that refine a registration come back to the same few chunks, which are large.
        self._reader = TSArrayReader(store / "0", cache_bytes=cache_bytes)
        self._first = first
        self.shape = (last - first, *self._reader.shape[-2:])

    def __getitem__(self, key: tuple[slice, ...], /) -> np.ndarray:
        frames, rows, columns = key
        start, stop, _ = frames.indices(self.shape[0])
        return self._reader.read_block(slice(self._first + start, self._first + stop), rows, columns)


@dataclass(frozen=True)
class _TriggeredCamera:
    """One camera's stored channel and per-frame encoder positions from a TTL-triggered pass."""

    channel: str
    positions_um: np.ndarray


@dataclass(frozen=True)
class _TriggeredPass:
    """A TTL-triggered continuous pass loaded from ``scan.json`` and its dataset records."""

    directory: Path
    scan_axis: str
    scan_direction: int
    cameras: Mapping[str, _TriggeredCamera]
    stage_speed_um_s: float | None
    plane_spacing_um: float | None


type _CalibrationPass = FreeRunPass | _TriggeredPass


@dataclass(frozen=True)
class _Strip:
    """One strip of the task: its label, volume folder and pass, and what the run recorded of its position.

    ``window_um`` is the scan axis range the strip was planned over; the stage runs up to it and on past it.
    """

    label: str
    volume: str
    scan: _CalibrationPass
    commanded_um: dict[str, float]
    reported_um: dict[str, float] | None
    window_um: tuple[float, float] | None
    image_ids: Mapping[str, Any]
    optics: Mapping[str, Any] = field(default_factory=dict)


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _load_triggered_pass(
    folder: Path,
    recorded: Mapping[str, Any],
    manifest: Mapping[str, Any],
    volume: Mapping[str, Any],
) -> _TriggeredPass:
    """Load a TTL-triggered continuous pass from ``scan.json`` (using recorded per-frame encoder positions)."""
    line_scan = _mapping(recorded.get("line_scan"))
    plan = _mapping(recorded.get("plan"))
    low, high = line_scan.get("start"), line_scan.get("end")
    spacing = line_scan.get("spacing") or plan.get("z_step")
    if not isinstance(spacing, int | float) or spacing <= 0:
        raise CalibrationError(f"{folder / 'scan.json'} is neither a free-run pass nor a continuous line scan")
    scan_axis = str(line_scan.get("axis") or "x")
    direction = -1 if isinstance(low, int | float) and isinstance(high, int | float) and high < low else 1
    speed = plan.get("speed")
    rec_frames = _mapping(_mapping(recorded.get("recorded")).get("frames"))
    manifest_channels = _mapping(_mapping(_mapping(manifest.get("state_snapshot")).get("imaging")).get("channels"))

    cameras: dict[str, _TriggeredCamera] = {}
    for channel in _mapping(volume.get("datasets")):
        store = _frames_store(folder, str(channel))
        _, acq = _sensor_to_store(store)
        cam_id = _mapping(_mapping(acq).get("camera")).get("id") if acq is not None else None
        if not isinstance(cam_id, str) or not cam_id:
            cam_id = _mapping(manifest_channels.get(channel)).get("detection")
        if not isinstance(cam_id, str) or not cam_id:
            continue
        raw_entries = rec_frames.get(cam_id)
        if isinstance(raw_entries, list) and len(raw_entries) >= 2:
            positions = np.array([float(_mapping(item)["position"]) for item in raw_entries], dtype=np.float64)
        else:
            n_frames = TSArrayReader(store / "0", cache_bytes=1 << 20).shape[-3]
            start_pos = float(low) if isinstance(low, int | float) else float(plan.get("z_start") or 0.0)
            positions = start_pos + float(direction) * float(spacing) * np.arange(n_frames, dtype=np.float64)
        cameras[cam_id] = _TriggeredCamera(channel=str(channel), positions_um=positions)
    if not cameras:
        raise CalibrationError(f"{folder} holds no camera datasets for a triggered pass")
    return _TriggeredPass(
        directory=folder,
        scan_axis=scan_axis,
        scan_direction=direction,
        cameras=cameras,
        stage_speed_um_s=float(speed) if isinstance(speed, int | float) else None,
        plane_spacing_um=float(spacing),
    )


def _planned_strips(manifest: Mapping[str, Any], task: str) -> bool:
    """Whether the run's snapshot of its plan holds ``task`` as a stage-to-camera calibration."""
    plan = _mapping(manifest.get("state_snapshot")).get("plan") or []
    return any(_mapping(entry).get("id") == task and _mapping(entry).get("kind") == RECORD_KIND for entry in plan)


def _strips(run_dir: Path, manifest: Mapping[str, Any], task: str | None) -> tuple[str, list[_Strip]]:
    volumes = [(index, _mapping(volume)) for index, volume in enumerate(manifest.get("volumes") or [], start=1)]
    tasks = sorted({str(volume.get("task")) for _, volume in volumes})
    if task is None:
        if len(tasks) != 1:
            raise CalibrationError(f"the run holds tasks {tasks}; name the calibration's with --task")
        task = tasks[0]
    chosen = [(index, volume) for index, volume in volumes if volume.get("task") == task]
    if len({volume.get("profile") for _, volume in chosen}) != 1:
        raise CalibrationError(f"task '{task}' needs strips of exactly one profile")
    # A task made as a calibration holds the planned strips in order; any other is labelled by its folders.
    planned = _planned_strips(manifest, task) and len(chosen) == len(STRIP_LABELS)
    strips = []
    for order, (index, volume) in enumerate(chosen):
        name = f"{index:06d}"
        folder = run_dir / "volumes" / name / str(volume["profile"])
        try:
            recorded = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise CalibrationError(f"volume {name} has no readable scan.json: {error}") from error
        try:
            scan: _CalibrationPass = (
                load_free_run_pass(folder)
                if recorded.get("mode") == "free_run"
                else _load_triggered_pass(folder, recorded, manifest, volume)
            )
        except (OSError, ValueError, KeyError) as error:
            raise CalibrationError(f"volume {name} has no readable continuous pass: {error}") from error
        reported, line_scan = recorded.get("stage_position_um"), _mapping(recorded.get("line_scan"))
        low, high = line_scan.get("start"), line_scan.get("end")
        strips.append(
            _Strip(
                label=STRIP_LABELS[order] if planned else name,
                volume=name,
                scan=scan,
                commanded_um={"x": float(volume["x"]), "y": float(volume["y"]), "z": float(volume["z_start"])},
                reported_um={axis: float(reported[axis]) for axis in STAGE_AXES} if reported else None,
                window_um=None if low is None or high is None else (float(low), float(high)),
                image_ids={
                    channel: _mapping(d).get("image_id") for channel, d in _mapping(volume.get("datasets")).items()
                },
                optics=_mapping(recorded.get("optics")),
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


def _sensor_geometry(record: Mapping[str, Any] | None) -> tuple[tuple[int, int] | None, tuple[int, int]]:
    """Whole-sensor ``(rows, cols)`` and ROI ``offset_yx`` from ``acquisition.json``, if present."""
    if record is None:
        return None, (0, 0)
    cam = _mapping(record.get("camera"))
    shape = cam.get("sensor_shape_yx")
    sensor_shape = (
        (int(shape[0]), int(shape[1]))
        if isinstance(shape, Sequence) and len(shape) == 2 and all(isinstance(v, int | float) for v in shape)
        else None
    )
    region = next((step for step in record.get("steps") or [] if _mapping(step).get("kind") == "sensor_region"), None)
    raw_offset = _mapping(region).get("offset_yx")
    offset = (
        (int(raw_offset[0]), int(raw_offset[1]))
        if isinstance(raw_offset, Sequence)
        and len(raw_offset) == 2
        and all(isinstance(v, int | float) for v in raw_offset)
        else (0, 0)
    )
    return sensor_shape, offset


def _timing_model(
    scan: _CalibrationPass,
    camera_id: str,
    binning_row: int,
    record: Mapping[str, Any] | None,
) -> TimingModel:
    """Build the explicit row/exposure timing model assumed by the calibration solve."""
    cam_mode = (
        next((step for step in record.get("steps") or [] if _mapping(step).get("kind") == "camera_mode"), None)
        if record is not None
        else None
    )
    raw_mode_line = _mapping(cam_mode).get("line_time_s")
    if isinstance(scan, _TriggeredPass):
        line_time_s = float(raw_mode_line) if isinstance(raw_mode_line, int | float) and raw_mode_line > 0 else 0.0
        line_time_source = "reported" if line_time_s > 0.0 else "default_zero"
        readout_order = str(_mapping(cam_mode).get("readout_order") or "top_down")
        readout_order_source = "reported" if _mapping(cam_mode).get("readout_order") else "nominal"
        return TimingModel(
            line_time_s=line_time_s,
            line_time_source=line_time_source,
            readout_order=readout_order,
            readout_order_source=readout_order_source,
            delta_s=0.0,
            delta_s_source="nominal",
            stage_speed_um_s=scan.stage_speed_um_s,
            rolling_shutter_compensated=line_time_s > 0.0 and scan.stage_speed_um_s is not None,
        )

    events = scan.cameras[camera_id]
    cam_entry = _mapping(_mapping(scan.free_run.get("cameras")).get(camera_id))
    cal = _mapping(cam_entry.get("calibration"))
    sources = _mapping(cal.get("sources"))
    fallback_source = str(cal.get("source") or events.calibration_source or "nominal")

    # Prefer sensor-row line_time_s from acquisition.json camera_mode step when reported; else unbin stored line_time_s.
    if isinstance(raw_mode_line, int | float) and raw_mode_line > 0:
        line_time_s = float(raw_mode_line)
        line_time_source = str(sources.get("line_time_s") or "reported")
    else:
        line_time_s = float(events.line_time_s) / max(1, binning_row)
        line_time_source = str(sources.get("line_time_s") or fallback_source)
    if line_time_s == 0.0 and line_time_source in ("nominal", ""):
        line_time_source = "default_zero"

    raw_speed = scan.free_run.get("stage_speed_um_s")
    stage_speed = float(raw_speed) if isinstance(raw_speed, int | float) else None
    return TimingModel(
        line_time_s=line_time_s,
        line_time_source=line_time_source,
        readout_order=events.readout_order,
        readout_order_source=str(sources.get("readout_order") or fallback_source),
        delta_s=float(events.delta_s),
        delta_s_source=str(sources.get("delta_s") or fallback_source),
        stage_speed_um_s=stage_speed,
        rolling_shutter_compensated=line_time_s > 0.0 and stage_speed is not None,
    )


# Told of each registered pair: the camera, its channel, the two strips' labels and the pair's pictures.
OnPair = Callable[[str, str, str, str, PairPictures], None]


def _calibrate_camera(
    camera_id: str,
    strips: Sequence[_Strip],
    nominal_angle: object,
    registration: Mapping[str, Any],
    on_pair: OnPair | None,
    cache_bytes: int,
) -> tuple[dict[str, Any], CameraCalibration, list[str]]:
    warnings: list[str] = []
    volumes, entries, pixels = [], [], []
    record: Mapping[str, Any] | None = None
    binning = (1, 1)
    for strip in strips:
        if (events := strip.scan.cameras.get(camera_id)) is None:
            raise CalibrationError(f"volume {strip.volume} has no frames from {camera_id}")
        store = _frames_store(strip.scan.directory, events.channel)
        binning, record = _sensor_to_store(store)
        if isinstance(strip.scan, FreeRunPass) and isinstance(events, CameraEvents):
            positions = _frame_positions(strip.scan, events)
            # The camera also runs while the stage speeds up and slows down, where frames are not evenly spaced.
            low, high = strip.window_um or (-np.inf, np.inf)
            inside = np.flatnonzero((positions >= low) & (positions < high))
            if inside.size < 2:
                raise CalibrationError(f"volume {strip.volume} has no {camera_id} frames inside its scan window")
            first, last = int(inside[0]), int(inside[-1]) + 1
            frames = _StoredFrames(store, first, last, cache_bytes)
        else:
            if not isinstance(events, _TriggeredCamera):
                raise CalibrationError(f"volume {strip.volume} has unexpected camera pass type for {camera_id}")
            positions = events.positions_um
            reader = TSArrayReader(store / "0", cache_bytes=1 << 20)
            first, last = 0, min(len(positions), reader.shape[-3])
            if last < 2:
                raise CalibrationError(f"volume {strip.volume} has fewer than 2 triggered frames for {camera_id}")
            frames = _StoredFrames(store, first, last, cache_bytes)
        line = frame_line(np.arange(last - first), positions[first:last])
        held = strip.reported_um or strip.commanded_um
        position = {**held, strip.scan.scan_axis: line.start_um}
        voxel = OmeZarrDataset.read_metadata(store).voxel_size
        theo = _mapping(_mapping(strip.optics.get(camera_id)).get("theoretical_pixel_size_um"))
        if isinstance(theo.get("row"), int | float) and isinstance(theo.get("column"), int | float):
            pixels.append((float(theo["row"]), float(theo["column"])))
        else:
            pixels.append((voxel.y / binning[0], voxel.x / binning[1]))
        volumes.append(
            CameraVolume(
                label=strip.label,
                frames=frames,
                position_um=np.array([position[axis] for axis in STAGE_AXES]),
                binning=(1.0, float(binning[0]), float(binning[1])),
            )
        )
        entries.append(
            {
                "label": strip.label,
                "volume": strip.volume,
                "image_id": strip.image_ids.get(events.channel),
                "start_um": [position[axis] for axis in STAGE_AXES],
                "frame_pitch_um": line.pitch_um,
                "frame_position_rms_um": line.rms_um,
                "first_frame": first,
                "frames": last - first,
            }
        )
    if record is None:
        warnings.append(
            f"{camera_id}: no acquisition record in its datasets, so stored pixels are taken as sensor pixels"
        )
    channel = strips[0].scan.cameras[camera_id].channel
    signed_encoder_pitch = float(np.mean([entry["frame_pitch_um"] for entry in entries]))
    encoder_pitch = abs(signed_encoder_pitch)
    sheet_angle = float(nominal_angle) if isinstance(nominal_angle, int | float) else None
    scan_axis = strips[0].scan.scan_axis
    sensor_shape_yx, sensor_offset_yx = _sensor_geometry(record)
    timing = _timing_model(strips[0].scan, camera_id, binning[0], record)
    logger.info("Stage-to-camera calibration: reading and registering %d strips of %s", len(volumes), camera_id)
    result = calibrate_camera(
        volumes,
        on_pair=None if on_pair is None else lambda a, b, pictures: on_pair(camera_id, channel, a, b, pictures),
        expected_matrix=lambda c2s: nominal_camera_to_stage(
            c2s,
            frame_pitch_um=encoder_pitch,
            pixel_row_um=pixels[0][0],
            pixel_col_um=pixels[0][1],
            sheet_angle_deg=sheet_angle,
            scan_axis=scan_axis,
        ),
        encoder_frame_pitch_um=signed_encoder_pitch,
        scan_axis=scan_axis,
        timing_model=timing,
        sensor_shape_yx=sensor_shape_yx,
        sensor_offset_yx=sensor_offset_yx,
        **registration,
    )
    solution = result.solution
    for pair in result.pairs:
        if pair.get("excluded"):
            warnings.append(
                f"{camera_id}: {pair['a']} → {pair['b']} failed cycle-consistency and was excluded from the fit"
            )
        elif pair.get("recovered"):
            warnings.append(
                f"{camera_id}: {pair['a']} → {pair['b']} hit a false coarse peak and was re-refined from loop closure"
            )
        if not pair["blocks"]:
            warnings.append(f"{camera_id}: {pair['a']} → {pair['b']} rests on the binned strips alone; no block agreed")
    lengths = np.linalg.norm(solution.residual_um, axis=1)
    rms_um = float(np.sqrt(np.mean(lengths**2)))
    if rms_um > 5.0:
        warnings.append(f"{camera_id}: high fit residual ({rms_um:.2f} um RMS); inspect pair overlays before accepting")
    repeat = next(
        (pair for pair in result.pairs if (pair["a"], pair["b"]) == (STRIP_LABELS[0], STRIP_LABELS[-1])), None
    )
    events = strips[0].scan.cameras[camera_id]
    uncertainty = (
        {
            "camera_to_stage_se": solution.camera_to_stage_se,
            "sensor_to_stage_se": solution.sensor_to_stage_se,
            "sensor_pixel_se_um": (
                None
                if solution.pixel_size_se_um is None
                else {"row": solution.pixel_size_se_um[0], "column": solution.pixel_size_se_um[1]}
            ),
            "sheet_angle_se_deg": solution.sheet_angle_se_deg,
        }
        if solution.camera_to_stage_se is not None
        else None
    )
    frame_step_check = {
        "encoder_um": encoder_pitch,
        "image_implied_um": solution.frame_step_check_um,
        "diff_pct": solution.frame_step_diff_pct,
    }
    return (
        {
            "channel": events.channel,
            "camera": None if record is None else record.get("camera"),
            "sensor_region": None
            if record is None
            else next((step for step in record.get("steps") or [] if step.get("kind") == "sensor_region"), None),
            "stored_binning_yx": list(binning),
            "line_time_s": timing.line_time_s,
            "readout_order": timing.readout_order,
            "timing_model": timing.as_dict(),
            "camera_to_stage": solution.camera_to_stage,
            "sensor_to_stage": solution.sensor_to_stage,
            "stage_to_camera": solution.stage_to_camera,
            "uncertainty": uncertainty,
            "frame_step_check": frame_step_check,
            "keystone": None if result.keystone is None else result.keystone.as_dict(),
            "geometry": describe(solution.camera_to_stage, scan_axis=strips[0].scan.scan_axis),
            "nominal": {
                "encoder_frame_pitch_um": encoder_pitch,
                "sensor_pixel_um": {"row": pixels[0][0], "column": pixels[0][1]},
                "sheet_angle_deg": nominal_angle if isinstance(nominal_angle, int | float) else None,
            },
            "strips": entries,
            "pairs": result.pairs,
            "residual_rms_um": float(np.sqrt(np.mean(lengths**2))),
            "residual_max_um": float(lengths.max()),
            # What the image saw between the first strip and its repeat that the reported positions do not hold.
            "repeat_um": None if repeat is None else -repeat["residual_um"],
        },
        result,
        warnings,
    )


def calibrate_run(
    run_dir: Path,
    *,
    output: Path | None = None,
    task: str | None = None,
    coarse_size: int = 160,
    block_shape: tuple[int, int, int] = (64, 256, 256),
    max_blocks: int = 24,
    cache_gb: float = 8.0,
    on_pair: OnPair | None = None,
) -> CalibrationFiles:
    """Solve the stage-to-camera calibration from the strips of one task of a run and write it.

    Args:
        run_dir: Run folder holding ``manifest.json`` and ``volumes/``.
        output: Folder for the calibration file and its report (default: ``<run_dir>/stage_camera``).
        task: The task whose volumes are the strips (default: the run's only task).
        coarse_size: Largest side, in voxels, of the binned strips registered first.
        block_shape: Shape, in stored voxels, of the full-resolution blocks that refine each registration.
        max_blocks: Most blocks used per pair of strips.
        cache_gb: Most memory, per strip, for decoded chunks kept between block reads.
        on_pair: Called as each pair of strips is registered, to show progress.

    Raises:
        CalibrationError: The run lacks the strips, frames or positions the calibration needs.
    """
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CalibrationError(f"{run_dir} has no readable manifest.json: {error}") from error
    task, strips = _strips(run_dir, manifest, task)
    if len(strips) < 4:
        raise CalibrationError(f"task '{task}' has {len(strips)} strips; a calibration needs at least 4")
    scan = strips[0].scan
    if len({(strip.scan.scan_axis, strip.scan.scan_direction) for strip in strips}) != 1:
        raise CalibrationError("the strips were not all scanned along one axis in one direction")
    warnings = [
        f"volume {strip.volume}: scan.json holds no reported stage position, so the commanded one stands in"
        for strip in strips
        if strip.reported_um is None
    ]
    registration = {"coarse_size": coarse_size, "block_shape": block_shape, "max_blocks": max_blocks}
    state, hardware = _mapping(manifest.get("state_snapshot")), _mapping(manifest.get("hardware_snapshot"))
    cameras: dict[str, Any] = {}
    results: dict[str, CameraCalibration] = {}
    try:
        for camera_id in scan.cameras:
            cameras[camera_id], results[camera_id], found = _calibrate_camera(
                camera_id,
                strips,
                _mapping(state.get("output")).get("sheet_angle_deg"),
                registration,
                on_pair,
                int(cache_gb * 2**30),
            )
            warnings += found
    except ValueError as error:
        raise CalibrationError(str(error)) from error

    camera_offsets: list[CameraPairOffset] = []
    camera_ids = list(results)
    if len(camera_ids) >= 2:
        ref_id = camera_ids[0]
        for other_id in camera_ids[1:]:
            logger.info("Stage-to-camera calibration: solving inter-camera offset %s -> %s", ref_id, other_id)
            try:
                pair_offset = solve_camera_offset(ref_id, results[ref_id], other_id, results[other_id])
            except (ValueError, np.linalg.LinAlgError) as error:
                warnings.append(f"{other_id} vs {ref_id}: inter-camera offset failed ({error})")
                continue
            camera_offsets.append(pair_offset)
            max_scatter = float(np.max(pair_offset.offset_scatter_um))
            if max_scatter > 2.0:
                warnings.append(
                    f"{other_id} vs {ref_id}: high inter-camera offset scatter ({max_scatter:.2f} um); "
                    "inspect inter-camera overlays before accepting"
                )
            min_peak = min(float(entry["peak"]) for entry in pair_offset.strips)
            if min_peak < 5.0:
                warnings.append(
                    f"{other_id} vs {ref_id}: weak inter-camera correlation peak ({min_peak:.1f}); check field overlap"
                )

    acquired = datetime.datetime.fromisoformat(str(manifest["created_at"]))
    calibration_id = f"stage-camera-{acquired:%Y%m%d-%H%M%S}"
    record = {
        "schema_version": SCHEMA_VERSION,
        "kind": RECORD_KIND,
        "calibration_id": calibration_id,
        "acquired_at": acquired.isoformat(),
        "analyzed_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
        "instrument": manifest.get("instrument"),
        "acquisition_id": _mapping(manifest.get("tracker")).get("acquisition_id"),
        "run_id": manifest.get("id"),
        "run": run_dir.name,
        "task": task,
        "model": _MODEL,
        "stage": {"axes": list(STAGE_AXES), "unit": "micrometer", "devices": _mapping(hardware.get("stage"))},
        "camera_axes": list(CAMERA_AXES),
        "scan": {
            "mode": "free_run" if isinstance(scan, FreeRunPass) else "triggered",
            "axis": scan.scan_axis,
            "direction": scan.scan_direction,
            "stage_speed_um_s": (
                scan.free_run.get("stage_speed_um_s") if isinstance(scan, FreeRunPass) else scan.stage_speed_um_s
            ),
            "dwell_time_ms": scan.free_run.get("dwell_time_ms") if isinstance(scan, FreeRunPass) else None,
            "plane_spacing_um": (
                scan.free_run.get("plane_spacing_um") if isinstance(scan, FreeRunPass) else scan.plane_spacing_um
            ),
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
        "camera_offsets": [item.as_dict() for item in camera_offsets],
        "warnings": warnings,
        "software": software_version(),
    }
    record = as_json(record)
    out_dir = output or run_dir / DEFAULT_OUTPUT
    files = CalibrationFiles(
        calibration_id,
        out_dir / f"{calibration_id}.json",
        out_dir / f"{calibration_id}.html",
        results=results,
        channels={cam_id: str(cam["channel"]) for cam_id, cam in cameras.items()},
        camera_offsets=tuple(camera_offsets),
    )
    if files.record.exists() and json.loads(files.record.read_text(encoding="utf-8")).get("task") != task:
        # The ID names the run, so a second calibration task of one run would replace the first's file.
        raise CalibrationError(f"{files.record} holds another task's calibration; give this one its own --output")
    write_whole(files.record, f"{json.dumps(record, indent=2)}\n")
    write_whole(files.report, render_report(record, results, camera_offsets=camera_offsets))
    return files


def run_calibrate_stage(
    run_dir: Path,
    *,
    output: Path | None,
    task: str | None,
    coarse_size: int,
    block_shape: tuple[int, int, int],
    max_blocks: int,
    cache_gb: float,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """CLI entry point; returns the process exit code."""
    try:
        files = calibrate_run(
            run_dir,
            output=output,
            task=task,
            coarse_size=coarse_size,
            block_shape=block_shape,
            max_blocks=max_blocks,
            cache_gb=cache_gb,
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
    for offset in record.get("camera_offsets") or []:
        ctr = ", ".join(f"{v:.3f}" for v in offset["offset_center_um"])
        org = ", ".join(f"{v:.3f}" for v in offset["offset_origin_um"])
        scat = ", ".join(f"{v:.3f}" for v in offset["offset_scatter_um"])
        stdout.write(
            f"{offset['camera']} vs {offset['reference']}: "
            f"center offset ({ctr}) ± ({scat}) um, origin offset ({org}) um\n"
        )
    stdout.writelines(f"warning: {warning}\n" for warning in record["warnings"])
    stdout.write(f"wrote {files.record}\nwrote {files.report}\n")
    return 0
