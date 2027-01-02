"""``vxl resample``: build C1 stage-plane datasets from a stored free-run pass.

Writes per camera: ``<channel>.ome.zarr`` (C1), ``<channel>.coverage.npz``, ``<channel>.resample.json``,
and (unless disabled) ``<channel>.2d.ome.zarr`` and ``<channel>.overview.ome.zarr``. Provenance is stored
in ``tform/voxel/resample.json`` (C1) and ``tform/voxel/tform_track.json`` (2D pictures) using relative
paths. C1 also holds ``tform/voxel/source_acquisition.json``, a copy of the acquired dataset's record. Outputs
are staged inside the output directory and renamed into place only when complete.
"""

import datetime
import json
import math
import os
import secrets
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np
from ome_zarr_writer import Local, WriterSettings
from ome_zarr_writer.dataset import OmeZarrDataset
from ome_zarr_writer.resample import (
    READOUT_ORDERS,
    RESAMPLING_METHOD,
    CalibratedGeometry,
    FrameTiming,
    KeystoneSpec,
    OutputFrame,
    Projection,
    ReadoutOrder,
    ResampleResult,
    TimeModel,
    resample_dataset,
    time_model,
)
from ome_zarr_writer.sizing import RingSizingError
from vxl_records import new_image_id
from vxl_records.tform import (
    ACQUISITION_RECORD,
    CALIBRATION_RECORD,
    RESAMPLE_RECORD,
    SOURCE_ACQUISITION_RECORD,
    TFORM_TRACK_RECORD,
)
from vxl_records.tform.acquisition import acquisition_record_copy, stored_array
from vxl_records.tform.calibration import calibration_record_from_optics
from vxl_records.tform.resample import resample_record
from vxl_records.tform.tform_track import mean_projection_record
from vxlib.schema import check_identifier

from vxl._utils.files import write_whole
from vxl._utils.software import software_version

_DEFAULT_OUTPUT = "resampled"
_STAGING_PREFIX = ".resample-staging-"


@dataclass(frozen=True)
class CameraEvents:
    """One camera's entry in the ``free_run`` block and its arrays from ``scan_events.npz``."""

    camera_id: str
    channel: str
    frame_start_s: np.ndarray
    frame_end_s: np.ndarray
    frame_number: np.ndarray
    dropped_frame_number: np.ndarray
    frames_dropped: int
    frames_untimed: int
    delta_s: float
    line_time_s: float
    readout_order: ReadoutOrder
    calibration_source: str


@dataclass(frozen=True)
class FreeRunPass:
    """The parts of a free-run pass the resampler reads."""

    directory: Path
    free_run: Mapping[str, Any]
    events_path: Path
    time_model: TimeModel
    cameras: dict[str, CameraEvents]
    scan_axis: str = "z"
    optics: Mapping[str, Any] = field(default_factory=dict)
    stage_position_um: Mapping[str, float] | None = None
    line_scan_start_um: float | None = None
    ttl0_encoder_um: float | None = None

    @property
    def ttl_s(self) -> np.ndarray:
        return self.time_model.ttl_s

    @property
    def ttl_source(self) -> str | None:
        """Which TTLs the pass says ``ttl_s`` holds (``di`` or ``virtual``), or ``None`` when it does not say."""
        source = self.free_run.get("ttl_source")
        return source if isinstance(source, str) else None

    @property
    def scan_direction(self) -> Literal[1, -1] | None:
        """Which way the pass says the stage moved along the scan axis, or ``None`` when it does not say."""
        direction = self.free_run.get("scan_direction")
        return 1 if direction == 1 else -1 if direction == -1 else None

    @property
    def plane_spacing_um(self) -> float:
        return float(self.free_run["plane_spacing_um"])

    @property
    def output_frame(self) -> OutputFrame:
        """The C1 frame the pass requested (default: stage)."""
        requested = self.free_run.get("output_frame", "stage")
        if requested not in ("stage", "camera"):
            raise ValueError(f"output_frame must be 'stage' or 'camera', got {requested!r}")
        return "camera" if requested == "camera" else "stage"


def _required(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{where} has no {key!r}")
    return mapping[key]


def _readout_order(value: object, camera_id: str) -> ReadoutOrder:
    for order in READOUT_ORDERS:
        if value == order:
            return order
    raise ValueError(f"Camera {camera_id!r}: readout_order must be one of {READOUT_ORDERS}, got {value!r}")


def load_free_run_pass(directory: Path) -> FreeRunPass:
    """Read ``scan.json`` and its events file from a free-run pass directory."""
    record = json.loads((directory / "scan.json").read_text(encoding="utf-8"))
    if record.get("mode") != "free_run":
        raise ValueError(f"{directory / 'scan.json'} is not a free-run pass (mode={record.get('mode')!r})")
    free_run = _required(record, "free_run", "scan.json")
    direction = free_run.get("scan_direction", 1)
    if direction not in (1, -1):
        raise ValueError(f"Invalid scan_direction={direction}; expected 1 or -1")
    events_path = directory / _required(free_run, "events_file", "free_run")
    with np.load(events_path) as events:
        arrays = {key: np.asarray(events[key]) for key in events.files}
    ttl_s = _required(arrays, "ttl_s", str(events_path)).astype(np.float64)

    cameras: dict[str, CameraEvents] = {}
    for camera_id, entry in _required(free_run, "cameras", "free_run").items():
        calibration = entry.get("calibration", {})

        def array(name: str, camera_id: str = camera_id) -> np.ndarray:
            return _required(arrays, f"{camera_id}/{name}", str(events_path))

        start = array("frame_start_s").astype(np.float64)
        end = array("frame_end_s").astype(np.float64)
        delivered = int(entry.get("frames_delivered", start.size))
        if start.shape != (delivered,) or end.shape != (delivered,):
            raise ValueError(
                f"Camera {camera_id!r}: {delivered} frames delivered, "
                f"but events hold {start.shape} starts and {end.shape} ends"
            )
        cameras[camera_id] = CameraEvents(
            camera_id=camera_id,
            # The channel names the datasets read and written, so it must not be able to leave their folders.
            channel=check_identifier(
                str(_required(entry, "channel", f"camera {camera_id!r}")), f"Camera {camera_id!r}: channel"
            ),
            frame_start_s=start,
            frame_end_s=end,
            frame_number=array("frame_number"),
            dropped_frame_number=arrays.get(f"{camera_id}/dropped_frame_number", np.empty(0, dtype=np.int64)),
            frames_dropped=int(entry.get("frames_dropped", 0)),
            frames_untimed=int(entry.get("frames_untimed", 0)),
            delta_s=float(calibration.get("delta_s", 0.0)),
            line_time_s=float(calibration.get("line_time_s", 0.0)),
            readout_order=_readout_order(calibration.get("readout_order", "top_down"), camera_id),
            calibration_source=str(calibration.get("source", "nominal")),
        )
    enc_t = arrays.get("encoder_t_s")
    enc_p = arrays.get("encoder_um")
    model = time_model(ttl_s, enc_t, enc_p, direction=direction)
    ttl0_enc: float | None = None
    if enc_t is not None and enc_p is not None and enc_t.size >= 2 and enc_t[0] <= ttl_s[0] <= enc_t[-1]:
        ttl0_enc = float(np.interp(ttl_s[0], enc_t.astype(np.float64), enc_p.astype(np.float64)))
    line_scan = record.get("line_scan") if isinstance(record.get("line_scan"), Mapping) else {}
    raw_start = line_scan.get("start")
    line_scan_start = float(raw_start) if isinstance(raw_start, int | float) and math.isfinite(raw_start) else None
    raw_stage = record.get("stage_position_um")
    stage_pos = (
        {axis: float(raw_stage[axis]) for axis in ("x", "y", "z") if isinstance(raw_stage.get(axis), int | float)}
        if isinstance(raw_stage, Mapping)
        else None
    )
    raw_optics = record.get("optics")
    optics = raw_optics if isinstance(raw_optics, Mapping) else {}
    scan_axis = str(line_scan.get("axis") or free_run.get("scan_axis") or "z")
    return FreeRunPass(
        directory=directory,
        free_run=free_run,
        events_path=events_path,
        time_model=model,
        cameras=cameras,
        scan_axis=scan_axis,
        optics=optics,
        stage_position_um=stage_pos,
        line_scan_start_um=line_scan_start,
        ttl0_encoder_um=ttl0_enc,
    )


@dataclass(frozen=True)
class AcquiredImage:
    """Metadata read from the acquired dataset's ``tform/voxel/acquisition.json``, and the whole record."""

    image_id: str
    acquisition_id: str | None
    image_axes_to_stage: Mapping[str, str] | None
    record: Mapping[str, Any]


def read_acquired_image(store: Path) -> AcquiredImage | None:
    """Read ``tform/voxel/acquisition.json`` inside ``store``; return ``None`` if absent."""
    record = store / ACQUISITION_RECORD
    if not record.exists():
        return None
    try:
        content = json.loads(record.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"{record} is not a readable acquisition record: {error}") from error
    image_id = content.get("image_id") if isinstance(content, dict) else None
    if not isinstance(image_id, str) or not image_id:
        raise ValueError(f"{record} names no image_id")
    acquisition_id, axes = content.get("acquisition_id"), content.get("image_axes_to_stage")
    stage = {axis: name for axis in "zyx" if isinstance(name := axes.get(axis), str)} if isinstance(axes, dict) else {}
    return AcquiredImage(
        image_id=image_id,
        acquisition_id=acquisition_id if isinstance(acquisition_id, str) else None,
        image_axes_to_stage=stage if len(stage) == 3 else None,
        record=content,
    )


def _planes_with_gaps(coverage: np.ndarray) -> list[int]:
    return [int(k) for k in np.flatnonzero(np.any(coverage <= 0.0, axis=1))]


def _planes_shorter_than_exposure(ttl_s: np.ndarray, camera: CameraEvents) -> list[int]:
    """Planes crossed faster than one exposure: every frame that sees them also sees a neighbour."""
    exposures = camera.frame_end_s - camera.frame_start_s
    if not np.isfinite(exposures).any():
        return []
    return [int(k) for k in np.flatnonzero(np.diff(ttl_s) < np.nanmedian(exposures))]


@dataclass(frozen=True)
class _Outputs:
    """The names of what one camera's resample puts in the output directory."""

    c1: str
    image_2d: str
    overview: str
    coverage: str
    beside: str

    @classmethod
    def of(cls, channel: str) -> "_Outputs":
        return cls(
            c1=f"{channel}.ome.zarr",
            image_2d=f"{channel}.2d.ome.zarr",
            overview=f"{channel}.overview.ome.zarr",
            coverage=f"{channel}.coverage.npz",
            beside=f"{channel}.resample.json",
        )

    @property
    def datasets(self) -> tuple[str, str, str]:
        return self.c1, self.image_2d, self.overview

    @property
    def names(self) -> tuple[str, ...]:
        return (*self.datasets, self.coverage, self.beside)


def _refuse_outputs_among_inputs(
    scan: FreeRunPass,
    out_dir: Path,
    selected: Sequence[str],
    *,
    source_dir: Path | None = None,
) -> None:
    """Refuse an output directory that overlaps any input read by this pass."""
    read = [scan.directory / "scan.json", scan.events_path]
    input_dir = source_dir or scan.directory
    read += [input_dir / f"{camera.channel}.ome.zarr" for camera in scan.cameras.values()]
    for camera_id in selected:
        for name in _Outputs.of(scan.cameras[camera_id].channel).names:
            output = (out_dir / name).resolve()
            for source in read:
                real = source.resolve()
                if output == real or output in real.parents or real in output.parents:
                    raise ValueError(
                        f"{out_dir / name} would write over {source}, which this pass reads; "
                        "give --output a folder of its own"
                    )


def _refuse_earlier_datasets(scan: FreeRunPass, out_dir: Path, selected: Sequence[str]) -> None:
    """Refuse an output directory that already holds a dataset of a selected camera."""
    for camera_id in selected:
        for name in _Outputs.of(scan.cameras[camera_id].channel).datasets:
            if (out_dir / name).exists(follow_symlinks=False):
                raise FileExistsError(
                    f"{out_dir / name} already exists; pass --overwrite to replace this camera's earlier "
                    "datasets with new ones and a new image ID"
                )


def _relative(path: Path, start: Path) -> str:
    """Return ``path`` relative to ``start`` (both real/resolved) as POSIX text."""
    try:
        return Path(os.path.relpath(path, start)).as_posix()
    except ValueError:  # Windows: no relative path between drives
        return path.as_posix()


def _matrix_rows(matrix: np.ndarray | None) -> list[list[float]] | None:
    return None if matrix is None else matrix.tolist()


def _write_c1_record(
    result: ResampleResult,
    beside: Mapping[str, Any],
    *,
    placed: Path,
    source: Path,
    image_id: str,
    acquired: AcquiredImage | None,
    scan: FreeRunPass,
    timing: FrameTiming,
    row_timing_source: str,
    cval: float,
) -> None:
    """Write ``resample.json`` and the acquired record's copy inside the staged C1, relative to ``placed``."""
    record_dir = (placed / RESAMPLE_RECORD).parent
    events_file = _relative(scan.events_path.resolve(), record_dir)
    located: dict[str, str | None] = {
        key: _relative(Path(beside[key]).resolve(), record_dir)
        for key in ("source", "scan_json")
        if beside[key] is not None
    }
    located["source_record"] = None if acquired is None else SOURCE_ACQUISITION_RECORD.name
    # The pictures are not at their place yet either. They will sit beside this dataset.
    located |= {
        key: _relative(placed.parent / Path(beside[key]).name, record_dir)
        for key in ("image_2d", "overview")
        if beside[key] is not None
    }
    grid = result.config
    record = resample_record(
        image_id=image_id,
        input_image_id=None if acquired is None else acquired.image_id,
        ttl_source=scan.ttl_source,
        between_ttls=scan.time_model.name,
        events_file=events_file,
        scan_direction=scan.scan_direction,
        delta_s=timing.delta_s,
        line_time_s=timing.line_time_s,
        readout_order=timing.readout_order,
        row_timing_source=row_timing_source,
        camera_frame_mapping=_matrix_rows(result.frame_matrices["camera"]),
        stage_frame_mapping=_matrix_rows(result.frame_matrices["stage"]),
        output_frame=result.mapping.frame,
        resampling_method=RESAMPLING_METHOD,
        fill=cval,
        grid_shape=[grid.volume_shape.z, grid.volume_shape.y, grid.volume_shape.x],
        grid_voxel_um=[grid.voxel_size.z, grid.voxel_size.y, grid.voxel_size.x],
        grid_origin_um=None if grid.origin is None else [grid.origin.z, grid.origin.y, grid.origin.x],
        grid_shear_xz=grid.shear_xz,
        grid_shear_yz=grid.shear_yz,
        grid_dtype=str(grid.dtype),
        frames_skipped=result.frames_skipped,
        software=software_version(),
        beside={**beside, **located},
    )
    write_whole(Path(result.target) / RESAMPLE_RECORD, f"{json.dumps(record, indent=2)}\n")
    if acquired is not None:
        acquired_grid = OmeZarrDataset.read_metadata(source)
        shape, voxel = acquired_grid.volume_shape, acquired_grid.voxel_size
        source_record = acquisition_record_copy(
            acquired.record,
            dropped_frames_in=events_file,
            stored=stored_array((shape.z, shape.y, shape.x), (voxel.z, voxel.y, voxel.x)),
        )
        write_whole(Path(result.target) / SOURCE_ACQUISITION_RECORD, f"{json.dumps(source_record, indent=2)}\n")
    source_cal = source / CALIBRATION_RECORD
    if source_cal.is_file():
        write_whole(Path(result.target) / CALIBRATION_RECORD, source_cal.read_text(encoding="utf-8"))
    elif (
        isinstance(cam_id := beside.get("camera_id"), str)
        and (
            cal_rec := calibration_record_from_optics(
                cam_id,
                scan.optics.get(cam_id) if isinstance(scan.optics, Mapping) else None,
                software=software_version(),
            )
        )
        is not None
    ):
        write_whole(Path(result.target) / CALIBRATION_RECORD, f"{json.dumps(cal_rec, indent=2)}\n")


def _stored_roi_and_binning(acquired: AcquiredImage | None) -> tuple[tuple[int, int], tuple[int, int]]:
    """Whole-sensor ROI ``offset_yx`` and total stored ``binning_yx`` from ``acquisition.json``."""
    if acquired is None:
        return (0, 0), (1, 1)
    roi_offset = (0, 0)
    bin_r, bin_c = 1, 1
    for step in acquired.record.get("steps") or []:
        if not isinstance(step, Mapping):
            continue
        kind = step.get("kind")
        if kind == "sensor_region":
            raw_off = step.get("offset_yx")
            if isinstance(raw_off, Sequence) and len(raw_off) == 2 and all(isinstance(v, int | float) for v in raw_off):
                roi_offset = (int(raw_off[0]), int(raw_off[1]))
        elif kind in ("camera_binning", "software_binning"):
            raw_fac = step.get("factor_yx")
            if (
                isinstance(raw_fac, Sequence)
                and len(raw_fac) == 2
                and all(isinstance(v, int | float) and v >= 1 for v in raw_fac)
            ):
                bin_r *= int(raw_fac[0])
                bin_c *= int(raw_fac[1])
    return roi_offset, (bin_r, bin_c)


def parse_calibrated_optics(
    optics: Mapping[str, Any] | None,
    *,
    scan_axis: str,
    stage_position_um: Mapping[str, float] | None,
    start_along_scan: float | None,
    roi_offset_yx: tuple[int, int] = (0, 0),
    binning_yx: tuple[int, int] = (1, 1),
    use_calibration: bool = True,
    apply_keystone: bool = True,
) -> tuple[CalibratedGeometry | None, dict[str, Any]]:
    """Build ``CalibratedGeometry`` and provenance metadata from an ``optics.<camera_id>`` mapping."""
    provenance: dict[str, Any] = {
        "geometry_source": "manual",
        "calibration_id": None,
        "calibration_sha256": None,
        "keystone_applied": False,
    }
    if not use_calibration or scan_axis not in ("x", "y", "z") or not isinstance(optics, Mapping):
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
            c_yx, s_yx = raw_ks["center_yx_px"], raw_ks["scale_yx_px"]
            r_c, c_c, j_mat = raw_ks["row_coeffs_px"], raw_ks["col_coeffs_px"], raw_ks["joint_sensor_to_stage"]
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

    stage_pos = dict(stage_position_um or {})
    axis_lit: Literal["x", "y", "z"] = "x" if scan_axis == "x" else "y" if scan_axis == "y" else "z"
    if start_along_scan is not None:
        stage_pos[axis_lit] = start_along_scan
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
            scan_axis=axis_lit,
            stage_start_um=stage_start,
            binning_yx=binning_yx,
            roi_offset_yx=roi_offset_yx,
            offset_origin_um=offset_origin,
            keystone=keystone_spec,
        ),
        provenance,
    )


def _calibrated_geometry(
    scan: FreeRunPass,
    camera_id: str,
    acquired: AcquiredImage | None,
    *,
    use_calibration: bool,
    apply_keystone: bool,
) -> tuple[CalibratedGeometry | None, dict[str, Any]]:
    roi_offset_yx, binning_yx = _stored_roi_and_binning(acquired)
    start_along = scan.ttl0_encoder_um if scan.ttl0_encoder_um is not None else scan.line_scan_start_um
    raw_optics = scan.optics.get(camera_id)
    return parse_calibrated_optics(
        raw_optics if isinstance(raw_optics, Mapping) else None,
        scan_axis=scan.scan_axis,
        stage_position_um=scan.stage_position_um,
        start_along_scan=start_along,
        roi_offset_yx=roi_offset_yx,
        binning_yx=binning_yx,
        use_calibration=use_calibration,
        apply_keystone=apply_keystone,
    )


def write_picture_records(
    pictures: Sequence[Projection | None],
    *,
    c1: Path,
    frame: OutputFrame,
    scan_direction: Literal[1, -1] | None,
    image_id: str,
    acquisition_id: str | None = None,
    image_axes_to_stage: Mapping[str, str] | None = None,
    stage_axes: tuple[str, str, str] | None = None,
) -> None:
    """Write ``tform/voxel/tform_track.json`` inside each generated 2D picture dataset."""
    axes_to_stage = (
        dict(image_axes_to_stage)
        if image_axes_to_stage is not None
        else ({"z": stage_axes[0], "y": stage_axes[1], "x": stage_axes[2]} if stage_axes is not None else None)
    )
    for picture in pictures:
        if picture is None:
            continue
        staged = Path(picture.target)
        record = mean_projection_record(
            acquisition_id=acquisition_id,
            image_id=image_id,
            record=_relative(c1 / RESAMPLE_RECORD, (c1.parent / staged.name / TFORM_TRACK_RECORD).parent),
            mean_along=picture.dropped_axis,
            resampled_to_pixel_um=picture.resampled_to_um,
            pixel_to_um=picture.pixel_to_um.tolist(),
            averaged_um=picture.averaged_um,
            frame=frame,
            scan_direction=scan_direction,
            image_axes_to_stage=axes_to_stage,
            software=software_version(),
        )
        write_whole(staged / TFORM_TRACK_RECORD, f"{json.dumps(record, indent=2)}\n")


def _name_final_place(staged: Path, final: Path) -> None:
    """Rewrite ``metrics.json`` ``target`` inside ``staged`` to ``final`` (best-effort)."""
    metrics = staged / "metrics.json"
    with suppress(OSError, ValueError):
        content = json.loads(metrics.read_text(encoding="utf-8"))
        if isinstance(content, dict) and "target" in content:
            content["target"] = str(final)
            metrics.write_text(json.dumps(content, indent=2), encoding="utf-8")


def _move_into_place(staging: Path, out_dir: Path, outputs: _Outputs, *, replace: bool) -> None:
    """Atomically swap a camera's staged outputs into ``out_dir``, rolling back on failure."""
    if not replace:
        for name in outputs.datasets:
            if (out_dir / name).exists(follow_symlinks=False):
                raise FileExistsError(f"{out_dir / name} appeared while its replacement was being written")
    aside = staging / "replaced"
    aside.mkdir()
    moves = [(out_dir / name, aside / name) for name in outputs.names if (out_dir / name).exists(follow_symlinks=False)]
    moves += [(staging / name, out_dir / name) for name in outputs.names if (staging / name).exists()]
    done: list[tuple[Path, Path]] = []
    try:
        for source, target in moves:
            source.rename(target)
            done.append((source, target))
    except BaseException:
        for source, target in reversed(done):
            with suppress(OSError):
                target.rename(source)
        raise
    shutil.rmtree(aside)


@dataclass(frozen=True)
class _Run:
    """What one ``vxl resample`` run was asked for and where it writes."""

    scan: FreeRunPass
    frame: OutputFrame
    sheet_angle_deg: float | None
    fallback_sheet_angle_deg: float | None
    sheet_axis: Literal["x", "y"]
    voxel_size_yx: tuple[float, float] | None
    cval: float
    use_gpu: bool
    use_calibration: bool
    apply_keystone: bool
    compensate_rolling_shutter: bool
    source_dir: Path | None
    discard_source: bool
    output_settings: WriterSettings | None
    on_plane: Callable[[str, np.ndarray], None] | None
    out_dir: Path
    staging: Path
    replace: bool


def _resample_camera(run: _Run, camera_id: str, acquired: AcquiredImage | None, stdout: TextIO) -> Path:
    """Resample one camera of the pass into the run's output directory; return where its C1 dataset is."""
    scan, out_dir, staging = run.scan, run.out_dir, run.staging
    camera = scan.cameras[camera_id]
    outputs = _Outputs.of(camera.channel)
    image_id = new_image_id(datetime.datetime.now(tz=datetime.UTC))
    effective_line_time_s = camera.line_time_s if run.compensate_rolling_shutter else 0.0
    timing = FrameTiming(
        frame_start_s=camera.frame_start_s,
        frame_end_s=camera.frame_end_s,
        delta_s=camera.delta_s,
        line_time_s=effective_line_time_s,
        readout_order=camera.readout_order,
    )
    calibration, cal_provenance = (
        (
            None,
            {
                "geometry_source": "manual",
                "calibration_id": None,
                "calibration_sha256": None,
                "keystone_applied": False,
            },
        )
        if run.sheet_angle_deg is not None
        else _calibrated_geometry(
            scan,
            camera_id,
            acquired,
            use_calibration=run.use_calibration,
            apply_keystone=run.apply_keystone,
        )
    )
    effective_sheet_angle = (
        run.sheet_angle_deg
        if run.sheet_angle_deg is not None
        else (None if calibration is not None else run.fallback_sheet_angle_deg)
    )
    source = (run.source_dir or scan.directory) / f"{camera.channel}.ome.zarr"
    save_2d = bool(scan.free_run.get("save_2d_image", True))
    scan_dir: Literal[1, -1] = scan.scan_direction or 1
    # Only a dataset acquired with a calibrated geometry is known to be in stage coordinates. Its z origin is
    # then the low end of the scan window whichever way the pass ran, and its shear is per unit of position.
    in_stage_coordinates = (acquired is not None and acquired.image_axes_to_stage is not None) or (
        calibration is not None
    )
    result = resample_dataset(
        source,
        Local(target=staging / outputs.c1),
        ttl_s=scan.time_model,
        timing=timing,
        plane_spacing=scan.plane_spacing_um,
        output_frame=run.frame,
        sheet_angle_deg=effective_sheet_angle,
        sheet_axis=run.sheet_axis,
        scan_direction=scan_dir,
        voxel_size_yx=run.voxel_size_yx,
        cval=run.cval,
        use_gpu=run.use_gpu,
        image_2d_storage=Local(target=staging / outputs.image_2d) if save_2d else None,
        overview_storage=Local(target=staging / outputs.overview) if save_2d else None,
        overview_pixel_um=1.0,
        overview_drop_axis=("y" if scan.scan_axis == "x" else "z"),
        on_plane=(
            (lambda plane, _cb=cb, _ch=camera.channel: _cb(_ch, plane)) if (cb := run.on_plane) is not None else None
        ),
        reverse_pass=in_stage_coordinates and scan.scan_direction == -1,
        output_settings=run.output_settings,
        calibration=calibration,
    )
    target = out_dir / outputs.c1
    gaps = _planes_with_gaps(result.coverage)
    short = _planes_shorter_than_exposure(scan.ttl_s, camera)
    np.savez(staging / outputs.coverage, coverage=result.coverage.astype(np.float32))
    record = {
        "source": None if run.discard_source else str(source),
        "image_2d": str(out_dir / outputs.image_2d) if result.image_2d is not None else None,
        "overview": str(out_dir / outputs.overview) if result.overview is not None else None,
        "scan_json": str(scan.directory / "scan.json"),
        "camera_id": camera_id,
        "channel": camera.channel,
        "time_model": scan.time_model.name,
        "plane_spacing_um": scan.plane_spacing_um,
        "n_planes": int(result.coverage.shape[0]),
        "output_frame": run.frame,
        "sheet_angle_deg": effective_sheet_angle,
        **cal_provenance,
        "stage_axes": None if result.stage_axes is None else list(result.stage_axes),
        "matrix": result.mapping.matrix.tolist(),
        "first_plane": result.mapping.first_plane,
        "c1_shape": list(result.mapping.out_shape),
        "calibration": {
            "delta_s": camera.delta_s,
            "line_time_s": effective_line_time_s,
            "readout_order": camera.readout_order,
            "source": camera.calibration_source,
        },
        "cval": run.cval,
        "frames_delivered": int(camera.frame_start_s.size),
        "frames_used": result.frames_used,
        "frames_skipped": list(result.frames_skipped),
        "frames_dropped": camera.frames_dropped,
        "dropped_frame_numbers": [int(n) for n in camera.dropped_frame_number],
        "planes_with_gaps": gaps,
        "planes_shorter_than_exposure": short,
        "open_slots": result.open_slots,
        "open_planes": result.open_planes,
    }
    (staging / outputs.beside).write_text(json.dumps(record, indent=2), encoding="utf-8")
    placed = out_dir.resolve() / outputs.c1
    _write_c1_record(
        result,
        record,
        placed=placed,
        source=source,
        image_id=image_id,
        acquired=acquired,
        scan=scan,
        timing=timing,
        row_timing_source=camera.calibration_source,
        cval=run.cval,
    )
    write_picture_records(
        (result.image_2d, result.overview),
        c1=placed,
        frame=result.mapping.frame,
        scan_direction=scan.scan_direction,
        image_id=image_id,
        acquisition_id=None if acquired is None else acquired.acquisition_id,
        image_axes_to_stage=None if acquired is None else acquired.image_axes_to_stage,
        stage_axes=result.stage_axes,
    )
    for name in (outputs.c1,):
        _name_final_place(staging / name, out_dir / name)
    _move_into_place(staging, out_dir, outputs, replace=run.replace)
    stdout.write(
        f"{camera_id}: {result.frames_used}/{camera.frame_start_s.size} frames -> "
        f"{record['n_planes']} planes at {scan.plane_spacing_um:g} um ({run.frame} frame), {target}\n"
    )
    if acquired is None:
        stdout.write(
            f"  no {ACQUISITION_RECORD} in {source.name}: "
            "the records written do not name the image or acquisition this was made from\n"
        )
    if result.frames_skipped:
        stdout.write(f"  skipped {len(result.frames_skipped)} untimed frame(s)\n")
    if camera.frames_dropped:
        stdout.write(f"  {camera.frames_dropped} frame(s) dropped by the camera; their planes average the rest\n")
    if gaps:
        stdout.write(f"  {len(gaps)} plane(s) have rows with no coverage (first: {gaps[0]})\n")
    if short:
        stdout.write(
            f"  {len(short)} plane(s) crossed in less than one exposure blur into their neighbours "
            f"(first: {short[0]})\n"
        )
    return target


def resample_pass(
    directory: Path,
    *,
    output: Path | None = None,
    cameras: Sequence[str] = (),
    output_frame: OutputFrame | None = None,
    sheet_angle_deg: float | None = None,
    fallback_sheet_angle_deg: float | None = None,
    sheet_axis: Literal["x", "y"] = "x",
    voxel_size_yx: tuple[float, float] | None = None,
    cval: float = 0.0,
    use_gpu: bool = False,
    use_calibration: bool = True,
    apply_keystone: bool = True,
    compensate_rolling_shutter: bool = True,
    source_dir: Path | None = None,
    discard_source: bool = False,
    output_settings: WriterSettings | None = None,
    on_plane: Callable[[str, np.ndarray], None] | None = None,
    overwrite: bool = False,
    stdout: TextIO,
) -> list[Path]:
    """Resample every (or each named) camera of a free-run pass; return the C1 dataset paths.

    With ``discard_source``, the acquired datasets are deleted once every camera has been resampled.
    """
    scan = load_free_run_pass(directory)
    out_dir = output if output is not None else directory / _DEFAULT_OUTPUT
    selected = list(cameras) if cameras else list(scan.cameras)
    if unknown := sorted(set(selected) - set(scan.cameras)):
        raise ValueError(f"Unknown camera(s) {unknown}; scan.json lists {sorted(scan.cameras)}")
    # Every camera is checked before the first is resampled, so a refused run changes nothing.
    _refuse_outputs_among_inputs(scan, out_dir, selected, source_dir=source_dir)
    if not overwrite:
        _refuse_earlier_datasets(scan, out_dir, selected)
    # Read before anything is written, so a damaged record stops the command with the output untouched.
    acquired = {
        camera_id: read_acquired_image((source_dir or directory) / f"{scan.cameras[camera_id].channel}.ome.zarr")
        for camera_id in selected
    }

    made_out_dir = not out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Inside the output directory, so that moving a finished dataset into place is a rename.
    staging = out_dir / f"{_STAGING_PREFIX}{secrets.token_hex(6)}"
    staging.mkdir()
    run = _Run(
        scan=scan,
        frame=output_frame if output_frame is not None else scan.output_frame,
        sheet_angle_deg=sheet_angle_deg,
        fallback_sheet_angle_deg=fallback_sheet_angle_deg,
        sheet_axis=sheet_axis,
        voxel_size_yx=voxel_size_yx,
        cval=cval,
        use_gpu=use_gpu,
        use_calibration=use_calibration,
        apply_keystone=apply_keystone,
        compensate_rolling_shutter=compensate_rolling_shutter,
        source_dir=source_dir,
        discard_source=discard_source,
        output_settings=output_settings,
        on_plane=on_plane,
        out_dir=out_dir,
        staging=staging,
        replace=overwrite,
    )
    try:
        targets = [_resample_camera(run, camera_id, acquired[camera_id], stdout) for camera_id in selected]
        if discard_source:
            # Only after the last camera, so a failed pass still has every acquired dataset.
            for camera_id in selected:
                shutil.rmtree((source_dir or directory) / f"{scan.cameras[camera_id].channel}.ome.zarr")
        return targets
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if made_out_dir:
            with suppress(OSError):  # not empty: a camera was resampled before the failure
                out_dir.rmdir()


def run_resample(
    directory: Path,
    *,
    output: Path | None,
    cameras: Sequence[str],
    output_frame: OutputFrame | None,
    sheet_angle_deg: float | None,
    sheet_axis: Literal["x", "y"] = "x",
    voxel_size_yx: tuple[float, float] | None,
    cval: float,
    use_gpu: bool = False,
    use_calibration: bool = True,
    apply_keystone: bool = True,
    overwrite: bool = False,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """CLI entry point; returns the process exit code."""
    if not math.isfinite(cval):
        stderr.write(f"--cval must be finite, got {cval}\n")
        return 2
    if voxel_size_yx is not None and not all(math.isfinite(size) and size > 0 for size in voxel_size_yx):
        stderr.write(f"--voxel-size must be positive, got {voxel_size_yx[0]:g} {voxel_size_yx[1]:g}\n")
        return 2
    try:
        resample_pass(
            directory,
            output=output,
            cameras=cameras,
            output_frame=output_frame,
            sheet_angle_deg=sheet_angle_deg,
            sheet_axis=sheet_axis,
            voxel_size_yx=voxel_size_yx,
            cval=cval,
            use_gpu=use_gpu,
            use_calibration=use_calibration,
            apply_keystone=apply_keystone,
            overwrite=overwrite,
            stdout=stdout,
        )
    except (OSError, ValueError, KeyError, RingSizingError) as error:
        stderr.write(f"vxl resample: {error}\n")
        return 1
    return 0
