"""``vxl resample``: build C1 stage-plane datasets from a stored free-run pass.

A free-run pass directory holds one S1 dataset per camera (``<channel>.ome.zarr``, z = delivered
frame index), ``scan.json`` with a ``free_run`` block, and the time-tags in ``scan_events.npz``.
For each camera this writes, under the output directory:

- ``<channel>.ome.zarr``: C1, one plane per TTL interval, in the stage frame (slabs perpendicular to
  the motion, unsheared) or the camera frame (camera slices at each plane's centre, S1's shear).
- ``<channel>.coverage.npz``: ``coverage`` (planes x S1 rows), the fraction of each plane's TTL
  interval that the row observed. Zero marks a plane the row never saw; its C1 voxels hold ``cval``.
- ``<channel>.resample.json``: the inputs, time model and frame accounting needed to rebuild C1.
- ``<channel>.2d.ome.zarr`` and ``<channel>.overview.ome.zarr``, unless the pass turns them off: the mean
  of C1 along one axis, at C1's pixel size and at 1 um pixels.

Inside C1, ``tform/voxel/resample.json`` holds the same and what ties C1 to its source, for tools that
follow an image through later processing: C1's own image ID and S1's (read from
``tform/voxel/acquisition.json`` inside S1), which TTLs and time model placed the planes, the row timing,
the matrix of each output frame, how voxels were filled, and the grid written. Its paths are relative to
itself, so C1 can move together with its pass.

Inside each 2D picture, ``tform/voxel/tform_track.json`` names the acquisition and the C1 it came from, how
it was made, and where its pixels sit. A picture has no image ID of its own.

C1's planes are in the order they were acquired, counted up from S1's z origin, so for a pass that ran
toward smaller stage positions C1's own grid is mirrored along the scan axis. The grid is left as it is. A
picture's record gives the true positions instead, when S1's record says its coordinates are the stage's.

A camera's outputs are written in a staging folder inside the output directory and moved into place only
when all of them are complete, so a run that fails leaves none of them half-made. The run refuses to start
if a dataset of a selected camera is already there, unless ``--overwrite`` is given. Then a camera's earlier
outputs stay whole until its new ones are complete, and are removed entirely as the new ones take their
place, with everything any tool put inside them: a dataset written again is a new image, with a new image ID.
An output directory that would put an output on, inside or around something the pass reads is always refused.
"""

import datetime
import json
import math
import os
import secrets
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np
from ome_zarr_writer import Local
from ome_zarr_writer.resample import (
    READOUT_ORDERS,
    RESAMPLING_METHOD,
    FrameTiming,
    OutputFrame,
    Projection,
    ReadoutOrder,
    ResampleResult,
    TimeModel,
    resample_dataset,
    time_model,
)
from vxl_records import new_image_id
from vxl_records.tform import ACQUISITION_RECORD, RESAMPLE_RECORD, TFORM_TRACK_RECORD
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
    """Read ``scan.json`` and its events file from a free-run pass directory.

    Raises:
        ValueError: if the pass is not a free-run pass, its files disagree, or a camera's channel is not a
            plain name of letters, digits, ``_`` and ``-``.
    """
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
    model = time_model(ttl_s, arrays.get("encoder_t_s"), arrays.get("encoder_um"), direction=direction)
    scan_axis = str((record.get("line_scan") or {}).get("axis") or free_run.get("scan_axis") or "z")
    return FreeRunPass(
        directory=directory,
        free_run=free_run,
        events_path=events_path,
        time_model=model,
        cameras=cameras,
        scan_axis=scan_axis,
    )


@dataclass(frozen=True)
class AcquiredImage:
    """What a resample takes from the record inside the acquired dataset it reads.

    `image_axes_to_stage` names the stage axis that each of the dataset's ``z``, ``y`` and ``x`` axes follows.
    It is ``None`` unless the record names all three, as it does not when the camera is not calibrated to the
    stage.
    """

    image_id: str
    acquisition_id: str | None = None
    image_axes_to_stage: Mapping[str, str] | None = None


def read_acquired_image(store: Path) -> AcquiredImage | None:
    """Read ``tform/voxel/acquisition.json`` inside the acquired dataset ``store``; ``None`` when it has none.

    Raises:
        ValueError: if the record is there but is not readable JSON or names no image, as after an
            interrupted write.
    """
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
    """Refuse an output directory that would put an output on, inside or around something the pass reads.

    Raises:
        ValueError: naming the output and what it would write over.
    """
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
    """Refuse an output directory that already holds a dataset of a selected camera.

    Raises:
        FileExistsError: naming the first such dataset.
    """
    for camera_id in selected:
        for name in _Outputs.of(scan.cameras[camera_id].channel).datasets:
            if (out_dir / name).exists(follow_symlinks=False):
                raise FileExistsError(
                    f"{out_dir / name} already exists; pass --overwrite to replace this camera's earlier "
                    "datasets with new ones and a new image ID"
                )


def _relative(path: Path, start: Path) -> str:
    """``path`` as a record in the folder ``start`` names it: relative, so both can move together.

    Both must be real paths, with links already followed. A path worked out from names that go through a
    link would not open from the folder the record is really in when the link stands for a folder at
    another depth.
    """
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
    image_id: str,
    acquired: AcquiredImage | None,
    scan: FreeRunPass,
    timing: FrameTiming,
    row_timing_source: str,
    cval: float,
) -> None:
    """Write ``tform/voxel/resample.json`` inside the C1 dataset ``result`` describes.

    ``beside`` is what ``<channel>.resample.json`` records for the same dataset. ``placed`` is where the
    dataset will be once it is complete, as a real path; the record's paths are relative to its place there.
    """
    record_dir = (placed / RESAMPLE_RECORD).parent
    located = {key: _relative(Path(beside[key]).resolve(), record_dir) for key in ("source", "scan_json")}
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
        events_file=_relative(scan.events_path.resolve(), record_dir),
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


def _write_picture_records(
    pictures: Sequence[Projection | None],
    *,
    c1: Path,
    frame: OutputFrame,
    scan_direction: Literal[1, -1] | None,
    image_id: str,
    acquired: AcquiredImage | None,
) -> None:
    """Write ``tform/voxel/tform_track.json`` inside each 2D picture that was made of a C1 dataset.

    ``c1`` is where that dataset will be once it is complete, as a real path. The pictures will sit beside
    it, and each record names its record from there. ``frame`` is the frame that dataset was written in.
    """
    for picture in pictures:
        if picture is None:
            continue
        staged = Path(picture.target)
        record = mean_projection_record(
            acquisition_id=None if acquired is None else acquired.acquisition_id,
            image_id=image_id,
            record=_relative(c1 / RESAMPLE_RECORD, (c1.parent / staged.name / TFORM_TRACK_RECORD).parent),
            mean_along=picture.dropped_axis,
            resampled_to_pixel_um=picture.resampled_to_um,
            pixel_to_um=picture.pixel_to_um.tolist(),
            averaged_um=picture.averaged_um,
            frame=frame,
            scan_direction=scan_direction,
            image_axes_to_stage=None if acquired is None else acquired.image_axes_to_stage,
            software=software_version(),
        )
        write_whole(staged / TFORM_TRACK_RECORD, f"{json.dumps(record, indent=2)}\n")


def _name_final_place(staged: Path, final: Path) -> None:
    """Make the writer's ``metrics.json`` in the dataset at ``staged`` name ``final`` as where it was written.

    The writer notes its target there for later analysis, and it wrote in the staging folder. Like the
    writer's own note, this never fails a run.
    """
    metrics = staged / "metrics.json"
    with suppress(OSError, ValueError):
        content = json.loads(metrics.read_text(encoding="utf-8"))
        if isinstance(content, dict) and "target" in content:
            content["target"] = str(final)
            metrics.write_text(json.dumps(content, indent=2), encoding="utf-8")


def _move_into_place(staging: Path, out_dir: Path, outputs: _Outputs, *, replace: bool) -> None:
    """Put a camera's finished outputs from ``staging`` into ``out_dir``, in place of any earlier ones.

    Every earlier output is first moved aside, whole, and only then are the new ones moved in. If a move
    fails, the moves made are undone, so the earlier outputs are either all still in place or all replaced.
    An earlier output this run made no successor for is removed too: it belongs to the image being replaced.

    Raises:
        FileExistsError: if a dataset is in the way and ``replace`` is not set.
    """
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
    sheet_axis: Literal["x", "y"]
    voxel_size_yx: tuple[float, float] | None
    cval: float
    use_gpu: bool
    source_dir: Path | None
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
    timing = FrameTiming(
        frame_start_s=camera.frame_start_s,
        frame_end_s=camera.frame_end_s,
        delta_s=camera.delta_s,
        line_time_s=camera.line_time_s,
        readout_order=camera.readout_order,
    )
    source = (run.source_dir or scan.directory) / f"{camera.channel}.ome.zarr"
    save_2d = bool(scan.free_run.get("save_2d_image", True))
    scan_dir: Literal[1, -1] = -1 if int(scan.free_run.get("scan_direction", 1)) == -1 else 1
    # Only a dataset acquired with a calibrated geometry is known to be in stage coordinates. Its z origin is
    # then the low end of the scan window whichever way the pass ran, and its shear is per unit of position.
    in_stage_coordinates = acquired is not None and acquired.image_axes_to_stage is not None
    result = resample_dataset(
        source,
        Local(target=staging / outputs.c1),
        ttl_s=scan.time_model,
        timing=timing,
        plane_spacing=scan.plane_spacing_um,
        output_frame=run.frame,
        sheet_angle_deg=run.sheet_angle_deg,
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
    )
    target = out_dir / outputs.c1
    gaps = _planes_with_gaps(result.coverage)
    short = _planes_shorter_than_exposure(scan.ttl_s, camera)
    np.savez(staging / outputs.coverage, coverage=result.coverage.astype(np.float32))
    record = {
        "source": str(source),
        "image_2d": str(out_dir / outputs.image_2d) if result.image_2d is not None else None,
        "overview": str(out_dir / outputs.overview) if result.overview is not None else None,
        "scan_json": str(scan.directory / "scan.json"),
        "camera_id": camera_id,
        "channel": camera.channel,
        "time_model": scan.time_model.name,
        "plane_spacing_um": scan.plane_spacing_um,
        "n_planes": int(result.coverage.shape[0]),
        "output_frame": run.frame,
        "sheet_angle_deg": run.sheet_angle_deg,
        "matrix": result.mapping.matrix.tolist(),
        "first_plane": result.mapping.first_plane,
        "c1_shape": list(result.mapping.out_shape),
        "calibration": {
            "delta_s": camera.delta_s,
            "line_time_s": camera.line_time_s,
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
        image_id=image_id,
        acquired=acquired,
        scan=scan,
        timing=timing,
        row_timing_source=camera.calibration_source,
        cval=run.cval,
    )
    _write_picture_records(
        (result.image_2d, result.overview),
        c1=placed,
        frame=result.mapping.frame,
        scan_direction=scan.scan_direction,
        image_id=image_id,
        acquired=acquired,
    )
    for name in outputs.datasets:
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
    sheet_axis: Literal["x", "y"] = "x",
    voxel_size_yx: tuple[float, float] | None = None,
    cval: float = 0.0,
    use_gpu: bool = False,
    source_dir: Path | None = None,
    on_plane: Callable[[str, np.ndarray], None] | None = None,
    overwrite: bool = False,
    stdout: TextIO,
) -> list[Path]:
    """Resample every (or each named) camera of a free-run pass; return the C1 dataset paths.

    `output_frame` overrides the frame the pass requested. The sheet geometry comes from each S1
    dataset's shear affine unless `sheet_angle_deg` is given.

    A camera's outputs are moved into the output directory together, once all of them are complete. With
    `overwrite` they take the place of that camera's earlier outputs, which are removed entirely; until
    then the earlier outputs are untouched. If a camera fails, the cameras before it stay resampled.

    Raises:
        FileExistsError: if the output directory already holds a dataset of a selected camera and
            `overwrite` is not set. Nothing has been written or removed.
        ValueError: if the pass cannot be resampled. When the cause is the pass's own files, an output
            that would land on something the pass reads, or an S1 dataset's acquisition record that is
            there but unreadable, nothing has been written or removed.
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
        sheet_axis=sheet_axis,
        voxel_size_yx=voxel_size_yx,
        cval=cval,
        use_gpu=use_gpu,
        source_dir=source_dir,
        on_plane=on_plane,
        out_dir=out_dir,
        staging=staging,
        replace=overwrite,
    )
    try:
        return [_resample_camera(run, camera_id, acquired[camera_id], stdout) for camera_id in selected]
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
            overwrite=overwrite,
            stdout=stdout,
        )
    except (OSError, ValueError, KeyError) as error:
        stderr.write(f"vxl resample: {error}\n")
        return 1
    return 0
