"""``vxl resample``: build C1 stage-plane datasets from a stored free-run pass.

A free-run pass directory holds one S1 dataset per camera (``<channel>.ome.zarr``, z = delivered
frame index), ``scan.json`` with a ``free_run`` block, and the time-tags in ``scan_events.npz``.
For each camera this writes, under the output directory:

- ``<channel>.ome.zarr``: C1, one plane per TTL interval, in the stage frame (slabs perpendicular to
  the motion, unsheared) or the camera frame (camera slices at each plane's centre, S1's shear).
- ``<channel>.coverage.npz``: ``coverage`` (planes x S1 rows), the fraction of each plane's TTL
  interval that the row observed. Zero marks a plane the row never saw; its C1 voxels hold ``cval``.
- ``<channel>.resample.json``: the inputs, time model and frame accounting needed to rebuild C1.
"""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np
from ome_zarr_writer import Local
from ome_zarr_writer.resample import (
    READOUT_ORDERS,
    FrameTiming,
    OutputFrame,
    ReadoutOrder,
    TimeModel,
    resample_dataset,
    time_model,
)

_DEFAULT_OUTPUT = "resampled"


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
    time_model: TimeModel
    cameras: dict[str, CameraEvents]
    scan_axis: str = "z"

    @property
    def ttl_s(self) -> np.ndarray:
        return self.time_model.ttl_s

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
        ValueError: if the pass is not a free-run pass or its files disagree.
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
            channel=str(_required(entry, "channel", f"camera {camera_id!r}")),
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
    return FreeRunPass(directory=directory, free_run=free_run, time_model=model, cameras=cameras, scan_axis=scan_axis)


def _planes_with_gaps(coverage: np.ndarray) -> list[int]:
    return [int(k) for k in np.flatnonzero(np.any(coverage <= 0.0, axis=1))]


def _planes_shorter_than_exposure(ttl_s: np.ndarray, camera: CameraEvents) -> list[int]:
    """Planes crossed faster than one exposure: every frame that sees them also sees a neighbour."""
    exposures = camera.frame_end_s - camera.frame_start_s
    if not np.isfinite(exposures).any():
        return []
    return [int(k) for k in np.flatnonzero(np.diff(ttl_s) < np.nanmedian(exposures))]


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
    stdout: TextIO,
) -> list[Path]:
    """Resample every (or each named) camera of a free-run pass; return the C1 dataset paths.

    `output_frame` overrides the frame the pass requested. The sheet geometry comes from each S1
    dataset's shear affine unless `sheet_angle_deg` is given.
    """
    scan = load_free_run_pass(directory)
    frame = output_frame if output_frame is not None else scan.output_frame
    out_dir = output if output is not None else directory / _DEFAULT_OUTPUT
    selected = list(cameras) if cameras else list(scan.cameras)
    if unknown := sorted(set(selected) - set(scan.cameras)):
        raise ValueError(f"Unknown camera(s) {unknown}; scan.json lists {sorted(scan.cameras)}")

    targets: list[Path] = []
    for camera_id in selected:
        camera = scan.cameras[camera_id]
        timing = FrameTiming(
            frame_start_s=camera.frame_start_s,
            frame_end_s=camera.frame_end_s,
            delta_s=camera.delta_s,
            line_time_s=camera.line_time_s,
            readout_order=camera.readout_order,
        )
        source = (source_dir or directory) / f"{camera.channel}.ome.zarr"
        save_2d = bool(scan.free_run.get("save_2d_image", True))
        scan_dir: Literal[1, -1] = -1 if int(scan.free_run.get("scan_direction", 1)) == -1 else 1
        result = resample_dataset(
            source,
            Local(target=out_dir / camera.channel),
            ttl_s=scan.time_model,
            timing=timing,
            plane_spacing=scan.plane_spacing_um,
            output_frame=frame,
            sheet_angle_deg=sheet_angle_deg,
            sheet_axis=sheet_axis,
            scan_direction=scan_dir,
            voxel_size_yx=voxel_size_yx,
            cval=cval,
            use_gpu=use_gpu,
            image_2d_storage=Local(target=out_dir / f"{camera.channel}.2d") if save_2d else None,
            overview_storage=Local(target=out_dir / f"{camera.channel}.overview") if save_2d else None,
            overview_pixel_um=1.0,
            overview_drop_axis=("y" if scan.scan_axis == "x" else "z"),
            on_plane=((lambda plane, ch=camera.channel: on_plane(ch, plane)) if on_plane is not None else None),
        )
        target = Path(result.target)
        gaps = _planes_with_gaps(result.coverage)
        short = _planes_shorter_than_exposure(scan.ttl_s, camera)
        np.savez(out_dir / f"{camera.channel}.coverage.npz", coverage=result.coverage.astype(np.float32))
        record = {
            "source": str(source),
            "image_2d": str(result.image_2d_target) if result.image_2d_target is not None else None,
            "overview": str(result.overview_target) if result.overview_target is not None else None,
            "scan_json": str(directory / "scan.json"),
            "camera_id": camera_id,
            "channel": camera.channel,
            "time_model": scan.time_model.name,
            "plane_spacing_um": scan.plane_spacing_um,
            "n_planes": int(result.coverage.shape[0]),
            "output_frame": frame,
            "sheet_angle_deg": sheet_angle_deg,
            "matrix": result.mapping.matrix.tolist(),
            "first_plane": result.mapping.first_plane,
            "c1_shape": list(result.mapping.out_shape),
            "calibration": {
                "delta_s": camera.delta_s,
                "line_time_s": camera.line_time_s,
                "readout_order": camera.readout_order,
                "source": camera.calibration_source,
            },
            "cval": cval,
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
        (out_dir / f"{camera.channel}.resample.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        stdout.write(
            f"{camera_id}: {result.frames_used}/{camera.frame_start_s.size} frames -> "
            f"{record['n_planes']} planes at {scan.plane_spacing_um:g} um ({frame} frame), {target}\n"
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
        targets.append(target)
    return targets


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
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """CLI entry point; returns the process exit code."""
    if not math.isfinite(cval):
        stderr.write(f"--cval must be finite, got {cval}\n")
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
            stdout=stdout,
        )
    except (OSError, ValueError, KeyError) as error:
        stderr.write(f"vxl resample: {error}\n")
        return 1
    return 0
