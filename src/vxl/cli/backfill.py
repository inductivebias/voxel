"""``vxl backfill``: write the records Voxel keeps inside its datasets into a run made before it wrote them.

A run folder holds ``manifest.json`` and ``volumes/<volume>/<profile>/`` pass folders. For every dataset of a
free-run pass that lacks one, this writes under ``tform/voxel/``:

- ``acquisition.json`` in an acquired dataset that has none;
- ``source_acquisition.json`` in a resampled dataset whose acquired frames were not kept;
- ``resample.json`` as well in a resampled dataset that has none, from ``<channel>.resample.json`` beside it.

The values come from what the run did record: the manifest's snapshot of the profile and hardware,
``scan.json`` and ``scan_events.npz``. Each record written here says so in ``rebuilt``: the files it was
built from, and the values that are Voxel's defaults because the run recorded no setting for them. A record
that exists is never changed.
"""

import datetime
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from ome_zarr_writer.dataset import OmeZarrDataset
from ome_zarr_writer.resample import RESAMPLING_METHOD
from vxl_records import new_image_id
from vxl_records.tform import ACQUISITION_RECORD, RESAMPLE_RECORD, SOURCE_ACQUISITION_RECORD
from vxl_records.tform.acquisition import Prefilter, SensorToStore, acquisition_record, stored_array
from vxl_records.tform.resample import resample_record

from vxl._utils.files import write_whole
from vxl._utils.software import software_version

_DEFAULT_BIN_MODE = "mean"
_DEFAULT_FILTER_SIZE = 3
# The Voxel that made the run, where the run does not say which it was.
_UNKNOWN_SOFTWARE: Mapping[str, str | bool | None] = {"name": "voxel", "version": None, "commit": None, "dirty": None}


class RebuildError(ValueError):
    """The run does not record enough to rebuild a dataset's record."""


@dataclass(frozen=True)
class _Pass:
    """One pass folder of a run and what the run recorded about it."""

    folder: Path
    volume: str
    profile: Mapping[str, Any]
    hardware: Mapping[str, Any]
    free_run: Mapping[str, Any]
    recorded: Mapping[str, Any]
    acquisition_id: str


def _load(path: Path) -> dict[str, Any]:
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise RebuildError(f"{path} is not a JSON object")
    return content


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _camera_serial(hardware: Mapping[str, Any], camera_id: str) -> str | None:
    """The serial number the camera was opened by, wherever the instrument declares the camera."""
    declared = [_mapping(hardware.get("devices")).get(camera_id)]
    declared += [
        _mapping(_mapping(node).get("devices")).get(camera_id) for node in _mapping(hardware.get("nodes")).values()
    ]
    for device in declared:
        serial = _mapping(_mapping(device).get("init")).get("serial")
        if isinstance(serial, str):
            return serial
    return None


def _sensor_to_store(scan: _Pass, camera_id: str, *, dtype: str) -> tuple[SensorToStore, list[str]]:
    """The camera's settings for the pass, and the names of those that are defaults, not recorded settings."""
    props = _mapping(_mapping(scan.profile.get("props")).get(camera_id))
    roi = _mapping(_mapping(scan.profile.get("rois")).get(camera_id))
    if not all(isinstance(roi.get(key), int) for key in ("x", "y", "w", "h")):
        raise RebuildError(f"the manifest's profile records no sensor region for {camera_id}")
    timing = _mapping(_mapping(scan.free_run.get("cameras")).get(camera_id))
    calibration, sources = (
        _mapping(timing.get("calibration")),
        _mapping(_mapping(timing.get("calibration")).get("sources")),
    )
    exposure = timing.get("exposure_time_ms", props.get("exposure_time_ms"))
    if not isinstance(exposure, int | float):
        raise RebuildError(f"neither scan.json nor the manifest records an exposure time for {camera_id}")
    assumed: list[str] = []

    def setting(name: str, default: Any, step: str) -> Any:
        if name in props:
            return props[name]
        assumed.append(step)
        return default

    binning = int(setting("binning", 1, "camera_binning.factor_yx"))
    bin_yx = (int(props.get("gpu_bin_y", 1)), int(props.get("gpu_bin_x", 1)))
    filter_name = str(props.get("gpu_pre_filter", "none"))
    processed = bin_yx != (1, 1) or filter_name != "none"
    bin_mode = (
        str(setting("gpu_bin_mode", _DEFAULT_BIN_MODE, "software_binning.mode")) if processed else _DEFAULT_BIN_MODE
    )
    # The pass's nominal row time is the camera's readout time over the stored rows, so the readout time
    # is that product. A measured or reported row time says nothing about the readout time.
    stored_rows = roi["h"] // binning // bin_yx[0]
    line_time_s = calibration.get("line_time_s")
    nominal = sources.get("line_time_s", calibration.get("source")) == "nominal"
    readout_time_ms = (
        line_time_s * stored_rows * 1000 if nominal and isinstance(line_time_s, int | float) and line_time_s else None
    )
    return (
        SensorToStore(
            camera_id=camera_id,
            serial=_camera_serial(scan.hardware, camera_id),
            model=None,
            sensor_shape_yx=None,
            region_offset_yx=(roi["y"], roi["x"]),
            region_shape_yx=(roi["h"], roi["w"]),
            camera_binning=binning,
            readout=None,
            readout_order=calibration.get("readout_order") if sources.get("readout_order") == "reported" else None,
            sensor_mode=props.get("sensor_mode") if isinstance(props.get("sensor_mode"), str) else None,
            readout_time_ms=readout_time_ms,
            line_time_s=None,
            exposure_time_ms=float(exposure),
            software_binning_yx=bin_yx,
            software_binning_mode=bin_mode,
            prefilter=(
                None
                if filter_name == "none"
                else Prefilter(name=filter_name, size=int(props.get("gpu_filter_size", _DEFAULT_FILTER_SIZE)))
            ),
            rounding="round_half_up" if processed else None,
            clip=(0, int(np.iinfo(dtype).max)) if processed else None,
            dtype=dtype,
        ),
        assumed,
    )


def _rebuilt(sources: Sequence[str], assumed: Sequence[str]) -> dict[str, Any]:
    return {"from": list(sources), "assumed": list(assumed), "software": software_version()}


def _acquisition(
    scan: _Pass,
    camera_id: str,
    *,
    image_id: str,
    frame_count: int,
    dtype: str,
    software: Mapping[str, str | bool | None] = _UNKNOWN_SOFTWARE,
    resampled_as: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The acquisition record of ``camera_id``'s dataset of the pass, as it reads from a dataset in the pass folder."""
    camera, assumed = _sensor_to_store(scan, camera_id, dtype=dtype)
    events = str(scan.free_run.get("events_file", "scan_events.npz"))
    first: int | None = None
    if (scan.folder / events).exists():
        with np.load(scan.folder / events) as arrays:
            numbers = arrays.get(f"{camera_id}/frame_number")
            first = int(numbers[0]) if numbers is not None and numbers.size else None
    source = _mapping(_mapping(scan.recorded.get("cameras")).get(camera_id)).get("frame_number_source")
    if source not in ("camera", "delivery"):
        raise RebuildError(f"scan.json does not say where {camera_id}'s frame numbers came from")
    record = acquisition_record(
        camera,
        image_id=image_id,
        acquisition_id=scan.acquisition_id,
        volume=scan.volume,
        image_axes_to_stage=None,
        frame_count=frame_count,
        frame_number_source=source,
        first_frame_number=first,
        dropped_frames_file=events if (scan.folder / events).exists() else None,
        software=software,
    )
    sources = ["manifest.json", "scan.json", events]
    if resampled_as is None:
        return {**record, "rebuilt": _rebuilt(sources, assumed)}
    # Kept inside the resampled dataset, so it also holds what the acquired dataset's own metadata did.
    stored = _acquired_array(resampled_as, camera, frame_count)
    return {**record, "stored": stored, "rebuilt": _rebuilt([*sources, RESAMPLE_RECORD.name], assumed)}


def _resample(scan: _Pass, store: Path, beside: Mapping[str, Any], *, input_image_id: str) -> dict[str, Any]:
    """The record of a resampled dataset that has none, from ``<channel>.resample.json`` beside it."""
    if beside.get("output_frame") != "stage":
        # Only a stage-frame dataset's shear is known without its record: it has none.
        raise RebuildError(f"{store.name} was not resampled into the stage frame, so its shear is not on record")
    grid = OmeZarrDataset.read_metadata(store)
    calibration = _mapping(beside.get("calibration"))
    here = {"source": None, "source_record": SOURCE_ACQUISITION_RECORD.name, "scan_json": "../../../scan.json"}
    here |= {key: f"../../../{Path(str(beside[key])).name}" for key in ("image_2d", "overview") if beside.get(key)}
    record = resample_record(
        image_id=new_image_id(datetime.datetime.now(tz=datetime.UTC)),
        input_image_id=input_image_id,
        ttl_source=scan.free_run.get("ttl_source"),
        between_ttls=str(beside.get("time_model")),
        events_file=f"../../../{scan.free_run.get('events_file', 'scan_events.npz')}",
        scan_direction=scan.free_run.get("scan_direction"),
        delta_s=float(calibration.get("delta_s", 0.0)),
        line_time_s=float(calibration.get("line_time_s", 0.0)),
        readout_order=str(calibration.get("readout_order")),
        row_timing_source=str(calibration.get("source")),
        camera_frame_mapping=None,
        stage_frame_mapping=beside.get("matrix"),
        output_frame="stage",
        resampling_method=RESAMPLING_METHOD,
        fill=float(beside.get("cval", 0.0)),
        grid_shape=[grid.volume_shape.z, grid.volume_shape.y, grid.volume_shape.x],
        grid_voxel_um=[grid.voxel_size.z, grid.voxel_size.y, grid.voxel_size.x],
        grid_origin_um=None,
        grid_shear_xz=0.0,
        grid_shear_yz=0.0,
        grid_dtype=str(grid.dtype),
        frames_skipped=list(beside.get("frames_skipped") or []),
        software=_UNKNOWN_SOFTWARE,
        beside={**beside, **here},
    )
    assumed = ["resampling", "camera_frame_mapping", "output_grid.origin_um"]
    return {
        **record,
        "rebuilt": _rebuilt([f"{store.name.removesuffix('.ome.zarr')}.resample.json", "zarr.json"], assumed),
    }


def _acquired_array(resample: Mapping[str, Any], camera: SensorToStore, frames: int) -> dict[str, Any] | None:
    """The shape and voxel size of the acquired array a stage-frame dataset was resampled from.

    The resampler keeps rows and columns and moves each along the scan by its distance down the tilted
    sheet: ``pixel * cos(angle) / plane spacing`` planes per row (or column). Its matrix holds that
    factor, so the pixel size along the sheet follows from it; across the sheet a voxel is a pixel.
    ``None`` when the record does not hold what this needs.
    """
    matrix = resample.get("stage_frame_mapping") or resample.get("matrix")
    grid = _mapping(resample.get("output_grid")).get("voxel_um")
    spacing, angle = resample.get("plane_spacing_um"), resample.get("sheet_angle_deg")
    if (
        resample.get("output_frame") != "stage"
        or not isinstance(spacing, int | float)
        or not isinstance(angle, int | float)
    ):
        return None
    if not isinstance(matrix, list) or not isinstance(grid, list) or len(grid) != 3:
        return None
    along = math.cos(math.radians(angle))
    if abs(along) < 1e-9:
        return None
    pixel = [
        abs(float(k)) * spacing / along if k else float(size) for k, size in zip(matrix[0][:2], grid[1:], strict=True)
    ]
    binned = [camera.camera_binning * factor for factor in camera.software_binning_yx]
    rows, columns = (size // factor for size, factor in zip(camera.region_shape_yx, binned, strict=True))
    return stored_array((frames, rows, columns), (float(spacing), *pixel))


def _records_owed(scan: _Pass, channel: str, image_id: object) -> dict[Path, dict[str, Any]]:
    """The record files ``channel``'s dataset of the pass lacks, by path, with their content."""
    store = scan.folder / f"{channel}.ome.zarr"
    cameras = {
        str(_mapping(entry).get("channel")): camera_id
        for camera_id, entry in _mapping(scan.free_run.get("cameras")).items()
    }
    if not store.is_dir() or (store / ACQUISITION_RECORD).exists() or (store / SOURCE_ACQUISITION_RECORD).exists():
        return {}
    if not isinstance(image_id, str):
        raise RebuildError("the manifest names no image ID for it")
    if (camera_id := cameras.get(channel)) is None:
        raise RebuildError(f"scan.json names no camera for channel {channel}")
    dtype = str(OmeZarrDataset.read_metadata(store).dtype)
    beside_path = scan.folder / f"{channel}.resample.json"
    written = _load(store / RESAMPLE_RECORD) if (store / RESAMPLE_RECORD).exists() else None
    if written is None and not beside_path.exists():
        frames = OmeZarrDataset.read_metadata(store).volume_shape.z
        record = _acquisition(scan, camera_id, image_id=image_id, frame_count=frames, dtype=dtype)
        return {store / ACQUISITION_RECORD: record}
    # A resampled dataset: its acquired frames, and their record, are gone.
    delivered = _mapping(_mapping(scan.free_run.get("cameras")).get(camera_id)).get("frames_delivered")
    if not isinstance(delivered, int):
        raise RebuildError(f"scan.json does not say how many frames {camera_id} delivered")
    owed: dict[Path, dict[str, Any]] = {}
    input_image_id = image_id if written is None else written.get("input_image_id") or image_id
    if written is None:
        written = owed[store / RESAMPLE_RECORD] = _resample(
            scan, store, _load(beside_path), input_image_id=input_image_id
        )
    # The Voxel that resampled the frames is the one that acquired them, in the same run.
    software = {} if (store / RESAMPLE_RECORD) in owed else _mapping(written.get("software"))
    owed[store / SOURCE_ACQUISITION_RECORD] = _acquisition(
        scan,
        camera_id,
        image_id=input_image_id,
        frame_count=delivered,
        dtype=dtype,
        software=software or _UNKNOWN_SOFTWARE,
        resampled_as=written,
    )
    return owed


def backfill_run(run_dir: Path, *, write: bool = True, stdout: TextIO) -> list[Path]:
    """Write every record the datasets of ``run_dir`` lack; return the files written, or that would be.

    With ``write`` false nothing is written. A dataset whose record cannot be rebuilt is reported on
    ``stdout`` and left as it is.

    Raises:
        RebuildError: if the folder has no readable manifest or the run has no ``acq-`` ID.
    """
    manifest = _load(run_dir / "manifest.json")
    acquisition_id = _mapping(manifest.get("tracker")).get("acquisition_id")
    if not isinstance(acquisition_id, str):
        raise RebuildError(f"{run_dir / 'manifest.json'} names no acq- ID for the run")
    profiles = _mapping(_mapping(_mapping(manifest.get("state_snapshot")).get("imaging")).get("profiles"))
    done: list[Path] = []
    for index, volume in enumerate(manifest.get("volumes") or [], start=1):
        name, profile = f"{index:06d}", str(_mapping(volume).get("profile"))
        folder = run_dir / "volumes" / name / profile
        if not (folder / "scan.json").exists():
            continue
        scan_json = _load(folder / "scan.json")
        if scan_json.get("mode") != "free_run":
            stdout.write(f"{name}/{profile}: not a free-run pass, left as it is\n")
            continue
        scan = _Pass(
            folder=folder,
            volume=name,
            profile=_mapping(profiles.get(profile)),
            hardware=_mapping(manifest.get("hardware_snapshot")),
            free_run=_mapping(scan_json.get("free_run")),
            recorded=_mapping(scan_json.get("recorded")),
            acquisition_id=acquisition_id,
        )
        for channel, dataset in _mapping(_mapping(volume).get("datasets")).items():
            image_id = _mapping(dataset).get("image_id")
            try:
                owed = _records_owed(scan, channel, image_id)
            except RebuildError as error:
                stdout.write(f"{name}/{profile}/{channel}: not rebuilt: {error}\n")
                continue
            for path, record in owed.items():
                if write:
                    write_whole(path, f"{json.dumps(record, indent=2)}\n")
                done.append(path)
                stdout.write(f"{'wrote' if write else 'would write'} {path.relative_to(run_dir)}\n")
    return done


def run_backfill(run_dir: Path, *, dry_run: bool, stdout: TextIO, stderr: TextIO) -> int:
    """CLI entry point; returns the process exit code."""
    try:
        done = backfill_run(run_dir, write=not dry_run, stdout=stdout)
    except (RebuildError, OSError, json.JSONDecodeError) as error:
        stderr.write(f"{error}\n")
        return 1
    if not done:
        stdout.write("every dataset already has its records\n")
    return 0
