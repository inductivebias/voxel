"""The record inside a resampled dataset: the one geometric step from the acquired dataset it was made from."""

from collections.abc import Mapping, Sequence
from typing import Any

from vxl_records.tform import SCHEMA_VERSION

type Matrix = Sequence[Sequence[float]]


def resample_record(
    *,
    image_id: str,
    input_image_id: str | None,
    ttl_source: str | None,
    between_ttls: str,
    events_file: str,
    scan_direction: int | None,
    delta_s: float,
    line_time_s: float,
    readout_order: str,
    row_timing_source: str,
    camera_frame_mapping: Matrix | None,
    stage_frame_mapping: Matrix | None,
    output_frame: str,
    resampling_method: Mapping[str, str],
    fill: float,
    grid_shape: Sequence[int],
    grid_voxel_um: Sequence[float],
    grid_origin_um: Sequence[float] | None,
    grid_shear_xz: float,
    grid_shear_yz: float,
    grid_dtype: str,
    frames_skipped: Sequence[int],
    software: Mapping[str, str | bool | None],
    beside: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble ``tform/voxel/resample.json`` for a dataset resampled from a free-run pass.

    Every path in the record is relative to the record file, so the caller gives them that way.

    Args:
        image_id: The resampled dataset's own ``img-...`` ID.
        input_image_id: The ``img-...`` ID of the acquired dataset it was made from, or ``None`` when that
            dataset carries no record naming it.
        ttl_source: Which TTLs defined the planes, as the pass says (``di`` or ``virtual``); ``None`` when
            it does not say.
        between_ttls: The resampler's name for how it placed times between TTLs.
        events_file: The file holding the TTL, encoder and frame times the resampler read.
        scan_direction: ``1`` when the pass says the stage moved toward larger positions along the scan axis,
            ``-1`` when toward smaller ones, ``None`` when it does not say. The dataset's planes are in the
            order they were acquired whichever it is, so for ``-1`` ``output_grid`` runs against the stage.
        delta_s: The delay from a frame's exposure edges to light collection that was applied.
        line_time_s: The time per stored row that was applied.
        readout_order: The order rows were taken to be read in.
        row_timing_source: Where the row timing came from, such as ``nominal``.
        camera_frame_mapping: The resampler's 4 x 4 matrix for a camera-frame output. It takes an acquired
            pixel ``(row, column, Z', 1)``, with Z' the fractional plane the stage was at, to its place along
            the motion in planes and its fractional row and column in the output.
        stage_frame_mapping: The same for a stage-frame output. Either is ``None`` when the geometry cannot
            be expressed in that frame.
        output_frame: Which of the two the dataset was written through, ``camera`` or ``stage``.
        resampling_method: The resampler's names for how it filled a voxel: ``weights`` along the motion,
            ``lateral`` across it, and the ``reduction`` of what reached the voxel.
        fill: The value given to voxels no light reached.
        grid_shape: The dataset's ``(z, y, x)`` shape.
        grid_voxel_um: Its ``(z, y, x)`` voxel size.
        grid_origin_um: The ``(z, y, x)`` position of its first voxel before the shear is applied.
        grid_shear_xz: How far ``x`` moves per unit of ``z``; zero in a stage-frame dataset.
        grid_shear_yz: How far ``y`` moves per unit of ``z``.
        grid_dtype: Its data type, such as ``uint16``.
        frames_skipped: Indices of the acquired frames left out because they had no usable time.
        software: The running Voxel, as ``vxl._utils.software.software_version`` gives it.
        beside: What ``<channel>.resample.json`` beside the dataset records. Every field of it is kept,
            except that a field this record defines replaces one of the same name: ``time_model``, which
            that file holds as the bare ``between_ttls`` name.
    """
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "image_id": image_id,
        "input_image_id": input_image_id,
        "kind": "free_run_resample",
        "time_model": {"ttl_source": ttl_source, "between_ttls": between_ttls, "events_file": events_file},
        "scan_direction": scan_direction,
        "row_timing": {
            "delta_s": delta_s,
            "line_time_s": line_time_s,
            "readout_order": readout_order,
            "source": row_timing_source,
        },
        "camera_frame_mapping": _rows(camera_frame_mapping),
        "stage_frame_mapping": _rows(stage_frame_mapping),
        "output_frame": output_frame,
        "resampling": {**resampling_method, "fill": fill},
        "output_grid": {
            "shape": list(grid_shape),
            "voxel_um": list(grid_voxel_um),
            "origin_um": None if grid_origin_um is None else list(grid_origin_um),
            "shear_xz": grid_shear_xz,
            "shear_yz": grid_shear_yz,
            "dtype": grid_dtype,
        },
        "frames_skipped": list(frames_skipped),
    }
    return {**record, **{key: value for key, value in beside.items() if key not in record}, "software": dict(software)}


def _rows(matrix: Matrix | None) -> list[list[float]] | None:
    return None if matrix is None else [list(row) for row in matrix]
