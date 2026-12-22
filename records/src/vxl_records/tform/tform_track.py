"""The light record inside a 2D picture made from a dataset: what it was made from, how, and where its pixels sit.

A picture has no image ID of its own; its record names the dataset it was derived from.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from vxl_records.tform import SCHEMA_VERSION

_AXES = ("z", "y", "x")


def mean_projection_record(
    *,
    acquisition_id: str | None,
    image_id: str,
    record: str,
    mean_along: str,
    resampled_to_pixel_um: float | None,
    pixel_to_um: Sequence[Sequence[float]],
    averaged_um: Sequence[float],
    frame: str,
    scan_direction: int | None,
    image_axes_to_stage: Mapping[str, str] | None,
    software: Mapping[str, str | bool | None],
) -> dict[str, Any]:
    """Assemble ``tform/voxel/tform_track.json`` for a picture that is the mean of a dataset along one axis.

    Args:
        acquisition_id: The ``acq-...`` ID of the acquisition behind the dataset, or ``None`` when nothing
            names it.
        image_id: The ``img-...`` ID of the dataset the picture was made from.
        record: That dataset's own record, as a path relative to this record's file.
        mean_along: The dataset axis that was averaged away, ``z``, ``y`` or ``x``.
        resampled_to_pixel_um: The pixel size the mean was then resampled to, or ``None`` when it keeps the
            dataset's pixels.
        pixel_to_um: Three rows, one per ``z``, ``y`` and ``x`` in the dataset's physical frame. A row
            ``(a, b, c)`` puts the pixel at ``a * row + b * column + c`` micrometres along that axis.
        averaged_um: How far the voxels behind one pixel extend along ``z``, ``y`` and ``x``.
        frame: The frame of the dataset the picture was made from. In ``stage`` each row of ``pixel_to_um``
            is micrometres along the stage axis named for it. In ``camera`` the rows are that dataset's own
            sheared coordinates: ``z`` is the stage position along the scan, but ``y`` and ``x`` follow the
            sensor's rows and columns.
        scan_direction: ``1`` when the pass says the stage moved toward larger positions along the scan
            axis, ``-1`` when toward smaller ones, ``None`` when it does not say. For ``-1`` the dataset's
            own grid runs against the stage; ``pixel_to_um`` must then give the true positions whenever
            ``image_axes_to_stage`` is given.
        image_axes_to_stage: The stage axis that each of ``z``, ``y`` and ``x`` follows, or ``None`` when
            the positions are not known to be stage positions. They are then the dataset's own.
        software: The running Voxel, as ``vxl._utils.software.software_version`` gives it.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "mean_projection",
        "derived_from": {"acquisition_id": acquisition_id, "image_id": image_id, "record": record},
        "how": {"mean_along": mean_along, "resampled_to_pixel_um": resampled_to_pixel_um},
        "position": {
            "pixel_to_um": [list(row) for row in pixel_to_um],
            "axes": list(_AXES),
            "stage_axes": None if image_axes_to_stage is None else [image_axes_to_stage[axis] for axis in _AXES],
            "frame": frame,
            "scan_direction": scan_direction,
            "averaged_um": list(averaged_um),
        },
        "software": dict(software),
    }
