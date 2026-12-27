"""The acquisition record: a camera and every step from its sensor to the array an acquired dataset stores.

:func:`acquisition_record` builds the content of ``tform/voxel/acquisition.json`` from plain values. The
machine that holds the dataset writes it once, when the dataset is closed and its frame count is final.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from . import ACQUISITION_RECORD, SCHEMA_VERSION

# From the record's folder up to the folder that holds the dataset: "../../../" for tform/voxel/acquisition.json.
_UP_TO_DATASET_FOLDER = "../" * len(ACQUISITION_RECORD.parts)


@dataclass(frozen=True)
class Prefilter:
    """A filter applied in software to each camera frame, before software binning.

    Attributes:
        name: The filter's name, for example ``"highpass"``.
        size: The kernel's width and height in pixels.
        sigma: The standard deviation, in pixels, of a kernel with Gaussian weights; ``None`` for any other.
        add: The offset a high-pass filter adds to its result; ``None`` for a filter that adds none.
    """

    name: str
    size: int
    sigma: float | None = None
    add: float | None = None


@dataclass(frozen=True)
class SensorToStore:
    """A camera and how a pixel of its sensor becomes a pixel of a stored frame.

    Read from the camera's settings when the dataset is sized. Offsets and shapes are (rows, columns) in
    unbinned sensor pixels. Whatever the camera does not report is ``None``.

    Attributes:
        camera_id: The camera's device ID.
        serial: The camera's serial number.
        model: The camera's product name.
        sensor_shape_yx: The whole sensor.
        region_offset_yx: Where the region the camera reads sits on the sensor.
        region_shape_yx: The region the camera reads.
        camera_binning: The factor the camera bins the region by, in rows and in columns.
        readout: ``"rolling"`` or ``"global"``.
        readout_order: The order rows are read in: ``"top_down"``, ``"bottom_up"`` or ``"center_out"``.
        sensor_mode: The camera's own name for its sensor mode.
        readout_time_ms: How long the camera takes to read the region out.
        line_time_s: The time between successive sensor rows, when the camera reports it directly.
        exposure_time_ms: The exposure time.
        software_binning_yx: The factors frames are binned by in software, after the camera's own binning.
        software_binning_mode: How software binning reduces a bin, for example ``"mean"``.
        prefilter: The filter applied to each frame before software binning, or ``None`` when there is none.
        rounding: How software processing rounds its result to the stored type; ``None`` when frames are
            stored as the camera delivered them.
        clip: The lowest and highest values software processing can store; ``None`` as for ``rounding``.
        dtype: The stored array's data type.
    """

    camera_id: str
    serial: str | None
    model: str | None
    sensor_shape_yx: tuple[int, int] | None
    region_offset_yx: tuple[int, int]
    region_shape_yx: tuple[int, int]
    camera_binning: int
    readout: str | None
    readout_order: str | None
    sensor_mode: str | None
    readout_time_ms: float | None
    line_time_s: float | None
    exposure_time_ms: float
    software_binning_yx: tuple[int, int]
    software_binning_mode: str
    prefilter: Prefilter | None
    rounding: str | None
    clip: tuple[int, int] | None
    dtype: str


def _line_time_s(camera: SensorToStore) -> float | None:
    """The time per sensor row: the camera's own figure, else its readout time over the region's rows."""
    if camera.line_time_s is not None:
        return camera.line_time_s
    if camera.readout_time_ms is None:
        return None
    return camera.readout_time_ms / 1000 / camera.region_shape_yx[0]


def acquisition_record(
    camera: SensorToStore,
    *,
    image_id: str,
    acquisition_id: str,
    volume: str,
    image_axes_to_stage: Mapping[str, str] | None,
    frame_count: int,
    frame_number_source: Literal["camera", "delivery"],
    first_frame_number: int | None,
    dropped_frames_file: str | None,
    software: Mapping[str, str | bool | None],
) -> dict[str, Any]:
    """Build the content of an acquired dataset's ``tform/voxel/acquisition.json``.

    Args:
        camera: The camera and how its sensor's pixels reach the stored array.
        image_id: The dataset's ``img-...`` ID.
        acquisition_id: The run's ``acq-...`` ID.
        volume: The volume of the run the dataset belongs to, as its folder is named (``"000007"``).
        image_axes_to_stage: The stage axis each of the dataset's ``z``, ``y`` and ``x`` axes follows, or
            ``None`` when the dataset's origin is its own and not a stage position.
        frame_count: The number of frames stored, final once the dataset is closed.
        frame_number_source: ``"camera"`` when frames carry the camera's own numbers, which skip exposures
            that never arrived; ``"delivery"`` when the numbers only count delivered frames.
        first_frame_number: The number of the first stored frame, or ``None`` when no frame was stored.
        dropped_frames_file: The file beside the dataset that lists the camera frames that never arrived, or
            ``None`` when there is none.
        software: The running software's name, version, commit and whether its checkout had local changes.

    Returns:
        The record as JSON-ready values. ``steps`` lists every step between the sensor and the stored array
        in the order applied. Paths are relative to the record file.
    """
    steps: list[dict[str, Any]] = [
        {"kind": "sensor_region", "offset_yx": list(camera.region_offset_yx), "shape_yx": list(camera.region_shape_yx)},
        # The camera delivers region // factor rows and columns.
        {"kind": "camera_binning", "factor_yx": [camera.camera_binning, camera.camera_binning], "remainder": "floor"},
        {
            "kind": "camera_mode",
            "readout": camera.readout,
            "readout_order": camera.readout_order,
            "sensor_mode": camera.sensor_mode,
            "readout_time_ms": camera.readout_time_ms,
            "line_time_s": _line_time_s(camera),
            "exposure_time_ms": camera.exposure_time_ms,
        },
        {
            "kind": "frames_to_planes",
            "rule": "delivered_frame_index",
            "frame_number_source": frame_number_source,
            "first_frame_number": first_frame_number,
            "frame_count": frame_count,
            "dropped_frames_in": (
                None if dropped_frames_file is None else f"{_UP_TO_DATASET_FOLDER}{dropped_frames_file}"
            ),
        },
    ]
    if (prefilter := camera.prefilter) is not None:
        steps.append(
            {
                "kind": "prefilter",
                "name": prefilter.name,
                "size": prefilter.size,
                "sigma": prefilter.sigma,
                "add": prefilter.add,
            }
        )
    steps.append(
        {
            "kind": "software_binning",
            "factor_yx": list(camera.software_binning_yx),
            "mode": camera.software_binning_mode,
            # Output bin k covers input rows (or columns) [k * factor, (k + 1) * factor).
            "remainder": "trailing rows and columns dropped",
            "rounding": camera.rounding,
            "clip": None if camera.clip is None else list(camera.clip),
        }
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "image_id": image_id,
        "acquisition_id": acquisition_id,
        "volume": volume,
        "camera": {
            "id": camera.camera_id,
            "serial": camera.serial,
            "model": camera.model,
            "sensor_shape_yx": None if camera.sensor_shape_yx is None else list(camera.sensor_shape_yx),
        },
        "image_axes_to_stage": None if image_axes_to_stage is None else dict(image_axes_to_stage),
        "steps": steps,
        "dtype": camera.dtype,
        "software": dict(software),
    }


def stored_array(shape: Sequence[int], voxel_um: Sequence[float]) -> dict[str, Any]:
    """The ``stored`` entry of a kept acquisition record: the acquired array's ``(z, y, x)`` shape and voxel size."""
    return {"shape": [int(size) for size in shape], "voxel_um": [float(size) for size in voxel_um]}


def acquisition_record_copy(
    record: Mapping[str, Any], *, dropped_frames_in: str | None, stored: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Return a copy of ``record`` with ``stored`` set and its dropped-frame path, if any, as ``dropped_frames_in``.

    ``stored`` is from :func:`stored_array`, or ``None`` when the acquired array's shape and voxel size are unknown.
    """
    copy = {**record, "stored": None if stored is None else dict(stored)}
    steps = record.get("steps")
    if isinstance(steps, list):
        copy["steps"] = [
            {**step, "dropped_frames_in": dropped_frames_in}
            if isinstance(step, dict) and step.get("dropped_frames_in") is not None
            else step
            for step in steps
        ]
    return copy
