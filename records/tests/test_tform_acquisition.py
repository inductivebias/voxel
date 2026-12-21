import json
import posixpath
from dataclasses import replace
from pathlib import PurePosixPath

import pytest
from hypothesis import given
from hypothesis import strategies as st
from vxl_records.tform import ACQUISITION_RECORD
from vxl_records.tform.acquisition import Prefilter, SensorToStore, acquisition_record

SOFTWARE = {"name": "voxel", "version": "0.1.0", "commit": "0123abc", "dirty": False}
# A 2000-row region of a 3200-row sensor, stored as the camera delivers it; the camera reports nothing optional.
PLAIN = SensorToStore(
    camera_id="camera_1",
    serial=None,
    model=None,
    sensor_shape_yx=(3200, 3200),
    region_offset_yx=(600, 0),
    region_shape_yx=(2000, 3200),
    camera_binning=1,
    readout=None,
    readout_order=None,
    sensor_mode=None,
    readout_time_ms=None,
    line_time_s=None,
    exposure_time_ms=1.0,
    software_binning_yx=(1, 1),
    software_binning_mode="mean",
    prefilter=None,
    rounding=None,
    clip=None,
    dtype="uint16",
)


def record_of(path: SensorToStore, *, dropped_frames_file: str | None = None) -> dict:
    return acquisition_record(
        path,
        image_id="img-20261215-211112-4f9c2a7e1b3d",
        acquisition_id="acq-20261215-211112-6d2dfca75f8b",
        volume="000007",
        image_axes_to_stage=None,
        frame_count=23,
        frame_number_source="camera",
        first_frame_number=1,
        dropped_frames_file=dropped_frames_file,
        software=SOFTWARE,
    )


def step(record: dict, kind: str) -> dict:
    (found,) = (step for step in record["steps"] if step["kind"] == kind)
    return found


def test_acquisition_record_processed_free_run_stack_names_every_field_in_the_order_applied() -> None:
    path = replace(
        PLAIN,
        serial="serial-under-test",
        model="Model under test",
        camera_binning=2,
        readout="rolling",
        readout_order="top_down",
        sensor_mode="Dynamic Range",
        readout_time_ms=20.0,
        software_binning_yx=(3, 3),
        prefilter=Prefilter(name="highpass", size=3, sigma=0.5, add=100.0),
        rounding="round_half_up",
        clip=(0, 65535),
    )

    record = acquisition_record(
        path,
        image_id="img-20261215-211112-4f9c2a7e1b3d",
        acquisition_id="acq-20261215-211112-6d2dfca75f8b",
        volume="000007",
        image_axes_to_stage={"z": "x", "y": "y", "x": "z"},
        frame_count=23,
        frame_number_source="camera",
        first_frame_number=2,
        dropped_frames_file="scan_events.npz",
        software=SOFTWARE,
    )

    assert record == {
        "schema_version": "0.1",
        "image_id": "img-20261215-211112-4f9c2a7e1b3d",
        "acquisition_id": "acq-20261215-211112-6d2dfca75f8b",
        "volume": "000007",
        "camera": {
            "id": "camera_1",
            "serial": "serial-under-test",
            "model": "Model under test",
            "sensor_shape_yx": [3200, 3200],
        },
        "image_axes_to_stage": {"z": "x", "y": "y", "x": "z"},
        "steps": [
            {"kind": "sensor_region", "offset_yx": [600, 0], "shape_yx": [2000, 3200]},
            {"kind": "camera_binning", "factor_yx": [2, 2], "remainder": "floor"},
            {
                "kind": "camera_mode",
                "readout": "rolling",
                "readout_order": "top_down",
                "sensor_mode": "Dynamic Range",
                "readout_time_ms": 20.0,
                "line_time_s": 1e-5,
                "exposure_time_ms": 1.0,
            },
            {
                "kind": "frames_to_planes",
                "rule": "delivered_frame_index",
                "frame_number_source": "camera",
                "first_frame_number": 2,
                "frame_count": 23,
                "dropped_frames_in": "../../../scan_events.npz",
            },
            {"kind": "prefilter", "name": "highpass", "size": 3, "sigma": 0.5, "add": 100.0},
            {
                "kind": "software_binning",
                "factor_yx": [3, 3],
                "mode": "mean",
                "remainder": "trailing rows and columns dropped",
                "rounding": "round_half_up",
                "clip": [0, 65535],
            },
        ],
        "dtype": "uint16",
        "software": SOFTWARE,
    }


def test_acquisition_record_camera_that_reports_nothing_optional_records_nulls_and_no_prefilter() -> None:
    record = record_of(PLAIN)

    assert record["camera"] == {"id": "camera_1", "serial": None, "model": None, "sensor_shape_yx": [3200, 3200]}
    assert step(record, "camera_mode") == {
        "kind": "camera_mode",
        "readout": None,
        "readout_order": None,
        "sensor_mode": None,
        "readout_time_ms": None,
        "line_time_s": None,
        "exposure_time_ms": 1.0,
    }
    assert [step["kind"] for step in record["steps"]] == [
        "sensor_region",
        "camera_binning",
        "camera_mode",
        "frames_to_planes",
        "software_binning",
    ], "a filter that is off is not a step"
    assert step(record, "frames_to_planes")["dropped_frames_in"] is None
    assert (step(record, "software_binning")["rounding"], step(record, "software_binning")["clip"]) == (None, None)
    assert record["image_axes_to_stage"] is None


@given(
    rows=st.integers(min_value=1, max_value=20_000),
    readout_time_ms=st.floats(min_value=1e-3, max_value=1e4),
    camera_binning=st.sampled_from([1, 2, 4, 8]),
    software_bin_y=st.integers(min_value=1, max_value=16),
)
def test_acquisition_record_unreported_line_time_is_the_readout_time_over_the_regions_sensor_rows(
    rows: int, readout_time_ms: float, camera_binning: int, software_bin_y: int
) -> None:
    path = replace(
        PLAIN,
        region_shape_yx=(rows, 3200),
        readout_time_ms=readout_time_ms,
        camera_binning=camera_binning,
        software_binning_yx=(software_bin_y, 1),
    )

    line_time_s = step(record_of(path), "camera_mode")["line_time_s"]

    assert line_time_s * rows == pytest.approx(readout_time_ms / 1000), "per sensor row, whatever the binning"


def test_acquisition_record_reported_line_time_is_recorded_as_the_camera_gave_it() -> None:
    path = replace(PLAIN, readout_time_ms=20.0, line_time_s=4.87e-6)

    assert step(record_of(path), "camera_mode")["line_time_s"] == 4.87e-6


@given(
    folder=st.lists(st.from_regex(r"[a-z0-9_]{1,8}", fullmatch=True), min_size=1, max_size=4),
    file_name=st.from_regex(r"[a-z_]{1,12}\.npz", fullmatch=True),
)
def test_acquisition_record_dropped_frames_path_leads_from_the_record_to_the_file_beside_the_dataset(
    folder: list[str], file_name: str
) -> None:
    dataset = PurePosixPath(*folder) / "gfp.ome.zarr"

    relative = step(record_of(PLAIN, dropped_frames_file=file_name), "frames_to_planes")["dropped_frames_in"]

    record_folder = dataset / ACQUISITION_RECORD.parent
    assert posixpath.normpath(str(record_folder / relative)) == str(dataset.parent / file_name)


optional_text = st.none() | st.text(max_size=12)
optional_time = st.none() | st.floats(min_value=1e-6, max_value=1e4)
shape = st.tuples(st.integers(min_value=1, max_value=20_000), st.integers(min_value=1, max_value=20_000))
paths = st.builds(
    SensorToStore,
    camera_id=st.text(min_size=1, max_size=12),
    serial=optional_text,
    model=optional_text,
    sensor_shape_yx=shape,
    region_offset_yx=st.tuples(st.integers(min_value=0, max_value=20_000), st.integers(min_value=0, max_value=20_000)),
    region_shape_yx=shape,
    camera_binning=st.sampled_from([1, 2, 4, 8]),
    readout=optional_text,
    readout_order=optional_text,
    sensor_mode=optional_text,
    readout_time_ms=optional_time,
    line_time_s=optional_time,
    exposure_time_ms=st.floats(min_value=1e-3, max_value=1e4),
    software_binning_yx=st.tuples(st.integers(min_value=1, max_value=16), st.integers(min_value=1, max_value=16)),
    software_binning_mode=st.sampled_from(["mean", "median", "max", "nearest"]),
    prefilter=st.none() | st.builds(Prefilter, name=st.text(max_size=12), size=st.sampled_from([3, 5])),
    rounding=optional_text,
    clip=st.none() | st.just((0, 65535)),
    dtype=st.sampled_from(["uint8", "uint16"]),
)


@given(
    path=paths,
    axes=st.none() | st.permutations("xyz").map(lambda stage: dict(zip("zyx", stage, strict=True))),
    frame_count=st.integers(min_value=0, max_value=10**6),
    first_frame_number=st.none() | st.integers(min_value=1, max_value=10**6),
    dropped_frames_file=st.none() | st.just("scan_events.npz"),
)
def test_acquisition_record_any_path_is_plain_json_with_the_prefilter_step_only_when_there_is_one(
    path: SensorToStore,
    axes: dict[str, str] | None,
    frame_count: int,
    first_frame_number: int | None,
    dropped_frames_file: str | None,
) -> None:
    record = acquisition_record(
        path,
        image_id="img-20261215-211112-4f9c2a7e1b3d",
        acquisition_id="acq-20261215-211112-6d2dfca75f8b",
        volume="000001",
        image_axes_to_stage=axes,
        frame_count=frame_count,
        frame_number_source="delivery",
        first_frame_number=first_frame_number,
        dropped_frames_file=dropped_frames_file,
        software=SOFTWARE,
    )

    assert json.loads(json.dumps(record)) == record, "nothing but JSON's own types, so it reads back as written"
    kinds = [step["kind"] for step in record["steps"]]
    assert kinds.count("prefilter") == (path.prefilter is not None)
    assert kinds[-1] == "software_binning", "the last step writes the stored array"
    assert list(record) == [
        "schema_version",
        "image_id",
        "acquisition_id",
        "volume",
        "camera",
        "image_axes_to_stage",
        "steps",
        "dtype",
        "software",
    ]
