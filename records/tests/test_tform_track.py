from vxl_records.tform.tform_track import mean_projection_record

_SOFTWARE = {"name": "voxel", "version": "0.1.0", "commit": "0123abc", "dirty": False}


def test_mean_projection_record_stage_axes_follow_the_rows_of_pixel_to_um() -> None:
    pixel_to_um = [[0.0, 0.0, 1007.0], [1.0, 0.0, 10.3], [0.0, 1.0, 523.8]]

    record = mean_projection_record(
        acquisition_id="acq-20260305-010203-0f1e2d3c4b5a",
        image_id="img-20260306-010506-ba9876543210",
        record="../../../green.ome.zarr/tform/voxel/resample.json",
        mean_along="z",
        resampled_to_pixel_um=1.0,
        pixel_to_um=pixel_to_um,
        averaged_um=(14.0, 0.0, 7.0),
        frame="camera",
        scan_direction=1,
        # Given out of order: the record lists stage axes in the order of its position rows.
        image_axes_to_stage={"x": "z", "y": "y", "z": "x"},
        software=_SOFTWARE,
    )

    assert record["position"] == {
        "pixel_to_um": pixel_to_um,
        "axes": ["z", "y", "x"],
        "stage_axes": ["x", "y", "z"],
        "frame": "camera",
        "scan_direction": 1,
        "averaged_um": [14.0, 0.0, 7.0],
    }
    assert record["derived_from"] == {
        "acquisition_id": "acq-20260305-010203-0f1e2d3c4b5a",
        "image_id": "img-20260306-010506-ba9876543210",
        "record": "../../../green.ome.zarr/tform/voxel/resample.json",
    }
    assert record["how"] == {"mean_along": "z", "resampled_to_pixel_um": 1.0}
    assert "image_id" not in record, "a picture has no image ID of its own"


def test_mean_projection_record_dataset_without_known_stage_axes_names_none() -> None:
    record = mean_projection_record(
        acquisition_id=None,
        image_id="img-20260306-010506-ba9876543210",
        record="../../../green.ome.zarr/tform/voxel/resample.json",
        mean_along="y",
        resampled_to_pixel_um=None,
        pixel_to_um=[[0.0, 2.0, 101.0], [0.0, 0.0, 11.8], [0.4, 0.0, 20.0]],
        averaged_um=(0.0, 4.0, 0.0),
        frame="stage",
        scan_direction=None,
        image_axes_to_stage=None,
        software=_SOFTWARE,
    )

    assert record["position"]["stage_axes"] is None
    assert (record["position"]["frame"], record["position"]["scan_direction"]) == ("stage", None)
    assert record["derived_from"]["acquisition_id"] is None
