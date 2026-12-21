from vxl_records.tform.resample import resample_record


def test_resample_record_field_beside_the_dataset_named_like_a_record_field_keeps_the_record_field() -> None:
    identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    record = resample_record(
        image_id="img-20260306-010506-ba9876543210",
        input_image_id=None,
        ttl_source="di",
        between_ttls="encoder_trace",
        events_file="../../../../scan_events.npz",
        scan_direction=-1,
        delta_s=0.0,
        line_time_s=1.0e-5,
        readout_order="top_down",
        row_timing_source="nominal",
        camera_frame_mapping=identity,
        stage_frame_mapping=None,
        output_frame="camera",
        resampling_method={"weights": "time_overlap", "lateral": "2-tap", "reduction": "weighted_mean"},
        fill=0.0,
        grid_shape=(3, 4, 6),
        grid_voxel_um=(2.0, 0.4, 0.4),
        grid_origin_um=(1001.0, 10.0, 20.0),
        grid_shear_xz=0.5,
        grid_shear_yz=0.0,
        grid_dtype="uint16",
        frames_skipped=(5,),
        software={"name": "voxel", "version": "0.1.0", "commit": "0123abc", "dirty": False},
        beside={"camera_id": "camera_1", "time_model": "encoder_trace", "frames_skipped": [], "cval": 0.0},
    )

    assert record["time_model"] == {
        "ttl_source": "di",
        "between_ttls": "encoder_trace",
        "events_file": "../../../../scan_events.npz",
    }
    assert record["scan_direction"] == -1
    assert record["frames_skipped"] == [5]
    assert (record["camera_id"], record["cval"]) == ("camera_1", 0.0), "fields only the file beside has are kept"
    assert record["stage_frame_mapping"] is None, "a frame the geometry cannot be expressed in has no matrix"
    assert record["output_grid"]["origin_um"] == [1001.0, 10.0, 20.0]
