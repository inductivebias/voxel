import io
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from ome_zarr_writer import (
    DownscaleType,
    Dtype,
    OmeZarrDataset,
    ScaleLevel,
    UIVec3D,
    UVec3D,
    Vec3D,
    WriterConfig,
)
from ome_zarr_writer.array.ts import TSArrayReader, TSArrayWriter
from ome_zarr_writer.resample import SourceGeometry
from vxl_records.tform import ACQUISITION_RECORD, RESAMPLE_RECORD, SOURCE_ACQUISITION_RECORD, TFORM_TRACK_RECORD

from vxl.cli.main import run
from vxl.cli.resample import AcquiredImage, load_free_run_pass, read_acquired_image, resample_pass

_S1_IMAGE_ID = "img-20260305-010506-0123456789ab"
_ACQUISITION_ID = "acq-20260305-010203-0f1e2d3c4b5a"


def _write_pass(
    directory: Path,
    frames: np.ndarray,
    ttl_s: np.ndarray,
    frame_start_s: np.ndarray,
    frame_end_s: np.ndarray,
    *,
    shear_xz: float = 0.0,
    dropped: tuple[int, ...] = (),
    encoder: bool = True,
    channels: Mapping[str, str] | None = None,
    scan_direction: int = 1,
    scan_axis: str = "z",
    pictures: bool = True,
) -> None:
    """Write scan.json, scan_events.npz and an S1 dataset per camera, as a free-run pass does.

    `channels` names each camera's channel (default: camera ``cam_a`` on ``green``); every camera gets `frames`.
    `pictures` says whether the pass asks for the 2D pictures of each resampled dataset.
    """
    channels = {"cam_a": "green"} if channels is None else channels
    directory.mkdir(parents=True, exist_ok=True)
    depth, height, width = frames.shape
    for channel in channels.values():
        config = WriterConfig(
            volume_shape=UIVec3D(z=depth, y=height, x=width),
            voxel_size=UVec3D(z=1.0, y=0.4, x=0.4),
            dtype=Dtype.UINT16,
            max_level=ScaleLevel.L0,
            downscale_type=DownscaleType.MEAN,
            origin=Vec3D(z=1000.0, y=10.0, x=20.0),
            shear_xz=shear_xz,
            channel_label=channel,
        )
        # Written directly: the frame writer's worker processes take longer to start than these tests run.
        store = directory / f"{channel}.ome.zarr"
        config.dataset.write_metadata(store)
        array = TSArrayWriter()
        array.open(store / "0")
        try:
            array.write_slice(0, 0, frames)
        finally:
            array.close()
    scan = {
        "mode": "free_run",
        "free_run": {
            "events_file": "scan_events.npz",
            "time_base": "daq",
            "plane_spacing_um": 2.0,
            "dwell_time_ms": 3.0,
            "stage_speed_um_s": 666.7,
            "scan_axis": scan_axis,
            "scan_direction": scan_direction,
            "ttl_source": "virtual",
            "sync": "independent",
            "output_frame": "camera",
            "save_2d_image": pictures,
            "cameras": {
                camera_id: {
                    "channel": channel,
                    "frames_delivered": depth,
                    "frames_dropped": len(dropped),
                    "frames_untimed": int(np.count_nonzero(np.isnan(frame_start_s))),
                    "exposure_time_ms": 1.0,
                    "calibration": {
                        "delta_s": 0.0,
                        "line_time_s": 0.0,
                        "readout_order": "top_down",
                        "source": "nominal",
                    },
                }
                for camera_id, channel in channels.items()
            },
        },
    }
    (directory / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    travelled = scan_direction * 2.0 * np.arange(ttl_s.size)
    trace = {"encoder_t_s": ttl_s, "encoder_um": travelled} if encoder else {}
    per_camera = {
        "frame_start_s": frame_start_s,
        "frame_end_s": frame_end_s,
        "frame_number": np.arange(depth),
        "dropped_frame_number": np.asarray(dropped, dtype=np.int64),
    }
    np.savez(
        directory / "scan_events.npz",
        ttl_s=ttl_s,
        virtual_ttl_s=ttl_s,
        **trace,
        **{f"{camera_id}/{name}": values for camera_id in channels for name, values in per_camera.items()},
    )


def _write_acquisition_record(pass_dir: Path, content: str, *, channel: str = "green") -> None:
    """Write `content` as the record inside one S1 dataset of the pass, where the acquisition leaves it."""
    record = pass_dir / f"{channel}.ome.zarr" / ACQUISITION_RECORD
    record.parent.mkdir(parents=True)
    record.write_text(content, encoding="utf-8")


def _make_pass(
    pass_dir: Path,
    *,
    n_planes: int = 3,
    shape: tuple[int, int] = (4, 6),
    value: int = 1000,
    shear_xz: float = 0.0,
    encoder: bool = True,
    channels: Mapping[str, str] | None = None,
    scan_direction: int = 1,
    scan_axis: str = "z",
    pictures: bool = True,
) -> Path:
    ttl = np.arange(n_planes + 1) * 3.0e-3
    frames = np.full((n_planes, *shape), value, dtype=np.uint16)
    _write_pass(
        pass_dir,
        frames,
        ttl,
        ttl[:-1],
        ttl[1:],
        shear_xz=shear_xz,
        encoder=encoder,
        channels=channels,
        scan_direction=scan_direction,
        scan_axis=scan_axis,
        pictures=pictures,
    )
    return pass_dir


def _run_cli(pass_dir: Path, *args: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    status = run(["resample", str(pass_dir), *args], stdout=stdout, stderr=stderr)
    return status, stdout.getvalue(), stderr.getvalue()


@pytest.fixture(scope="module")
def resampled_pass(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A pass whose S1 names its image, its acquisition and its stage axes, resampled once into ``resampled``."""
    pass_dir = _make_pass(tmp_path_factory.mktemp("resampled_pass") / "pass", shear_xz=0.5)
    acquired = {
        "image_id": _S1_IMAGE_ID,
        "acquisition_id": _ACQUISITION_ID,
        "image_axes_to_stage": {"z": "x", "y": "y", "x": "z"},
    }
    _write_acquisition_record(pass_dir, json.dumps(acquired))
    status, _, _ = _run_cli(pass_dir)
    assert status == 0
    return pass_dir


def test_load_free_run_pass_rejects_a_triggered_pass(tmp_path: Path) -> None:
    (tmp_path / "scan.json").write_text(json.dumps({"mode": "triggered"}), encoding="utf-8")

    with pytest.raises(ValueError, match="not a free-run pass"):
        load_free_run_pass(tmp_path)


@pytest.mark.slow
def test_resample_command_writes_c1_coverage_and_record_for_a_pass_with_an_untimed_frame(tmp_path: Path) -> None:
    rng = np.random.default_rng(seed=20261217)
    n_planes, height, width = 6, 8, 10
    ttl = np.cumsum(rng.uniform(2.0e-3, 4.0e-3, n_planes + 1))
    # Two frames per plane, each exactly half of the plane's interval; frame 5 is untimed.
    start = np.repeat(ttl[:-1], 2) + np.tile([0.0, 0.5], n_planes) * np.repeat(np.diff(ttl), 2)
    end = start + np.repeat(np.diff(ttl), 2) / 2.0
    start[5] = end[5] = np.nan
    # Rows are constant along x, so the camera frame's sideways shift of each half-plane exposure
    # leaves interior columns at the plain mean.
    rows = rng.integers(100, 4000, size=(2 * n_planes, height, 1), dtype=np.uint16)
    frames = np.repeat(rows, width, axis=2)
    _write_pass(tmp_path / "pass", frames, ttl, start, end, shear_xz=0.5, dropped=(17,))

    stdout = io.StringIO()
    status = run(["resample", str(tmp_path / "pass")], stdout=stdout, stderr=io.StringIO())

    assert status == 0, stdout.getvalue()
    out_dir = tmp_path / "pass" / "resampled"
    c1 = TSArrayReader(out_dir / "green.ome.zarr" / "0").read_3d(0, n_planes)
    expected = np.rint(frames.reshape(n_planes, 2, height, width).astype(np.float64).mean(axis=1))
    expected[2] = frames[4]  # plane 2 averages only the frame that arrived
    np.testing.assert_array_equal(c1[..., 2:-2], expected.astype(np.uint16)[..., 2:-2])
    coverage = np.load(out_dir / "green.coverage.npz")["coverage"]
    np.testing.assert_allclose(coverage[2], 0.5, err_msg="the untimed frame's half of plane 2 is unobserved")
    np.testing.assert_allclose(np.delete(coverage, 2, axis=0), 1.0, rtol=1e-6)
    meta = OmeZarrDataset.read_metadata(out_dir / "green.ome.zarr")
    assert meta.voxel_size == UVec3D(z=2.0, y=0.4, x=0.4)
    assert meta.shear_xz == pytest.approx(0.5)
    record = json.loads((out_dir / "green.resample.json").read_text())
    assert record["frames_skipped"] == [5]
    assert record["dropped_frame_numbers"] == [17]
    assert record["planes_with_gaps"] == []
    assert record["output_frame"] == "camera"
    assert "skipped 1 untimed frame" in stdout.getvalue()

    status = run(
        ["resample", str(tmp_path / "pass"), "--frame", "stage", "-o", str(tmp_path / "stage")],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    assert status == 0
    stage = OmeZarrDataset.read_metadata(tmp_path / "stage" / "green.ome.zarr")
    # 0.5 shear is a sheet at 60 degrees: depth sampling is 0.4 * sin(60 deg) per column, and the
    # pixel centres 9 columns apart spread over 9 * 0.4 * 0.5 / 2 = 0.9 extra plane along the motion.
    assert stage.shear_xz == 0.0
    assert stage.voxel_size.x == pytest.approx(0.4 * np.sqrt(0.75))
    assert stage.volume_shape.z == n_planes + 1


def test_resample_command_angle_override_keeps_the_source_shear_direction(tmp_path: Path) -> None:
    pass_dir = _make_pass(tmp_path / "pass", shear_xz=-0.5)
    status, _, _ = _run_cli(pass_dir, "--angle-deg", "45")

    assert status == 0
    c1 = OmeZarrDataset.read_metadata(pass_dir / "resampled" / "green.ome.zarr")
    assert c1.shear_xz == pytest.approx(-np.cos(np.radians(45.0))), "the angle sets the size, the source the sign"
    record = json.loads((pass_dir / "resampled" / "green.resample.json").read_text())
    assert record["time_model"] == "encoder_trace"


def test_read_acquired_image_store_without_a_record_returns_none(tmp_path: Path) -> None:
    assert read_acquired_image(tmp_path / "green.ome.zarr") is None


def test_read_acquired_image_record_naming_only_an_image_returns_its_id(tmp_path: Path) -> None:
    _write_acquisition_record(tmp_path, json.dumps({"image_id": _S1_IMAGE_ID}))

    content = {"image_id": _S1_IMAGE_ID}
    assert read_acquired_image(tmp_path / "green.ome.zarr") == AcquiredImage(_S1_IMAGE_ID, None, None, content)


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ({"z": "x", "y": "y", "x": "z"}, {"z": "x", "y": "y", "x": "z"}),
        (None, None),
        ({"z": "x"}, None),
    ],
)
def test_read_acquired_image_names_stage_axes_only_when_all_three_are_recorded(
    tmp_path: Path, written: dict[str, str] | None, expected: dict[str, str] | None
) -> None:
    content = {"image_id": _S1_IMAGE_ID, "acquisition_id": _ACQUISITION_ID, "image_axes_to_stage": written}
    _write_acquisition_record(tmp_path, json.dumps(content))

    assert read_acquired_image(tmp_path / "green.ome.zarr") == AcquiredImage(
        _S1_IMAGE_ID, _ACQUISITION_ID, expected, content
    )


@pytest.mark.parametrize("content", ['{"image_id": "img-2026', "[]", '{"schema_version": "0.1"}', '{"image_id": null}'])
def test_read_acquired_image_record_without_a_readable_image_id_raises(tmp_path: Path, content: str) -> None:
    _write_acquisition_record(tmp_path, content)

    with pytest.raises(ValueError, match=r"acquisition\.json"):
        read_acquired_image(tmp_path / "green.ome.zarr")


@pytest.mark.parametrize("discard_source", [False, True])
def test_resample_pass_keeps_the_acquired_record_inside_c1_whether_or_not_the_frames_are_kept(
    tmp_path: Path, discard_source: bool
) -> None:
    pass_dir = _make_pass(tmp_path / "pass")
    acquired = {
        "image_id": _S1_IMAGE_ID,
        "acquisition_id": _ACQUISITION_ID,
        "camera": {"id": "camera_1"},
        "steps": [
            {"kind": "camera_mode", "exposure_time_ms": 1.6},
            {"kind": "frames_to_planes", "frame_count": 3, "dropped_frames_in": "../../../scan_events.npz"},
        ],
    }
    _write_acquisition_record(pass_dir, json.dumps(acquired))
    # As the instrument does before resampling in place: the acquired dataset moves one folder down, which
    # leaves the path its own record holds pointing at nothing.
    sensor_dir = pass_dir / "sensor-stream"
    sensor_dir.mkdir()
    (pass_dir / "green.ome.zarr").rename(sensor_dir / "green.ome.zarr")

    resample_pass(pass_dir, source_dir=sensor_dir, output=pass_dir, discard_source=discard_source, stdout=io.StringIO())

    assert (sensor_dir / "green.ome.zarr").exists() is not discard_source
    record_dir = pass_dir / "green.ome.zarr" / RESAMPLE_RECORD.parent
    record = json.loads((record_dir / RESAMPLE_RECORD.name).read_text())
    assert record["input_image_id"] == _S1_IMAGE_ID
    assert record["source"] == (None if discard_source else "../../../sensor-stream/green.ome.zarr")
    assert json.loads((pass_dir / "green.resample.json").read_text())["source"] == (
        None if discard_source else str(sensor_dir / "green.ome.zarr")
    )
    kept = json.loads((record_dir / record["source_record"]).read_text())
    assert record_dir / record["source_record"] == pass_dir / "green.ome.zarr" / SOURCE_ACQUISITION_RECORD
    dropped_frames_in = kept["steps"][1].pop("dropped_frames_in")
    assert (record_dir / dropped_frames_in).resolve() == (pass_dir / "scan_events.npz").resolve()
    del acquired["steps"][1]["dropped_frames_in"]
    # What the acquired dataset's own metadata said, which goes when its frames do.
    assert kept.pop("stored") == {"shape": [3, 4, 6], "voxel_um": [1.0, 0.4, 0.4]}
    assert kept == acquired, "everything else is the acquired dataset's record, unchanged"


def test_resample_pass_camera_that_fails_leaves_every_acquired_dataset_in_place(tmp_path: Path) -> None:
    pass_dir = _make_pass(tmp_path / "pass", channels={"cam_a": "green", "cam_b": "red"}, pictures=False)
    (pass_dir / "red.ome.zarr" / "zarr.json").unlink()

    with pytest.raises(Exception):  # noqa: B017, PT011 - any failure of the second camera
        resample_pass(pass_dir, discard_source=True, stdout=io.StringIO())

    assert (pass_dir / "green.ome.zarr").is_dir(), "the camera resampled before the failure keeps its frames"
    assert (pass_dir / "red.ome.zarr").is_dir()


def test_resample_command_pass_without_an_acquisition_record_names_no_source_record(tmp_path: Path) -> None:
    pass_dir = _make_pass(tmp_path / "pass")
    status, _, _ = _run_cli(pass_dir)

    assert status == 0
    c1 = pass_dir / "resampled" / "green.ome.zarr"
    assert json.loads((c1 / RESAMPLE_RECORD).read_text())["source_record"] is None
    assert not (c1 / SOURCE_ACQUISITION_RECORD).exists()


def test_resample_command_pass_with_an_acquisition_record_writes_c1_record_naming_its_input_and_time_model(
    resampled_pass: Path,
) -> None:
    pass_dir = resampled_pass
    out_dir = pass_dir / "resampled"
    record_path = out_dir / "green.ome.zarr" / RESAMPLE_RECORD
    record = json.loads(record_path.read_text())
    assert (record["schema_version"], record["kind"]) == ("0.1", "free_run_resample")
    assert record["input_image_id"] == _S1_IMAGE_ID
    assert re.fullmatch(r"img-\d{8}-\d{6}-[0-9a-f]{12}", record["image_id"])
    assert record["image_id"] != _S1_IMAGE_ID, "C1 is a new image"
    assert record["time_model"] == {
        "ttl_source": "virtual",
        "between_ttls": "encoder_trace",
        "events_file": "../../../../scan_events.npz",
    }
    assert record["scan_direction"] == 1
    # Paths are relative to the record, so C1 can move together with its pass.
    assert (record_path.parent / record["time_model"]["events_file"]).resolve() == (
        pass_dir / "scan_events.npz"
    ).resolve()
    assert (record_path.parent / record["source"]).resolve() == (pass_dir / "green.ome.zarr").resolve()
    assert (record_path.parent / record["scan_json"]).resolve() == (pass_dir / "scan.json").resolve()
    assert (record_path.parent / record["overview"]).resolve() == (out_dir / "green.overview.ome.zarr").resolve()
    assert record["row_timing"] == {
        "delta_s": 0.0,
        "line_time_s": 0.0,
        "readout_order": "top_down",
        "source": "nominal",
    }
    assert record["output_frame"] == "camera"
    assert record["camera_frame_mapping"] == record["matrix"], "C1 was written through the camera-frame mapping"
    stage = np.asarray(record["stage_frame_mapping"])
    assert stage.shape == (4, 4)
    assert stage[0, 1] == pytest.approx(0.4 * 0.5 / 2.0), "a 0.4 um column at shear 0.5 is 0.1 of a 2 um plane on"
    assert record["resampling"] == {
        "weights": "time_overlap",
        "lateral": "2-tap",
        "reduction": "weighted_mean",
        "fill": 0.0,
    }
    c1 = OmeZarrDataset.read_metadata(out_dir / "green.ome.zarr")
    written = SourceGeometry.read(c1)
    grid = record["output_grid"]
    assert grid["shape"] == [c1.volume_shape.z, c1.volume_shape.y, c1.volume_shape.x]
    assert grid["voxel_um"] == pytest.approx([written.voxel_size.z, written.voxel_size.y, written.voxel_size.x])
    assert grid["origin_um"] == pytest.approx([written.origin.z, written.origin.y, written.origin.x])
    assert (grid["shear_xz"], grid["shear_yz"]) == pytest.approx((0.5, 0.0)), "a camera-frame C1 keeps S1's shear"
    assert grid["dtype"] == "uint16"
    assert record["software"]["name"] == "voxel"
    beside = json.loads((out_dir / "green.resample.json").read_text())
    assert beside["time_model"] == "encoder_trace", "the file beside C1 keeps its own layout"
    assert "image_id" not in beside
    relocated = {"time_model", "source", "image_2d", "overview", "scan_json"}
    assert {key: record[key] for key in beside if key not in relocated} == {
        key: value for key, value in beside.items() if key not in relocated
    }, "the record inside C1 holds everything else the file beside it does, unchanged"


def test_resample_command_pass_with_an_acquisition_record_writes_picture_records_naming_c1_and_the_acquisition(
    resampled_pass: Path,
) -> None:
    out_dir = resampled_pass / "resampled"
    c1_record = out_dir / "green.ome.zarr" / RESAMPLE_RECORD
    tracks = {}
    for picture in ("green.2d", "green.overview"):
        track_path = out_dir / f"{picture}.ome.zarr" / TFORM_TRACK_RECORD
        track = tracks[picture] = json.loads(track_path.read_text())
        assert (track["schema_version"], track["kind"]) == ("0.1", "mean_projection")
        assert "image_id" not in track, "a picture has no image ID of its own"
        assert track["derived_from"] == {
            "acquisition_id": _ACQUISITION_ID,
            "image_id": json.loads(c1_record.read_text())["image_id"],
            "record": "../../../green.ome.zarr/tform/voxel/resample.json",
        }
        assert (track_path.parent / track["derived_from"]["record"]).resolve() == c1_record.resolve()
        assert track["position"]["axes"] == ["z", "y", "x"]
        assert track["position"]["stage_axes"] == ["x", "y", "z"]
        assert track["position"]["frame"] == "camera", "the rows are C1's own sheared coordinates"
        assert track["position"]["scan_direction"] == 1
        assert track["position"]["averaged_um"] == pytest.approx([6.0, 0.0, 3.0]), "3 planes of 2 um, sheared 0.5"
    assert tracks["green.2d"]["how"] == {"mean_along": "z", "resampled_to_pixel_um": None}
    assert tracks["green.overview"]["how"] == {"mean_along": "z", "resampled_to_pixel_um": 1.0}
    # C1's first voxel is at z 1001, y 10 and, sheared, x 20 + 0.5 * 1001. The middle of its 3 planes is one
    # plane on: 2 um in z and so 1 um in x.
    np.testing.assert_allclose(
        tracks["green.2d"]["position"]["pixel_to_um"], [[0.0, 0.0, 1003.0], [0.4, 0.0, 10.0], [0.0, 0.4, 521.5]]
    )
    # 1 um pixels cut from the same edge as the 0.4 um ones: the first centre is 0.5 - 0.2 um further in.
    np.testing.assert_allclose(
        tracks["green.overview"]["position"]["pixel_to_um"],
        [[0.0, 0.0, 1003.0], [1.0, 0.0, 10.3], [0.0, 1.0, 521.8]],
    )


def test_resample_command_pass_without_an_acquisition_record_writes_records_naming_no_source_and_says_so(
    tmp_path: Path,
) -> None:
    pass_dir = _make_pass(tmp_path / "pass", encoder=False, scan_axis="x", scan_direction=-1)
    status, stdout, _ = _run_cli(pass_dir)

    assert status == 0
    record = json.loads((pass_dir / "resampled" / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert record["input_image_id"] is None
    assert "no tform/voxel/acquisition.json in green.ome.zarr" in stdout, "the missing link is reported"
    assert record["time_model"]["between_ttls"] == "ttl_piecewise_linear", "no encoder trace: linear between TTLs"
    track = json.loads((pass_dir / "resampled" / "green.2d.ome.zarr" / TFORM_TRACK_RECORD).read_text())
    assert track["derived_from"]["acquisition_id"] is None
    assert track["position"]["stage_axes"] is None, "nothing says this pass's positions are stage positions"
    assert track["position"]["scan_direction"] == -1
    np.testing.assert_allclose(
        track["position"]["pixel_to_um"],
        [[0.0, 2.0, 1001.0], [0.0, 0.0, 10.6], [0.4, 0.0, 20.0]],
        err_msg="positions that are not known to be the stage's stay C1's own, in the order the planes were acquired",
    )


def test_resample_command_unreadable_acquisition_record_stops_before_anything_is_written(tmp_path: Path) -> None:
    pass_dir = _make_pass(tmp_path / "pass")
    _write_acquisition_record(pass_dir, '{"image_id": "img-2026')
    status, _, stderr = _run_cli(pass_dir)

    assert status == 1
    assert "acquisition.json is not a readable acquisition record" in stderr
    assert not (pass_dir / "resampled").exists(), "C1 must not be written without knowing which S1 it came from"


def _files(folder: Path) -> dict[Path, bytes]:
    """Every file under `folder` and what it holds."""
    return {path.relative_to(folder): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def _leave_earlier_outputs(out_dir: Path, channel: str = "green") -> None:
    """Put in `out_dir` what an earlier run of `channel`, and other tools since, would have left there."""
    names = (
        f"{channel}.ome.zarr/zarr.json",
        f"{channel}.ome.zarr/5/zarr.json",
        f"{channel}.ome.zarr/tform/voxel/resample.json",
        f"{channel}.ome.zarr/tform/other/notes.json",
        f"{channel}.ome.zarr/notes.json",
        f"{channel}.2d.ome.zarr/zarr.json",
        f"{channel}.2d.ome.zarr/tform/voxel/tform_track.json",
        f"{channel}.overview.ome.zarr/zarr.json",
        f"{channel}.overview.ome.zarr/notes.json",
        f"{channel}.coverage.npz",
        f"{channel}.resample.json",
    )
    for name in names:
        (out_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / name).write_text(f"EARLIER {name}", encoding="utf-8")


@pytest.mark.parametrize("earlier", ["red.ome.zarr", "red.2d.ome.zarr", "red.overview.ome.zarr"])
def test_resample_command_earlier_dataset_of_any_selected_camera_refuses_before_writing_the_first(
    tmp_path: Path, earlier: str
) -> None:
    pass_dir = _make_pass(tmp_path / "pass", channels={"cam_a": "green", "cam_b": "red"})
    out_dir = pass_dir / "resampled"
    (out_dir / earlier).mkdir(parents=True)
    (out_dir / earlier / "zarr.json").write_text("EARLIER", encoding="utf-8")
    status, _, stderr = _run_cli(pass_dir)

    assert status == 1
    assert f"{earlier} already exists" in stderr
    assert "--overwrite" in stderr, "the refusal says how to go ahead"
    assert [path.name for path in out_dir.iterdir()] == [earlier], "the first camera was not resampled either"
    assert _files(out_dir) == {Path(earlier) / "zarr.json": b"EARLIER"}, "the earlier dataset is as it was"


def test_resample_command_overwrite_replaces_a_cameras_earlier_outputs_entirely_with_a_new_image(
    tmp_path: Path,
) -> None:
    pass_dir = _make_pass(tmp_path / "pass")
    out_dir = pass_dir / "resampled"
    _leave_earlier_outputs(out_dir)
    status, _, _ = _run_cli(pass_dir, "--overwrite")

    assert status == 0
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "green.2d.ome.zarr",
        "green.coverage.npz",
        "green.ome.zarr",
        "green.overview.ome.zarr",
        "green.resample.json",
    ], "the new outputs are in place and the staging folder is gone"
    left = [path for path, content in _files(out_dir).items() if content.startswith(b"EARLIER")]
    assert left == [], "nothing of the earlier image stays, in tform or anywhere else inside its datasets"
    assert not (out_dir / "green.ome.zarr" / "5").exists()
    assert not (out_dir / "green.ome.zarr" / "tform" / "other").exists()
    image_id = json.loads((out_dir / "green.ome.zarr" / RESAMPLE_RECORD).read_text())["image_id"]
    assert re.fullmatch(r"img-\d{8}-\d{6}-[0-9a-f]{12}", image_id), "a dataset written again is a new image"
    track = json.loads((out_dir / "green.2d.ome.zarr" / TFORM_TRACK_RECORD).read_text())
    assert track["derived_from"]["image_id"] == image_id, "its pictures are new too and name the new image"
    assert OmeZarrDataset.read_metadata(out_dir / "green.ome.zarr").volume_shape.z == 3
    assert np.load(out_dir / "green.coverage.npz")["coverage"].shape == (3, 4)
    noted = json.loads((out_dir / "green.ome.zarr" / "metrics.json").read_text())["target"]
    assert noted == str(out_dir / "green.ome.zarr"), "the writer's note names the dataset's place, not staging"
    assert (out_dir / "green.2d.ome.zarr" / "0" / "zarr.json").is_file()
    assert (out_dir / "green.overview.ome.zarr" / "0" / "zarr.json").is_file()


def test_resample_command_overwrite_that_fails_part_way_leaves_every_earlier_output_as_it_was(
    tmp_path: Path,
) -> None:
    pass_dir = _make_pass(tmp_path / "pass")
    # Damaged pixel data is found only when frames are read, after the new dataset has been started.
    (pass_dir / "green.ome.zarr" / "0" / "c" / "0" / "0" / "0" / "0").write_bytes(b"not a shard")
    out_dir = pass_dir / "resampled"
    _leave_earlier_outputs(out_dir)
    before = _files(out_dir)
    status, _, _ = _run_cli(pass_dir, "--overwrite")

    assert status == 1
    assert _files(out_dir) == before, "an earlier dataset stays whole, with everything inside it"
    assert not [path for path in out_dir.iterdir() if path.name.startswith(".")], "the staging folder is cleaned up"


def test_resample_command_overwrite_camera_that_fails_keeps_its_earlier_outputs_after_another_was_replaced(
    tmp_path: Path,
) -> None:
    pass_dir = _make_pass(tmp_path / "pass", channels={"cam_a": "green", "cam_b": "red"}, pictures=False)
    (pass_dir / "red.ome.zarr" / "zarr.json").unlink()
    out_dir = pass_dir / "resampled"
    _leave_earlier_outputs(out_dir, "green")
    _leave_earlier_outputs(out_dir, "red")
    before = _files(out_dir)
    status, _, _ = _run_cli(pass_dir, "--overwrite")

    assert status == 1
    after = _files(out_dir)
    assert {path: content for path, content in after.items() if path.parts[0].startswith("red.")} == {
        path: content for path, content in before.items() if path.parts[0].startswith("red.")
    }, "the camera that failed keeps its earlier outputs whole"
    green = {path: content for path, content in after.items() if path.parts[0].startswith("green.")}
    assert not any(content.startswith(b"EARLIER") for content in green.values()), "the camera before it was replaced"
    assert (out_dir / "green.ome.zarr" / RESAMPLE_RECORD).is_file()
    assert not (out_dir / "green.2d.ome.zarr").exists(), "an earlier picture with no successor goes with its image"
    assert not [path for path in out_dir.iterdir() if path.name.startswith(".")], "the staging folder is cleaned up"


def test_resample_command_first_run_that_fails_leaves_no_output_folder(tmp_path: Path) -> None:
    pass_dir = _make_pass(tmp_path / "pass")
    (pass_dir / "green.ome.zarr" / "zarr.json").unlink()
    status, _, _ = _run_cli(pass_dir)

    assert status == 1
    assert not (pass_dir / "resampled").exists()


@pytest.mark.parametrize("frame", ["camera", "stage"])
def test_resample_command_voxel_size_that_is_not_positive_is_refused_in_either_frame(
    tmp_path: Path, frame: str
) -> None:
    pass_dir = _make_pass(tmp_path / "pass", shear_xz=0.5)
    status, _, stderr = _run_cli(pass_dir, "--frame", frame, "--voxel-size", "0", "0")

    assert status == 2
    assert "--voxel-size must be positive" in stderr
    assert not (pass_dir / "resampled").exists(), "a sheet that has a stage frame must not be recorded as having none"


def test_resample_command_reverse_pass_in_the_stage_frame_records_the_frame_written_and_the_scan_direction(
    tmp_path: Path,
) -> None:
    pass_dir = _make_pass(tmp_path / "pass", shear_xz=0.5, scan_direction=-1, pictures=False)
    status, _, _ = _run_cli(pass_dir, "--frame", "stage")

    assert status == 0
    c1 = OmeZarrDataset.read_metadata(pass_dir / "resampled" / "green.ome.zarr")
    record = json.loads((pass_dir / "resampled" / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert record["output_frame"] == "stage"
    assert record["stage_frame_mapping"] == record["matrix"], "C1 was written through the stage-frame mapping"
    assert np.asarray(record["camera_frame_mapping"])[2, 2] == pytest.approx(-0.5 * 2.0 / 0.4), (
        "for a reverse pass the camera-frame shear is negated, shifting -2.5 columns per 2 um plane"
    )
    written = SourceGeometry.read(c1)
    grid = record["output_grid"]
    # The 6 columns spread over 5 * 0.4 um * 0.5 = 1 um along the motion, half a plane, so one plane is added.
    assert grid["shape"] == [c1.volume_shape.z, c1.volume_shape.y, c1.volume_shape.x] == [4, 4, 6]
    assert grid["voxel_um"] == pytest.approx([2.0, 0.4, 0.4 * np.sqrt(0.75)]), "depth is sampled at 0.4 um * sin(60)"
    assert grid["origin_um"] == pytest.approx([written.origin.z, written.origin.y, written.origin.x])
    assert (grid["shear_xz"], grid["shear_yz"]) == (0.0, 0.0), "a stage-frame C1 is not sheared"
    assert record["scan_direction"] == -1, "the planes are in acquisition order, which here runs against the stage"
    assert (record["image_2d"], record["overview"]) == (None, None), "the pass asked for no pictures"


def test_resample_command_output_reached_through_a_link_records_paths_that_open_from_the_record(
    tmp_path: Path,
) -> None:
    pass_dir = _make_pass(tmp_path / "pass", pictures=False)
    # The output folder really sits two levels deeper than the link that names it.
    real = tmp_path / "elsewhere" / "deeper" / "out"
    real.mkdir(parents=True)
    link = tmp_path / "out"
    link.symlink_to(real, target_is_directory=True)
    status, _, _ = _run_cli(pass_dir, "-o", str(link))

    assert status == 0
    record_dir = (real / "green.ome.zarr" / RESAMPLE_RECORD).parent
    record = json.loads((real / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    for named, expected in (
        (record["time_model"]["events_file"], pass_dir / "scan_events.npz"),
        (record["source"], pass_dir / "green.ome.zarr"),
        (record["scan_json"], pass_dir / "scan.json"),
    ):
        assert (record_dir / named).resolve() == expected.resolve(), f"{named} must open from the record's folder"


def test_resample_command_unreadable_acquisition_record_of_a_later_camera_stops_before_the_first_is_written(
    tmp_path: Path,
) -> None:
    pass_dir = _make_pass(tmp_path / "pass", channels={"cam_a": "green", "cam_b": "red"})
    _write_acquisition_record(pass_dir, '{"image_id": "img-2026', channel="red")
    status, _, stderr = _run_cli(pass_dir)

    assert status == 1
    assert "red.ome.zarr" in stderr
    assert not (pass_dir / "resampled").exists(), "the first camera must not be resampled before the second is checked"


@pytest.mark.parametrize("channel", ["sub/../../escaped", "..", "escaped/green", "", "green.2d"])
def test_resample_command_channel_that_is_not_a_plain_name_is_refused_before_any_path_is_built(
    tmp_path: Path, channel: str
) -> None:
    pass_dir = _make_pass(tmp_path / "run" / "pass")
    scan = json.loads((pass_dir / "scan.json").read_text())
    scan["free_run"]["cameras"]["cam_a"]["channel"] = channel
    (pass_dir / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    before = sorted(path for path in tmp_path.rglob("*"))
    status, _, stderr = _run_cli(pass_dir, "--overwrite")

    assert status == 1
    assert "channel" in stderr
    assert sorted(path for path in tmp_path.rglob("*")) == before, "nothing is written, in the output folder or outside"


@pytest.mark.parametrize("overwrite", [[], ["--overwrite"]])
@pytest.mark.parametrize(
    ("pass_at", "output_at", "why"),
    [
        ("pass", "pass", "C1 would be the acquired dataset itself"),
        ("pass", "pass/green.ome.zarr/out", "the outputs would be inside the acquired dataset"),
        ("out/green.ome.zarr/pass", "out", "C1 would hold the whole pass"),
    ],
)
def test_resample_command_output_that_overlaps_what_the_pass_reads_is_refused_whatever_the_flag(
    tmp_path: Path, pass_at: str, output_at: str, why: str, overwrite: list[str]
) -> None:
    pass_dir = _make_pass(tmp_path / pass_at)
    _write_acquisition_record(pass_dir, json.dumps({"image_id": _S1_IMAGE_ID}))
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    status, _, stderr = _run_cli(pass_dir, "-o", str(tmp_path / output_at), *overwrite)

    assert status == 1, why
    assert "which this pass reads" in stderr
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before, (
        "what the pass reads is neither written over nor removed, and nothing is added"
    )


def test_resample_command_reverse_pass_in_stage_coordinates_writes_picture_positions_that_follow_the_stage(
    tmp_path: Path,
) -> None:
    pass_dir = _make_pass(tmp_path / "pass", shear_xz=0.5, scan_axis="x", scan_direction=-1)
    acquired = {"image_id": _S1_IMAGE_ID, "image_axes_to_stage": {"z": "x", "y": "y", "x": "z"}}
    _write_acquisition_record(pass_dir, json.dumps(acquired))
    status, _, _ = _run_cli(pass_dir)

    assert status == 0
    out_dir = pass_dir / "resampled"
    record = json.loads((out_dir / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert record["scan_direction"] == -1
    assert record["output_grid"]["origin_um"] == pytest.approx([1001.0, 10.0, 20.0]), (
        "C1's own grid stays as written: its first plane at the low end, though it was acquired at the high end"
    )
    position = json.loads((out_dir / "green.2d.ome.zarr" / TFORM_TRACK_RECORD).read_text())["position"]
    assert (position["frame"], position["scan_direction"]) == ("camera", -1)
    assert position["stage_axes"] == ["x", "y", "z"]
    # The pass covers 1000 to 1006 um in three 2 um planes, the first acquired around 1005. A picture of an
    # x scan has one column per plane, so its columns go down the stage axis, and each plane's shift along x,
    # 0.5 um per um of stage position, goes down with them.
    np.testing.assert_allclose(position["pixel_to_um"], [[0.0, -2.0, 1005.0], [0.0, 0.0, 10.6], [0.4, -1.0, 522.5]])


def test_resample_command_auto_uses_calibrated_optics_keystone_offset_and_honors_overrides(tmp_path: Path) -> None:
    """``vxl resample`` automatically consumes ``scan.json -> optics`` calibration, keystone, and offset."""
    pass_dir = _make_pass(
        tmp_path / "dual_pass",
        channels={"cam_a": "green", "cam_b": "red"},
        scan_axis="x",
        scan_direction=1,
    )
    # Attach calibrated optics (including keystone and inter-camera offset) + stage_position_um to scan.json.
    scan_path = pass_dir / "scan.json"
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    s2s_a = [[0.2, 0.0], [0.0, 0.4], [0.35, 0.0]]
    s2s_b = [[0.25, 0.0], [0.0, 0.5], [0.44, 0.0]]
    offset_b = [3.0, -5.0, 4.0]
    scan["stage_position_um"] = {"x": 1000.0, "y": 50.0, "z": 20.0}
    scan["line_scan"] = {"axis": "x", "start": 1000.0, "end": 1006.0}
    scan["free_run"]["cameras"]["cam_a"]["calibration"]["line_time_s"] = 1e-4
    scan["optics"] = {
        "cam_a": {
            "calibration_id": "stage-camera-20261231-230112",
            "calibration_sha256": "abc123",
            "sensor_to_stage": s2s_a,
            "keystone": {
                "center_yx_px": [4.0, 5.0],
                "scale_yx_px": [4.0, 5.0],
                "row_coeffs_px": [0.2, 0.0, 0.1],
                "col_coeffs_px": [0.0, 0.3, -0.1],
                "joint_sensor_to_stage": s2s_a,
            },
        },
        "cam_b": {
            "calibration_id": "stage-camera-20261231-230112",
            "calibration_sha256": "abc123",
            "sensor_to_stage": s2s_b,
            "reference_camera": "cam_a",
            "offset_origin_um": offset_b,
        },
    }
    scan_path.write_text(json.dumps(scan), encoding="utf-8")
    for ch in ("green", "red"):
        _write_acquisition_record(pass_dir, json.dumps({"image_id": _S1_IMAGE_ID}), channel=ch)

    # Default stage-frame resample auto-applies calibrated geometry, keystone, and offset_origin_um.
    out_cal = tmp_path / "out_cal"
    status, _, stderr = _run_cli(pass_dir, "-o", str(out_cal), "--frame", "stage")
    assert (status, stderr) == (0, "")
    rec_a = json.loads((out_cal / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    rec_b = json.loads((out_cal / "red.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert rec_a["geometry_source"] == "calibrated"
    assert rec_a["calibration_id"] == "stage-camera-20261231-230112"
    assert rec_a["calibration_sha256"] == "abc123"
    assert rec_a["keystone_applied"] is True
    assert rec_a["stage_axes"] == ["x", "z", "y"]
    assert rec_b["geometry_source"] == "calibrated"
    assert rec_b["keystone_applied"] is False
    assert rec_b["stage_axes"] == ["x", "z", "y"]
    # cam_b origin reflects offset_origin_um = [3.0 (x), -5.0 (y), 4.0 (z)] relative to stage_position_um.
    assert rec_b["output_grid"]["origin_um"][1] == pytest.approx(20.0 + 4.0, abs=1e-6)  # z axis
    assert rec_b["output_grid"]["origin_um"][2] == pytest.approx(50.0 - 5.0, abs=1e-6)  # y axis

    # --no-keystone keeps calibrated affine but disables keystone.
    out_noks = tmp_path / "out_noks"
    status, _, _ = _run_cli(pass_dir, "-o", str(out_noks), "--frame", "stage", "--camera", "cam_a", "--no-keystone")
    assert status == 0
    rec_noks = json.loads((out_noks / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert (rec_noks["geometry_source"], rec_noks["keystone_applied"]) == ("calibrated", False)

    # --no-calibration and explicit --angle-deg fall back to manual geometry.
    out_manual = tmp_path / "out_manual"
    status, _, _ = _run_cli(
        pass_dir, "-o", str(out_manual), "--frame", "stage", "--camera", "cam_a", "--no-calibration"
    )
    assert status == 0
    assert json.loads((out_manual / "green.ome.zarr" / RESAMPLE_RECORD).read_text())["geometry_source"] == "manual"

    out_override = tmp_path / "out_override"
    status, _, _ = _run_cli(
        pass_dir, "-o", str(out_override), "--frame", "stage", "--camera", "cam_a", "--angle-deg", "62"
    )
    assert status == 0
    rec_ov = json.loads((out_override / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert (rec_ov["geometry_source"], rec_ov["sheet_angle_deg"]) == ("manual", 62.0)

    # compensate_rolling_shutter=False zeros line_time_s in resample_pass.
    out_nors = tmp_path / "out_nors"
    resample_pass(
        pass_dir,
        output=out_nors,
        cameras=["cam_a"],
        output_frame="stage",
        compensate_rolling_shutter=False,
        stdout=io.StringIO(),
    )
    rec_nors = json.loads((out_nors / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert rec_nors["row_timing"]["line_time_s"] == 0.0


def test_calibrated_reverse_serpentine_pass_places_c1_origin_at_low_end_and_reverse_projection(tmp_path: Path) -> None:
    """A reverse pass (direction=-1, X: 1006 -> 1000) anchors C1 origin at the low end and 2D track in reverse."""
    pass_dir = _make_pass(
        tmp_path / "rev_pass",
        channels={"cam_a": "green"},
        scan_axis="x",
        scan_direction=-1,
    )
    with np.load(pass_dir / "scan_events.npz") as ev:
        ev_dict = dict(ev)
    # Reverse encoder trace from 1006.0 down to 1000.0 over the pass's 6 planes (spacing = 1.0 um).
    t_enc = ev_dict["encoder_t_s"]
    ev_dict["encoder_um"] = np.linspace(1006.0, 1000.0, t_enc.size)
    np.savez(pass_dir / "scan_events.npz", **ev_dict)

    scan_path = pass_dir / "scan.json"
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    s2s_a = [[0.2, 0.0], [0.0, 0.4], [0.35, 0.0]]
    scan["stage_position_um"] = {"x": 1006.0, "y": 50.0, "z": 20.0}
    scan["line_scan"] = {"axis": "x", "start": 1000.0, "end": 1006.0}
    scan["optics"] = {
        "cam_a": {
            "calibration_id": "stage-camera-20261231-230112",
            "calibration_sha256": "abc123",
            "sensor_to_stage": s2s_a,
        }
    }
    scan_path.write_text(json.dumps(scan), encoding="utf-8")
    _write_acquisition_record(pass_dir, json.dumps({"image_id": _S1_IMAGE_ID}), channel="green")

    out_rev = tmp_path / "out_rev"
    status, _, stderr = _run_cli(pass_dir, "-o", str(out_rev), "--frame", "stage")
    assert (status, stderr) == (0, "")
    rec = json.loads((out_rev / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    origin_z = rec["output_grid"]["origin_um"][0]
    # Low end is ~1000.0 (minus Tilted-sheet first_plane margin), NOT ~1006.0!
    assert 997.0 <= origin_z <= 1001.0
    track = json.loads((out_rev / "green.2d.ome.zarr" / TFORM_TRACK_RECORD).read_text())
    p2u = np.asarray(track["position"]["pixel_to_um"])
    assert p2u.shape == (3, 3)
    # Column step along C1 planes is negative (-plane_spacing = -2.0) starting from the high end (~1006 um).
    assert p2u[0, 1] == pytest.approx(-2.0)
    assert 1005.0 <= p2u[0, 2] <= 1008.0
