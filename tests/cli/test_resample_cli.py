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
from vxl_records.tform import ACQUISITION_RECORD, RESAMPLE_RECORD

from vxl.cli.main import run
from vxl.cli.resample import AcquiredImage, load_free_run_pass, read_acquired_image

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
            "scan_axis": "z",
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


@pytest.fixture(scope="module")
def resampled_pass(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A pass whose S1 names its image, its acquisition and its stage axes, resampled once into ``resampled``."""
    ttl = np.arange(4) * 3.0e-3
    pass_dir = tmp_path_factory.mktemp("resampled_pass") / "pass"
    _write_pass(pass_dir, np.full((3, 4, 6), 1000, dtype=np.uint16), ttl, ttl[:-1], ttl[1:], shear_xz=0.5)
    acquired = {
        "image_id": _S1_IMAGE_ID,
        "acquisition_id": _ACQUISITION_ID,
        "image_axes_to_stage": {"z": "x", "y": "y", "x": "z"},
    }
    _write_acquisition_record(pass_dir, json.dumps(acquired))
    assert run(["resample", str(pass_dir)], stdout=io.StringIO(), stderr=io.StringIO()) == 0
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
    ttl = np.arange(4) * 3.0e-3
    start, end = ttl[:-1], ttl[1:]
    frames = np.full((3, 4, 6), 1000, dtype=np.uint16)
    _write_pass(tmp_path / "pass", frames, ttl, start, end, shear_xz=-0.5)

    status = run(["resample", str(tmp_path / "pass"), "--angle-deg", "45"], stdout=io.StringIO(), stderr=io.StringIO())

    assert status == 0
    c1 = OmeZarrDataset.read_metadata(tmp_path / "pass" / "resampled" / "green.ome.zarr")
    assert c1.shear_xz == pytest.approx(-np.cos(np.radians(45.0))), "the angle sets the size, the source the sign"
    record = json.loads((tmp_path / "pass" / "resampled" / "green.resample.json").read_text())
    assert record["time_model"] == "encoder_trace"


def test_read_acquired_image_store_without_a_record_returns_none(tmp_path: Path) -> None:
    assert read_acquired_image(tmp_path / "green.ome.zarr") is None


def test_read_acquired_image_record_naming_an_image_returns_its_id(tmp_path: Path) -> None:
    _write_acquisition_record(tmp_path, json.dumps({"image_id": "img-20260305-010506-0123456789ab"}))

    assert read_acquired_image(tmp_path / "green.ome.zarr") == AcquiredImage("img-20260305-010506-0123456789ab")


@pytest.mark.parametrize("content", ['{"image_id": "img-2026', "[]", '{"schema_version": "0.1"}', '{"image_id": null}'])
def test_read_acquired_image_record_without_a_readable_image_id_raises(tmp_path: Path, content: str) -> None:
    _write_acquisition_record(tmp_path, content)

    with pytest.raises(ValueError, match=r"acquisition\.json"):
        read_acquired_image(tmp_path / "green.ome.zarr")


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


def test_resample_command_pass_without_an_acquisition_record_writes_null_input_image_id_and_says_so(
    tmp_path: Path,
) -> None:
    ttl = np.arange(4) * 3.0e-3
    pass_dir = tmp_path / "pass"
    _write_pass(pass_dir, np.full((3, 4, 6), 1000, dtype=np.uint16), ttl, ttl[:-1], ttl[1:], encoder=False)
    stdout = io.StringIO()

    status = run(["resample", str(pass_dir)], stdout=stdout, stderr=io.StringIO())

    assert status == 0
    record = json.loads((pass_dir / "resampled" / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert record["input_image_id"] is None
    assert "no tform/voxel/acquisition.json in green.ome.zarr" in stdout.getvalue(), "the missing link is reported"
    assert record["time_model"]["between_ttls"] == "ttl_piecewise_linear", "no encoder trace: linear between TTLs"


def test_resample_command_unreadable_acquisition_record_stops_before_anything_is_written(tmp_path: Path) -> None:
    ttl = np.arange(4) * 3.0e-3
    pass_dir = tmp_path / "pass"
    _write_pass(pass_dir, np.full((3, 4, 6), 1000, dtype=np.uint16), ttl, ttl[:-1], ttl[1:])
    _write_acquisition_record(pass_dir, '{"image_id": "img-2026')
    stderr = io.StringIO()

    status = run(["resample", str(pass_dir)], stdout=io.StringIO(), stderr=stderr)

    assert status == 1
    assert "acquisition.json is not a readable acquisition record" in stderr.getvalue()
    assert not (pass_dir / "resampled").exists(), "C1 must not be written without knowing which S1 it came from"


@pytest.mark.parametrize("frame", ["camera", "stage"])
def test_resample_command_voxel_size_that_is_not_positive_is_refused_in_either_frame(
    tmp_path: Path, frame: str
) -> None:
    ttl = np.arange(4) * 3.0e-3
    pass_dir = tmp_path / "pass"
    _write_pass(pass_dir, np.full((3, 4, 6), 1000, dtype=np.uint16), ttl, ttl[:-1], ttl[1:], shear_xz=0.5)
    stderr = io.StringIO()

    status = run(
        ["resample", str(pass_dir), "--frame", frame, "--voxel-size", "0", "0"], stdout=io.StringIO(), stderr=stderr
    )

    assert status == 2
    assert "--voxel-size must be positive" in stderr.getvalue()
    assert not (pass_dir / "resampled").exists(), "a sheet that has a stage frame must not be recorded as having none"


def test_resample_command_reverse_pass_in_the_stage_frame_records_the_frame_written_and_the_scan_direction(
    tmp_path: Path,
) -> None:
    ttl = np.arange(4) * 3.0e-3
    pass_dir = tmp_path / "pass"
    frames = np.full((3, 4, 6), 1000, dtype=np.uint16)
    _write_pass(pass_dir, frames, ttl, ttl[:-1], ttl[1:], shear_xz=0.5, scan_direction=-1, pictures=False)

    status = run(["resample", str(pass_dir), "--frame", "stage"], stdout=io.StringIO(), stderr=io.StringIO())

    assert status == 0
    c1 = OmeZarrDataset.read_metadata(pass_dir / "resampled" / "green.ome.zarr")
    record = json.loads((pass_dir / "resampled" / "green.ome.zarr" / RESAMPLE_RECORD).read_text())
    assert record["output_frame"] == "stage"
    assert record["stage_frame_mapping"] == record["matrix"], "C1 was written through the stage-frame mapping"
    assert np.asarray(record["camera_frame_mapping"])[2, 2] == pytest.approx(0.5 * 2.0 / 0.4), (
        "the camera frame would shift a pixel 2.5 columns per 2 um plane"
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
    ttl = np.arange(4) * 3.0e-3
    pass_dir = tmp_path / "pass"
    _write_pass(pass_dir, np.full((3, 4, 6), 1000, dtype=np.uint16), ttl, ttl[:-1], ttl[1:], pictures=False)
    # The output folder really sits two levels deeper than the link that names it.
    real = tmp_path / "elsewhere" / "deeper" / "out"
    real.mkdir(parents=True)
    link = tmp_path / "out"
    link.symlink_to(real, target_is_directory=True)

    status = run(["resample", str(pass_dir), "-o", str(link)], stdout=io.StringIO(), stderr=io.StringIO())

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
    ttl = np.arange(4) * 3.0e-3
    pass_dir = tmp_path / "pass"
    frames = np.full((3, 4, 6), 1000, dtype=np.uint16)
    _write_pass(pass_dir, frames, ttl, ttl[:-1], ttl[1:], channels={"cam_a": "green", "cam_b": "red"})
    _write_acquisition_record(pass_dir, '{"image_id": "img-2026', channel="red")
    stderr = io.StringIO()

    status = run(["resample", str(pass_dir)], stdout=io.StringIO(), stderr=stderr)

    assert status == 1
    assert "red.ome.zarr" in stderr.getvalue()
    assert not (pass_dir / "resampled").exists(), "the first camera must not be resampled before the second is checked"
