import io
import json
from pathlib import Path

import numpy as np
import pytest
from ome_zarr_writer import (
    DownscaleType,
    Dtype,
    Local,
    OmeZarrDataset,
    OMEZarrWriter,
    ScaleLevel,
    UIVec3D,
    UVec3D,
    Vec3D,
    WriterConfig,
)
from ome_zarr_writer.array.ts import TSArrayReader

from vxl.cli.main import run
from vxl.cli.resample import load_free_run_pass


def _write_pass(
    directory: Path,
    frames: np.ndarray,
    ttl_s: np.ndarray,
    frame_start_s: np.ndarray,
    frame_end_s: np.ndarray,
    *,
    shear_xz: float = 0.0,
    dropped: tuple[int, ...] = (),
) -> None:
    """Write an S1 dataset, scan.json and scan_events.npz for one camera, as a free-run pass does."""
    directory.mkdir(parents=True, exist_ok=True)
    depth, height, width = frames.shape
    writer = OMEZarrWriter(slots=3)
    try:
        writer.begin_stack(
            WriterConfig(
                volume_shape=UIVec3D(z=depth, y=height, x=width),
                voxel_size=UVec3D(z=1.0, y=0.4, x=0.4),
                dtype=Dtype.UINT16,
                max_level=ScaleLevel.L0,
                downscale_type=DownscaleType.MEAN,
                origin=Vec3D(z=1000.0, y=10.0, x=20.0),
                shear_xz=shear_xz,
                channel_label="green",
            ),
            Local(target=directory / "green"),
        )
        for frame in frames:
            with writer.new_frame() as lease:
                np.copyto(lease, frame)
        writer.end_stack()
    finally:
        writer.close()
    scan = {
        "mode": "free_run",
        "free_run": {
            "events_file": "scan_events.npz",
            "time_base": "daq",
            "plane_spacing_um": 2.0,
            "dwell_time_ms": 3.0,
            "stage_speed_um_s": 666.7,
            "scan_axis": "z",
            "scan_direction": 1,
            "ttl_source": "virtual",
            "sync": "independent",
            "output_frame": "camera",
            "cameras": {
                "cam_a": {
                    "channel": "green",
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
            },
        },
    }
    (directory / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    np.savez(
        directory / "scan_events.npz",
        ttl_s=ttl_s,
        virtual_ttl_s=ttl_s,
        encoder_t_s=ttl_s,
        encoder_um=2.0 * np.arange(ttl_s.size),
        **{
            "cam_a/frame_start_s": frame_start_s,
            "cam_a/frame_end_s": frame_end_s,
            "cam_a/frame_number": np.arange(depth),
            "cam_a/dropped_frame_number": np.asarray(dropped, dtype=np.int64),
        },
    )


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
