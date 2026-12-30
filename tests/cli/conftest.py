import json
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest
from ome_zarr_writer import Dtype, ScaleLevel, UIVec3D, UVec3D, WriterConfig
from ome_zarr_writer.array.ts import TSArrayWriter
from vxl_records.tform import ACQUISITION_RECORD


def _smooth_target(rng: np.random.Generator, shape: tuple[int, int, int]) -> np.ndarray:
    """A smooth random sample of ``shape`` voxels."""
    spectrum = np.fft.rfftn(rng.normal(size=shape))
    for axis, size in enumerate(shape):
        frequency = np.fft.rfftfreq(size) if axis == 2 else np.fft.fftfreq(size)
        spectrum *= np.exp(-2.0 * (np.pi * 2.0 * frequency) ** 2).reshape([-1 if i == axis else 1 for i in range(3)])
    field = np.fft.irfftn(spectrum, s=shape, axes=range(3))
    return (1000 + 800 * field / np.abs(field).max()).astype(np.uint16)


def _write_strip(
    folder: Path,
    cameras: Mapping[str, tuple[str, np.ndarray, tuple[int, int]]],
    *,
    start_x: float,
    reported: dict[str, float] | None,
) -> None:
    """Write a pass whose cameras ran from before the stage reached the scan window until after it left.

    ``cameras`` gives each camera's channel, the frames it took inside the window, and its sensor region's
    offset; every camera bins 2 x 2.
    """
    folder.mkdir(parents=True)
    window = next(iter(cameras.values()))[1].shape[0]
    # Six frames while the stage sped up and four while it slowed, none evenly spaced.
    positions = np.concatenate(
        [
            start_x - np.array([30.0, 30.0, 29.0, 22.0, 12.0, 4.0]),
            start_x + 2.0 * np.arange(window),
            start_x + 2.0 * window + np.array([0.0, 1.5, 2.0, 2.0]),
        ]
    )
    stored = window + 10
    for camera_id, (channel, taken, region) in cameras.items():
        frames = np.concatenate([np.repeat(taken[:1], 6, axis=0), taken, np.repeat(taken[-1:], 4, axis=0)])
        store = folder / f"{channel}.ome.zarr"
        WriterConfig(
            volume_shape=UIVec3D(z=frames.shape[0], y=frames.shape[1], x=frames.shape[2]),
            voxel_size=UVec3D(z=2.0, y=1.0, x=1.0),
            dtype=Dtype.UINT16,
            max_level=ScaleLevel.L0,
        ).dataset.write_metadata(store)
        array = TSArrayWriter()
        array.open(store / "0")
        try:
            array.write_slice(0, 0, frames)
        finally:
            array.close()
        record = {
            "camera": {"id": camera_id, "serial": "S1", "model": None, "sensor_shape_yx": [512, 512]},
            "steps": [
                {"kind": "sensor_region", "offset_yx": list(region), "shape_yx": [128, 128]},
                {"kind": "camera_binning", "factor_yx": [2, 2]},
                {"kind": "software_binning", "factor_yx": [1, 1]},
            ],
        }
        (store / ACQUISITION_RECORD).parent.mkdir(parents=True)
        (store / ACQUISITION_RECORD).write_text(json.dumps(record), encoding="utf-8")
    scan = {
        "mode": "free_run",
        "line_scan": {"axis": "x", "start": start_x, "end": start_x + 2.0 * window},
        "free_run": {
            "events_file": "scan_events.npz",
            "plane_spacing_um": 2.0,
            "dwell_time_ms": 10.0,
            "stage_speed_um_s": 200.0,
            "scan_axis": "x",
            "scan_direction": 1,
            "cameras": {
                camera_id: {"channel": channel, "frames_delivered": stored}
                for camera_id, (channel, _, _) in cameras.items()
            },
        },
    }
    if reported is not None:
        scan["stage_position_um"] = reported
    (folder / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    # A frame every 10 ms, exposed for 2 ms; inside the window the stage crosses 2 um in that time.
    starts = 0.01 * np.arange(stored)
    np.savez(
        folder / "scan_events.npz",
        ttl_s=starts,
        virtual_ttl_s=starts,
        encoder_t_s=starts + 0.001,
        encoder_um=positions,
        **{
            f"{camera_id}/{name}": values
            for camera_id in cameras
            for name, values in (
                ("frame_start_s", starts),
                ("frame_end_s", starts + 0.002),
                ("frame_number", np.arange(stored)),
            )
        },
    )


@pytest.fixture(scope="session")
def smooth_target() -> Callable[..., np.ndarray]:
    return _smooth_target


@pytest.fixture(scope="session")
def write_strip() -> Callable[..., None]:
    return _write_strip
