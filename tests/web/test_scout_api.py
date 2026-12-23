"""Tests for scout overview OME-Zarr discovery and Z-projected PNG rendering."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from vxl.instrument.roi_planner import ScoutSample
from vxl.instrument.scout import ScoutConfig, write_overview_omezarr
from vxl.web.scouts import (
    compute_scout_stats,
    discover_scouts,
    envelope_from_overview,
    find_scout_path,
    is_within_scout_roots,
    register_scout_path,
    render_scout_png,
)


def test_discover_and_render_scout_omezarr(tmp_path: Path) -> None:
    cfg = ScoutConfig(
        x_range_um=(20000.0, 21000.0),
        y_range_um=(30000.0, 34000.0),
        y_step_um=2000.0,
        z_positions_um=(16000.0, 16500.0),
    )
    samples = [
        ScoutSample(x_um=20100.0, y_um=30000.0, z_um=16000.0, p99=100.0, bg_mean=10.0, bg_std=2.0),
        ScoutSample(x_um=20100.0, y_um=30000.0, z_um=16500.0, p99=200.0, bg_mean=20.0, bg_std=2.0),
    ]
    zarr_dir = tmp_path / "scouts" / "run-a.ome.zarr"
    write_overview_omezarr(samples, cfg=cfg, target=zarr_dir, x_step_um=200.0)

    runs = discover_scouts([tmp_path])
    assert len(runs) == 1
    run = runs[0]
    assert run.id == "run-a"
    assert run.shape == [1, 2, 3, 5]
    assert run.bounds.x == 20000.0
    assert run.bounds.y == 30000.0
    assert run.bounds.width == 1000.0
    assert run.bounds.height == 6000.0
    assert run.z_positions == [16000.0, 16500.0]
    assert find_scout_path([tmp_path], "run-a") == zarr_dir

    # Default mean projection: (100 + 200) / 2 = 150 at (y=0, x=0)
    png_mean = render_scout_png(zarr_dir, z_mode="mean", max_dim=2048)
    img_mean = cv2.imdecode(np.frombuffer(png_mean, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img_mean is not None
    assert img_mean.shape == (3, 5)
    assert img_mean[0, 0] == 150

    # Max projection: max(100, 200) = 200
    png_max = render_scout_png(zarr_dir, z_mode="max", max_dim=2048)
    img_max = cv2.imdecode(np.frombuffer(png_max, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img_max is not None
    assert img_max[0, 0] == 200

    # Slice projection: z_idx=0 -> 100
    png_slice = render_scout_png(zarr_dir, z_mode="slice", z_idx=0, max_dim=2048)
    img_slice = cv2.imdecode(np.frombuffer(png_slice, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img_slice is not None
    assert img_slice[0, 0] == 100

    # Auto-contrast stats ignore zero background when non-zero pixels exist
    stats = compute_scout_stats(zarr_dir, z_mode="mean")
    assert stats.min == 150.0
    assert stats.max == 150.0
    png_small = render_scout_png(zarr_dir, z_mode="mean", max_dim=3)
    img_small = cv2.imdecode(np.frombuffer(png_small, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img_small is not None
    assert max(img_small.shape) == 3

    allowed_root = tmp_path / "scouts"
    outside_dir = tmp_path / "outside" / "rogue.ome.zarr"
    outside_dir.mkdir(parents=True)
    assert is_within_scout_roots(zarr_dir, [allowed_root])
    assert not is_within_scout_roots(outside_dir, [allowed_root])
    with pytest.raises(PermissionError):
        register_scout_path(outside_dir, roots=[allowed_root])

    # Anisotropic brush edit (x_step=200, y_step=2000, r=600 -> rx=3, ry=1): cv2.circle would span rx=3 rows
    cfg_tall = ScoutConfig(x_range_um=(20000.0, 22000.0), y_range_um=(30000.0, 46000.0), y_step_um=2000.0)
    tall_dir = tmp_path / "scouts" / "run-tall.ome.zarr"
    write_overview_omezarr([], cfg=cfg_tall, target=tall_dir, x_step_um=200.0)
    env = envelope_from_overview(
        tall_dir,
        confidence=0.99,
        edits=[{"x": 21000.0, "y": 38000.0, "r": 600.0, "mode": "add"}],
    )
    assert max(env.y_positions_um) - min(env.y_positions_um) <= 4000.0
