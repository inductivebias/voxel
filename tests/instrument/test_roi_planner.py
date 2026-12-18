"""Unit tests for the polygon / 3D Z-envelope ROI planner."""

import numpy as np
import pytest
from vxl_records.models.acquisition import LineScan

from vxl.instrument.roi_planner import (
    ScoutSample,
    TissueEnvelope,
    build_envelope,
    detect_tissue_2d_map,
    detect_tissue_samples,
    envelope_to_strips,
    format_envelope_ascii,
    plan_roi_task,
    smooth_envelope,
    summarize_scout_frame,
)


def test_summarize_and_detect_tissue_samples() -> None:
    rng = np.random.default_rng(0)
    bg_frame = rng.normal(20.0, 0.4, size=(64, 64)).clip(0, 255).astype(np.uint8)
    tissue_frame = bg_frame.copy()
    tissue_frame[10:30, 10:30] = 60

    bg_sample = summarize_scout_frame(bg_frame, x_um=25000.0, y_um=30000.0, z_um=16900.0)
    tissue_sample = summarize_scout_frame(tissue_frame, x_um=55000.0, y_um=30000.0, z_um=16900.0)

    detected = detect_tissue_samples([bg_sample, tissue_sample])
    assert detected == [tissue_sample]

    # Single isolated spike is dropped when min_run_length=2
    spike = ScoutSample(x_um=20000.0, y_um=30000.0, z_um=16900.0, p99=80, bg_mean=20, bg_std=0.5)
    adj = ScoutSample(x_um=56000.0, y_um=30000.0, z_um=16900.0, p99=60, bg_mean=20, bg_std=0.5)
    assert detect_tissue_samples([spike, bg_sample, tissue_sample, adj], min_run_length=2) == [tissue_sample, adj]


def test_envelope_clips_x_and_varies_z_with_tilt() -> None:
    # Diamond-like brain outline: narrow at y=30000 and y=38000, wide at y=34000, tilted in Z.
    samples = [
        ScoutSample(x_um=60000.0, y_um=30000.0, z_um=16000.0, p99=50, bg_mean=20, bg_std=0.5),
        ScoutSample(x_um=62000.0, y_um=30000.0, z_um=16200.0, p99=50, bg_mean=20, bg_std=0.5),
        ScoutSample(x_um=50000.0, y_um=34000.0, z_um=16200.0, p99=50, bg_mean=20, bg_std=0.5),
        ScoutSample(x_um=70000.0, y_um=34000.0, z_um=17800.0, p99=50, bg_mean=20, bg_std=0.5),
        ScoutSample(x_um=60000.0, y_um=38000.0, z_um=16500.0, p99=50, bg_mean=20, bg_std=0.5),
        ScoutSample(x_um=62000.0, y_um=38000.0, z_um=16700.0, p99=50, bg_mean=20, bg_std=0.5),
    ]
    env = build_envelope(
        samples,
        y_step_um=2000.0,
        spacing_um=4.0,
        x_margin_um=500.0,
        z_fov_um=624.0,
        z_margin_um=100.0,
    )
    assert env.y_positions_um == (30000.0, 32000.0, 34000.0, 36000.0, 38000.0)
    # Narrow ends vs wide middle
    assert env.x_bounds_um[0][1] - env.x_bounds_um[0][0] < env.x_bounds_um[2][1] - env.x_bounds_um[2][0]

    strips = envelope_to_strips(env, z_fov_um=624.0, z_overlap=0.1, serpentine=True)
    # Thin ends need only 1 Z pass; thick center (16100..17900) needs multiple Z passes
    z_counts_end = sum(1 for s in strips if s.y == 30000.0)
    z_counts_mid = sum(1 for s in strips if s.y == 34000.0)
    assert z_counts_end == 1
    assert z_counts_mid >= 3
    assert [s.direction for s in strips[:4]] == [1, -1, 1, -1]

    task = plan_roi_task(
        task_id="brain-roi",
        profile="daq_single_camera_1",
        envelope=env,
        template_scan=LineScan(start=20000.0, end=130000.0, spacing=4.0, dwell_time_ms=2.5),
    )
    assert task.scan is not None
    assert task.scan.strips is not None
    assert len(task.scan.strips) == len(strips)

    # Densified FOV-pitch tiling covers full tissue Y span
    dense_task = plan_roi_task(
        task_id="brain-roi-dense",
        profile="daq_single_camera_1",
        envelope=env,
        template_scan=LineScan(start=20000.0, end=130000.0, spacing=4.0, dwell_time_ms=2.5),
        y_pitch_um=561.6,
    )
    assert dense_task.scan is not None
    assert dense_task.scan.strips is not None
    assert len(dense_task.scan.strips) > len(strips)

    # 2D map detection keeps main blob and drops isolated outlier
    blob = [
        ScoutSample(x_um=50000.0 + i * 500.0, y_um=30000.0, z_um=16300.0, p99=32.0, bg_mean=21.0, bg_std=0.5)
        for i in range(6)
    ]
    outlier = ScoutSample(x_um=120000.0, y_um=70000.0, z_um=16300.0, p99=40.0, bg_mean=21.0, bg_std=0.5)
    kept = detect_tissue_2d_map([*blob, outlier], x_bin_um=500.0, y_step_um=4000.0)
    assert len(kept) == 6
    assert outlier not in kept

    ascii_map = format_envelope_ascii(env, x_box_um=(40000.0, 80000.0), width=20)
    assert "ROI outline" in ascii_map
    assert "#" in ascii_map


def test_build_envelope_clamps_to_bounding_box() -> None:
    samples = [
        ScoutSample(x_um=20200.0, y_um=20000.0, z_um=16900.0, p99=50, bg_mean=20, bg_std=0.5),
        ScoutSample(x_um=129700.0, y_um=25000.0, z_um=16900.0, p99=50, bg_mean=20, bg_std=0.5),
    ]
    env = build_envelope(
        samples,
        y_step_um=2500.0,
        spacing_um=4.0,
        x_margin_um=1000.0,
        y_margin_um=1000.0,
        x_box_um=(20000.0, 130000.0),
        y_box_um=(20000.0, 82000.0),
    )
    assert env.y_positions_um[0] >= 20000.0
    assert env.y_positions_um[-1] <= 82000.0
    assert all(xs >= 20000.0 and xe <= 130000.0 for xs, xe in env.x_bounds_um)


def test_build_envelope_requires_tissue() -> None:
    with pytest.raises(ValueError, match="no tissue samples"):
        build_envelope([], y_step_um=500.0, spacing_um=4.0)


def test_smooth_envelope_fills_concave_notch_without_shrinking_tissue() -> None:
    env = TissueEnvelope(
        y_positions_um=(0.0, 500.0, 1000.0, 1500.0, 2000.0),
        x_bounds_um=(
            (1000.0, 9000.0),
            (1000.0, 9000.0),
            (4000.0, 6000.0),  # ragged inward notch
            (1000.0, 9000.0),
            (1000.0, 9000.0),
        ),
        z_bounds_um=((0.0, 1000.0),) * 5,
        z_tilt_slope_xz=0.0,
        z_tilt_slope_yz=0.0,
    )
    smoothed = smooth_envelope(env, spacing_um=1.0, window=5)
    # Notch row must expand outward (never shrink any detected row).
    assert smoothed.x_bounds_um[2][0] < 4000.0
    assert smoothed.x_bounds_um[2][1] > 6000.0
    for (r_lo, r_hi), (s_lo, s_hi) in zip(env.x_bounds_um, smoothed.x_bounds_um, strict=True):
        assert s_lo <= r_lo
        assert s_hi >= r_hi


def test_smooth_envelope_noop_when_window_disabled() -> None:
    env = TissueEnvelope(
        y_positions_um=(0.0, 500.0, 1000.0),
        x_bounds_um=((1000.0, 5000.0), (3000.0, 4000.0), (1000.0, 5000.0)),
        z_bounds_um=((0.0, 500.0),) * 3,
        z_tilt_slope_xz=0.0,
        z_tilt_slope_yz=0.0,
    )
    assert smooth_envelope(env, spacing_um=1.0, window=1) == env
