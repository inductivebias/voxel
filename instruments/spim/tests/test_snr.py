import datetime as dt
from pathlib import Path

import numpy as np
from vxl_spim.snr import compute_camera_snr_diagnostics, render_snr_html_report


def test_compute_camera_snr_diagnostics_and_html_report(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    sig = rng.normal(loc=1000.0, scale=20.0, size=(8, 32, 32)).clip(0, 65535).astype(np.uint16)
    sig[:, 8:24, 8:24] += 500
    dark = rng.normal(loc=100.0, scale=5.0, size=(4, 32, 32)).clip(0, 65535).astype(np.uint16)

    analysis = compute_camera_snr_diagnostics(
        sig,
        dark_frames=dark,
        camera_id="cam1",
        channel_id="gfp",
        profile_id="gfp",
        valid_bits=16,
        exposure_time_ms=10.0,
        pixel_size_um=(0.4, 0.4),
        output_dir=tmp_path,
    )
    assert analysis.num_signal_frames == 8
    assert analysis.num_dark_frames == 4
    assert analysis.snr_fg_mean_corrected > 0
    assert analysis.saved_tiffs
    assert all(Path(p).exists() for p in analysis.saved_tiffs.values())

    report_path = render_snr_html_report(
        report_id="snr_test",
        timestamp=dt.datetime.now(dt.UTC),
        instrument_name="test-rig",
        profile_id="gfp",
        stage_xyz_um=(0.0, 0.0, 0.0),
        laser_summary={"gfp": {"source": "laser_488"}},
        cameras={"cam1": analysis},
        output_dir=tmp_path,
    )
    assert report_path.exists()
    assert "snr_test" in report_path.read_text(encoding="utf-8")
