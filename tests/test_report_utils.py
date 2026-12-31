"""Tests for shared 2D image rendering helpers and standalone HTML+JSON report bundles."""

import json
from pathlib import Path

import numpy as np
import pytest

from vxl._utils.images import downsample_2d, encode_png, overlay_rgb, percentile_range, png_data_uri, scale_to_u8
from vxl._utils.report import (
    badge,
    figure,
    kpi,
    read_report_html,
    render_html_report,
    section,
    sha256_file,
    table,
    write_report_bundle,
)


def test_downsample_2d_respects_max_width_max_dim_and_bool_masks() -> None:
    arr = np.arange(100 * 200, dtype=np.float32).reshape(100, 200)
    assert downsample_2d(arr, max_width=50).shape == (25, 50)
    assert downsample_2d(arr, max_dim=100).shape == (50, 100)
    assert downsample_2d(arr, max_dim=500).shape == (100, 200)

    mask = np.zeros((40, 80), dtype=bool)
    mask[:, 40:] = True
    out = downsample_2d(mask, max_width=40, nearest=True)
    assert out.dtype == np.bool_
    assert out.shape == (20, 40)
    assert not out[:, :20].any()
    assert out[:, 20:].all()


def test_scale_overlay_and_png_encoding() -> None:
    img = np.array([[0.0, np.nan], [50.0, 100.0]], dtype=np.float32)
    lo, hi = percentile_range(img)
    assert hi > lo
    u8 = scale_to_u8(img, vmin=0.0, vmax=100.0)
    assert u8.dtype == np.uint8
    assert (u8[0, 0], u8[0, 1], u8[1, 1]) == (0, 0, 255)

    assert encode_png(u8).startswith(b"\x89PNG")
    assert png_data_uri(u8).startswith("data:image/png;base64,")

    a = np.full((8, 8), 100.0, dtype=np.float32)
    b = np.full((8, 8), 100.0, dtype=np.float32)
    rgb = overlay_rgb([a, b], [(0.0, 1.0, 0.0), (1.0, 0.0, 1.0)], vmin=0.0, vmax=100.0)
    assert rgb.shape == (8, 8, 3)
    assert rgb.dtype == np.uint8
    assert tuple(int(v) for v in rgb[0, 0]) == (255, 255, 255)


def test_report_html_escapes_and_bundle_writes_envelope_and_hash(tmp_path: Path) -> None:
    html_doc = render_html_report(
        title="Test <Report>",
        heading="Stage <Camera>",
        badges=[badge("ok <1>", accent=True)],
        warnings=["careful <now>"],
        sections=[
            section(
                "Cam 1",
                kpi("Pixel", "0.18 <um>", "measured")
                + table(["a", "b"], [["1", "<2>"]])
                + figure("data:image/png;base64,AA==", "cap <x>", title="Map", tag="raw"),
            )
        ],
    )
    assert "<script>" not in html_doc
    assert "Stage &lt;Camera&gt;" in html_doc
    assert "careful &lt;now&gt;" in html_doc
    assert "0.18 &lt;um&gt;" in html_doc
    assert "cap &lt;x&gt;" in html_doc

    bundle = write_report_bundle(
        tmp_path / "run_1",
        report_id="run_1",
        kind="stage_camera_calibration",
        record={"values": [1, 2, 3]},
        html_text=html_doc,
    )
    saved = json.loads(bundle.record_path.read_text(encoding="utf-8"))
    assert saved == {
        "schema_version": 1,
        "kind": "stage_camera_calibration",
        "id": "run_1",
        "values": [1, 2, 3],
    }
    assert bundle.sha256 == sha256_file(bundle.record_path)
    assert read_report_html(tmp_path, "run_1") == html_doc

    # Flat layout (e.g. stage-camera-<ts>.html) works with nested=False.
    flat = write_report_bundle(
        tmp_path / "flat",
        report_id="cal-1",
        kind="stage_camera_calibration",
        record={"ok": True},
        html_text=html_doc,
        json_name="cal-1.json",
        html_name="cal-1.html",
    )
    assert flat.html_path.is_file()
    assert read_report_html(tmp_path / "flat", "cal-1", nested=False) == html_doc

    for bad in ("", "../escape", "a/b", "a\\b", "bad\x00id"):
        with pytest.raises(FileNotFoundError):
            read_report_html(tmp_path, bad)
