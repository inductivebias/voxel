"""The HTML report of a stage-to-camera calibration."""

import base64
import html
from collections.abc import Mapping, Sequence
from pathlib import Path
from string import Template
from typing import Any

import cv2
import numpy as np

from .stage_camera import CAMERA_AXES, STAGE_AXES, CameraCalibration, CameraPairOffset, PairPictures

_TEMPLATE = Template(Path(__file__).with_name("_stage_camera_report.html").read_text(encoding="utf-8"))
_CAMERA_UNITS = ("frames", "px", "px")
# Distinct RGB colors (0..1) for multi-strip additive composites; summed and normalized to prevent saturation.
_STRIP_PALETTE: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("#00e5ff", (0.0, 0.9, 1.0)),  # origin: cyan
    ("#ffe600", (1.0, 0.9, 0.0)),  # y: yellow
    ("#ff00e5", (1.0, 0.0, 0.9)),  # z: magenta
    ("#00ff55", (0.0, 1.0, 0.33)),  # x: green
    ("#ff7700", (1.0, 0.47, 0.0)),  # origin_repeat: orange
)


def _number(value: object, digits: int = 3) -> str:
    return "-" if not isinstance(value, int | float) else f"{value:.{digits}f}"


def _vector(values: Sequence[object] | None, digits: int = 3) -> str:
    return "-" if values is None else ", ".join(_number(value, digits) for value in values)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    cells = "".join(f"<th>{html.escape(name)}</th>" for name in head)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><tr>{cells}</tr>{body}</table>"


def _kpi(label: str, value: str, note: str = "") -> str:
    return f'<div class="kpi"><span>{html.escape(label)}</span><b>{value}</b><span>{html.escape(note)}</span></div>'


def _png(picture: np.ndarray) -> str:
    low, high = (float(value) for value in np.percentile(picture, (1.0, 99.8)))
    scaled = np.clip((picture - low) / max(high - low, 1e-9), 0.0, 1.0)
    ok, encoded = cv2.imencode(".png", (scaled * 255).astype(np.uint8))
    return f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}" if ok else ""


def _matrix(matrix: Sequence[Sequence[float]], rows: Sequence[str], columns: Sequence[str], digits: int) -> str:
    return _table(
        ["", *columns],
        [[html.escape(name), *(_number(v, digits) for v in row)] for name, row in zip(rows, matrix, strict=True)],
    )


def _overlay_png(reference: np.ndarray, other: np.ndarray, *, independent_scale: bool = False) -> str:
    """One picture in green and another in magenta: grey/white where they agree.

    Use ``independent_scale=True`` when comparing two different cameras with different gain or bit depth.
    """

    def scaled(picture: np.ndarray, low: float, high: float) -> np.ndarray:
        return (np.clip((picture - low) / max(high - low, 1e-9), 0.0, 1.0) * 255).astype(np.uint8)

    if independent_scale:
        low_r, high_r = (float(value) for value in np.percentile(reference, (1.0, 99.8)))
        low_o, high_o = (float(value) for value in np.percentile(other, (1.0, 99.8)))
        green, magenta = scaled(reference, low_r, high_r), scaled(other, low_o, high_o)
    else:
        low, high = (float(value) for value in np.percentile(np.stack([reference, other]), (1.0, 99.8)))
        green, magenta = scaled(reference, low, high), scaled(other, low, high)
    ok, encoded = cv2.imencode(".png", np.dstack([magenta, green, magenta]))
    return f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}" if ok else ""


def _composite_png(strips: Mapping[str, np.ndarray]) -> str:
    """Render all strips in distinct colors, additively summed and normalized by peak to prevent saturation."""
    if not strips:
        return ""
    stacked = np.stack(list(strips.values()))
    low, high = (float(value) for value in np.percentile(stacked, (1.0, 99.8)))
    span = max(high - low, 1e-9)
    rgb = np.zeros((*stacked.shape[1:], 3), dtype=np.float32)
    for index, picture in enumerate(strips.values()):
        _, color = _STRIP_PALETTE[index % len(_STRIP_PALETTE)]
        norm = np.clip((picture - low) / span, 0.0, 1.0).astype(np.float32)
        rgb[..., 0] += norm * color[0]
        rgb[..., 1] += norm * color[1]
        rgb[..., 2] += norm * color[2]
    # Normalize additive overlaps to [0, 1] so multi-strip overlaps stay crisp without clipping/saturation.
    peak = float(rgb.max())
    if peak > 1.0:
        rgb /= peak
    bgr = (rgb[..., ::-1] * 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", bgr)
    return f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}" if ok else ""


def _all_strips_composite(result: CameraCalibration) -> str:
    """All strips overlaid in distinct colors: expected (theoretical) vs calculated (calibrated) along all 3 axes."""
    if not result.calculated_composites:
        return ""
    labels = list(result.calculated_composites.keys())
    legend = "".join(
        f'<span class="swatch"><i style="background:{_STRIP_PALETTE[i % len(_STRIP_PALETTE)][0]}"></i>'
        f"{html.escape(label)}</span>"
        for i, label in enumerate(labels)
    )
    modes: list[tuple[str, Mapping[str, tuple[np.ndarray, ...]]]] = []
    if result.expected_composites:
        modes.append(("expected", result.expected_composites))
    modes.append(("calculated", result.calculated_composites))
    figures = "".join(
        f'<figure><img src="{_composite_png({label: views[axis] for label, views in comp.items()})}" alt="" />'
        f"<figcaption>along {name}, {state}</figcaption></figure>"
        for axis, name in enumerate(("frames", "rows", "columns"))
        for state, comp in modes
    )
    return (
        "<h3>All strips overlaid — expected vs calculated</h3>"
        "<p>Each strip in its own color, summed additively and normalized to prevent saturation. "
        "Left: moved back by theoretical optics (expected); right: moved back by calibrated solution (calculated).</p>"
        f'<div class="legend">{legend}</div><div class="overlays">{figures}</div>'
    )


def _pair_overlays(pictures: Mapping[tuple[str, str], PairPictures]) -> str:
    """Each pair's first strip in green and second in magenta: expected (theoretical) vs calculated (calibrated)."""
    rows = []
    for (a, b), pair in pictures.items():
        first_label, first_views = (
            ("expected", pair.expected) if pair.expected is not None else ("as stored", pair.before)
        )
        figures = "".join(
            f'<figure><img src="{_overlay_png(pair.reference[axis], moved[axis])}" alt="" />'
            f"<figcaption>along {name}, {state}</figcaption></figure>"
            for axis, name in enumerate(("frames", "rows", "columns"))
            for state, moved in ((first_label, first_views), ("calculated", pair.after))
        )
        rows.append(f'<h4>{html.escape(f"{a} → {b}")}</h4><div class="overlays">{figures}</div>')
    return "".join(rows)


def _with_se(value: object, se: object, digits: int = 4, suffix: str = "") -> str:
    base = _number(value, digits)
    if isinstance(se, int | float):
        return f"{base} ± {_number(se, digits)}{suffix}"
    return f"{base}{suffix}"


def _keystone_section(keystone: Mapping[str, Any] | None) -> str:
    if not isinstance(keystone, Mapping):
        return ""
    rms_no_px = keystone.get("rms_without_keystone_px") or {}
    rms_yes_px = keystone.get("rms_with_keystone_px") or {}
    grid = keystone.get("displacement_grid") or {}
    kpis = [
        _kpi(
            "Block RMS, affine only",
            f"{_number(keystone.get('rms_without_keystone_um'), 3)} µm",
            f"row {_number(rms_no_px.get('row'), 2)}, col {_number(rms_no_px.get('column'), 2)} px",
        ),
        _kpi(
            "Block RMS, with keystone",
            f"{_number(keystone.get('rms_with_keystone_um'), 3)} µm",
            f"row {_number(rms_yes_px.get('row'), 2)}, col {_number(rms_yes_px.get('column'), 2)} px",
        ),
        _kpi(
            "Corner displacement",
            f"{_number(keystone.get('corner_max_displacement_px'), 2)} px",
            f"{keystone.get('blocks_used', '-')} blocks across sensor",
        ),
        _kpi(
            "Displacement grid",
            " x ".join(str(v) for v in (grid.get("shape_yx") or [])),
            f"max bilinear error {_number(grid.get('max_interpolation_error_px'), 4)} px",
        ),
    ]
    terms = keystone.get("terms") or ["u^2", "u*v", "v^2"]
    r_c, r_se = keystone.get("row_coeffs_px") or [], keystone.get("row_coeffs_se_px") or []
    c_c, c_se = keystone.get("col_coeffs_px") or [], keystone.get("col_coeffs_se_px") or []
    coeff_table = _table(
        ["term", "row coeff (px)", "column coeff (px)"],
        [
            [
                html.escape(str(term)),
                _with_se(r_c[i] if i < len(r_c) else None, r_se[i] if i < len(r_se) else None, 3),
                _with_se(c_c[i] if i < len(c_c) else None, c_se[i] if i < len(c_se) else None, 3),
            ]
            for i, term in enumerate(terms)
        ],
    )
    center = _vector(keystone.get("center_yx_px"), 1)
    convention = str(keystone.get("convention", "corrected_yx = observed_yx + displacement_yx"))
    return (
        "<h3>Field scale / sensor-plane keystone</h3>"
        f"<p>Quadratic displacement about sensor centre ({center}) px in whole-sensor pixels "
        f"(<code>{html.escape(convention)}</code>).</p>"
        f'<div class="kpis">{"".join(kpis)}</div>'
        f'<div class="scroll">{coeff_table}</div>'
    )


def _camera_section(camera_id: str, camera: Mapping[str, Any], result: CameraCalibration | None) -> str:
    previews = {} if result is None else result.previews
    geometry, nominal = camera["geometry"], camera["nominal"]
    pixel, nominal_pixel = geometry["sensor_pixel_um"], nominal.get("sensor_pixel_um") or {}
    uncertainty = camera.get("uncertainty") or {}
    pixel_se = uncertainty.get("sensor_pixel_se_um") or {}
    frame_check = camera.get("frame_step_check") or {}
    timing = camera.get("timing_model") or {}
    follows = ", ".join(
        f"{name} → {'+' if axis['sign'] > 0 else '-'}{axis['stage_axis']}" for name, axis in geometry["follows"].items()
    )
    frame_note = f"encoder: {_number(nominal.get('encoder_frame_pitch_um'), 4)} µm"
    if isinstance(frame_check.get("image_implied_um"), int | float):
        diff_pct = frame_check.get("diff_pct")
        diff_str = f" ({diff_pct:+.2f}%)" if isinstance(diff_pct, int | float) else ""
        frame_note = f"pinned to encoder; images: {_number(frame_check['image_implied_um'], 4)} µm{diff_str}"
    timing_bits = []
    if timing:
        lt = timing.get("line_time_s")
        lt_us = f"{lt * 1e6:.2f} µs/row" if isinstance(lt, int | float) else "-"
        timing_bits.append(f"line time {lt_us} ({timing.get('line_time_source', '?')})")
        timing_bits.append(str(timing.get("readout_order", "top_down")))
        shutter_label = (
            "rolling shutter compensated"
            if timing.get("rolling_shutter_compensated")
            else "rolling shutter uncompensated"
        )
        timing_bits.append(shutter_label)
    kpis = [
        _kpi(
            "Travel per frame",
            f"{_number(geometry['frame_pitch_um'], 4)} µm",
            frame_note,
        ),
        _kpi(
            "Sensor pixel, rows",
            _with_se(pixel["row"], pixel_se.get("row"), 4, " µm"),
            f"nominal: {_number(nominal_pixel.get('row'), 4)}",
        ),
        _kpi(
            "Sensor pixel, columns",
            _with_se(pixel["column"], pixel_se.get("column"), 4, " µm"),
            f"nominal: {_number(nominal_pixel.get('column'), 4)}",
        ),
        _kpi(
            "Sheet angle to scan",
            _with_se(geometry["sheet_angle_deg"], uncertainty.get("sheet_angle_se_deg"), 2, "°"),
            f"configured: {_number(nominal.get('sheet_angle_deg'), 2)}",
        ),
        _kpi("Rows to columns", f"{_number(geometry['row_column_angle_deg'], 2)}°", "90 when the pixels are square-on"),
        _kpi(
            "Fit residual, RMS",
            f"{_number(camera['residual_rms_um'])} µm",
            f"largest: {_number(camera['residual_max_um'])} µm",
        ),
        _kpi(
            "Back at the origin",
            f"{_vector(camera.get('repeat_um'))} µm",
            "image shift not in the reported position (x, y, z)",
        ),
    ]
    stage_rows = [f"stage {axis}" for axis in STAGE_AXES]
    stage_columns = [f"stage {axis} (µm)" for axis in STAGE_AXES]
    pairs = _table(
        [
            "pair",
            "stage shift x, y, z (µm)",
            "image shift frame, row, column",
            "scatter",
            "blocks",
            "peak",
            "residual frame, row, column",
            "residual x, y, z (µm)",
        ],
        [
            [
                html.escape(f"{pair['a']} → {pair['b']}"),
                _vector(pair["stage_shift_um"]),
                _vector(pair["camera_shift"]),
                _vector(pair["scatter"]),
                str(pair["blocks"]),
                _number(pair["peak"], 1),
                _vector(pair["residual_camera"]),
                _vector(pair["residual_um"]),
            ]
            for pair in camera["pairs"]
        ],
    )
    strips = _table(
        [
            "strip",
            "start x, y, z (µm)",
            "travel per frame (µm)",
            "frames off the line, RMS (µm)",
            "first frame",
            "frames",
        ],
        [
            [
                html.escape(strip["label"]),
                _vector(strip["start_um"]),
                _number(strip["frame_pitch_um"], 5),
                _number(strip["frame_position_rms_um"], 4),
                str(strip["first_frame"]),
                str(strip["frames"]),
            ]
            for strip in camera["strips"]
        ],
    )
    pictures = "".join(
        f'<figure><img src="{_png(picture)}" alt="" /><figcaption>{html.escape(label)}</figcaption></figure>'
        for label, picture in previews.items()
    )
    timing_html = f"<p>Timing: {html.escape(' • '.join(timing_bits))}</p>" if timing_bits else ""
    return (
        f"<section><h2>{html.escape(camera_id)}</h2>"
        f"<p>Channel <code>{html.escape(str(camera['channel']))}</code> &bull; {html.escape(follows)} &bull; "
        f"{'right' if geometry['right_handed'] else 'left'}-handed</p>"
        f"{timing_html}"
        f'<div class="kpis">{"".join(kpis)}</div>'
        "<h3>Camera to stage (µm per frame or sensor pixel)</h3>"
        f'<div class="scroll">{_matrix(camera["camera_to_stage"], stage_rows, CAMERA_AXES, 5)}</div>'
        "<h3>Stage to camera (frames or sensor pixels per µm)</h3>"
        f'<div class="scroll">{_matrix(camera["stage_to_camera"], CAMERA_AXES, stage_columns, 5)}</div>'
        f"{_keystone_section(camera.get('keystone'))}"
        f"<h3>Every pair of strips</h3><p>Scatter is the spread between blocks, in {', '.join(_CAMERA_UNITS)}.</p>"
        f'<div class="scroll">{pairs}</div>'
        f'<h3>Frame positions along the scan</h3><div class="scroll">{strips}</div>'
        f'<h3>Brightest value along frames</h3><div class="previews">{pictures}</div>'
        f"{'' if result is None else _all_strips_composite(result)}"
        "<h3>Every pair, overlaid — expected vs calculated</h3>"
        "<p>First strip in green and second in magenta on a shared normalized scale (grey/white where they agree, "
        "no saturation). Left: expected (theoretical optics); right: calculated (calibrated shift).</p>"
        f"{'' if result is None else _pair_overlays(result.pictures)}</section>"
    )


def _camera_offsets_section(
    offsets: Sequence[Mapping[str, Any]],
    offset_results: Mapping[tuple[str, str], CameraPairOffset],
) -> str:
    """Inter-camera 3D stage-space offset section with repeatability table and before/after overlays."""
    if not offsets:
        return ""
    blocks = []
    for entry in offsets:
        ref = str(entry["reference"])
        cam = str(entry["camera"])
        se = entry.get("offset_se_um")
        kpis = [
            _kpi(
                "Sensor centre offset (x, y, z)",
                f"{_vector(entry.get('offset_center_um'))} µm",
                f"{cam} centre minus {ref} centre" + (f" (SE: {_vector(se)} µm)" if se else ""),
            ),
            _kpi(
                "Whole-sensor origin offset (x, y, z)",
                f"{_vector(entry.get('offset_origin_um'))} µm",
                f"add to {cam} stage placement to match {ref}",
            ),
            _kpi(
                f"Centre offset in {ref} units",
                f"{_vector(entry.get('offset_center_reference_camera'), 2)}",
                "frame, sensor row (px), sensor column (px)",
            ),
            _kpi(
                "Strip repeatability scatter",
                f"{_vector(entry.get('offset_scatter_um'))} µm",
                f"MAD across {entry.get('strips_used', len(entry.get('strips') or []))} strips",
            ),
        ]
        strip_table = _table(
            ["strip", "centre offset x, y, z (µm)", "origin offset x, y, z (µm)", "peak"],
            [
                [
                    html.escape(str(item["label"])),
                    _vector(item.get("offset_center_um")),
                    _vector(item.get("offset_origin_um")),
                    _number(item.get("peak"), 1),
                ]
                for item in entry.get("strips") or []
            ],
        )
        overlays_html = ""
        if (result := offset_results.get((ref, cam))) is not None:
            pair = result.pictures
            figures = "".join(
                f'<figure><img src="{_overlay_png(pair.reference[axis], moved[axis], independent_scale=True)}" '
                f'alt="" /><figcaption>along {name}, {state}</figcaption></figure>'
                for axis, name in enumerate(("frames", "rows", "columns"))
                for state, moved in (("before offset", pair.before), ("after offset", pair.after))
            )
            overlays_html = (
                f"<h4>{html.escape(ref)} (green) + warped {html.escape(cam)} (magenta) — origin strip</h4>"
                "<p>Left: sensor centres assumed coincident (before offset); right: solved inter-camera offset "
                "applied (grey/white where aligned).</p>"
                f'<div class="overlays">{figures}</div>'
            )
        convention = str(entry.get("convention", ""))
        blocks.append(
            f"<section><h2>Inter-camera offset: {html.escape(cam)} vs {html.escape(ref)}</h2>"
            + (f"<p><code>{html.escape(convention)}</code></p>" if convention else "")
            + f'<div class="kpis">{"".join(kpis)}</div>'
            + f'<h3>Per-strip measurements</h3><div class="scroll">{strip_table}</div>'
            + overlays_html
            + "</section>"
        )
    return "".join(blocks)


def render_report(
    record: Mapping[str, Any],
    results: Mapping[str, CameraCalibration],
    *,
    camera_offsets: Sequence[CameraPairOffset] = (),
) -> str:
    """Render a calibration record as one self-contained HTML page.

    Args:
        record: The calibration file's content.
        results: Per camera id, its calibration, for the pictures of its strips and pairs.
        camera_offsets: Solved inter-camera offsets, for before/after alignment overlays.
    """
    warnings = record.get("warnings") or []
    offset_lookup = {(item.reference, item.camera): item for item in camera_offsets}
    strips = _table(
        ["strip", "volume", "commanded x, y, z (µm)", "reported x, y, z (µm)"],
        [
            [
                html.escape(volume["label"]),
                html.escape(volume["volume"]),
                _vector([volume["commanded_um"][axis] for axis in STAGE_AXES]),
                _vector([(volume.get("reported_um") or {}).get(axis) for axis in STAGE_AXES]),
            ]
            for volume in record["volumes"]
        ],
    )
    return _TEMPLATE.substitute(
        calibration_id=html.escape(record["calibration_id"]),
        instrument=html.escape(str(record.get("instrument"))),
        run=html.escape(str(record.get("run"))),
        acquired=html.escape(str(record.get("acquired_at"))),
        model=html.escape(record["model"]),
        warnings=(
            '<section class="warnings"><h2>Warnings</h2><ul>'
            + "".join(f"<li>{html.escape(warning)}</li>" for warning in warnings)
            + "</ul></section>"
            if warnings
            else ""
        ),
        strips=strips,
        camera_offsets=_camera_offsets_section(record.get("camera_offsets") or [], offset_lookup),
        cameras="".join(
            _camera_section(camera_id, camera, results.get(camera_id))
            for camera_id, camera in record["cameras"].items()
        ),
    )
