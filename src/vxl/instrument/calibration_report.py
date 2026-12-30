"""The HTML reports of the stage-to-camera and camera-offset calibrations."""

import base64
import html
from collections.abc import Mapping, Sequence
from pathlib import Path
from string import Template
from typing import Any

import cv2
import numpy as np

from .stage_camera import CAMERA_AXES, STAGE_AXES

_TEMPLATE = Template(Path(__file__).with_name("_calibration_report.html").read_text(encoding="utf-8"))
_CAMERA_UNITS = ("frames", "px", "px")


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


def _camera_section(camera_id: str, camera: Mapping[str, Any], previews: Mapping[str, np.ndarray]) -> str:
    geometry, nominal = camera["geometry"], camera["nominal"]
    pixel, nominal_pixel = geometry["sensor_pixel_um"], nominal.get("sensor_pixel_um") or {}
    follows = ", ".join(
        f"{name} → {'+' if axis['sign'] > 0 else '-'}{axis['stage_axis']}" for name, axis in geometry["follows"].items()
    )
    kpis = [
        _kpi(
            "Travel per frame",
            f"{_number(geometry['frame_pitch_um'], 4)} µm",
            f"encoder: {_number(nominal.get('encoder_frame_pitch_um'), 4)} µm",
        ),
        _kpi(
            "Sensor pixel, rows", f"{_number(pixel['row'], 4)} µm", f"nominal: {_number(nominal_pixel.get('row'), 4)}"
        ),
        _kpi(
            "Sensor pixel, columns",
            f"{_number(pixel['column'], 4)} µm",
            f"nominal: {_number(nominal_pixel.get('column'), 4)}",
        ),
        _kpi(
            "Sheet angle to scan",
            f"{_number(geometry['sheet_angle_deg'], 2)}°",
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
    return (
        f"<section><h2>{html.escape(camera_id)}</h2>"
        f"<p>Channel <code>{html.escape(str(camera['channel']))}</code> &bull; {html.escape(follows)} &bull; "
        f"{'right' if geometry['right_handed'] else 'left'}-handed</p>"
        f'<div class="kpis">{"".join(kpis)}</div>'
        "<h3>Camera to stage (µm per frame or sensor pixel)</h3>"
        f'<div class="scroll">{_matrix(camera["camera_to_stage"], stage_rows, CAMERA_AXES, 5)}</div>'
        "<h3>Stage to camera (frames or sensor pixels per µm)</h3>"
        f'<div class="scroll">{_matrix(camera["stage_to_camera"], CAMERA_AXES, stage_columns, 5)}</div>'
        f"<h3>Every pair of strips</h3><p>Scatter is the spread between blocks, in {', '.join(_CAMERA_UNITS)}.</p>"
        f'<div class="scroll">{pairs}</div>'
        f'<h3>Frame positions along the scan</h3><div class="scroll">{strips}</div>'
        f'<h3>Brightest value along frames</h3><div class="previews">{pictures}</div></section>'
    )


def _page(record: Mapping[str, Any], heading: str, body: str) -> str:
    warnings = record.get("warnings") or []
    return _TEMPLATE.substitute(
        heading=html.escape(heading),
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
        body=body,
    )


def render_stage_camera_report(record: Mapping[str, Any], previews: Mapping[str, Mapping[str, np.ndarray]]) -> str:
    """Render a stage-to-camera calibration record as one self-contained HTML page.

    Args:
        record: The calibration file's content.
        previews: Per camera id, a picture of each strip by label.
    """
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
    cameras = "".join(
        _camera_section(camera_id, camera, previews.get(camera_id, {}))
        for camera_id, camera in record["cameras"].items()
    )
    return _page(
        record,
        "Stage-to-camera calibration",
        f'<section><h2>Strips</h2><div class="scroll">{strips}</div></section>{cameras}',
    )


def _overlay_png(reference: np.ndarray, other: np.ndarray) -> str:
    """The reference picture in green and the other camera's in magenta: grey where they agree."""

    def scaled(picture: np.ndarray) -> np.ndarray:
        low, high = (float(value) for value in np.percentile(picture, (1.0, 99.8)))
        return (np.clip((picture - low) / max(high - low, 1e-9), 0.0, 1.0) * 255).astype(np.uint8)

    green, magenta = scaled(reference), scaled(other)
    ok, encoded = cv2.imencode(".png", np.dstack([magenta, green, magenta]))
    return f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}" if ok else ""


def _offset_section(
    camera_id: str, camera: Mapping[str, Any], reference: str, overlay: tuple[np.ndarray, np.ndarray] | None
) -> str:
    strip = camera["strip"]
    head = (
        f"<section><h2>{html.escape(camera_id)}</h2>"
        f"<p>Channel <code>{html.escape(str(camera['channel']))}</code> &bull; volume "
        f"<code>{html.escape(strip['volume'])}</code> &bull; strip start x, y, z {_vector(strip['start_um'])} µm</p>"
    )
    if camera_id == reference:
        return f'{head}<div class="kpis">{_kpi("Offset x, y, z", "0, 0, 0 µm", "the reference camera")}</div></section>'
    fit = camera["fit"]
    kpis = [
        _kpi("Offset x, y, z", f"{_vector(camera.get('offset_um'))} µm", "in stage space, from the reference camera"),
        _kpi("Rows and columns", html.escape(fit["arrangement"]), "as they lie on the reference camera's"),
        _kpi("Fitted", html.escape(fit["fitted"]), f"{fit['blocks']} blocks"),
        _kpi("Block misfit, RMS", f"{_vector(fit['residual_um'])} µm", "along reference frame, row, column"),
        _kpi("Binned peak", _number(fit["peak"], 1), "height over the correlation surface's spread"),
    ]
    to_reference = camera["to_reference"]
    rows = [[*row, shift] for row, shift in zip(to_reference["matrix"], to_reference["translation"], strict=True)]
    picture = (
        ""
        if overlay is None
        else "<h3>Brightest value along frames: reference in green, this camera in magenta</h3>"
        f'<div class="previews"><figure><img src="{_overlay_png(*overlay)}" alt="" /></figure></div>'
    )
    difference = camera.get("camera_to_stage_difference")
    own = (
        ""
        if difference is None
        else "<h3>This camera's own camera_to_stage, less the one the fit gives it (µm per frame or sensor pixel)</h3>"
        f'<div class="scroll">{_matrix(difference, [f"stage {a}" for a in STAGE_AXES], CAMERA_AXES, 5)}</div>'
    )
    return (
        f'{head}<div class="kpis">{"".join(kpis)}</div>'
        "<h3>To the reference camera (frame, sensor row, sensor column)</h3>"
        f'<div class="scroll">{_matrix(rows, CAMERA_AXES, [*CAMERA_AXES, "shift"], 5)}</div>{own}{picture}</section>'
    )


def render_camera_offset_report(
    record: Mapping[str, Any], overlays: Mapping[str, tuple[np.ndarray, np.ndarray]]
) -> str:
    """Render a camera-offset calibration record as one self-contained HTML page.

    Args:
        record: The calibration file's content.
        overlays: Per camera id, the reference camera's picture and that camera's laid on it.
    """
    reference = record["reference_camera"]
    used = record.get("stage_camera_calibration")
    body = (
        f"<section><h2>Reference</h2><p>Camera <code>{html.escape(reference)}</code> &bull; stage-to-camera "
        f"calibration: <code>{html.escape(str(used)) if used else 'none, so no offsets in stage space'}</code></p>"
        "</section>"
    ) + "".join(
        _offset_section(camera_id, camera, reference, overlays.get(camera_id))
        for camera_id, camera in record["cameras"].items()
    )
    return _page(record, "Camera-offset calibration", body)
