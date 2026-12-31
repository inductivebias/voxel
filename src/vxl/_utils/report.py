"""Shared standalone HTML report builder and JSON+HTML report bundle I/O.

Every diagnostic or calibration report treats JSON as the canonical record (with a common header:
``schema_version``, ``kind``, ``id``) and derives the optional single-file HTML view through one
shared shell (``_report.html``) so new diagnostics never duplicate CSS, escaping, or path guards.
"""

from __future__ import annotations

import hashlib
import html
import json
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING, Any

from .files import write_whole

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_TEMPLATE = Template(Path(__file__).with_name("_report.html").read_text(encoding="utf-8"))
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ReportBundle:
    """A persisted diagnostic/calibration report pair: canonical JSON record and sibling HTML view."""

    report_id: str
    kind: str
    record_path: Path
    html_path: Path
    sha256: str


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of the file at ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(value: str, *, raw: bool) -> str:
    return value if raw else html.escape(value)


def badge(text: str, *, accent: bool = False, raw: bool = False) -> str:
    cls = "badge accent" if accent else "badge"
    return f'<span class="{cls}">{_text(text, raw=raw)}</span>'


def kpi(label: str, value: str, note: str = "", *, highlight: bool = False, raw: bool = False) -> str:
    cls = "kpi highlight" if highlight else "kpi"
    return (
        f'<div class="{cls}"><span class="kpi-label">{_text(label, raw=raw)}</span>'
        f'<span class="kpi-val">{_text(value, raw=raw)}</span>'
        f'<span class="kpi-note">{_text(note, raw=raw)}</span></div>'
    )


def table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    cls: str = "",
    title: str | None = None,
    raw: bool = False,
) -> str:
    if title is not None:
        head = f'<thead><tr><th colspan="{max(1, len(headers))}">{_text(title, raw=raw)}</th></tr></thead>'
    else:
        head = "<thead><tr>" + "".join(f"<th>{_text(h, raw=raw)}</th>" for h in headers) + "</tr></thead>"
    body = "".join("<tr>" + "".join(f"<td>{_text(cell, raw=raw)}</td>" for cell in row) + "</tr>" for row in rows)
    table_cls = f' class="{html.escape(cls)}"' if cls else ""
    return f"<table{table_cls}>{head}<tbody>{body}</tbody></table>"


def figure(src: str, caption: str, *, title: str | None = None, tag: str = "", alt: str = "", raw: bool = False) -> str:
    img = f'<img src="{html.escape(src)}" alt="{html.escape(alt or tag)}" />'
    cap_html = f"<figcaption>{_text(caption, raw=raw)}</figcaption>"
    if title is None:
        return f"<figure>{img}{cap_html}</figure>"
    tag_html = f' <span class="tag">{html.escape(tag)}</span>' if tag else ""
    return f'<div class="map-card"><div class="card-title">{_text(title, raw=raw)}{tag_html}</div>{img}{cap_html}</div>'


def section(heading: str, body_html: str, *, subtitle: str = "", meta_html: str = "", cls: str = "") -> str:
    sub = f' <span class="sub">{html.escape(subtitle)}</span>' if subtitle else ""
    meta = f'<p class="meta-line">{meta_html}</p>' if meta_html else ""
    sec_cls = f"report-section {cls}".strip()
    return f'<section class="{html.escape(sec_cls)}"><h2>{html.escape(heading)}{sub}</h2>{meta}{body_html}</section>'


def render_html_report(
    *,
    title: str,
    heading: str,
    subtitle_html: str = "",
    badges: Sequence[str] = (),
    warnings: Sequence[str] = (),
    sections: Sequence[str] = (),
) -> str:
    """Render a self-contained HTML report inside the shared ``_report.html`` shell."""
    badges_html = f'<div class="badges">{"".join(badges)}</div>' if badges else ""
    warnings_html = (
        '<section class="report-section warnings"><h2>Warnings</h2><ul>'
        + "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
        + "</ul></section>"
        if warnings
        else ""
    )
    return _TEMPLATE.substitute(
        title=html.escape(title),
        heading=html.escape(heading),
        subtitle=subtitle_html,
        badges=badges_html,
        warnings=warnings_html,
        sections="".join(sections),
    )


def write_report_bundle(
    output_dir: Path,
    *,
    report_id: str,
    kind: str,
    record: Mapping[str, Any],
    html_text: str,
    json_name: str = "report.json",
    html_name: str = "report.html",
    schema_version: int = SCHEMA_VERSION,
) -> ReportBundle:
    """Atomically write canonical JSON (with common header fields) and sibling HTML report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    envelope: dict[str, Any] = {"schema_version": schema_version, "kind": kind, "id": report_id}
    for key, value in record.items():
        envelope.setdefault(key, value)
    json_text = f"{json.dumps(envelope, indent=2)}\n"
    record_path = output_dir / json_name
    html_path = output_dir / html_name
    write_whole(record_path, json_text)
    write_whole(html_path, html_text)
    return ReportBundle(
        report_id=report_id,
        kind=kind,
        record_path=record_path,
        html_path=html_path,
        sha256=sha256_bytes(json_text.encode("utf-8")),
    )


def read_report_html(report_root: Path, report_id: str, *, filename: str = "report.html", nested: bool = True) -> str:
    """Safely read a stored report HTML file under ``report_root``, rejecting path traversal."""
    if not report_id or "\x00" in report_id or "/" in report_id or "\\" in report_id or ".." in report_id:
        raise FileNotFoundError(report_id)
    root = report_root.resolve()
    candidate = (root / report_id / filename).resolve() if nested else (root / f"{report_id}.html").resolve()
    if root not in candidate.parents or not candidate.is_file():
        raise FileNotFoundError(f"Report '{report_id}' not found")
    return candidate.read_text(encoding="utf-8")
