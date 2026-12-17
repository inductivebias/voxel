"""Polygon and 3D Z-envelope ROI planner for coarse-to-fine free-run acquisitions."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from vxl_records.models.acquisition import LineScan, ScanStrip

from vxl.instrument.config import AcquisitionTask, Point2D, XYDefinition, XYMode


@dataclass(frozen=True)
class ScoutSample:
    """One coarse scout measurement at stage position ``(x_um, y_um, z_um)``."""

    x_um: float
    y_um: float
    z_um: float
    p99: float
    bg_mean: float
    bg_std: float

    @property
    def snr(self) -> float:
        return (self.p99 - self.bg_mean) / max(self.bg_std, 1e-6)


@dataclass(frozen=True)
class TissueEnvelope:
    """Detected XY extent and per-row Z bounds extracted from coarse scout samples."""

    y_positions_um: tuple[float, ...]
    x_bounds_um: tuple[tuple[float, float], ...]
    z_bounds_um: tuple[tuple[float, float], ...]
    z_tilt_slope_xz: float
    z_tilt_slope_yz: float


def summarize_scout_frame(
    frame: np.ndarray,
    *,
    x_um: float,
    y_um: float,
    z_um: float,
) -> ScoutSample:
    """Compute a lightweight background + p99 summary for one scout frame."""
    arr = np.asarray(frame, dtype=np.float64)
    med = float(np.percentile(arr, 50))
    bg = arr[arr <= med]
    bg_mean = float(np.percentile(arr, 10))
    bg_std = float(bg.std()) if bg.size else 0.0
    return ScoutSample(
        x_um=x_um,
        y_um=y_um,
        z_um=z_um,
        p99=float(np.percentile(arr, 99)),
        bg_mean=bg_mean,
        bg_std=bg_std,
    )


def detect_tissue_samples(
    samples: Sequence[ScoutSample],
    *,
    snr_threshold: float = 8.0,
    min_delta: float = 5.0,
    min_run_length: int = 1,
) -> list[ScoutSample]:
    """Return scout samples whose signal exceeds background by both SNR and absolute counts.

    When ``min_run_length > 1``, isolated single-frame spikes (e.g. dust/bubbles) within each
    ``(y_um, z_um)`` row are dropped unless at least ``min_run_length`` consecutive X-ordered
    samples in that row pass the threshold.
    """
    flags = [s.snr >= snr_threshold and (s.p99 - s.bg_mean) >= min_delta for s in samples]
    if min_run_length <= 1:
        return [s for s, ok in zip(samples, flags, strict=True) if ok]

    by_row: dict[tuple[float, float], list[tuple[int, ScoutSample, bool]]] = {}
    for idx, (s, ok) in enumerate(zip(samples, flags, strict=True)):
        by_row.setdefault((s.y_um, s.z_um), []).append((idx, s, ok))

    keep = [False] * len(samples)
    for entries in by_row.values():
        entries.sort(key=lambda item: item[1].x_um)
        run: list[int] = []
        for idx, _s, ok in entries:
            if ok:
                run.append(idx)
            else:
                if len(run) >= min_run_length:
                    for r_idx in run:
                        keep[r_idx] = True
                run.clear()
        if len(run) >= min_run_length:
            for r_idx in run:
                keep[r_idx] = True
    return [s for s, ok in zip(samples, keep, strict=True) if ok]


def _snap_bounds(
    x_min: float,
    x_max: float,
    spacing_um: float,
    *,
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> tuple[float, float]:
    """Snap [x_min, x_max] outward so (x_end - x_start) is an exact whole number of spacings."""
    if clip_min is not None:
        x_min = max(x_min, clip_min)
    if clip_max is not None:
        x_max = min(x_max, clip_max)
    x_start = math.floor(x_min / spacing_um) * spacing_um
    if clip_min is not None and x_start < clip_min:
        x_start = math.ceil(clip_min / spacing_um) * spacing_um
    n_planes = max(1, math.ceil((x_max - x_start) / spacing_um))
    x_end = x_start + n_planes * spacing_um
    if clip_max is not None and x_end > clip_max:
        n_planes = max(1, math.floor((clip_max - x_start) / spacing_um))
        x_end = x_start + n_planes * spacing_um
    return x_start, x_end


def build_envelope(
    tissue_samples: Sequence[ScoutSample],
    *,
    y_step_um: float,
    spacing_um: float,
    x_margin_um: float = 500.0,
    y_margin_um: float = 0.0,
    x_box_um: tuple[float, float] | None = None,
    y_box_um: tuple[float, float] | None = None,
    z_fov_um: float = 624.0,
    z_margin_um: float = 150.0,
    z_overlap: float = 0.1,
) -> TissueEnvelope:
    """Interpolate a 2D XY outline and per-row Z-envelope from detected tissue scout samples."""
    if not tissue_samples:
        raise ValueError("no tissue samples detected")
    if y_step_um <= 0 or spacing_um <= 0 or z_fov_um <= 0:
        raise ValueError("y_step_um, spacing_um, and z_fov_um must be positive")
    if not 0 <= z_overlap < 1:
        raise ValueError("z_overlap must be in [0, 1)")

    # Group tissue detections by coarse scout Y row.
    by_y: dict[float, list[ScoutSample]] = {}
    for s in tissue_samples:
        by_y.setdefault(s.y_um, []).append(s)

    scout_ys = np.array(sorted(by_y), dtype=np.float64)
    scout_x_min = np.array([min(s.x_um for s in by_y[y]) for y in scout_ys], dtype=np.float64)
    scout_x_max = np.array([max(s.x_um for s in by_y[y]) for y in scout_ys], dtype=np.float64)
    scout_z_min = np.array([min(s.z_um for s in by_y[y]) for y in scout_ys], dtype=np.float64)
    scout_z_max = np.array([max(s.z_um for s in by_y[y]) for y in scout_ys], dtype=np.float64)

    # Fit a simple linear plane to Z midpoints to summarize sample tilt.
    pts_x = np.array([s.x_um for s in tissue_samples], dtype=np.float64)
    pts_y = np.array([s.y_um for s in tissue_samples], dtype=np.float64)
    pts_z = np.array([s.z_um for s in tissue_samples], dtype=np.float64)
    if len(tissue_samples) >= 3 and np.ptp(pts_x) > 0 and np.ptp(pts_y) > 0:
        design = np.column_stack([pts_x - pts_x.mean(), pts_y - pts_y.mean(), np.ones_like(pts_x)])
        coef, *_ = np.linalg.lstsq(design, pts_z, rcond=None)
        slope_xz, slope_yz = float(coef[0]), float(coef[1])
    else:
        slope_xz, slope_yz = 0.0, 0.0

    y0 = float(scout_ys[0]) - y_margin_um
    y1 = float(scout_ys[-1]) + y_margin_um
    if y_box_um is not None:
        y0 = max(y0, y_box_um[0])
        y1 = min(y1, y_box_um[1])
    n_y = math.floor((y1 - y0) / y_step_um + 1e-9) + 1
    target_ys = [y0 + i * y_step_um for i in range(n_y)]

    # Clamp-interpolate X and Z bounds from the coarse scout Y rows onto target Y rows.
    interp_x_min = np.interp(target_ys, scout_ys, scout_x_min) - x_margin_um
    interp_x_max = np.interp(target_ys, scout_ys, scout_x_max) + x_margin_um
    interp_z_min = np.interp(target_ys, scout_ys, scout_z_min) - z_margin_um
    interp_z_max = np.interp(target_ys, scout_ys, scout_z_max) + z_margin_um

    x_lo, x_hi = x_box_um if x_box_um is not None else (None, None)
    x_bounds = tuple(
        _snap_bounds(float(lo), float(hi), spacing_um, clip_min=x_lo, clip_max=x_hi)
        for lo, hi in zip(interp_x_min, interp_x_max, strict=True)
    )
    z_bounds = tuple((float(lo), float(hi)) for lo, hi in zip(interp_z_min, interp_z_max, strict=True))

    return TissueEnvelope(
        y_positions_um=tuple(target_ys),
        x_bounds_um=x_bounds,
        z_bounds_um=z_bounds,
        z_tilt_slope_xz=slope_xz,
        z_tilt_slope_yz=slope_yz,
    )


def envelope_to_strips(
    envelope: TissueEnvelope,
    *,
    z_fov_um: float = 624.0,
    z_overlap: float = 0.1,
    serpentine: bool = True,
) -> list[ScanStrip]:
    """Expand a 3D ``TissueEnvelope`` into variable-X, per-Z ``ScanStrip`` sweeps."""
    z_step = z_fov_um * (1.0 - z_overlap)
    strips: list[ScanStrip] = []
    idx = 0
    for y, (x_start, x_end), (z_min, z_max) in zip(
        envelope.y_positions_um, envelope.x_bounds_um, envelope.z_bounds_um, strict=True
    ):
        span = max(0.0, z_max - z_min)
        n_z = max(1, math.ceil(span / z_step)) if span > z_fov_um else 1
        z_center = 0.5 * (z_min + z_max)
        z_first = z_center - 0.5 * (n_z - 1) * z_step
        for kz in range(n_z):
            z = z_first + kz * z_step
            direction = -1 if (serpentine and idx % 2 == 1) else 1
            strips.append(ScanStrip(y=y, z=z, x_start=x_start, x_end=x_end, direction=direction))
            idx += 1
    return strips


def plan_roi_task(
    *,
    task_id: str,
    profile: str,
    envelope: TissueEnvelope,
    template_scan: LineScan,
    z_fov_um: float = 624.0,
    z_overlap: float = 0.1,
    serpentine: bool = True,
) -> AcquisitionTask:
    """Build an ``AcquisitionTask`` whose ``scan.strips`` follow the detected 3D tissue envelope."""
    strips = envelope_to_strips(envelope, z_fov_um=z_fov_um, z_overlap=z_overlap, serpentine=serpentine)
    scan = template_scan.model_copy(
        update={
            "start": strips[0].x_start,
            "end": strips[0].x_end,
            "y_stack": None,
            "z_stack": None,
            "strips": strips,
        }
    )
    return AcquisitionTask(
        id=task_id,
        xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=strips[0].x_start, y=strips[0].y)]),
        scan=scan,
        profiles=[profile],
        z={"type": "fixed", "start": strips[0].z, "end": strips[0].z},  # type: ignore[arg-type]
        traversal="custom",
    )


def format_envelope_ascii(
    envelope: TissueEnvelope,
    *,
    x_box_um: tuple[float, float] = (20000.0, 130000.0),
    width: int = 44,
    row_stride: int = 1,
) -> str:
    """Render a compact ASCII map of the detected XY outline and Z span per Y row."""
    x_lo, x_hi = x_box_um
    span = max(x_hi - x_lo, 1.0)
    lines = [
        f"ROI outline (X=[{x_lo / 1e3:.0f}, {x_hi / 1e3:.0f}] mm, "
        f"tilt xz={envelope.z_tilt_slope_xz * 1e3:+.2f} um/mm, "
        f"yz={envelope.z_tilt_slope_yz * 1e3:+.2f} um/mm):"
    ]
    rows = list(zip(envelope.y_positions_um, envelope.x_bounds_um, envelope.z_bounds_um, strict=True))[::row_stride]
    for y, (xs, xe), (zs, ze) in rows:
        i0 = max(0, min(width - 1, int((xs - x_lo) / span * width)))
        i1 = max(i0 + 1, min(width, int(math.ceil((xe - x_lo) / span * width))))
        bar = "." * i0 + "#" * (i1 - i0) + "." * (width - i1)
        lines.append(
            f"  y={y / 1e3:5.1f}mm | x=[{xs / 1e3:5.1f},{xe / 1e3:5.1f}]mm "
            f"| z=[{zs / 1e3:4.1f},{ze / 1e3:4.1f}]mm | {bar}"
        )
    return "\n".join(lines)
