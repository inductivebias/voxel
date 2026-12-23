"""Scout overview OME-Zarr discovery and 2D projection rendering for manual stage navigation."""

import datetime
import json
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import tensorstore as ts
from pydantic import BaseModel, Field

from vxl.instrument.roi_planner import TissueEnvelope

ZProjectionMode = Literal["mean", "max", "slice"]
_REGISTERED_SCOUT_PATHS: list[Path] = []
_SCOUT_PREVIEW_CACHE: OrderedDict[tuple[str, int, ZProjectionMode, int, int], np.ndarray] = OrderedDict()
_SCOUT_PREVIEW_CACHE_LOCK = threading.Lock()
_SCOUT_PREVIEW_CACHE_MAX = 4


class ScoutBounds(BaseModel):
    """Physical 2D bounds of a scout overview in stage micrometers."""

    x: float
    y: float
    width: float
    height: float


class ScoutRunInfo(BaseModel):
    """Metadata for a discovered scout overview OME-Zarr store."""

    id: str
    name: str
    path: str
    modified_at: str
    shape: list[int] = Field(min_length=4, max_length=4)
    scale: list[float] = Field(min_length=4, max_length=4)
    translation: list[float] = Field(min_length=4, max_length=4)
    bounds: ScoutBounds
    z_positions: list[float]
    dtype: str = "uint8"
    live: bool = False


def _extract_transforms(root_meta: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Extract 4D `[c, z, y, x]` scale and translation from OME-Zarr v0.6 root metadata."""
    scale = [1.0, 1.0, 1.0, 1.0]
    translation = [0.0, 0.0, 0.0, 0.0]
    ome = root_meta.get("attributes", {}).get("ome", {})
    multiscales = ome.get("multiscales", [])
    if not multiscales:
        return scale, translation
    datasets = multiscales[0].get("datasets", [])
    if not datasets:
        return scale, translation
    for top in datasets[0].get("coordinateTransformations", []):
        items = top.get("transformations", [top]) if top.get("type") == "sequence" else [top]
        for tx in items:
            if tx.get("type") == "scale" and isinstance(tx.get("scale"), list):
                scale = [float(v) for v in tx["scale"][:4]]
            elif tx.get("type") == "translation" and isinstance(tx.get("translation"), list):
                translation = [float(v) for v in tx["translation"][:4]]
    return scale, translation


def _read_scout_run(zarr_dir: Path, run_id: str) -> ScoutRunInfo | None:
    """Parse OME-Zarr metadata for a single scout overview directory, returning None if invalid."""
    root_json = zarr_dir / "zarr.json"
    arr_json = zarr_dir / "0" / "zarr.json"
    if not root_json.is_file() or not arr_json.is_file():
        return None
    try:
        root_meta = json.loads(root_json.read_text(encoding="utf-8"))
        arr_meta = json.loads(arr_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    shape = [int(v) for v in arr_meta.get("shape", [])]
    if len(shape) != 4:
        return None
    scale, translation = _extract_transforms(root_meta)
    _, n_z, n_y, n_x = shape
    _, z_step, y_step, x_step = scale
    _, z0, y0, x0 = translation
    scout_meta = root_meta.get("attributes", {}).get("voxel_scout", {})
    raw_zs = scout_meta.get("z_positions_um") if isinstance(scout_meta, dict) else None
    z_positions = (
        [float(v) for v in raw_zs]
        if isinstance(raw_zs, list) and len(raw_zs) > 0
        else [z0 + i * z_step for i in range(n_z)]
    )
    mtime = datetime.datetime.fromtimestamp(arr_json.stat().st_mtime, tz=datetime.UTC).isoformat()
    return ScoutRunInfo(
        id=run_id,
        name=zarr_dir.name.removesuffix(".ome.zarr"),
        path=str(zarr_dir),
        modified_at=mtime,
        shape=shape,
        scale=scale,
        translation=translation,
        bounds=ScoutBounds(
            x=x0,
            y=y0,
            width=float(n_x) * x_step,
            height=float(n_y) * y_step,
        ),
        z_positions=z_positions,
        dtype=str(arr_meta.get("data_type", "uint8")),
    )


def _read_live_scout_run(live_json: Path, run_id: str) -> ScoutRunInfo | None:
    """Parse metadata for an in-progress `.live.json` + `.live.npy` overview snapshot."""
    live_npy = live_json.with_name(live_json.name.removesuffix(".live.json") + ".live.npy")
    if not live_json.is_file() or not live_npy.is_file():
        return None
    try:
        meta = json.loads(live_json.read_text(encoding="utf-8"))
        shape = [int(v) for v in meta["shape"]]
        scale = [float(v) for v in meta["scale"]]
        translation = [float(v) for v in meta["translation"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if len(shape) != 4 or len(scale) != 4 or len(translation) != 4:
        return None
    _, _, n_y, n_x = shape
    _, _, y_step, x_step = scale
    _, _, y0, x0 = translation
    z_positions = [float(v) for v in meta.get("z_positions", [translation[1]])]
    mtime = datetime.datetime.fromtimestamp(live_json.stat().st_mtime, tz=datetime.UTC).isoformat()
    zarr_equiv = live_json.with_name(live_json.name.removesuffix(".live.json") + ".ome.zarr")
    return ScoutRunInfo(
        id=run_id,
        name=_scout_display_name(zarr_equiv),
        path=str(live_npy),
        modified_at=mtime,
        shape=shape,
        scale=scale,
        translation=translation,
        bounds=ScoutBounds(x=x0, y=y0, width=float(n_x) * x_step, height=float(n_y) * y_step),
        z_positions=z_positions,
        dtype=str(meta.get("dtype", "uint16")),
        live=True,
    )


def _candidate_live_jsons(roots: list[Path]) -> list[Path]:
    """Return deduplicated in-progress `.live.json` overview snapshot paths sorted newest-first."""
    seen: dict[Path, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in (
            "*/volumes/*/*/*.overview.live.json",
            "*/*/volumes/*/*/*.overview.live.json",
            "scout*.live.json",
            "scouts/*.live.json",
        ):
            for match in root.glob(pattern):
                if match.is_file():
                    seen.setdefault(match.resolve(), match)
    return sorted(seen.values(), key=lambda p: p.stat().st_mtime, reverse=True)


def _candidate_scout_dirs(roots: list[Path]) -> list[Path]:
    """Return deduplicated `.ome.zarr` scout overview paths sorted newest-first."""
    seen: dict[Path, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in (
            "scout*.ome.zarr",
            "scouts/*.ome.zarr",
            "*/volumes/*/*/*.overview.ome.zarr",
            "*/volumes/*/*/*.2d.ome.zarr",
            "*/*/volumes/*/*/*.overview.ome.zarr",
            "*/*/volumes/*/*/*.2d.ome.zarr",
        ):
            for match in root.glob(pattern):
                if match.is_dir():
                    resolved = match.resolve()
                    seen.setdefault(resolved, match)
    for extra in _REGISTERED_SCOUT_PATHS:
        if extra.is_dir():
            seen.setdefault(extra.resolve(), extra)
    return sorted(seen.values(), key=lambda p: p.stat().st_mtime, reverse=True)


def is_within_scout_roots(path: Path, roots: Sequence[Path]) -> bool:
    """Return True if ``path`` resolves inside one of ``roots``."""
    resolved = path.expanduser().resolve()
    return any(resolved.is_relative_to(r.expanduser().resolve()) for r in roots)


def register_scout_path(path: Path, *, roots: Sequence[Path] | None = None) -> ScoutRunInfo | None:
    """Register an explicit `.ome.zarr` path so it appears in Stage/Scout discovery."""
    resolved = path.expanduser().resolve()
    if roots is not None and not is_within_scout_roots(resolved, roots):
        raise PermissionError(f"Scout path is outside allowed station roots: {resolved}")
    info = _read_scout_run(resolved, f"custom__{resolved.name.removesuffix('.ome.zarr')}")
    if info is None:
        return None
    info.name = _scout_display_name(resolved)
    if resolved not in [p.resolve() for p in _REGISTERED_SCOUT_PATHS]:
        _REGISTERED_SCOUT_PATHS.append(resolved)
    return info


def _scout_display_name(zarr_dir: Path) -> str:
    stem = zarr_dir.name.removesuffix(".ome.zarr")
    # Include the run folder name for per-volume 2D/overview stores so runs stay distinct.
    if len(zarr_dir.parents) >= 4 and zarr_dir.parents[2].name == "volumes":
        return f"{zarr_dir.parents[3].name}/{stem}"
    return stem


def discover_scouts(roots: list[Path]) -> list[ScoutRunInfo]:
    """Discover all valid scout overview OME-Zarr stores and active live snapshots under ``roots``."""
    runs: list[ScoutRunInfo] = []
    seen_names: set[str] = set()
    used_ids: dict[str, int] = {}

    # Live snapshots appear first and shadow any matching final store until removed.
    for live_json in _candidate_live_jsons(roots):
        zarr_equiv = live_json.with_name(live_json.name.removesuffix(".live.json") + ".ome.zarr")
        raw_name = _scout_display_name(zarr_equiv)
        base_id = raw_name.replace("/", "__")
        count = used_ids.get(base_id, 0)
        used_ids[base_id] = count + 1
        run_id = base_id if count == 0 else f"{base_id}-{count + 1}"
        if (info := _read_live_scout_run(live_json, run_id)) is not None:
            info.name = raw_name
            seen_names.add(raw_name)
            runs.append(info)

    for zarr_dir in _candidate_scout_dirs(roots):
        raw_name = _scout_display_name(zarr_dir)
        if raw_name in seen_names:
            continue
        base_id = raw_name.replace("/", "__")
        count = used_ids.get(base_id, 0)
        used_ids[base_id] = count + 1
        run_id = base_id if count == 0 else f"{base_id}-{count + 1}"
        if (info := _read_scout_run(zarr_dir, run_id)) is not None:
            info.name = raw_name
            runs.append(info)
    return runs


def resolve_scout_run(roots: list[Path], run_id: str) -> ScoutRunInfo | None:
    """Resolve ``run_id`` to its ``ScoutRunInfo``, or None if not found."""
    for info in discover_scouts(roots):
        if info.id == run_id:
            return info
    return None


def find_scout_live_npy(roots: list[Path], run_id: str) -> Path | None:
    """Resolve an active live ``run_id`` to its `.live.npy` snapshot file, or None."""
    info = resolve_scout_run(roots, run_id)
    return Path(info.path) if info is not None and info.live else None


def find_scout_path(roots: list[Path], run_id: str) -> Path | None:
    """Resolve ``run_id`` to its OME-Zarr directory (or `.live.npy` for live runs), or None if not found."""
    info = resolve_scout_run(roots, run_id)
    return Path(info.path) if info is not None else None


class ScoutStats(BaseModel):
    """Intensity statistics for a Z-projected scout overview."""

    min: float
    max: float
    p1: float
    p99: float


def _project_scout(zarr_dir: Path, *, z_mode: ZProjectionMode = "mean", z_idx: int = 0) -> np.ndarray:
    """Load `(1, Z, Y, X)` scout array and project along Z to float32 `(Y, X)`."""
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": str(zarr_dir / "0")},
            "open": True,
        }
    ).result()
    data = np.asarray(store[...].read().result())
    if data.ndim != 4 or data.shape[0] < 1:
        raise ValueError(f"Expected 4D (C, Z, Y, X) scout array, got shape {data.shape}")
    vol = data[0]  # (Z, Y, X)

    if z_mode == "mean":
        return np.mean(vol, axis=0, dtype=np.float32)
    if z_mode == "max":
        return np.max(vol, axis=0).astype(np.float32)
    if z_mode == "slice":
        clamped = max(0, min(vol.shape[0] - 1, z_idx))
        return vol[clamped].astype(np.float32)
    raise ValueError(f"Unsupported z_mode: {z_mode!r}")


def compute_array_stats(proj: np.ndarray) -> ScoutStats:
    """Compute min/max and non-zero percentiles for auto-contrast from a 2D array."""
    nz = proj[proj > 0]
    sample = nz if nz.size > 0 else proj.ravel()
    return ScoutStats(
        min=float(np.min(sample)),
        max=float(np.max(sample)),
        p1=float(np.percentile(sample, 1.0)),
        p99=float(np.percentile(sample, 99.5)),
    )


def compute_scout_stats(
    zarr_dir: Path,
    *,
    z_mode: ZProjectionMode = "mean",
    z_idx: int = 0,
) -> ScoutStats:
    """Compute min/max and non-zero percentiles for auto-contrast."""
    proj = _project_scout(zarr_dir, z_mode=z_mode, z_idx=z_idx)
    return compute_array_stats(proj)


def _downsample_2d(arr: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = arr.shape
    if max_dim > 0 and max(h, w) > max_dim:
        scale_factor = max_dim / float(max(h, w))
        new_w = max(1, round(w * scale_factor))
        new_h = max(1, round(h * scale_factor))
        return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return arr


def load_scout_preview_2d(
    roots: list[Path],
    run_id: str,
    *,
    z_mode: ZProjectionMode = "mean",
    z_idx: int = 0,
    max_dim: int = 2048,
) -> np.ndarray | None:
    """Load a 2D preview projection from either an active `.live.npy` snapshot or cached Zarr overview."""
    info = resolve_scout_run(roots, run_id)
    if info is None:
        return None
    if info.live:
        return _downsample_2d(np.load(info.path), max_dim)
    return _load_scout_preview_cached(Path(info.path), z_mode=z_mode, z_idx=z_idx, max_dim=max_dim)


def render_array_png(
    proj: np.ndarray,
    *,
    max_dim: int = 2048,
    vmin: float = 0.0,
    vmax: float = 255.0,
) -> bytes:
    """Contrast-stretch a 2D float/uint8 array, downsample to ``max_dim``, and encode PNG."""
    lo = float(vmin)
    hi = float(vmax) if vmax > lo else lo + 1e-3
    scaled = np.clip((proj.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0) * 255.0
    img_u8 = _downsample_2d(scaled.astype(np.uint8), max_dim)
    ok, buf = cv2.imencode(".png", img_u8)
    if not ok:
        raise RuntimeError("Failed to encode scout projection PNG")
    return buf.tobytes()


def _load_scout_preview_cached(
    zarr_dir: Path,
    *,
    z_mode: ZProjectionMode = "mean",
    z_idx: int = 0,
    max_dim: int = 2048,
) -> np.ndarray:
    """Return a cached downsampled 2D float32 projection so slider drags skip 100+ MB Zarr reloads."""
    arr_meta = zarr_dir / "0" / "zarr.json"
    mtime_ns = arr_meta.stat().st_mtime_ns if arr_meta.is_file() else 0
    key = (str(zarr_dir.resolve()), mtime_ns, z_mode, z_idx, max_dim)
    with _SCOUT_PREVIEW_CACHE_LOCK:
        cached = _SCOUT_PREVIEW_CACHE.get(key)
        if cached is not None:
            _SCOUT_PREVIEW_CACHE.move_to_end(key)
            return cached
    proj = _downsample_2d(_project_scout(zarr_dir, z_mode=z_mode, z_idx=z_idx), max_dim)
    if max_dim > 0:
        with _SCOUT_PREVIEW_CACHE_LOCK:
            _SCOUT_PREVIEW_CACHE[key] = proj
            _SCOUT_PREVIEW_CACHE.move_to_end(key)
            while len(_SCOUT_PREVIEW_CACHE) > _SCOUT_PREVIEW_CACHE_MAX:
                _SCOUT_PREVIEW_CACHE.popitem(last=False)
    return proj


def render_scout_png(
    zarr_dir: Path,
    *,
    z_mode: ZProjectionMode = "mean",
    z_idx: int = 0,
    max_dim: int = 2048,
    vmin: float = 0.0,
    vmax: float = 255.0,
) -> bytes:
    """Project a `(1, Z, Y, X)` scout OME-Zarr to 2D, downsample to ``max_dim``, and encode PNG."""
    proj = _load_scout_preview_cached(zarr_dir, z_mode=z_mode, z_idx=z_idx, max_dim=max_dim)
    return render_array_png(proj, max_dim=0, vmin=vmin, vmax=vmax)


def compute_tissue_confidence(proj: np.ndarray) -> np.ndarray:
    """Estimate per-pixel normalized tissue confidence `[0.0, 1.0]` from a 2D projection."""
    proj_f = proj.astype(np.float32)
    nz = proj_f[proj_f > 0]
    if nz.size == 0:
        return np.zeros_like(proj_f, dtype=np.float32)
    bg = float(np.percentile(nz, 10.0))
    mad = float(np.median(np.abs(nz - float(np.median(nz))))) * 1.4826
    scale = max(8.0 * mad, 8.0)
    conf = np.clip((proj_f - bg) / scale, 0.0, 1.0)
    conf[proj_f <= 0] = 0.0
    return conf.astype(np.float32)


def render_array_heatmap_png(
    proj: np.ndarray,
    *,
    confidence: float = 0.35,
    max_dim: int = 2048,
) -> bytes:
    """Render an RGBA PNG tissue-confidence heatmap for pixels with confidence >= ``confidence``."""
    conf = _downsample_2d(compute_tissue_confidence(proj), max_dim)
    thr = float(np.clip(confidence, 0.0, 1.0))
    mask = conf >= thr
    # Colorize with VIRIDIS colormap (BGR -> BGRA for cv2.imencode), transparent below threshold.
    norm_u8 = np.clip(conf * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_VIRIDIS)
    alpha = np.where(mask, np.clip((0.35 + 0.55 * conf) * 255.0, 0, 230), 0).astype(np.uint8)
    bgra = np.dstack([bgr, alpha])

    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("Failed to encode scout heatmap PNG")
    return buf.tobytes()


def _apply_envelope_margins(
    y_positions: list[float],
    x_bounds: list[tuple[float, float]],
    z_bounds: list[tuple[float, float]],
    *,
    margin_x_um: float,
    margin_y_um: float,
    margin_z_um: float,
    y_step: float,
    z_tilt_slope_xz: float = 0.0,
    z_tilt_slope_yz: float = 0.0,
) -> TissueEnvelope:
    """Expand envelope X, Y, and Z bounds by safety margins while preserving Z tilt slopes."""
    mx = max(0.0, float(margin_x_um))
    my = max(0.0, float(margin_y_um))
    mz = max(0.0, float(margin_z_um))
    step = max(float(y_step), 100.0)

    ys = list(y_positions)
    xs = [(xl - mx, xr + mx) for xl, xr in x_bounds]
    zs = [(zl - mz, zr + mz) for zl, zr in z_bounds]

    if my > 0.0 and ys:
        n_pad = max(1, round(my / step))
        pre_ys = [ys[0] - k * step for k in range(n_pad, 0, -1)]
        post_ys = [ys[-1] + k * step for k in range(1, n_pad + 1)]
        ys = pre_ys + ys + post_ys
        xs = [xs[0]] * n_pad + xs + [xs[-1]] * n_pad
        zs = [zs[0]] * n_pad + zs + [zs[-1]] * n_pad

    return TissueEnvelope(
        y_positions_um=tuple(ys),
        x_bounds_um=tuple(xs),
        z_bounds_um=tuple(zs),
        z_tilt_slope_xz=z_tilt_slope_xz,
        z_tilt_slope_yz=z_tilt_slope_yz,
    )


def envelope_from_overview(
    zarr_dir: Path,
    *,
    confidence: float = 0.20,
    margin_x_um: float = 0.0,
    margin_y_um: float = 0.0,
    margin_z_um: float = 0.0,
    edits: list[dict[str, Any]] | None = None,
) -> TissueEnvelope:
    """Build a ``TissueEnvelope`` from a scout OME-Zarr with confidence, brush/erase edits, and XYZ margins."""
    info = _read_scout_run(zarr_dir, zarr_dir.name.removesuffix(".ome.zarr"))
    if info is None:
        raise ValueError(f"Invalid scout overview at {zarr_dir}")

    _, _, y_step, x_step = info.scale
    _, _, y0, x0 = info.translation
    z_min = float(min(info.z_positions)) if info.z_positions else 0.0
    z_max = float(max(info.z_positions)) if info.z_positions else 0.0

    # Load persisted 3D Z envelope & tilt slopes when available so UI re-planning preserves Z tilt.
    env_ys: list[float] = []
    env_z_lo: list[float] = []
    env_z_hi: list[float] = []
    slope_xz = 0.0
    slope_yz = 0.0
    try:
        root_meta = json.loads((zarr_dir / "zarr.json").read_text(encoding="utf-8"))
        scout_meta = root_meta.get("attributes", {}).get("voxel_scout", {})
        if isinstance(scout_meta, dict):
            raw_ey = scout_meta.get("envelope_y_um")
            raw_ez = scout_meta.get("envelope_z_bounds_um")
            if isinstance(raw_ey, list) and isinstance(raw_ez, list) and len(raw_ey) == len(raw_ez) and len(raw_ey) > 0:
                pairs = sorted(zip([float(v) for v in raw_ey], raw_ez, strict=True), key=lambda p: p[0])
                env_ys = [p[0] for p in pairs]
                env_z_lo = [float(p[1][0]) for p in pairs]
                env_z_hi = [float(p[1][1]) for p in pairs]
            slope_xz = float(scout_meta.get("z_tilt_slope_xz", 0.0))
            slope_yz = float(scout_meta.get("z_tilt_slope_yz", 0.0))
    except (OSError, ValueError, TypeError, IndexError):
        pass

    proj = _project_scout(zarr_dir, z_mode="max", z_idx=0)
    conf = compute_tissue_confidence(proj)
    mask_u8 = (conf >= float(np.clip(confidence, 0.0, 1.0))).astype(np.uint8)

    if edits:
        sx = max(float(x_step), 1.0)
        sy = max(float(y_step), 1.0)
        for ed in edits:
            ex = float(ed["x"])
            ey = float(ed["y"])
            er = float(ed["r"])
            mode = ed.get("mode", "add")
            cx = round((ex - x0) / float(x_step))
            cy = round((ey - y0) / float(y_step))
            rx = max(1, round(er / sx))
            ry = max(1, round(er / sy))
            val = 0 if mode == "erase" else 1
            cv2.ellipse(mask_u8, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, val, thickness=-1)

    mask = mask_u8 > 0
    y_positions: list[float] = []
    x_bounds: list[tuple[float, float]] = []
    z_bounds: list[tuple[float, float]] = []
    for iy in range(mask.shape[0]):
        xs = np.where(mask[iy])[0]
        if xs.size < 2:
            continue
        ry = y0 + iy * y_step
        y_positions.append(ry)
        x_bounds.append((x0 + float(xs[0]) * x_step, x0 + float(xs[-1] + 1) * x_step))
        if env_ys:
            z_bounds.append((float(np.interp(ry, env_ys, env_z_lo)), float(np.interp(ry, env_ys, env_z_hi))))
        else:
            z_bounds.append((z_min, z_max))

    if not y_positions:
        raise ValueError(f"No tissue pixels above confidence {confidence:.2f}")

    return _apply_envelope_margins(
        y_positions,
        x_bounds,
        z_bounds,
        margin_x_um=margin_x_um,
        margin_y_um=margin_y_um,
        margin_z_um=margin_z_um,
        y_step=y_step,
        z_tilt_slope_xz=slope_xz,
        z_tilt_slope_yz=slope_yz,
    )
