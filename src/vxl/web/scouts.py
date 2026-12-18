"""Scout overview OME-Zarr discovery and 2D projection rendering for manual stage navigation."""

import datetime
import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import tensorstore as ts
from pydantic import BaseModel, Field

ZProjectionMode = Literal["mean", "max", "slice"]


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
        z_positions=[z0 + i * z_step for i in range(n_z)],
    )


def _candidate_scout_dirs(roots: list[Path]) -> list[Path]:
    """Return deduplicated `.ome.zarr` scout overview paths sorted newest-first."""
    seen: dict[Path, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in ("scout*.ome.zarr", "scouts/*.ome.zarr"):
            for match in root.glob(pattern):
                if match.is_dir():
                    resolved = match.resolve()
                    seen.setdefault(resolved, match)
    return sorted(seen.values(), key=lambda p: p.stat().st_mtime, reverse=True)


def discover_scouts(roots: list[Path]) -> list[ScoutRunInfo]:
    """Discover all valid scout overview OME-Zarr stores under ``roots``."""
    runs: list[ScoutRunInfo] = []
    used_ids: dict[str, int] = {}
    for zarr_dir in _candidate_scout_dirs(roots):
        base_id = zarr_dir.name.removesuffix(".ome.zarr")
        count = used_ids.get(base_id, 0)
        used_ids[base_id] = count + 1
        run_id = base_id if count == 0 else f"{base_id}-{count + 1}"
        if (info := _read_scout_run(zarr_dir, run_id)) is not None:
            runs.append(info)
    return runs


def find_scout_path(roots: list[Path], run_id: str) -> Path | None:
    """Resolve ``run_id`` to its OME-Zarr directory, or None if not found."""
    for info in discover_scouts(roots):
        if info.id == run_id:
            return Path(info.path)
    return None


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


def compute_scout_stats(
    zarr_dir: Path,
    *,
    z_mode: ZProjectionMode = "mean",
    z_idx: int = 0,
) -> ScoutStats:
    """Compute min/max and non-zero percentiles for auto-contrast."""
    proj = _project_scout(zarr_dir, z_mode=z_mode, z_idx=z_idx)
    nz = proj[proj > 0]
    sample = nz if nz.size > 0 else proj.ravel()
    return ScoutStats(
        min=float(np.min(sample)),
        max=float(np.max(sample)),
        p1=float(np.percentile(sample, 1.0)),
        p99=float(np.percentile(sample, 99.5)),
    )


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
    proj = _project_scout(zarr_dir, z_mode=z_mode, z_idx=z_idx)

    lo = float(vmin)
    hi = float(vmax) if vmax > lo else lo + 1e-3
    scaled = np.clip((proj - lo) / (hi - lo), 0.0, 1.0) * 255.0
    img_u8 = scaled.astype(np.uint8)

    h, w = img_u8.shape
    if max_dim > 0 and max(h, w) > max_dim:
        scale_factor = max_dim / float(max(h, w))
        new_w = max(1, int(round(w * scale_factor)))
        new_h = max(1, int(round(h * scale_factor)))
        img_u8 = cv2.resize(img_u8, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".png", img_u8)
    if not ok:
        raise RuntimeError("Failed to encode scout projection PNG")
    return buf.tobytes()
