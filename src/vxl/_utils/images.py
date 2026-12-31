"""Shared 2D image scaling, downsampling, PNG encoding, and additive overlay helpers."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


def downsample_2d(
    arr: np.ndarray,
    *,
    max_dim: int = 0,
    max_width: int = 0,
    nearest: bool = False,
) -> np.ndarray:
    """Downsample a 2D array (or mask) to fit within ``max_dim`` (longest side) or ``max_width``."""
    h, w = arr.shape[:2]
    if max_width > 0:
        if w <= max_width:
            return arr
        scale = max_width / float(w)
        dsize = (max_width, max(1, round(h * scale)))
    elif max_dim > 0 and max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        dsize = (max(1, round(w * scale)), max(1, round(h * scale)))
    else:
        return arr

    if arr.dtype == np.bool_:
        return cv2.resize(arr.astype(np.uint8), dsize, interpolation=cv2.INTER_NEAREST).astype(bool)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    if arr.dtype in (np.uint8, np.uint16, np.float32):
        return cv2.resize(arr, dsize, interpolation=interp)
    return cv2.resize(arr.astype(np.float32, copy=False), dsize, interpolation=interp)


def percentile_range(
    arrays: np.ndarray | Sequence[np.ndarray],
    *,
    low: float = 1.0,
    high: float = 99.8,
) -> tuple[float, float]:
    """Compute a robust ``(lo, hi)`` intensity range across one or more arrays with non-zero span."""
    items = [arrays] if isinstance(arrays, np.ndarray) else list(arrays)
    if not items:
        return (0.0, 1.0)
    flat = np.concatenate(
        [np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0).ravel() for a in items]
    )
    if flat.size == 0:
        return (0.0, 1.0)
    lo, hi = (float(v) for v in np.percentile(flat, (low, high)))
    if not (hi > lo + 1e-9):
        hi = lo + 1.0
    return (lo, hi)


def scale_to_unit(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Linearly map ``arr`` from ``[vmin, vmax]`` into float32 ``[0, 1]``."""
    clean = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(vmin)
    span = float(vmax) - lo
    if span <= 1e-9:
        span = 1.0
    return np.clip((clean - lo) / span, 0.0, 1.0).astype(np.float32, copy=False)


def scale_to_u8(
    arr: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    low_pct: float = 1.0,
    high_pct: float = 99.5,
    scale: float = 255.0,
    offset: float = 0.0,
) -> np.ndarray:
    """Scale a 2D array to ``uint8`` using explicit bounds or percentile auto-contrast."""
    clean = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    if vmin is None or vmax is None:
        lo_p, hi_p = percentile_range(clean, low=low_pct, high=high_pct)
        lo = lo_p if vmin is None else float(vmin)
        hi = hi_p if vmax is None else float(vmax)
    else:
        lo, hi = float(vmin), float(vmax)
    unit = scale_to_unit(clean, lo, hi)
    return (unit * scale + offset).astype(np.uint8)


def encode_png(image: np.ndarray) -> bytes:
    """Encode a 2D grayscale, BGR, or BGRA ``uint8`` image as PNG bytes."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Failed to encode PNG image")
    return buf.tobytes()


def png_data_uri(image: np.ndarray) -> str:
    """Encode an image as a base64 ``data:image/png`` URI for self-contained HTML reports."""
    return f"data:image/png;base64,{base64.b64encode(encode_png(image)).decode('ascii')}"


def overlay_rgb(
    images: Sequence[np.ndarray],
    colors: Sequence[tuple[float, float, float]],
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    low_pct: float = 1.0,
    high_pct: float = 99.8,
) -> np.ndarray:
    """Additively composite 2D images in RGB ``colors`` (0..1) on one shared scale without clipping."""
    if not images:
        raise ValueError("overlay_rgb requires at least one image")
    if vmin is None or vmax is None:
        lo_p, hi_p = percentile_range(images, low=low_pct, high=high_pct)
        lo = lo_p if vmin is None else float(vmin)
        hi = hi_p if vmax is None else float(vmax)
    else:
        lo, hi = float(vmin), float(vmax)
    rgb = np.zeros((*images[0].shape[:2], 3), dtype=np.float32)
    for idx, image in enumerate(images):
        r, g, b = colors[idx % len(colors)]
        norm = scale_to_unit(image, lo, hi)
        rgb[..., 0] += norm * r
        rgb[..., 1] += norm * g
        rgb[..., 2] += norm * b
    peak = float(rgb.max())
    if peak > 1.0:
        rgb /= peak
    return (rgb * 255.0).astype(np.uint8)
