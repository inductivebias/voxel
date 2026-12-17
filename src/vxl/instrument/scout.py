"""Continuous no-Zarr scout runner that keeps laser and camera streaming across serpentine XY/Z sweeps."""

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vxl.devices.camera.base import TriggerMode
from vxl.instrument.roi_planner import (
    ScoutSample,
    TissueEnvelope,
    build_envelope,
    detect_tissue_samples,
    summarize_scout_frame,
)


@dataclass(frozen=True)
class ScoutConfig:
    """Parameters for a continuous serpentine scout sweep."""

    x_range_um: tuple[float, float] = (20000.0, 130000.0)
    y_range_um: tuple[float, float] = (20000.0, 82000.0)
    y_step_um: float = 3000.0
    z_positions_um: tuple[float, ...] = (16000.0, 16620.4)
    speed_um_s: float = 16667.0
    ramp_margin_um: float = 8000.0
    snr_threshold: float = 8.0
    min_delta: float = 5.0
    min_run_length: int = 3


async def run_continuous_scout(
    *,
    stage: Any,
    camera: Any,
    lasers: Sequence[Any],
    cfg: ScoutConfig,
) -> tuple[list[ScoutSample], TissueEnvelope]:
    """Sweep serpentine X rows at ``cfg.z_positions_um`` with laser and preview active continuously.

    Returns all ``ScoutSample``s collected and the resulting ``TissueEnvelope``.
    """
    x_lo, x_hi = cfg.x_range_um
    y_lo, y_hi = cfg.y_range_um
    n_y = int(np.floor((y_hi - y_lo) / cfg.y_step_um + 1e-9)) + 1
    y_rows = [y_lo + i * cfg.y_step_um for i in range(n_y)]

    # Clamp pass endpoints to stage limits so ramp_margin_um never exceeds travel range.
    lower_x = await stage.x.get_lower_limit()
    upper_x = await stage.x.get_upper_limit()
    pass_lo = max(lower_x, x_lo - cfg.ramp_margin_um)
    pass_hi = min(upper_x, x_hi + cfg.ramp_margin_um)

    samples: list[ScoutSample] = []
    active_row: dict[str, Any] | None = None
    row_frames: list[tuple[float, np.ndarray]] = []

    def _on_frame(frame: Any) -> None:
        if active_row is not None:
            data = getattr(frame, "data", frame)
            row_frames.append((time.monotonic(), np.asarray(data)))

    prev_speed = await stage.x.get_speed()
    await camera.start_preview(TriggerMode.OFF)
    unsubscribe = camera.preview_frames.subscribe(_on_frame) if hasattr(camera, "preview_frames") else None
    for laser in lasers:
        await laser.enable_output()

    try:
        # Move to starting corner before setting scout speed.
        await stage.z.move_abs(cfg.z_positions_um[0], wait=True)
        await stage.y.move_abs(y_rows[0], wait=True)
        await stage.x.move_abs(pass_lo, wait=True)
        await stage.x.set_speed(cfg.speed_um_s)

        strip_idx = 0
        for z_um in cfg.z_positions_um:
            await stage.z.move_abs(z_um, wait=True)
            for y_um in y_rows:
                await stage.y.move_abs(y_um, wait=True)
                forward = strip_idx % 2 == 0
                start_x, end_x = (pass_lo, pass_hi) if forward else (pass_hi, pass_lo)
                row_frames.clear()
                t0 = time.monotonic()
                active_row = {"y": y_um, "z": z_um}
                await stage.x.move_abs(end_x, wait=True)
                t1 = time.monotonic()
                active_row = None

                span_t = max(t1 - t0, 1e-6)
                for tf, arr in row_frames:
                    frac = max(0.0, min(1.0, (tf - t0) / span_t))
                    x_um = start_x + frac * (end_x - start_x)
                    if x_lo <= x_um <= x_hi:
                        samples.append(summarize_scout_frame(arr, x_um=x_um, y_um=y_um, z_um=z_um))
                strip_idx += 1
    finally:
        active_row = None
        if unsubscribe is not None:
            unsubscribe()
        await asyncio.gather(*(laser.disable_output() for laser in lasers), return_exceptions=True)
        await camera.stop_preview()
        if prev_speed is not None:
            await stage.x.set_speed(prev_speed)

    detected = detect_tissue_samples(
        samples,
        snr_threshold=cfg.snr_threshold,
        min_delta=cfg.min_delta,
        min_run_length=cfg.min_run_length,
    )
    envelope = build_envelope(
        detected,
        y_step_um=cfg.y_step_um,
        spacing_um=4.0,
        x_box_um=cfg.x_range_um,
        y_box_um=cfg.y_range_um,
    )
    return samples, envelope
