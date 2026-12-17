"""Continuous no-Zarr scout runner that keeps laser and camera streaming across serpentine XY/Z sweeps."""

import asyncio
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorstore as ts

from vxl.devices.camera.base import TriggerMode
from vxl.instrument.roi_planner import (
    ScoutSample,
    TissueEnvelope,
    build_envelope,
    detect_tissue_samples,
    summarize_scout_frame,
)
from vxl.preview.protocol import PreviewFrame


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


RowCallback = Callable[[int, int, float, float, list[ScoutSample]], None]


async def _set_axis_speed(axis: Any, speed: float) -> None:
    if hasattr(axis, "props"):
        await axis.props.set(speed=speed)
    else:
        await axis.set_speed(speed)


def write_overview_omezarr(
    samples: Sequence[ScoutSample],
    *,
    cfg: ScoutConfig,
    target: Path,
    x_step_um: float = 200.0,
) -> Path:
    """Write a lightweight 3D `(Z, Y, X)` OME-Zarr v3 overview with stage-um physical coordinates."""
    if not target.name.endswith(".ome.zarr"):
        target = target.with_name(f"{target.name}.ome.zarr")
    x_lo, x_hi = cfg.x_range_um
    y_lo, y_hi = cfg.y_range_um
    n_z = len(cfg.z_positions_um)
    n_y = int(np.floor((y_hi - y_lo) / cfg.y_step_um + 1e-9)) + 1
    n_x = max(1, int(math.ceil((x_hi - x_lo) / x_step_um)))
    z_step = (
        abs(cfg.z_positions_um[1] - cfg.z_positions_um[0])
        if n_z > 1
        else 624.0
    )

    grid = np.zeros((1, n_z, n_y, n_x), dtype=np.uint8)
    z_map = {z: i for i, z in enumerate(cfg.z_positions_um)}
    for s in samples:
        iz = z_map.get(s.z_um)
        if iz is None:
            continue
        iy = round((s.y_um - y_lo) / cfg.y_step_um)
        ix = int((s.x_um - x_lo) / x_step_um)
        if 0 <= iy < n_y and 0 <= ix < n_x:
            val = int(max(0, min(255, round(s.p99))))
            if val > grid[0, iz, iy, ix]:
                grid[0, iz, iy, ix] = val

    target.mkdir(parents=True, exist_ok=True)
    arr_dir = target / "0"
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": str(arr_dir)},
            "metadata": {
                "shape": list(grid.shape),
                "data_type": "uint8",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(grid.shape)}},
                "dimension_names": ["c", "z", "y", "x"],
            },
            "create": True,
            "delete_existing": True,
        }
    ).result()
    store[...].write(grid).result()

    root_meta = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "ome": {
                "version": "0.6",
                "multiscales": [
                    {
                        "coordinateSystems": [
                            {
                                "name": "physical",
                                "axes": [
                                    {"name": "c", "type": "channel"},
                                    {"name": "z", "type": "space", "unit": "micrometer"},
                                    {"name": "y", "type": "space", "unit": "micrometer"},
                                    {"name": "x", "type": "space", "unit": "micrometer"},
                                ],
                            }
                        ],
                        "datasets": [
                            {
                                "path": "0",
                                "coordinateTransformations": [
                                    {
                                        "type": "sequence",
                                        "input": {"path": "0"},
                                        "output": {"name": "physical"},
                                        "name": "transformSequence",
                                        "transformations": [
                                            {"type": "scale", "scale": [1.0, z_step, cfg.y_step_um, x_step_um]},
                                            {
                                                "type": "translation",
                                                "translation": [0.0, cfg.z_positions_um[0], y_lo, x_lo],
                                            },
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        },
    }
    (target / "zarr.json").write_text(json.dumps(root_meta, indent=2), encoding="utf-8")
    return target


async def run_continuous_scout(
    *,
    stage: Any,
    camera: Any,
    lasers: Sequence[Any],
    cfg: ScoutConfig,
    on_row: RowCallback | None = None,
) -> tuple[list[ScoutSample], TissueEnvelope]:
    """Sweep serpentine X rows at ``cfg.z_positions_um`` with laser and preview active continuously.

    Returns all ``ScoutSample``s collected and the resulting ``TissueEnvelope``.
    """
    x_lo, x_hi = cfg.x_range_um
    y_lo, y_hi = cfg.y_range_um
    n_y = int(np.floor((y_hi - y_lo) / cfg.y_step_um + 1e-9)) + 1
    y_rows = [y_lo + i * cfg.y_step_um for i in range(n_y)]
    total_strips = len(cfg.z_positions_um) * len(y_rows)

    # Clamp pass endpoints to stage limits so ramp_margin_um never exceeds travel range.
    lower_x = await stage.x.get_lower_limit()
    upper_x = await stage.x.get_upper_limit()
    pass_lo = max(lower_x, x_lo - cfg.ramp_margin_um)
    pass_hi = min(upper_x, x_hi + cfg.ramp_margin_um)

    samples: list[ScoutSample] = []
    active_row: dict[str, Any] | None = None
    row_frames: list[tuple[float, np.ndarray]] = []

    async def _on_frame(frame: Any) -> None:
        if active_row is None:
            return
        if isinstance(frame, (bytes, bytearray, memoryview)):
            arr = PreviewFrame.from_packed(frame).decode()
        else:
            arr = np.asarray(getattr(frame, "data", frame))
        row_frames.append((time.monotonic(), arr))

    prev_speed = await stage.x.get_speed()
    await camera.start_preview(TriggerMode.OFF)
    if hasattr(camera, "subscribe"):
        unsubscribe = camera.subscribe("preview", _on_frame)
    elif hasattr(camera, "preview_frames"):
        unsubscribe = camera.preview_frames.subscribe(_on_frame)
    else:
        unsubscribe = None
    for laser in lasers:
        if hasattr(laser, "enable_laser_output"):
            await laser.enable_laser_output()
        else:
            await laser.enable_output()

    try:
        # Move to starting corner before setting scout speed.
        await stage.z.move_abs(cfg.z_positions_um[0], wait=True)
        await stage.y.move_abs(y_rows[0], wait=True)
        await stage.x.move_abs(pass_lo, wait=True)
        await _set_axis_speed(stage.x, cfg.speed_um_s)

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

                row_samples: list[ScoutSample] = []
                span_t = max(t1 - t0, 1e-6)
                for tf, arr in row_frames:
                    frac = max(0.0, min(1.0, (tf - t0) / span_t))
                    x_um = start_x + frac * (end_x - start_x)
                    if x_lo <= x_um <= x_hi:
                        row_samples.append(summarize_scout_frame(arr, x_um=x_um, y_um=y_um, z_um=z_um))
                samples.extend(row_samples)
                if on_row is not None:
                    on_row(strip_idx + 1, total_strips, y_um, z_um, row_samples)
                strip_idx += 1
    finally:
        active_row = None
        if unsubscribe is not None:
            unsubscribe()
        await asyncio.gather(
            *(
                laser.disable_laser_output() if hasattr(laser, "disable_laser_output") else laser.disable_output()
                for laser in lasers
            ),
            return_exceptions=True,
        )
        await camera.stop_preview()
        if prev_speed is not None:
            await _set_axis_speed(stage.x, prev_speed)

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
