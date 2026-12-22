"""Standalone continuous 2D overview sweep (multi-camera, lasers held on, binned to pixel_um)."""

import asyncio
import contextlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorstore as ts

from vxl.devices.camera.base import TriggerMode
from vxl.instrument.scout import (
    LiveOverviewGrid,
    _capture_axis_motion,
    _decode_frame,
    _set_axis_motion,
)


@dataclass(frozen=True)
class OverviewConfig:
    """Parameters for a continuous laser-on 2D overview acquisition."""

    x_range_um: tuple[float, float]
    y_positions_um: tuple[float, ...]
    y_step_um: float
    z_um: float
    serpentine: bool = True
    speed_um_s: float = 10000.0
    acceleration_um_s2: float = 6000.0
    ramptime_ms: float = 50.0
    pixel_um: float = 10.0
    y_fov_um: float = 624.0


OverviewRowCallback = Callable[[int, int, float], None]


def _write_2d_overview_zarr(
    grid_2d: np.ndarray,
    *,
    target: Path,
    x_lo: float,
    y_lo: float,
    z_um: float,
    z_step: float,
    y_step_out: float,
    x_step_out: float,
) -> Path:
    """Write a 2D `(Y, X)` uint8 overview as a 4D `(1, 1, Y, X)` OME-Zarr v0.6 store."""
    if not target.name.endswith(".ome.zarr"):
        target = target.with_name(f"{target.name}.ome.zarr")
    grid = grid_2d[None, None, :, :]
    target.mkdir(parents=True, exist_ok=True)
    store = ts.open(
        {
            "driver": "zarr3",
            "kvstore": {"driver": "file", "path": str(target / "0")},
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
                                        "transformations": [
                                            {"type": "scale", "scale": [1.0, z_step, y_step_out, x_step_out]},
                                            {"type": "translation", "translation": [0.0, z_um, y_lo, x_lo]},
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        },
    }
    (target / "zarr.json").write_text(json.dumps(root_meta, indent=2), encoding="utf-8")
    return target


async def run_overview_pass(  # noqa: C901, PLR0915
    *,
    stage: Any,
    cameras: Mapping[str, Any],
    lasers: Sequence[Any],
    cfg: OverviewConfig,
    targets: Mapping[str, Path],
    on_row: OverviewRowCallback | None = None,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Path]:
    """Sweep `cfg.y_positions_um` with lasers held on and write one 2D overview OME-Zarr per channel."""
    if not cameras:
        raise ValueError("run_overview_pass requires at least one camera")
    if not cfg.y_positions_um:
        raise ValueError("run_overview_pass requires at least one Y row")

    lower_x = await stage.x.get_lower_limit() if hasattr(stage.x, "get_lower_limit") else -1e9
    upper_x = await stage.x.get_upper_limit() if hasattr(stage.x, "get_upper_limit") else 1e9
    x_lo = max(lower_x, min(cfg.x_range_um))
    x_hi = min(upper_x, max(cfg.x_range_um))
    y_range = (min(cfg.y_positions_um), max(cfg.y_positions_um))

    grids: dict[str, LiveOverviewGrid] = {
        ch_id: LiveOverviewGrid(
            x_range_um=(x_lo, x_hi),
            y_range_um=y_range,
            y_fov_um=cfg.y_fov_um,
            y_step_um=cfg.y_step_um,
            x_step_um=cfg.pixel_um,
            y_pixel_um=cfg.pixel_um,
        )
        for ch_id in cameras
    }

    active = False
    row_profiles: dict[str, list[tuple[float, np.ndarray]]] = {ch_id: [] for ch_id in cameras}
    unsubscribes: list[Callable[[], None]] = []

    def _make_handler(ch_id: str) -> Callable[[Any], Any]:
        async def _on_frame(frame: Any) -> None:
            if not active:
                return
            arr = _decode_frame(frame)
            prof = arr.astype(np.float32) if arr.ndim == 1 else np.max(arr, axis=0).astype(np.float32)
            row_profiles[ch_id].append((time.monotonic(), prof))

        return _on_frame

    prev_x = await _capture_axis_motion(stage.x)
    prev_y = await _capture_axis_motion(stage.y)
    prev_z = await _capture_axis_motion(stage.z)
    await _set_axis_motion(
        stage.x, speed=cfg.speed_um_s, acceleration=cfg.acceleration_um_s2, ramptime_ms=cfg.ramptime_ms
    )
    await _set_axis_motion(
        stage.y, speed=cfg.speed_um_s, acceleration=cfg.acceleration_um_s2, ramptime_ms=cfg.ramptime_ms
    )
    await _set_axis_motion(
        stage.z,
        speed=min(cfg.speed_um_s, 3000.0),
        acceleration=cfg.acceleration_um_s2,
        ramptime_ms=cfg.ramptime_ms,
    )

    for ch_id, cam in cameras.items():
        await cam.start_preview(TriggerMode.OFF)
        handler = _make_handler(ch_id)
        if hasattr(cam, "subscribe"):
            unsubscribes.append(cam.subscribe("preview", handler))
        elif hasattr(cam, "preview_frames"):
            unsubscribes.append(cam.preview_frames.subscribe(handler))

    for laser in lasers:
        if hasattr(laser, "enable_laser_output"):
            await laser.enable_laser_output()
        else:
            await laser.enable_output()

    async def _poll_x(stop_flag: asyncio.Event, enc_t: list[float], enc_x: list[float]) -> None:
        while not stop_flag.is_set():
            if hasattr(stage.x, "get_position"):
                with contextlib.suppress(Exception):
                    pos = float(await stage.x.get_position())
                    enc_t.append(time.monotonic())
                    enc_x.append(pos)
            await asyncio.sleep(0.015)

    try:
        await stage.z.move_abs(cfg.z_um, wait=True)
        total = len(cfg.y_positions_um)
        for idx, y_um in enumerate(cfg.y_positions_um, start=1):
            if cancel_event is not None and cancel_event.is_set():
                break
            cur_x = await stage.x.get_position() if hasattr(stage.x, "get_position") else x_lo
            if cfg.serpentine:
                start_x, end_x = (x_lo, x_hi) if abs(cur_x - x_lo) <= abs(cur_x - x_hi) else (x_hi, x_lo)
            else:
                start_x, end_x = x_lo, x_hi

            await asyncio.gather(stage.y.move_abs(y_um, wait=True), stage.x.move_abs(start_x, wait=True))
            for buf in row_profiles.values():
                buf.clear()

            enc_t = [time.monotonic()]
            enc_x = [start_x]
            stop_poll = asyncio.Event()
            poll_task = asyncio.create_task(_poll_x(stop_poll, enc_t, enc_x))
            active = True
            try:
                await stage.x.move_abs(end_x, wait=True)
            finally:
                active = False
                stop_poll.set()
                await poll_task
            enc_t.append(time.monotonic())
            enc_x.append(end_x)

            t0, t1 = enc_t[0], enc_t[-1]
            span_t = max(t1 - t0, 1e-6)
            use_enc = len(enc_t) >= 4 and (enc_t[-2] > enc_t[0])
            for ch_id, buf in row_profiles.items():
                grid = grids[ch_id]
                for tf, prof in buf:
                    x_um = (
                        float(np.interp(tf, enc_t, enc_x))
                        if use_enc
                        else start_x + max(0.0, min(1.0, (tf - t0) / span_t)) * (end_x - start_x)
                    )
                    if x_lo <= x_um <= x_hi:
                        grid.add_profile(x_um, y_um, prof)

            if on_row is not None:
                on_row(idx, total, y_um)
    finally:
        active = False
        for unsub in unsubscribes:
            unsub()
        await asyncio.gather(
            *(
                laser.disable_laser_output() if hasattr(laser, "disable_laser_output") else laser.disable_output()
                for laser in lasers
            ),
            return_exceptions=True,
        )
        await asyncio.gather(*(cam.stop_preview() for cam in cameras.values()), return_exceptions=True)
        await _set_axis_motion(
            stage.x, speed=prev_x.speed, acceleration=prev_x.acceleration, ramptime_ms=prev_x.ramptime_ms
        )
        await _set_axis_motion(
            stage.y, speed=prev_y.speed, acceleration=prev_y.acceleration, ramptime_ms=prev_y.ramptime_ms
        )
        await _set_axis_motion(
            stage.z, speed=prev_z.speed, acceleration=prev_z.acceleration, ramptime_ms=prev_z.ramptime_ms
        )

    written: dict[str, Path] = {}
    for ch_id, grid in grids.items():
        written[ch_id] = await asyncio.to_thread(
            _write_2d_overview_zarr,
            grid.to_uint8(),
            target=targets[ch_id],
            x_lo=x_lo,
            y_lo=y_range[0],
            z_um=cfg.z_um,
            z_step=cfg.y_fov_um,
            y_step_out=grid.ov_y_step,
            x_step_out=grid.x_step_um,
        )
    return written
