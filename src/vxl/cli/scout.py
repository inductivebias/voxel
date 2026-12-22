"""``vxl scout``: fast continuous no-Zarr scout sweep that builds a clipped ScanStrip ROI."""

import asyncio
import contextlib
import datetime
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from vxl_records import LineScan, SQLiteRecords

if TYPE_CHECKING:
    import numpy as np

from vxl.instrument import Instrument
from vxl.instrument.config import InstrumentState
from vxl.instrument.roi_planner import ScoutSample, detect_tissue_samples, format_envelope_ascii, plan_roi_task
from vxl.instrument.scout import ScoutConfig, run_continuous_scout, write_overview_omezarr
from vxl.system import StationConfig

_DEFAULT_STATION_HOME = Path.home() / ".voxel"


def _default_overview_path() -> Path:
    """Return a timestamped `.ome.zarr` path under the station store's `scouts/` directory."""
    station_yaml = _DEFAULT_STATION_HOME / "station.yaml"
    store_root = _DEFAULT_STATION_HOME / "store"
    if station_yaml.is_file():
        with contextlib.suppress(Exception):
            cfg = StationConfig.load()
            if cfg.store is not None:
                store_root = Path(cfg.store)
    stamp = datetime.datetime.now(tz=datetime.UTC).strftime("%Y%m%d-%H%M%S")
    return store_root / "scouts" / f"scout-{stamp}.ome.zarr"


def resolve_instrument_home(target: str) -> Path:
    """Resolve either a path to a ``.voxel`` directory or an instrument name under ``~/.voxel/instruments``."""
    candidate = Path(target).expanduser()
    if candidate.exists():
        return candidate.resolve()
    name = target if target.endswith(".voxel") else f"{target}.voxel"
    in_station = _DEFAULT_STATION_HOME / "instruments" / name
    if in_station.exists():
        return in_station.resolve()
    raise FileNotFoundError(f"Instrument not found: {target!r} (checked {candidate} and {in_station})")


async def _run_scout_async(
    home: Path,
    *,
    profile_id: str | None,
    cfg: ScoutConfig,
    save_plan: bool,
    task_id: str,
    spacing_um: float,
    dwell_time_ms: float,
    overview_out: Path | None,
    stdout: TextIO,
) -> int:
    records = SQLiteRecords(_DEFAULT_STATION_HOME / "records.sqlite3", resolve_root=lambda spec: Path(spec.path))
    inst = Instrument.from_path(home, records=records)
    await inst.open()
    try:
        state = inst.state.value
        chosen_profile = profile_id or next(iter(state.imaging.profiles))
        if chosen_profile not in state.imaging.profiles:
            raise ValueError(f"Unknown profile {chosen_profile!r}; available: {sorted(state.imaging.profiles)}")
        await inst.set_active_profile(chosen_profile)
        profile = state.imaging.profiles[chosen_profile]
        camera_id = next(iter(inst._hal.cameras))  # noqa: SLF001
        for ch_id in profile.channels:
            camera_id = state.imaging.channels[ch_id].detection
            break
        camera = inst._hal.cameras[camera_id]  # noqa: SLF001
        lasers = inst._profile_lasers(profile)  # noqa: SLF001
        for ch in lasers:
            await ch.prepare_laser(profile.lasers[ch.uid])

        stdout.write(
            f"Scouting {home.name} (profile={chosen_profile}, camera={camera_id}, "
            f"x={cfg.x_range_um}, y={cfg.y_range_um} step={cfg.y_step_um}, z={cfg.z_positions_um})...\n"
        )
        stdout.flush()
        t_start = time.monotonic()
        x_lo, x_hi = cfg.x_range_um
        x_span = max(x_hi - x_lo, 1.0)
        bar_w = 36

        def _on_row(idx: int, total: int, y_um: float, z_um: float, row_samples: list[ScoutSample]) -> None:
            elapsed = time.monotonic() - t_start
            mm, ss = divmod(int(elapsed), 60)
            hits = detect_tissue_samples(
                row_samples,
                snr_threshold=cfg.snr_threshold,
                min_delta=cfg.min_delta,
                min_run_length=cfg.min_run_length,
            )
            if hits:
                xs = min(s.x_um for s in hits)
                xe = max(s.x_um for s in hits)
                i0 = max(0, min(bar_w - 1, int((xs - x_lo) / x_span * bar_w)))
                i1 = max(i0 + 1, min(bar_w, math.ceil((xe - x_lo) / x_span * bar_w)))
                bar = "." * i0 + "#" * (i1 - i0) + "." * (bar_w - i1)
            else:
                bar = "." * bar_w
            stdout.write(f"  [{mm:02d}:{ss:02d}] {idx:2d}/{total} y={y_um / 1e3:4.1f} z={z_um / 1e3:4.1f} | {bar}\n")
            stdout.flush()

        strip_profiles: list[tuple[float, float, np.ndarray]] = []
        samples, envelope = await run_continuous_scout(
            stage=inst._hal.stage,  # noqa: SLF001
            camera=camera,
            lasers=lasers,
            cfg=cfg,
            on_row=_on_row,
            strip_profiles_out=strip_profiles,
        )
        stdout.write(f"Collected {len(samples)} samples.\n")
        if envelope is None:
            raise RuntimeError("No tissue envelope detected during scout sweep.")
        stdout.write(format_envelope_ascii(envelope, x_box_um=cfg.x_range_um) + "\n")

        target_overview = overview_out
        if target_overview is None:
            target_overview = _default_overview_path()
        elif target_overview.is_dir() and not target_overview.name.endswith(".ome.zarr"):
            stamp = datetime.datetime.now(tz=datetime.UTC).strftime("%Y%m%d-%H%M%S")
            target_overview = target_overview / f"scout-{stamp}.ome.zarr"
        out_zarr = write_overview_omezarr(samples, cfg=cfg, target=target_overview, strip_profiles=strip_profiles)
        stdout.write(f"Wrote Neuroglancer overview OME-Zarr: {out_zarr}\n")

        if save_plan:
            template = LineScan(
                start=cfg.x_range_um[0],
                end=cfg.x_range_um[1],
                spacing=spacing_um,
                dwell_time_ms=dwell_time_ms,
            )
            task = plan_roi_task(
                task_id=task_id,
                profile=chosen_profile,
                envelope=envelope,
                template_scan=template,
                y_pitch_um=cfg.y_fov_um * 0.9,
            )
            state_path = home / "state.json"
            updated = InstrumentState.model_validate(
                {**state.model_dump(mode="json"), "plan": [task.model_dump(mode="json")]}
            )
            state_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
            n_strips = len(task.scan.strips or ()) if task.scan is not None else 0
            stdout.write(f"Saved {n_strips} ScanStrips as task {task_id!r} in {state_path}\n")
        return 0
    finally:
        await inst.close()


def run_scout(
    instrument: str,
    *,
    profile_id: str | None = None,
    x_range: tuple[float, float] = (20000.0, 130000.0),
    y_range: tuple[float, float] = (20000.0, 82000.0),
    y_step: float = 4000.0,
    coarse_y_step: float = 6000.0,
    edge_band: float = 5000.0,
    adaptive: bool = False,
    z_positions: Sequence[float] = (16000.0, 16620.4),
    speed: float = 15000.0,
    acceleration: float = 10000.0,
    snr: float = 8.0,
    min_delta: float = 5.0,
    min_run: int = 3,
    save_plan: bool = True,
    task_id: str = "scout-roi",
    spacing: float = 4.0,
    dwell_ms: float = 2.5,
    overview_out: Path | None = None,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Execute ``vxl scout`` synchronously from the CLI."""
    try:
        home = resolve_instrument_home(instrument)
        cfg = ScoutConfig(
            x_range_um=x_range,
            y_range_um=y_range,
            y_step_um=y_step,
            coarse_y_step_um=coarse_y_step,
            edge_band_um=edge_band,
            adaptive=adaptive,
            z_positions_um=tuple(z_positions),
            speed_um_s=speed,
            acceleration_um_s2=acceleration,
            snr_threshold=snr,
            min_delta=min_delta,
            min_run_length=min_run,
        )
        return asyncio.run(
            _run_scout_async(
                home,
                profile_id=profile_id,
                cfg=cfg,
                save_plan=save_plan,
                task_id=task_id,
                spacing_um=spacing,
                dwell_time_ms=dwell_ms,
                overview_out=overview_out,
                stdout=stdout,
            )
        )
    except Exception as error:
        stderr.write(f"vxl scout failed: {error}\n")
        return 1
