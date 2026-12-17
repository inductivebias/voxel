"""``vxl scout``: fast continuous no-Zarr scout sweep that builds a clipped ScanStrip ROI."""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from vxl_records import LineScan, VoxelRecords

from vxl.instrument import Instrument
from vxl.instrument.config import InstrumentState
from vxl.instrument.roi_planner import format_envelope_ascii, plan_roi_task
from vxl.instrument.scout import ScoutConfig, run_continuous_scout

_DEFAULT_STATION_HOME = Path.home() / ".voxel"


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
    stdout: TextIO,
) -> int:
    records = VoxelRecords(_DEFAULT_STATION_HOME / "records.sqlite3")
    inst = Instrument.load(home, records=records)
    await inst.open()
    try:
        state = inst.state
        chosen_profile = profile_id or next(iter(state.imaging.profiles))
        if chosen_profile not in state.imaging.profiles:
            raise ValueError(f"Unknown profile {chosen_profile!r}; available: {sorted(state.imaging.profiles)}")
        await inst.set_active_profile(chosen_profile)
        profile = state.imaging.profiles[chosen_profile]
        camera_id = next(iter(inst.hal.cameras))
        for ch_id in profile.channels:
            camera_id = state.imaging.channels[ch_id].detection
            break
        camera = inst.hal.cameras[camera_id]
        lasers = [inst.hal.lasers[lid] for lid in profile.lasers]

        stdout.write(
            f"Scouting {home.name} (profile={chosen_profile}, camera={camera_id}, "
            f"x={cfg.x_range_um}, y={cfg.y_range_um} step={cfg.y_step_um}, z={cfg.z_positions_um})...\n"
        )
        samples, envelope = await run_continuous_scout(stage=inst.hal.stage, camera=camera, lasers=lasers, cfg=cfg)
        stdout.write(f"Collected {len(samples)} samples.\n")
        stdout.write(format_envelope_ascii(envelope, x_box_um=cfg.x_range_um) + "\n")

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
            )
            state_path = home / "state.json"
            updated = InstrumentState.model_validate(
                {**state.model_dump(mode="json"), "plan": [task.model_dump(mode="json")]}
            )
            state_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
            stdout.write(f"Saved {len(task.scan.strips or ())} ScanStrips as task {task_id!r} in {state_path}\n")
        return 0
    finally:
        await inst.close()


def run_scout(
    instrument: str,
    *,
    profile_id: str | None = None,
    x_range: tuple[float, float] = (20000.0, 130000.0),
    y_range: tuple[float, float] = (20000.0, 82000.0),
    y_step: float = 3000.0,
    z_positions: Sequence[float] = (16000.0, 16620.4),
    speed: float = 16667.0,
    snr: float = 8.0,
    min_delta: float = 5.0,
    min_run: int = 3,
    save_plan: bool = True,
    task_id: str = "scout-roi",
    spacing: float = 4.0,
    dwell_ms: float = 2.5,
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
            z_positions_um=tuple(z_positions),
            speed_um_s=speed,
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
                stdout=stdout,
            )
        )
    except Exception as error:
        stderr.write(f"vxl scout failed: {error}\n")
        return 1
