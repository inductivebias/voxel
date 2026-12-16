import asyncio
import base64
import contextvars
import datetime as dt
import json
import logging
import math
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Unpack

import numpy as np
from ome_zarr_writer import WriterSettings
from rigup.activity import Activity, ActivityInfo
from rigup.device.handle import NotObservedError
from rigup.interface import action, create, failsafe, update
from vxlib.asyncio import gather_all, gather_in_order, spawn
from vxlib.imaging.writer import WriterProgress
from vxlib.issues import Issue, Level, Problems
from vxlib.reactivity import AsyncComputed, Cell, Computed, Derived, Readable
from vxlib.vector import Span

from vxl.devices.axes.continuous.base import AxisResolution, Pulses, Sweep
from vxl.devices.axes.discrete.handle import DiscreteAxisHandle
from vxl.devices.base import DeviceId
from vxl.devices.camera import AreaROI, CameraSensor
from vxl.devices.camera.base import CameraSizing, ImageSpec, TriggerMode
from vxl.devices.camera.handle import AreaCameraHandle
from vxl.devices.signals.generator.base import Cycle, GenerationCountDiscrepancy, InputEdges, OwnClock
from vxl.devices.signals.recording import PositionRecorderHandle, RecordedPass, RecorderArm
from vxl.errors import RejectedError, StaleError
from vxl.instrument.base import Instrument, InstrumentView, KeyedTopics
from vxl.instrument.config import Stage
from vxl.instrument.state import ProfileId, StageFollowRule, TaskId
from vxl.instrument.store import ABSENT
from vxl.optics import AxisPosition, SpecimenAxis
from vxl.records import Acquisition, Image, Operator, Records, Visit, VisitRecording
from vxl.settings import StoreSettings
from vxl.storage import StorageSpace, StorageSpec
from vxl.system import System

from .codes import SPIMIssueCode
from .config import SPIMConfig, SPIMProfile, TriggerChain
from .plan import (
    Footprint,
    FootprintId,
    PlannedTask,
    Planner,
    TaskPlans,
    Unplanned,
    Volume,
    resolve_camera_sampling_yz,
)
from .scanning import ContinuousAxisInfo, ContinuousScanParams, plan_continuous_pass
from .snr import (
    CameraSnrAnalysis,
    SnrReportResult,
    compute_camera_snr_diagnostics,
    read_snr_report_html,
    render_snr_html_report,
)
from .state import SPIMProfileFields, SPIMState, WriterFields
from .task import SPIMTask, SPIMTaskFields

if TYPE_CHECKING:
    from vxlib.lifecycle import Teardown

    from vxl.instrument.folder import InstrumentFolder

logger = logging.getLogger(__name__)

type SPIMInstrumentFolder = "InstrumentFolder[SPIMConfig, SPIMState]"


@dataclass(frozen=True)
class _Preview:
    """A running preview: its activity, and the devices it started."""

    activity: Activity
    cameras: tuple[DeviceId, ...]
    generators: tuple[DeviceId, ...]


type DeviceIds = Sequence[DeviceId]

type Cameras = Mapping[DeviceId, AreaCameraHandle]

type SpaceTarget = tuple[StorageSpec, Mapping[DeviceId, list[ImageSpec]], WriterSettings]
"""What the space check needs: the storage with its store's address, each camera's images, and the writer settings."""

type Sizings = tuple[SpaceTarget | None, Mapping[DeviceId, CameraSizing]]
"""The space target that the space check last worked out, and what writing it takes on each camera."""

_STOP_WAIT_S = 30.0
"""How long a stop waits for the acquisition's cleanup before it goes on without it."""

_GENERATOR_SLACK_S = 5.0
"""How much longer than its cycles a counted generator run may take."""

_SWEEP_SLACK_S = 60.0
"""How much longer than twice its travel time a sweep may take before the run gives up on it."""


class AcquisitionInfo(ActivityInfo, frozen=True):
    """A running acquisition, as a screen sees it: the visit that runs, of how many, and whether it is stopping. Frame
    counts are in its record."""

    kind: str = "acquisition"
    acquisition_id: uuid.UUID
    visit: int = 0
    visits: int
    stopping: bool = False
    paused: bool = False
    pause_requested: bool = False
    paused_duration_s: float = 0.0
    continue_on_error: bool = False


def _complete_trigger_loopbacks(recorded: RecordedPass, cameras: set[str], frames: int) -> bool:
    """Require full FIRE records and complete LOW/HIGH/LOW electrical loopbacks.

    The recorder's configured clock lines are the camera-trigger loopbacks. Truncated,
    missing, initially HIGH, or unfinished pulse records cannot reconcile an AO count.
    """
    readback = recorded.readback
    lines = readback.get("clock_lines", [])
    events = readback.get("digital_events", {})
    if (
        recorded.errors
        or readback.get("digital_events_truncated")
        or not cameras
        or not cameras <= set(recorded.frames)
        or any(len(recorded.frames[camera]) != frames for camera in cameras)
        or any(readback.get("marker_counts", {}).get(camera) != frames for camera in cameras)
        or len(lines) < len(cameras)
        or len(set(lines)) != len(lines)
        or set(events) != set(lines)
    ):
        return False
    matching_lines = 0
    for line in lines:
        pulses = events[line]
        if len(pulses) != 2 * frames + 1 or not pulses[0].get("initial") or pulses[0].get("level") != 0:
            continue
        previous_sample = pulses[0].get("sample", -1)
        complete = True
        for index, event in enumerate(pulses[1:], 1):
            sample = event.get("sample", -1)
            if (
                event.get("initial")
                or "level" not in event
                or event["level"] != (index % 2)
                or sample <= previous_sample
            ):
                complete = False
                break
            previous_sample = sample
        if complete:
            matching_lines += 1
    return matching_lines >= len(cameras)


def _reconcile_generation_count(
    recorded: RecordedPass, count: GenerationCountDiscrepancy, cameras: set[str], waveforms: set[str], frames: int
) -> RecordedPass:
    """Downgrade a small AO readback shortfall (NI FIFO lag) to a warning when independent records verify capture."""
    del waveforms  # wire names (e.g. 'camera_1_trigger') need not match camera device IDs ('camera_1')
    shortfall = count.expected - count.generated
    max_lag = max(16 * count.samples_per_cycle, 128)
    verified = (
        0 < shortfall <= max_lag
        and shortfall % count.samples_per_cycle == 0
        and count.expected == frames * count.samples_per_cycle
        and _complete_trigger_loopbacks(recorded, cameras, frames)
    )
    message = count.message
    if verified:
        message += "; complete camera capture and electrical TTL/FIRE records verified; retained as a warning"
        return recorded.model_copy(
            update={"warnings": [*recorded.warnings, message], "violations": [*recorded.violations, message]}
        )
    return recorded.model_copy(
        update={"violations": [*recorded.violations, message + "; independent capture verification failed"]}
    )


@dataclass
class _DarkfieldTracker:
    """Tracks before/after dark-frame state for one ``(task, profile)`` group, excluding operator pauses."""

    first_volume_index: int
    frames: int
    before_acquired_at: str
    threshold_s: float
    scan_started_mono: float = field(default_factory=time.monotonic)
    paused_at_start_s: float = 0.0
    after_acquired_at: str | None = None
    task_scan_duration_s: float | None = None
    completed_volumes: list[int] = field(default_factory=list)

    def elapsed_active_s(self, total_paused_s: float) -> float:
        return max(0.0, (time.monotonic() - self.scan_started_mono) - (total_paused_s - self.paused_at_start_s))

    def _paths(self, volume_index: int, profile_id: str, channel_id: str, tag: str) -> tuple[str, str]:
        vol_dir = f"{self.first_volume_index:06d}"
        acq = f"{vol_dir}/{profile_id}/{channel_id}/dark/{tag}.ome.zarr"
        rel = (
            f"dark/{tag}.ome.zarr"
            if volume_index == self.first_volume_index
            else f"../../../{vol_dir}/{profile_id}/{channel_id}/dark/{tag}.ome.zarr"
        )
        return rel, acq

    def _base_meta(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "frames": self.frames,
            "lasers_off": True,
            "post_scan_threshold_s": self.threshold_s,
            "task_scan_duration_s": self.task_scan_duration_s,
            "before_acquired_at": self.before_acquired_at,
            "after_acquired_at": self.after_acquired_at,
        }

    def channel_meta(self, volume_index: int, profile_id: str, channel_id: str) -> dict[str, Any]:
        rel_before, acq_before = self._paths(volume_index, profile_id, channel_id, "before")
        rel_after, acq_after = (
            self._paths(volume_index, profile_id, channel_id, "after")
            if self.after_acquired_at is not None
            else (None, None)
        )
        return {
            **self._base_meta(),
            "before": rel_before,
            "after": rel_after,
            "acquisition_before": acq_before,
            "acquisition_after": acq_after,
        }

    def volume_meta(self, volume_index: int, profile_id: str, channel_ids: Sequence[str]) -> dict[str, Any]:
        return {
            **self._base_meta(),
            "channels": {ch_id: self.channel_meta(volume_index, profile_id, ch_id) for ch_id in channel_ids},
        }


def _write_json(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{json.dumps(payload, indent=2, default=str)}\n", encoding="utf-8")


def _pad_cycle_for_rate(cycle: Cycle, rate_hz: float | None) -> Cycle:
    """Zero-pad ``cycle`` to match ``rate_hz`` when running on ``OwnClock`` (darkfield / preview)."""
    if rate_hz is None or rate_hz <= 0:
        return cycle
    target_samples = round(float(cycle.sample_rate) / rate_hz)
    if target_samples <= cycle.samples:
        return cycle
    pad = target_samples - cycle.samples
    padded = {pin: [*samples, *([0.0] * pad)] for pin, samples in cycle.volts.items()}
    return cycle.model_copy(update={"volts": padded})


@dataclass(frozen=True)
class _Acquisition:
    """A running acquisition: its activity, and the task that runs it."""

    activity: Activity
    task: asyncio.Task[None]


class SPIMView(InstrumentView[SPIMConfig, SPIMState]):
    """A SPIM instrument as a screen sees it: also the channels that a preview of the active profile shows, by camera,
    whether or not a preview runs, and the plan before a run.

    ``planned_tasks`` gives each task's plan, or why it has none, and ``footprints`` the footprints that they name.
    ``plan_fingerprint`` is what Start compares with the plan that a person saw; it is ``None`` while a task has no
    plan. ``new_task_tile_um`` is the area on each tiled axis that 1 capture of the active profile surely covers, with
    the devices where they are now, around the stage position; ``None`` while it cannot be worked out.
    ``storage_space`` is what the plan needs on each disk of the storage, and its free space, as last worked out."""

    preview_channels: tuple[DeviceId, ...]
    footprints: Annotated[dict[FootprintId, Footprint], KeyedTopics()]
    planned_tasks: Annotated[dict[TaskId, PlannedTask | Unplanned], KeyedTopics()]
    plan_fingerprint: str | None
    new_task_tile_um: dict[SpecimenAxis, tuple[float, float]] | None
    storage_space: tuple[StorageSpace, ...]


class Microscope(Instrument[SPIMConfig, SPIMState, SPIMView]):
    """A SPIM instrument.

    A preview shows the live image of some channels of the active profile, as each profile last chose them, or its
    first channel, lit by the lasers of those channels. Each generator runs on its own clock and the stage stands
    still, so it works the same on every rig. It holds the active profile, the devices it uses and every device on a
    path that the lasers' light can take, but not the stage: a change to one of them restarts it, and the stage moves
    freely under it. The choices last while the instrument runs."""

    def __init__(
        self,
        folder: SPIMInstrumentFolder,
        *,
        records: Records,
        system: System,
        stores: Readable[Mapping[str, StoreSettings]] | None = None,
    ) -> None:
        super().__init__(folder, records=records, system=system, stores=stores)
        self._preview_choices: dict[ProfileId, frozenset[DeviceId]] = {}
        self._preview_channels = Cell[tuple[DeviceId, ...]](self._preview_choice(self._active_profile.value))
        self._preview: _Preview | None = None
        self._acquisition: _Acquisition | None = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._paused_duration_s: float = 0.0
        self._plan = Computed[TaskPlans](self._store, fn=self._work_out_plan)
        self._new_task_tile = Computed[dict[SpecimenAxis, tuple[float, float]] | None](
            self._store, self._active_profile, fn=self._work_out_new_task_tile
        )
        self._space_target = Computed[SpaceTarget | None](
            self._store, self._plan, self._stores, fn=self._work_out_space_target
        )
        self._sizings = AsyncComputed[Sizings](self._space_target, initial=(None, {}), fn=self._work_out_sizings)
        self._device_unsubs: list[Teardown] = []

    def _is_jog_blocked(self) -> bool:
        return self._acquisition is not None

    async def open(self) -> None:
        """Open the instrument, then work out the plan again each time a camera reports its sensor or a stage axis its
        resolution, and the new task's tile also each time a device with named positions moves."""
        await super().open()
        sensors = [camera.sensor for camera in self._hal.area_cameras.values()]
        resolutions = [axis.resolution for axis in self._hal.stage.values()]
        axes = [axis.state for axis in self._discrete_axes().values()]
        self._device_unsubs = [
            *(fact.subscribe(lambda _: self._plan.refresh()) for fact in (*sensors, *resolutions)),
            *(trigger.subscribe(lambda _: self._new_task_tile.refresh()) for trigger in (*sensors, *axes)),
        ]
        await self._plan.refresh()
        await self._new_task_tile.refresh()
        spawn(self._sizings.refresh(), name="space check", log=logger)

    async def close(self) -> None:
        for unsub in self._device_unsubs:
            unsub()
        self._device_unsubs = []
        self._sizings.close()
        await super().close()

    @action(on="preview", verb="start")
    async def start_preview(self) -> None:
        """Start a preview of the active profile's chosen channels. Do nothing when a preview runs."""
        async with self._scheduler.run("starting preview", requires=()):
            if self._preview is None:
                await self._begin_preview()

    @failsafe(on="preview", verb="stop")
    async def stop_preview(self) -> None:
        """Stop the preview. Do nothing when none runs."""
        async with self._scheduler.run("stopping preview", requires=()):
            await self._end_preview()

    @action(on="acquisition", verb="start")
    async def start_acquisition(
        self,
        operator: Operator,
        name: str | None = None,
        plan_fingerprint: str | None = None,
        continue_on_error: bool | None = None,
    ) -> uuid.UUID:
        """Start the current plan into the chosen storage and return the acquisition ID once its record exists.

        ``operator`` is who starts it. The acquisition runs in the background. Pass the ``plan_fingerprint`` of the
        plan you checked, to reject a start if that plan has changed. The run folder template can include the
        optional ``name``.

        Start runs the storage checks again, so that each camera of the plan can write to the storage and each disk
        has the space. Then it checks the alerts, stage travel (including sweep run-up), folder names and writer
        memory. An existing run folder also blocks Start. The acquisition holds all instrument devices and the saved
        state until it ends.
        """
        async with self._scheduler.run("starting acquisition", requires=()):
            if self._acquisition is not None:
                raise RejectedError("An acquisition is already running")
            await self._jog.stop()
            state, plan = self._store.value, self._plan.value
            if not state.plan:
                raise RejectedError("The plan has no tasks")
            storage = self._with_store_address(state.storage)
            await asyncio.gather(self._write_failures.refresh(), self._sizings.refresh())
            started = dt.datetime.now().astimezone()
            run_folder, task_folders, folder_problems = self._folders(name, started)
            problems = self._start_errors()
            problems += folder_problems
            cameras = self._hal.area_cameras
            used = sorted({camera for volume in plan.volumes for camera in volume.transforms})
            found = await gather_all(*(cameras[c].folder_exists(storage, run_folder) for c in used), message="storage")
            if any(found):
                problems.add(SPIMIssueCode.ACQUISITION_FOLDER_EXISTS, f"The run folder {run_folder} already exists.")
            problems += await self._frame_rate_problems(state, plan.volumes, cameras)
            limits: dict[SpecimenAxis, Span] = {axis: await self._hal.stage[axis].get_limits() for axis in Stage.axes()}
            speeds = {volume.scan.speed for volume in plan.volumes if volume.scan.speed is not None}
            scan_axis = self._hal.stage[self._config.scan.axis]
            run_ups = {speed: await scan_axis.run_up(speed) for speed in speeds}
            shown = {(found.code, found.loc, found.msg) for found in problems}
            problems += Problems(
                found
                for found in self._travel_problems(plan, limits, run_ups)
                if (found.code, found.loc, found.msg) not in shown
            )
            _, sizings = self._sizings.value
            problems += self._memory_problems(sizings, plan.volumes)
            if problems:
                raise RejectedError(str(problems), problems)
            volumes = plan.volumes
            if plan_fingerprint is not None and plan_fingerprint != plan.fingerprint:
                raise StaleError("The plan changed since it was shown; look at it again")
            effective_continue = (
                state.continue_on_error_next if continue_on_error is None else bool(continue_on_error)
            )
            if state.continue_on_error_next:
                await self._store.update({("continue_on_error_next",): False})
            await self._end_preview()
            if self._config.scan.motion == "sweep":
                if short := sorted({v.task for v in volumes if v.scan.speed is None or v.scan.count < 2}):
                    raise RejectedError(f"A sweep needs a speed and at least 2 frames; {', '.join(short)} has fewer")
                for profile_id in {v.profile for v in volumes}:
                    self._pulse_pin(state.profiles[profile_id].trigger_chain(self._config))
            visits = [  # 1 image for each camera of each channel of the visit's profile
                Visit(
                    task=volume.task,
                    profile=volume.profile,
                    folder=task_folders[volume.task],
                    channels={
                        channel: {camera: Image(transform=volume.transforms[camera]) for camera in channel_cameras}
                        for channel, channel_cameras in state.profiles[volume.profile].channels.items()
                    },
                )
                for volume in volumes
            ]
            acquisition = Acquisition(
                id=uuid.uuid4(),
                operator=operator,
                host=self._system.hostname(),
                created_at=started.astimezone(dt.UTC),
                name=name,
                storage=storage,
                folder=run_folder,
                instrument_config=self._config.model_dump(mode="json"),
                instrument_state=state.model_dump(mode="json"),
                visits=visits,
            )
            requires = {self._store, self._active_profile, self._power_mode, *self._config.all_devices}
            self._resume_event.set()
            self._paused_duration_s = 0.0
            info = AcquisitionInfo(
                acquisition_id=acquisition.id,
                visits=len(volumes),
                continue_on_error=effective_continue,
            )
            activity = await self._scheduler.start(info, requires, stop=self.stop_acquisition)
            recorded = asyncio.get_running_loop().create_future()
            # A fresh context: the run must not inherit this operation's mark, or its own commands would skip the lock.
            task = asyncio.create_task(
                self._acquire(
                    acquisition,
                    volumes,
                    activity,
                    recorded,
                    continue_on_error=effective_continue,
                ),
                context=contextvars.Context(),
            )
            self._acquisition = _Acquisition(activity, task)
        await recorded
        return acquisition.id

    async def _frame_rate_problems(
        self, state: SPIMState, volumes: Sequence[Volume], cameras: Cameras
    ) -> Problems:
        """Validate explicit ``target_frame_rate_hz`` on profiles against camera ``acquisition_rate_limit_hz``."""
        problems = Problems()
        for profile_id in sorted({v.profile for v in volumes}):
            profile = state.profiles[profile_id]
            if profile.target_frame_rate_hz is None:
                continue
            target_hz = float(profile.target_frame_rate_hz)
            for camera_id in sorted(profile.lights()):
                handle = cameras.get(camera_id)
                if handle is None:
                    continue
                limit_hz = await handle.acquisition_rate_limit_hz.get()
                if limit_hz is not None and math.isfinite(limit_hz) and limit_hz > 0 and target_hz > limit_hz:
                    msg = (
                        f"Profile '{profile_id}' target_frame_rate_hz ({target_hz:g} Hz) exceeds camera "
                        f"'{camera_id}' acquisition_rate_limit_hz ({limit_hz:g} Hz)"
                    )
                    problems.add(SPIMIssueCode.PROFILE_FRAME_RATE_EXCEEDED, msg, "profiles", profile_id)
        return problems

    @action(on="acquisition", verb="pause")
    async def pause_acquisition(self) -> None:
        """Pause the running acquisition after the current visit finishes."""
        if (running := self._acquisition) is None or running.task.done():
            raise RejectedError("No acquisition is running")
        info = running.activity.info
        if not isinstance(info, AcquisitionInfo) or info.stopping or info.paused:
            raise RejectedError("Acquisition cannot be paused in its current state")
        self._resume_event.clear()
        await running.activity.update(info.model_copy(update={"pause_requested": True}))

    @action(on="acquisition", verb="resume")
    async def resume_acquisition(self) -> None:
        """Resume a paused acquisition or cancel a pending pause request."""
        if (running := self._acquisition) is None or running.task.done():
            raise RejectedError("No acquisition is running")
        info = running.activity.info
        if not isinstance(info, AcquisitionInfo) or info.stopping or (not info.paused and not info.pause_requested):
            raise RejectedError("Acquisition is not paused")
        self._resume_event.set()
        await running.activity.update(info.model_copy(update={"pause_requested": False}))

    @action(on="acquisition", verb="set_continue_on_error_next")
    async def set_continue_on_error_next(self, enabled: bool) -> None:
        """Set whether the next acquisition continues past per-visit errors."""
        async with self._scheduler.run("setting continue_on_error_next", requires={self._store}):
            await self._store.update({("continue_on_error_next",): bool(enabled)})

    @action(on="acquisition", verb="update_darkfield")
    async def update_darkfield(
        self,
        darkfield_frames: int | None = None,
        darkfield_post_scan_threshold_s: float | None = None,
    ) -> None:
        """Update darkfield frame count and/or post-scan duration threshold."""
        updates: dict[tuple[str, ...], Any] = {}
        if darkfield_frames is not None:
            updates[("darkfield_frames",)] = int(darkfield_frames)
        if darkfield_post_scan_threshold_s is not None:
            updates[("darkfield_post_scan_threshold_s",)] = float(darkfield_post_scan_threshold_s)
        if not updates:
            return
        async with self._state_edit("Update darkfield settings") as edit:
            await edit.record(updates)

    @failsafe(on="acquisition", verb="stop")
    async def stop_acquisition(self) -> None:
        """Cancel the running acquisition and wait at most ``_STOP_WAIT_S`` for its cleanup. Do nothing when none runs.
        It is also the activity's stop, which ``stop`` calls without waiting for the running command, so it never goes
        through the scheduler."""
        if (running := self._acquisition) is None or running.task.done():
            return
        info = running.activity.info
        if isinstance(info, AcquisitionInfo):
            await running.activity.update(info.model_copy(update={"stopping": True, "pause_requested": False}))
        self._resume_event.set()
        running.task.cancel()
        _, pending = await asyncio.wait({running.task}, timeout=_STOP_WAIT_S)
        if pending:
            logger.error("Acquisition %s did not end within %.0f s of the stop", info, _STOP_WAIT_S)

    @action(on="preview", verb="set_channels")
    async def set_preview_channels(self, channels: list[DeviceId]) -> None:
        """Choose the channels, by camera, that a preview of the active profile shows. A running preview restarts
        with them when they differ."""
        async with self._scheduler.run(f"setting preview channels to {', '.join(channels)}", requires=()):
            profile_id = self._active_profile.value
            known = self._store.value.profiles[profile_id].lights()
            if not channels:
                raise RejectedError("A preview needs at least 1 channel")
            if unknown := sorted(set(channels) - set(known)):
                raise RejectedError(f"Profile '{profile_id}' has no channel {', '.join(unknown)}")
            self._preview_choices[profile_id] = frozenset(channels)
            if self._preview_choice(profile_id) == self._preview_channels.value:
                return
            running = self._preview is not None
            await self._end_preview()
            await self._preview_channels.set(self._preview_choice(profile_id))
            if running:
                await self._begin_preview()

    @action(on="cameras", key="camera", verb="set_region")
    async def set_camera_region(self, camera: DeviceId, region: AreaROI | None) -> AreaROI:
        """Set a camera's region, or its full frame when ``region`` is ``None``, and give back the region the camera
        applied after snapping it to its grid. When the camera is a channel of the active profile, save that region
        as its ``fov`` there, or drop its ``fov`` for the full frame. A save cannot be undone."""
        async with self._scheduler.run(f"setting {camera} region", requires={camera, self._store}):
            handle = self._hal.area_camera(camera)
            applied = await (handle.reset_roi() if region is None else handle.update_roi(region))
            active = self._active_profile.value
            if camera in self._store.value.profiles[active].lights():
                await self._store.update({("profiles", active, "fov", camera): ABSENT if region is None else applied})
            return applied

    @update("writer")
    async def update_writer_settings(self, **fields: Unpack[WriterFields]) -> None:
        """Change fields of the writer settings."""
        async with self._state_edit("Update writer settings") as edit:
            if unknown := sorted(fields.keys() - WriterFields.__annotations__.keys()):
                raise RejectedError(f"An edit cannot change {unknown} of the writer settings")
            await edit.record({("writer", name): value for name, value in fields.items()})

    @update("profiles", key="profile_id")
    async def update_profile(self, profile_id: ProfileId, **fields: Unpack[SPIMProfileFields]) -> None:
        """Change the spacing, label or notes of a profile, as 1 edit."""
        await self._update_profile(profile_id, fields, SPIMProfileFields)

    @create("plan")
    async def add_task(self, task: SPIMTask) -> None:
        """Add a task at the end of the plan."""
        await self._add_task(task)

    @update("plan", key="task_id")
    async def update_task(
        self, task_id: TaskId, *, edit_id: str | None = None, **fields: Unpack[SPIMTaskFields]
    ) -> None:
        """Change fields of a task. It keeps its place in the plan."""
        await self._update_task(task_id, fields, SPIMTaskFields, edit_id=edit_id)

    @action(on="plan", key="task_id", verb="update_metadata")
    async def update_task_metadata(self, task_id: TaskId, fields: dict[str, Any]) -> None:
        """Change fields of the metadata of a task, checked against the metadata form."""
        await self._update_task_metadata(task_id, fields)

    @action(on="plan", key="task_id", verb="rename")
    async def rename_task(self, task_id: TaskId, new_id: TaskId) -> None:
        """Give a task another id. It keeps its place in the plan."""
        await self._rename_task(task_id, new_id)

    @action(on="plan", verb="remove")
    async def remove_tasks(self, task_ids: list[TaskId]) -> None:
        """Remove tasks from the plan, as 1 edit."""
        await self._remove_tasks(task_ids)

    @action(on="plan", verb="reorder")
    async def reorder_tasks(self, task_ids: list[TaskId]) -> None:
        """Put the tasks of the plan in the order of ``task_ids``, which names each task 1 time."""
        await self._reorder_tasks(task_ids)

    async def _open_problems(self) -> Problems:
        """Also each channel camera that is not an area camera: SPIM images with area cameras only."""
        problems = await super()._open_problems()
        for profile_id, profile in self._store.value.profiles.items():
            for camera in sorted(profile.lights().keys() & self._hal.line_cameras.keys()):
                msg = f"'{camera}' is a line camera; SPIM needs area cameras."
                problems.add(SPIMIssueCode.SPIM_CAMERA_NOT_AREA, msg, "profiles", profile_id, "channels", camera)
        return problems

    async def _apply_profile(self, profile_id: ProfileId) -> None:
        """Apply the profile as the base does, then each channel camera's region: its ``fov``, or its whole sensor."""
        await super()._apply_profile(profile_id)
        profile, hal = self._store.value.profiles[profile_id], self._hal
        regions = (
            hal.area_camera(camera).reset_roi()
            if (region := profile.fov.get(camera)) is None
            else hal.area_camera(camera).update_roi(region)
            for camera in profile.lights()
        )
        await gather_all(*regions, message="camera regions")
        await self._preview_channels.set(self._preview_choice(profile_id))

    def _preview_choice(self, profile_id: ProfileId) -> tuple[DeviceId, ...]:
        """The channels a preview of a profile shows: those it chose that it still has, in its order, or else its
        first channel."""
        channels = self._store.value.profiles[profile_id].lights()
        chosen = self._preview_choices.get(profile_id, frozenset())
        return tuple(camera for camera in channels if camera in chosen) or (next(iter(channels)),)

    async def _begin_preview(self) -> None:
        """Start the preview's devices, in order: the scan axis disarmed when it scans, the chosen channels' cameras
        with a new live stream each, the light of their lasers, every generator of the profile on its own clock (a run
        leaves its own cycles loaded). Then hold the active
        profile, those devices, and every device on a path that the lasers' light can take, so a change to one of them
        lights the sample again. A laser whose light has no way to the sample now stays off, and the preview runs
        without it. When a step fails, turn every light off and stop what started."""
        hal = self._hal
        profile = self._store.value.profiles[self._active_profile.value]
        cameras = self._preview_channels.value
        generators = tuple(profile.timelines)
        lights = profile.lights()
        sources = dict.fromkeys(lights[c] for c in cameras)
        axis = hal.stage[self._config.scan.axis]
        if await axis.scan_state.get() != "idle":
            await axis.halt()
        try:
            await gather_all(*(hal.area_camera(c).start_preview() for c in cameras), message="cameras")
            await self._reset_live(cameras)  # a camera starts a new stream when it starts; frames before the light drop
            lit = await hal.lights_on(sources)
            await self._load_profile_timelines(profile)
            await gather_all(*(hal.signal_generator(g).start() for g in generators), message="generators")
        except BaseException:
            await self._stop_preview_devices(cameras, generators)
            raise
        if blocked := sorted(source for source, paths in lit.items() if not paths):
            logger.warning("The preview runs without %s: its light has no way to the sample now", ", ".join(blocked))
        paths = (path for source in sources for path in self._config.optics.paths_from(source, {}))
        on_paths = {node for path in paths for node in path.nodes if node in self._config.all_devices}
        requires = {self._active_profile, *cameras, *generators, *on_paths}
        activity = await self._scheduler.start(
            ActivityInfo(kind="preview"), requires, stop=self._end_preview, restart=self._restart_preview
        )
        self._preview = _Preview(activity, cameras, generators)

    def _view_sources(self) -> dict[str, Readable[Any]]:
        return {
            **super()._view_sources(),
            "preview_channels": self._preview_channels,
            "footprints": Derived(self._plan, fn=lambda plan: plan.footprints),
            "planned_tasks": Derived(self._plan, fn=lambda plan: plan.tasks),
            "plan_fingerprint": Derived(self._plan, fn=lambda plan: plan.fingerprint),
            "new_task_tile_um": self._new_task_tile,
            "storage_space": Derived(self._sizings, fn=lambda sizings: tuple(StorageSpace.of(sizings[1]))),
        }

    def _work_out_space_target(self) -> SpaceTarget | None:
        """What the space check needs. ``None`` when the storage names a store or root that the station does not
        offer, which is an alert of its own."""
        state = self._store.value
        try:
            storage = self._with_store_address(state.storage)
        except RejectedError:
            return None
        return storage, self._plan.value.images(state.profiles), state.writer

    async def _work_out_sizings(self) -> Sizings:
        """What writing the space target takes on each camera, and the target. Nothing before every camera is open."""
        target = self._space_target.value
        if target is None:
            return target, {}
        storage, images, writer = target
        if not images.keys() <= self._hal.area_cameras.keys():
            return target, {}
        return target, await self._hal.write_sizings(storage, images, writer)

    def _sensors(self) -> dict[DeviceId, CameraSensor]:
        """The sensor that each area camera last reported. A camera that has not reported it is left out."""
        found: dict[DeviceId, CameraSensor] = {}
        for camera, handle in self._hal.area_cameras.items():
            with suppress(NotObservedError):
                found[camera] = handle.sensor.value
        return found

    def _resolutions(self) -> dict[SpecimenAxis, AxisResolution]:
        """The resolution that each stage axis last reported. An axis that has not reported it is left out."""
        found: dict[SpecimenAxis, AxisResolution] = {}
        for axis, handle in self._hal.stage.items():
            with suppress(NotObservedError):
                found[axis] = handle.resolution.value
        return found

    def _discrete_axes(self) -> dict[DeviceId, DiscreteAxisHandle]:
        """Each open device that holds 1 of some named positions."""
        hal = self._hal
        return {d: handle for d in hal.device_views.value if isinstance(handle := hal.device(d), DiscreteAxisHandle)}

    def _work_out_plan(self) -> TaskPlans:
        return Planner(self._config, self._store.value, self._sensors(), self._resolutions()).plan()

    def _work_out_new_task_tile(self) -> dict[SpecimenAxis, tuple[float, float]] | None:
        """The tile of the active profile, with each device that has named positions where it last said it is, and
        each other device where the state puts it."""
        state = self._store.value
        picks: dict[str, AxisPosition] = {
            d: p for d, p in state.positions.items() if not isinstance(p, StageFollowRule)
        }
        for device_id, axis in self._discrete_axes().items():
            with suppress(NotObservedError):
                if (position := axis.state.value.position) is not None:
                    picks[device_id] = position
        try:
            planner = Planner(self._config, state, self._sensors(), self._resolutions())
            tile = planner.tile([self._active_profile.value], picks)
        except Exception:
            logger.debug("The new task's tile cannot be worked out", exc_info=True)
            return None
        return {axis: (span.low, span.high) for axis, span in tile.items()}

    def _issue_triggers(self) -> tuple[Readable[Any], ...]:
        """Also the plan, which updates after the state when the cameras report, and the space check."""
        return (*super()._issue_triggers(), self._plan, self._sizings)

    def _live_issues(self) -> list[Issue]:
        """Also each task with no plan or no stop, and each run past the stage limits the axes last reported. A
        sweep's run-up is left out here: it needs a call to the axis, which Start makes."""
        plan = self._plan.value
        limits: dict[SpecimenAxis, Span] = {}
        for axis in Stage.axes():
            view = self._hal.device_views.value.get(self._config.stage.device(axis))
            prop = view.props.get("limits") if view else None
            if prop is not None and prop.value is not None:
                limits[axis] = Span(*prop.value)
        return [
            *super()._live_issues(),
            *self._plan_problems(plan),
            *self._travel_problems(plan, limits, {}),
            *self._space_problems(),
        ]

    def _plan_problems(self, plan: TaskPlans) -> Problems:
        """A problem for each task that has no plan or no stop, and a warning for each profile whose spacing the scan
        axis runs rounded to its resolution."""
        state = self._store.value
        problems = Problems()
        rounded: dict[ProfileId, float] = {}
        for index, task in enumerate(state.plan):
            planned = plan.tasks[task.id]
            if isinstance(planned, Unplanned):
                problems.add(planned.code, f"{task.id}: {planned.msg}", "plan", index)
                continue
            if not planned.stops:
                problems.add(
                    SPIMIssueCode.TASK_PLAN_NO_STOPS, f"{task.id}: no tile of it meets its region.", "plan", index
                )
            spacings = planned.scan.spacing_um.items()
            rounded |= {p: spacing for p, spacing in spacings if spacing != state.profiles[p].spacing}
        scan = self._config.scan
        axis = self._config.stage.device(scan.axis)
        unit = getattr(self._resolutions().get(scan.axis, AxisResolution()), scan.spaced_by)
        does = "spaces its pulses" if scan.spaced_by == "pulses" else "moves"
        for profile_id, spacing in sorted(rounded.items()):
            typed = state.profiles[profile_id].spacing
            msg = f"Spacing {typed:g} µm is rounded to {spacing:g} µm: {axis} {does} in steps of {unit:g} µm."
            problems.add(
                SPIMIssueCode.PROFILE_SPACING_ROUNDED, msg, "profiles", profile_id, "spacing", level=Level.WARNING
            )
        return problems

    @staticmethod
    def _memory_problems(sizings: Mapping[DeviceId, CameraSizing], volumes: Sequence[Volume]) -> Problems:
        """Name the affected profiles for each camera whose required batch buffers exceed its share of host RAM."""
        problems = Problems()
        for camera, sizing in sizings.items():
            if not sizing.memory_fits:
                profiles = sorted({volume.profile for volume in volumes if camera in volume.transforms})
                needed = sizing.min_buffers * sizing.buffer_bytes
                msg = (
                    f"{camera} ({', '.join(profiles)}) needs {needed / 1e9:.1f} GB to write"
                    f" ({sizing.min_buffers} batches of {sizing.buffer_bytes / 1e9:.1f} GB), but may use"
                    f" {sizing.ram_budget_bytes / 1e9:.1f} GB of RAM. Lower Batch frames or Pyramid level."
                )
                problems.add(SPIMIssueCode.WRITER_MEMORY, msg, "writer")
        return problems

    def _space_problems(self) -> Problems:
        """A problem for each disk that the last space check found too small for the plan. A check of an older space
        target shows nothing."""
        problems = Problems()
        checked, sizings = self._sizings.value
        if checked is None or checked != self._space_target.value:
            return problems
        for space in StorageSpace.of(sizings):
            if not space.fits:
                msg = (
                    f"The run needs up to {space.needed_bytes / 1e9:.1f} GB on {space.disk} of {space.host}"
                    f" ({', '.join(space.cameras)}), and it has {space.free_bytes / 1e9:.1f} GB free."
                    " Free some space or plan fewer tasks."
                )
                problems.add(SPIMIssueCode.STORAGE_SPACE, msg, "storage")
        return problems

    def _travel_problems(
        self, plan: TaskPlans, limits: Mapping[SpecimenAxis, Span], run_ups: Mapping[float, float]
    ) -> Problems:
        """A problem for each task and stage axis where its run would take the stage past the axis's ``limits``: to a
        stop, to a frame, or through a sweep's run-up at its speed, 0 for a speed missing from ``run_ups``. An axis
        missing from ``limits`` is not checked."""
        stage = self._config.stage
        travel: dict[tuple[TaskId, SpecimenAxis], list[float]] = {}
        for volume in plan.volumes:
            run = volume.scan
            last = run.first + (run.count - 1) * run.spacing
            run_up = 0.0 if run.speed is None else run_ups.get(run.speed, 0.0)
            for axis in stage.axes():
                if axis == run.axis:
                    at = [min(run.first, last) - run_up, max(run.first, last) + run_up]
                else:
                    at = [getattr(volume.start, axis)]
                travel.setdefault((volume.task, axis), []).extend(at)
        problems = Problems()
        for index, task in enumerate(self._store.value.plan):
            for axis in stage.axes():
                if not (taken := travel.get((task.id, axis))) or (span := limits.get(axis)) is None:
                    continue
                low, high = min(taken), max(taken)
                if low < span.low or high > span.high:
                    msg = (
                        f"{task.id}: the run goes to {axis} {low:g} to {high:g} µm, past the stage limits "
                        f"{span.low:g} to {span.high:g} µm."
                    )
                    problems.add(SPIMIssueCode.TASK_PLAN_OUTSIDE_LIMITS, msg, "plan", index, "region")
        return problems

    async def _end_preview(self) -> None:
        """Stop the preview's devices and end its activity. Do nothing when no preview runs."""
        if (preview := self._preview) is None:
            return
        self._preview = None
        try:
            await self._stop_preview_devices(preview.cameras, preview.generators)
        finally:
            await preview.activity.end()

    @asynccontextmanager
    async def _restart_preview(self) -> AsyncGenerator[None]:
        """Stop the preview around a command that changes what it requires, then start it again as the instrument now
        is. When the command fails, the preview stays stopped."""
        await self._end_preview()
        yield
        await self._begin_preview()

    async def _stop_preview_devices(self, cameras: DeviceIds, generators: DeviceIds) -> None:
        """Stop a preview's devices, in order: every light dark, cameras, generators. A triggered camera ends its
        wait for a frame on the next trigger, so the generators stop after the cameras. Each step runs even when one
        fails; raise every failure together."""
        hal = self._hal
        steps = (
            ((hal.lights_off(),), "lights off"),
            ((hal.area_camera(c).stop_preview() for c in cameras), "cameras"),
            ((hal.signal_generator(g).stop() for g in generators), "generators"),
        )
        await gather_in_order(steps, "The preview did not stop cleanly")

    async def _acquire(
        self,
        acquisition: Acquisition,
        volumes: Sequence[Volume],
        activity: Activity,
        recorded: asyncio.Future[None],
        *,
        continue_on_error: bool = False,
    ) -> None:
        """Run every visit of ``acquisition``, at full power, then release the cameras' writers and end the activity.
        Its own commands never go through the scheduler: the activity holds every device, so the scheduler would refuse
        them, and ``close`` holds the scheduler while it waits for this task to end, so taking it here would deadlock.
        ``recorded`` is set once the record exists, or to the error that came before."""
        info = AcquisitionInfo(
            acquisition_id=acquisition.id,
            visits=len(volumes),
            continue_on_error=continue_on_error,
        )
        state = self._store.value
        dark_frames = state.darkfield_frames
        dark_threshold_s = state.darkfield_post_scan_threshold_s
        trackers: dict[tuple[TaskId, ProfileId], _DarkfieldTracker] = {}
        try:
            await self._power_mode.set("full")
            async with self._records.record(acquisition) as run:
                recorded.set_result(None)
                for index, volume in enumerate(volumes):
                    info = info.model_copy(update={"visit": index, "paused_duration_s": self._paused_duration_s})
                    await activity.update(info)
                    key = (volume.task, volume.profile)
                    tracker = trackers.get(key)
                    if dark_frames >= 2 and tracker is None:
                        tracker = _DarkfieldTracker(
                            first_volume_index=index,
                            frames=dark_frames,
                            before_acquired_at=dt.datetime.now(dt.UTC).isoformat(),
                            threshold_s=dark_threshold_s,
                            paused_at_start_s=self._paused_duration_s,
                        )
                        trackers[key] = tracker
                        await self._capture_darkfield_group(index, volume, acquisition, dark_frames, tag="before")
                    try:
                        async with run.visit(index) as visit:
                            await self._visit(index, volume, acquisition, visit, darkfield=tracker)
                        if tracker is not None:
                            tracker.completed_volumes.append(index)
                    except asyncio.CancelledError:
                        raise
                    except Exception as visit_error:
                        if not continue_on_error:
                            raise
                        logger.warning(
                            "Visit %d (%s/%s) failed under continue_on_error; continuing: %s",
                            index,
                            volume.task,
                            volume.profile,
                            visit_error,
                        )
                    is_last_in_group = index + 1 >= len(volumes) or (
                        (volumes[index + 1].task, volumes[index + 1].profile) != key
                    )
                    if tracker is not None and is_last_in_group:
                        tracker.task_scan_duration_s = tracker.elapsed_active_s(self._paused_duration_s)
                        if tracker.task_scan_duration_s <= tracker.threshold_s:
                            tracker.after_acquired_at = dt.datetime.now(dt.UTC).isoformat()
                            await self._capture_darkfield_group(
                                tracker.first_volume_index, volume, acquisition, dark_frames, tag="after"
                            )
                    if index + 1 < len(volumes):
                        await self._await_pause_if_requested(activity, info, index, len(volumes))
        except asyncio.CancelledError:
            logger.info("Acquisition %s stopped", acquisition.id)
        except BaseException as error:
            if not recorded.done():
                recorded.set_exception(error)
            logger.exception("Acquisition %s failed", acquisition.id)
        finally:
            if not recorded.done():
                recorded.set_exception(RejectedError("The acquisition was stopped before it started"))
            await activity.update(
                info.model_copy(update={"stopping": True, "paused": False, "pause_requested": False})
            )
            await self._release_writers()
            self._acquisition = None
            await activity.end()

    async def _await_pause_if_requested(
        self, activity: Activity, info: AcquisitionInfo, volume_index: int, total_volumes: int
    ) -> None:
        if self._resume_event.is_set():
            return
        paused_info = info.model_copy(
            update={"paused": True, "pause_requested": False, "paused_duration_s": self._paused_duration_s}
        )
        await activity.update(paused_info)
        pause_started = time.monotonic()
        logger.info("Acquisition paused after visit %d of %d", volume_index + 1, total_volumes)
        await self._resume_event.wait()
        self._paused_duration_s += time.monotonic() - pause_started
        logger.info("Acquisition resumed at visit %d of %d", volume_index + 2, total_volumes)
        await activity.update(
            paused_info.model_copy(update={"paused": False, "paused_duration_s": self._paused_duration_s})
        )

    async def _capture_darkfield_group(
        self,
        first_volume_index: int,
        volume: Volume,
        acquisition: Acquisition,
        dark_frames: int,
        *,
        tag: str,
    ) -> None:
        """Capture stationary dark frames (lasers off) for each camera of ``volume``."""
        hal = self._hal
        await self._apply_profile(volume.profile)
        await hal.lights_off()
        profile = self._store.value.profiles[volume.profile]
        channel_of = {camera: channel for channel, of in profile.channels.items() for camera in of}
        cameras = {camera: hal.area_camera(camera) for camera in volume.transforms}
        visit_folder = acquisition.folder / acquisition.visits[first_volume_index].folder / f"{first_volume_index:06d}"
        settings = self._store.value.writer
        for camera, handle in cameras.items():
            channel = channel_of[camera]
            base_tf = volume.transforms[camera]
            dark_tf = replace(base_tf, shape=(dark_frames, base_tf.shape[1], base_tf.shape[2]))
            await handle.open_image(
                storage=acquisition.storage,
                subpath=visit_folder / volume.profile / channel / camera / "dark" / f"{tag}.ome.zarr",
                transform=dark_tf,
                settings=settings,
                when_full="wait",
                attributes={"voxel": {"darkfield": tag, "lasers_off": True, "frames": dark_frames}},
            )
        try:
            chain = profile.trigger_chain(self._config)
            cycles = await self._load_profile_timelines(profile, partial(chain.start_of, count=dark_frames))
            batches = await gather_all(*(c.begin_batch(dark_frames) for c in cameras.values()), message="darkfield arm")
            if self._config.scan.pacer != "software":
                await gather_all(
                    *(
                        hal.signal_generator(g).load(
                            _pad_cycle_for_rate(c, profile.target_frame_rate_hz).model_copy(
                                update={"start": OwnClock(count=dark_frames)}
                            )
                        )
                        for g, c in cycles.items()
                    ),
                    message="darkfield timelines",
                )
            await gather_all(*(hal.signal_generator(g).start() for g in cycles), message="darkfield start")
            await self._wait_for_batches(cameras, batches)
            await gather_all(*(hal.signal_generator(g).stop() for g in cycles), message="darkfield stop")
        finally:
            with suppress(Exception):
                await gather_all(*(c.wait_until_collected() for c in cameras.values()), message="darkfield collect")
            await gather_all(*(c.close_image() for c in cameras.values()), message="darkfield close")

    async def _release_writers(self) -> None:
        """Free every camera's writer. A failure is logged, and the others are still freed."""
        cameras = self._hal.area_cameras
        results = await asyncio.gather(*(c.release_writer() for c in cameras.values()), return_exceptions=True)
        for camera, result in zip(cameras, results, strict=True):
            if isinstance(result, BaseException):
                logger.warning("The writer of %s was not released: %r", camera, result)

    async def _visit(
        self,
        index: int,
        volume: Volume,
        acquisition: Acquisition,
        visit: VisitRecording,
        *,
        darkfield: _DarkfieldTracker | None = None,
    ) -> None:
        """Run 1 visit of ``acquisition``: set the devices to its profile and its stop, open 1 image on each camera in
        the visit's folder, scan, stop the scan's devices, save each camera's final counts, and close the images. Each
        image names its acquisition and its place in the run in its own metadata. Each cleanup step runs on every
        path, and its failure never hides the error that ended the visit."""
        hal, scan = self._hal, self._config.scan
        profile = self._store.value.profiles[volume.profile]
        cameras = {camera: hal.area_camera(camera) for camera in volume.transforms}
        await self._apply_profile(volume.profile)
        moves = (hal.stage[axis].move_to(getattr(volume.start, axis), wait=True) for axis in Stage.axes())
        await gather_all(*moves, message="move the stage")
        # The profile set the devices that follow the stage, and the powers for each router, for where it was; the
        # plan has them for this stop.
        await gather_all(*(self._move_axis(d, p) for d, p in volume.positions.items()), message="positions")
        await self._apply_powers(profile, self._power_mode.value)
        settings = self._store.value.writer
        when_full = "drop" if scan.motion == "sweep" else "wait"
        channel_of = {camera: channel for channel, of in profile.channels.items() for camera in of}
        opened: dict[DeviceId, AreaCameraHandle] = {}
        visit_folder = acquisition.folder / acquisition.visits[index].folder / f"{index:06d}"
        sampling_yz = {
            cam: resolve_camera_sampling_yz(
                cam,
                profile,
                self._sensors()[cam],
                self._camera_magnification(cam, {**profile.positions, **volume.positions}),
            ).model_dump()
            for cam in cameras
            if cam in self._sensors()
        }
        try:
            async with AsyncExitStack() as watching:
                for camera, handle in cameras.items():
                    channel = channel_of[camera]
                    location = await handle.open_image(
                        storage=acquisition.storage,
                        subpath=visit_folder / volume.profile / channel / camera,
                        transform=volume.transforms[camera],
                        settings=settings,
                        when_full=when_full,
                        attributes={
                            "voxel": {
                                "acquisition": str(acquisition.id),
                                "visit": index,
                                "task": volume.task,
                                "profile": volume.profile,
                                "channel": channel,
                                "camera": camera,
                            }
                        },
                    )
                    opened[camera] = handle
                    await visit.image_opened(camera, location)
                    # The camera streams its progress to the record, which saves it at most once a second.
                    watching.callback(handle.progress.subscribe(partial(self._frames_collected, visit, camera)))
                await self._reset_live(tuple(cameras))
                sweep_meta: dict[str, Any] = {}
                try:
                    if scan.motion == "sweep":
                        sweep_meta = await self._sweep_scan(volume, profile, cameras)
                    elif scan.pacer == "software":
                        await self._software_scan(volume, profile, cameras)
                    else:
                        await self._step_scan(volume, profile, cameras)
                except Exception as scan_error:
                    with suppress(Exception):
                        resolved = self._system.resolve_storage(acquisition.storage, visit_folder)
                        if isinstance(resolved.target, Path):
                            await asyncio.to_thread(
                                _write_json,
                                resolved.target / "scan_failure.json",
                                {
                                    "acquisition_id": str(acquisition.id),
                                    "visit": index,
                                    "task": volume.task,
                                    "profile": volume.profile,
                                    "error": str(scan_error),
                                    "camera_sampling_yz": sampling_yz,
                                },
                            )
                    raise
                else:
                    with suppress(Exception):
                        resolved = self._system.resolve_storage(acquisition.storage, visit_folder)
                        if isinstance(resolved.target, Path):
                            await asyncio.to_thread(
                                _write_json,
                                resolved.target / "scan.json",
                                {
                                    "acquisition_id": str(acquisition.id),
                                    "visit": index,
                                    "task": volume.task,
                                    "profile": volume.profile,
                                    "axis": scan.axis,
                                    "motion": scan.motion,
                                    "scan": {
                                        "first": volume.scan.first,
                                        "spacing": volume.scan.spacing,
                                        "count": volume.scan.count,
                                        "speed": volume.scan.speed,
                                    },
                                    "camera_sampling_yz": sampling_yz,
                                    "darkfield": (
                                        darkfield.volume_meta(index, volume.profile, list(channel_of.values()))
                                        if darkfield is not None
                                        else None
                                    ),
                                    **sweep_meta,
                                },
                            )
                finally:
                    # Every light dark, generators, the scan axis, then each camera's batch ended (a grab that waits
                    # for a trigger gives up after its timeout), so its image can close.
                    stop = (
                        ((hal.lights_off(),), "lights off"),
                        ((hal.signal_generator(g).stop() for g in profile.timelines), "generators"),
                        ((hal.stage[scan.axis].halt(),), "scan axis"),
                        ((c.wait_until_collected() for c in cameras.values()), "cameras"),
                    )
                    try:
                        await self._after_scan(
                            gather_in_order(stop, "The scan did not stop cleanly"), "stopping the scan"
                        )
                    finally:
                        await self._after_scan(self._save_counts(visit, opened), "saving the frame counts")
        finally:
            await self._after_scan(self._close_images(visit, opened), "closing the images")

    @staticmethod
    async def _after_scan(step: Awaitable[None], what: str) -> None:
        """Run 1 cleanup step of a visit. While an error ends the visit, a failure of the step is logged, so it never
        hides that error; otherwise the failure goes on up."""
        ending = sys.exception()
        try:
            await step
        except Exception:
            if ending is None:
                raise
            logger.exception("%s failed too, after the visit failed", what.capitalize())

    @staticmethod
    async def _save_counts(visit: VisitRecording, cameras: Cameras) -> None:
        """Save each camera's final count of collected frames and the frames its writer dropped. Read them while the
        images are still open: a writer resets both when its image closes."""

        async def save(camera: DeviceId, handle: AreaCameraHandle) -> None:
            await visit.frames(camera, (await handle.progress.get()).collected)
            if dropped := await handle.dropped():
                await visit.frames_dropped(camera, dropped)

        await gather_all(*(save(camera, handle) for camera, handle in cameras.items()), message="frame counts")

    @staticmethod
    async def _close_images(visit: VisitRecording, cameras: Cameras) -> None:
        """Close the image of each of ``cameras`` together, and save each close that succeeded. A cancel lets every
        close and its save end first, so a stop never records a good image as failed. Raise every failed close
        together."""

        async def close(camera: DeviceId, handle: AreaCameraHandle) -> None:
            await handle.close_image()
            await visit.image_closed(camera)

        closing = asyncio.ensure_future(
            gather_all(*(close(camera, handle) for camera, handle in cameras.items()), message="images")
        )
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            with suppress(Exception):
                await closing
            raise

    @staticmethod
    async def _frames_collected(visit: VisitRecording, camera: DeviceId, progress: WriterProgress) -> None:
        await visit.frames(camera, progress.collected)

    async def _step_scan(self, volume: Volume, profile: SPIMProfile, cameras: Cameras) -> None:
        """Step the scan axis 1 spacing per frame on the pacer's pulses, in batches of the writer's size. Each batch
        waits for a free buffer before the cameras arm, so a slow writer makes the scan wait instead of losing
        frames."""
        hal, config = self._hal, self._config
        chain = profile.trigger_chain(config)
        axis_id = config.stage.device(config.scan.axis)
        axis = hal.stage[config.scan.axis]
        step_pin = chain.waits[axis_id].inputs_on(axis_id)[0]
        run, batch = volume.scan, await self._batch_frames(cameras)
        done = 0
        while done < run.count:
            count = min(batch, run.count - done)
            cycles = await self._load_profile_timelines(profile, partial(chain.start_of, count=count))
            batches = await gather_all(*(c.begin_batch(count) for c in cameras.values()), message="arm the cameras")
            self._check_spacing(await axis.arm_steps(run.spacing, count, step_pin), run.spacing)
            if done == 0:
                await self._lights_on(profile)
            await self._start_generators(cycles, chain)
            await self._wait_for_batches(cameras, batches)
            await self._wait_for_generators(cycles)
            done += count

    async def _software_scan(self, volume: Volume, profile: SPIMProfile, cameras: Cameras) -> None:
        """Move the scan axis to each frame's position, then play 1 cycle of every generator, in batches of the
        writer's size."""
        hal, config = self._hal, self._config
        axis = hal.stage[config.scan.axis]
        chain = profile.trigger_chain(config)
        cycles = await self._load_profile_timelines(profile, partial(chain.start_of, count=1))
        run, batch = volume.scan, await self._batch_frames(cameras)
        done = 0
        while done < run.count:
            count = min(batch, run.count - done)
            batches = await gather_all(*(c.begin_batch(count) for c in cameras.values()), message="arm the cameras")
            if done == 0:
                await self._lights_on(profile)
            for frame in range(done, done + count):
                await axis.move_to(run.first + frame * run.spacing, wait=True)
                await self._start_generators(cycles, chain)
                await self._wait_for_generators(cycles)
            await self._wait_for_batches(cameras, batches)
            done += count

    async def _sweep_scan(self, volume: Volume, profile: SPIMProfile, cameras: Cameras) -> dict[str, Any]:
        """Sweep the scan axis once at the planned speed.

        When a generator reports ``edge_pacing`` (encoder-paced NI-DAQ continuous scan), plans the pass via
        :func:`plan_continuous_pass`, arms an optional :class:`PositionRecorderHandle`, starts the generator via
        ``start_paced``, sweeps the stage, reconciles any 1-cycle ``GenerationCountDiscrepancy`` against complete
        trigger loopbacks, and returns the ``recorded`` / ``generation_count`` metadata for ``scan.json``.
        Otherwise runs the standard pulse-driven ``Sweep`` flow.
        """
        hal, config = self._hal, self._config
        chain = profile.trigger_chain(config)
        axis = hal.stage[config.scan.axis]
        run = volume.scan
        if run.speed is None:  # refused at Start; narrows the type
            raise RejectedError(f"A sweep of '{volume.task}' has no speed")
        cycles = await self._load_profile_timelines(profile, partial(chain.start_of, count=run.count))
        edge_paced: list[tuple[DeviceId, Cycle, Any]] = []
        for g, cycle in cycles.items():
            pacing = await hal.signal_generator(g).get_edge_pacing()
            if pacing is not None:
                edge_paced.append((g, cycle, pacing))

        if edge_paced:
            return await self._continuous_edge_paced_sweep(volume, profile, cameras, edge_paced[0])

        batches = await gather_all(*(c.begin_batch(run.count) for c in cameras.values()), message="arm the cameras")
        await self._lights_on(profile)
        await self._start_generators(cycles, chain)
        last = run.first + run.spacing * (run.count - 1)
        pulses = Pulses(count=run.count, pin=self._pulse_pin(chain))
        sweep = await axis.sweep(Sweep(first=run.first, last=last, speed=run.speed, pulses=pulses))
        self._check_spacing(sweep.spacing, abs(run.spacing))
        travel = abs(sweep.last - sweep.first) + 2 * await axis.run_up(sweep.speed)
        await axis.wait_until_still(2 * travel / sweep.speed + _SWEEP_SLACK_S)
        await self._wait_for_batches(cameras, batches)
        await self._wait_for_generators(cycles)
        return {}

    async def _continuous_edge_paced_sweep(
        self,
        volume: Volume,
        profile: SPIMProfile,
        cameras: Cameras,
        paced: tuple[DeviceId, Cycle, Any],
    ) -> dict[str, Any]:
        """Run an encoder-paced continuous sweep with ``plan_continuous_pass``, ``start_paced``, and recorder."""
        hal, config = self._hal, self._config
        axis = hal.stage[config.scan.axis]
        run = volume.scan
        gen_id, cycle, pacing = paced
        gen = hal.signal_generator(gen_id)
        limits = await axis.get_limits()
        res = await axis.resolution.get()
        edge_spacing = res.pulses if res and res.pulses else abs(run.spacing)
        accel = float(await axis.props.get_value("acceleration") or 10_000.0)
        max_speed = 10_000.0
        with suppress(Exception):
            speed_val = await axis.props.get_value("speed")
            if isinstance(speed_val, (int, float)) and speed_val > 0:
                max_speed = max(float(speed_val), abs(run.speed or 0.0) * 1.1)
        ramptime = 0.0
        with suppress(Exception):
            ramptime = float(await axis.props.get_value("ramptime_ms") or 0.0)
        info = ContinuousAxisInfo(
            edge_spacing=edge_spacing,
            max_speed=max_speed,
            acceleration=accel,
            ramptime_ms=ramptime,
            window_available=pacing.window_source is not None,
        )
        planned, errors = plan_continuous_pass(
            z_start=run.first,
            z_step=abs(run.spacing),
            frames=run.count,
            cycle=cycle,
            scan=ContinuousScanParams(speed_tolerance=float(config.scan.margin or 0.05)),
            info=info,
            pacing=pacing,
            limits=(float(limits.low), float(limits.high)),
            camera_rate_hz=float(profile.target_frame_rate_hz) if profile.target_frame_rate_hz else None,
            rest_time_s=max(0.0, abs(run.spacing) / run.speed - cycle.duration),
        )
        if planned is None:
            raise RejectedError("; ".join(errors))

        recorder: PositionRecorderHandle | None = next(iter(hal.position_recorders.values()), None)
        if recorder is not None:
            with suppress(Exception):
                await recorder.abort()
            await recorder.arm(
                RecorderArm(
                    filter_s=planned.division.filter_s,
                    origin=float(await axis.position.get()),
                    edge_spacing=edge_spacing,
                    frames=run.count,
                    spacing=abs(run.spacing),
                    first_exposure=planned.first_exposure,
                    speed=planned.speed,
                    active_markers=sorted(cameras),
                )
            )
        recorded: RecordedPass | None = None
        discrepancy: GenerationCountDiscrepancy | None = None
        try:
            batches = await gather_all(*(c.begin_batch(run.count) for c in cameras.values()), message="arm the cameras")
            await self._lights_on(profile)
            await gen.start_paced(planned.division)
            if planned.window is not None:
                win_start, win_end = planned.window
                pulses: Pulses | None = Pulses(count=run.count, pin="ttl_out")
            else:
                win_start = run.first
                win_end = run.first + run.spacing * (run.count - 1)
                pulses = None
            await axis.sweep(Sweep(first=win_start, last=win_end, speed=planned.speed, pulses=pulses))
            if recorder is not None:
                await recorder.mark_motion()
            await axis.wait_until_still(planned.timeout_s)
            try:
                await self._wait_for_batches(cameras, batches)
            except BaseException:
                with suppress(Exception):
                    disc = await gen.wait_until_done(0.2, reconcile_count=True)
                    logger.warning("Generator state after batch failure on %s: discrepancy=%s", gen_id, disc)
                raise
            discrepancy = await gen.wait_until_done(planned.timeout_s, reconcile_count=True)
            if recorder is not None:
                recorded = await recorder.finish(planned.timeout_s)
                if discrepancy is not None:
                    recorded = _reconcile_generation_count(
                        recorded,
                        discrepancy,
                        set(cameras),
                        set(cycle.volts),
                        run.count,
                    )
        except BaseException:
            if recorder is not None:
                with suppress(Exception):
                    await recorder.abort()
            raise
        if recorded is not None and recorded.errors:
            raise RuntimeError("; ".join(recorded.errors))
        return {
            "recorded": recorded.model_dump(mode="json") if recorded is not None else None,
            "generation_count": discrepancy.model_dump(mode="json") if discrepancy is not None else None,
            "sweep_plan": {
                "start": planned.start,
                "end": planned.end,
                "speed": planned.speed,
                "division": planned.division.model_dump(mode="json"),
            },
        }

    def _check_spacing(self, ran: float | None, planned: float) -> None:
        """Raise when the scan axis runs a spacing other than the planned one, which the plan rounded to the resolution
        that the axis reported."""
        axis = self._config.stage.device(self._config.scan.axis)
        if ran is None:
            raise RejectedError(f"{axis} did not report its spacing.")
        if not math.isclose(ran, planned, rel_tol=1e-9):
            raise RejectedError(f"Spacing {planned:g} µm was planned, but {axis} moved in steps of {ran:g} µm.")

    def _pulse_pin(self, chain: TriggerChain) -> str:
        """The pin of the pacer whose pulses start the others in ``chain``. Raise when they leave from no pin or from
        several."""
        pacer = self._config.scan.pacer
        pins = {wire.config.pin for wire in chain.waits.values() if wire.sender == pacer}
        if not pins:
            raise RejectedError(f"No wire from '{pacer}' carries pulses.")
        if len(pins) > 1:
            shown = ", ".join(sorted(pins))
            raise RejectedError(f"'{pacer}' sends its pulses on {len(pins)} pins ({shown}); a sweep needs exactly 1.")
        return pins.pop()

    async def _batch_frames(self, cameras: Cameras) -> int:
        """The smallest batch of the cameras' writers: each batch of the scan then waits for a free buffer on every
        camera."""
        return min(await gather_all(*(c.batch_frames() for c in cameras.values()), message="batch sizes"))

    async def _start_generators(self, cycles: Mapping[DeviceId, Cycle], chain: TriggerChain) -> None:
        """Start each generator of ``cycles``: those that wait for pulses first, then the starters of ``chain``."""
        first = set(chain.starters)
        handles = {g: self._hal.signal_generator(g) for g in cycles}
        await gather_all(*(h.start() for g, h in handles.items() if g not in first), message="arm the generators")
        await gather_all(*(h.start() for g, h in handles.items() if g in first), message="start the generators")

    async def _wait_for_generators(self, cycles: Mapping[DeviceId, Cycle]) -> None:
        """Wait until each generator on its own clock has played its count of cycles, which also stops it. Then stop
        each generator that pulses start, 1 cycle after: the last pulse has come, and its cycle has ended."""
        hal = self._hal
        waits = (
            hal.signal_generator(g).wait_until_done(c.start.count * c.duration + _GENERATOR_SLACK_S)
            for g, c in cycles.items()
            if isinstance(c.start, OwnClock) and c.start.count is not None
        )
        await gather_all(*waits, message="generators")
        if edged := {g: c for g, c in cycles.items() if isinstance(c.start, InputEdges)}:
            await asyncio.sleep(max(c.duration for c in edged.values()))
            await gather_all(*(hal.signal_generator(g).stop() for g in edged), message="generators")

    async def _wait_for_batches(self, cameras: Cameras, batches: Sequence[int]) -> None:
        """Wait until each camera's batch, numbered in ``batches``, is done. A batch that failed raises."""
        waits = (c.wait_for_batch(b) for c, b in zip(cameras.values(), batches, strict=True))
        await gather_all(*waits, message="cameras")

    async def _lights_on(self, profile: SPIMProfile) -> None:
        """Light the specimen with the lasers of ``profile``. Raise when one's light has no way to the specimen."""
        lit = await self._hal.lights_on(dict.fromkeys(profile.lights().values()))
        if blocked := sorted(source for source, paths in lit.items() if not paths):
            raise RejectedError(f"The light of {', '.join(blocked)} has no way to the specimen now")

    @asynccontextmanager
    async def _stationary_capture(
        self, what: str
    ) -> AsyncGenerator[tuple[SPIMProfile, dict[DeviceId, AreaCameraHandle], tuple[float, float, float] | None]]:
        """Pause preview if active, set full power, yield active profile/cameras/stage_xyz, and ensure lights off."""
        async with self._scheduler.run(what, requires=()):
            if self._acquisition is not None:
                raise RejectedError("Cannot run stationary capture while an acquisition is active")
            profile_id = self._active_profile.value
            profile = self._store.value.profiles[profile_id]
            cameras = {cam: self._hal.area_camera(cam) for cam in profile.lights()}
            if not cameras:
                raise RejectedError(f"Profile '{profile_id}' has no channels")
            await self._end_preview()
            await self._power_mode.set("full")
            await self._apply_powers(profile, "full")
            stage_xyz: tuple[float, float, float] | None = None
            with suppress(Exception):
                x, y, z = await gather_all(
                    *(self._hal.stage[a].get_position() for a in ("x", "y", "z")),
                    message="read stage",
                )
                stage_xyz = (float(x), float(y), float(z))
            try:
                yield profile, cameras, stage_xyz
            finally:
                with suppress(Exception):
                    await self._hal.lights_off()

    async def _capture_gated_burst(
        self,
        profile: SPIMProfile,
        cameras: Mapping[DeviceId, AreaCameraHandle],
        num_frames: int,
        *,
        slot_key: str,
        lasers_on: bool,
    ) -> None:
        """Arm cameras, gate lasers, fire ``num_frames`` generator cycles, and grab raw frames."""
        await gather_all(
            *(c.arm_capture(num_frames, trigger_mode=TriggerMode.ON) for c in cameras.values()),
            message="arm capture",
        )
        cycles = await self._load_profile_timelines(
            profile, lambda _g: OwnClock(count=num_frames)
        )
        if lasers_on:
            await self._lights_on(profile)
        else:
            await self._hal.lights_off()
        try:
            await gather_all(*(self._hal.signal_generator(g).start() for g in cycles), message="start burst")
            await gather_all(
                *(c.capture_frames_raw(num_frames, slot_key=slot_key) for c in cameras.values()),
                message="capture frames",
            )
            await gather_all(
                *(
                    self._hal.signal_generator(g).wait_until_done(num_frames * c.duration + _GENERATOR_SLACK_S)
                    for g, c in cycles.items()
                ),
                message="wait burst",
            )
        finally:
            with suppress(Exception):
                await self._hal.lights_off()
            with suppress(Exception):
                await gather_all(*(self._hal.signal_generator(g).stop() for g in cycles), message="stop burst")

    def _camera_magnification(self, camera_id: DeviceId, positions: Mapping[str, AxisPosition]) -> float:
        paths = self._config.optics.paths_to(camera_id, positions)
        mags = [m for path in paths if (m := self._config.magnification(path, positions)) is not None]
        return float(mags[0]) if mags else 1.0

    async def _camera_capture_info(
        self, camera_id: DeviceId, handle: AreaCameraHandle
    ) -> tuple[tuple[float, float], float]:
        profile = self._store.value.profiles[self._active_profile.value]
        positions = {**self._store.value.positions, **profile.positions}
        resolved_positions = {k: v for k, v in positions.items() if isinstance(v, str)}
        magnification = self._camera_magnification(camera_id, resolved_positions)
        sensor = await handle.sensor.get()
        binning = await handle.props.get_value("binning")
        exp_val = await handle.props.get_value("exposure_time_ms")
        b = int(binning) if isinstance(binning, (int, float)) and binning >= 1 else 1
        px_um = (float(sensor.pixel_um.y) * b / magnification, float(sensor.pixel_um.x) * b / magnification)
        exp_ms = float(exp_val) if isinstance(exp_val, (int, float)) else 10.0
        return px_um, exp_ms

    @action(on="preview", verb="snapshot")
    async def snapshot(self, *, save_tiff: bool = True) -> dict[str, Any]:
        """Capture one laser-gated frame per active channel, optionally save calibrated TIFFs, and keep displayed."""
        async with self._stationary_capture("take a snapshot") as (profile, cameras, stage_xyz):
            profile_id = self._active_profile.value
            await self._capture_gated_burst(profile, cameras, 1, slot_key="snapshot", lasers_on=True)
            now = dt.datetime.now()
            snap_dir = self._system.store / self.name / "snapshots" / now.strftime("%Y%m%d")
            pos_part = (
                f"_x{round(stage_xyz[0])}um_y{round(stage_xyz[1])}um_z{round(stage_xyz[2])}um"
                if stage_xyz is not None
                else ""
            )
            channel_of = {cam: ch for ch, cams in profile.channels.items() for cam in cams}
            base_meta = {
                "instrument": self.name,
                "profile_id": profile_id,
                "timestamp": now.isoformat(),
                "stage_xyz_um": list(stage_xyz) if stage_xyz is not None else None,
            }

            async def _process_one(camera_id: DeviceId, handle: AreaCameraHandle) -> tuple[str, dict[str, Any]]:
                ch_id = channel_of[camera_id]
                px_um, exp_ms = await self._camera_capture_info(camera_id, handle)
                fname = (
                    f"snapshot_{now:%Y%m%d_%H%M%S}_{profile_id}_{ch_id}_{camera_id}"
                    f"{pos_part}_{round(exp_ms)}ms.tif"
                )
                meta = {**base_meta, "channel_id": ch_id, "camera_id": camera_id, "exposure_time_ms": exp_ms}
                info = await handle.process_snapshot(
                    slot_key="snapshot",
                    save_path=str(snap_dir / fname) if save_tiff else None,
                    pixel_size_um=px_um,
                    metadata=meta,
                )
                return ch_id, info.model_dump(mode="json")

            processed = dict(
                await gather_all(*(_process_one(cid, h) for cid, h in cameras.items()), message="snapshot")
            )

        return {
            "timestamp": now.isoformat(),
            "profile_id": profile_id,
            "stage_xyz_um": stage_xyz,
            "output_dir": str(snap_dir),
            "frames": processed,
        }

    @action(on="preview", verb="run_snr_diagnostics")
    async def run_snr_diagnostics(self, *, num_frames: int = 32, dark_frames: int = 8) -> dict[str, Any]:
        """Capture stationary signal/dark frames, compute SNR/bleaching diagnostics, and write ``snr_report.html``."""
        if not 2 <= num_frames <= 256:
            raise RejectedError("num_frames must be between 2 and 256")
        if not (dark_frames == 0 or 2 <= dark_frames <= 128):
            raise RejectedError("dark_frames must be 0 or between 2 and 128")

        async with self._stationary_capture("run stationary SNR diagnostics") as (profile, cameras, stage_xyz):
            profile_id = self._active_profile.value
            channel_of = {cam: ch for ch, cams in profile.channels.items() for cam in cams}
            try:
                await self._capture_gated_burst(profile, cameras, num_frames, slot_key="signal", lasers_on=True)
                if dark_frames > 0:
                    await self._capture_gated_burst(profile, cameras, dark_frames, slot_key="dark", lasers_on=False)
                now = dt.datetime.now()
                report_id = f"snr_{now:%Y%m%d_%H%M%S}_{profile_id}"
                out_dir = self._system.store / self.name / "snr_diagnostics" / report_id

                async def _analyze_one(camera_id: DeviceId, handle: AreaCameraHandle) -> tuple[str, CameraSnrAnalysis]:
                    ch_id = channel_of[camera_id]
                    px_um, exp_ms = await self._camera_capture_info(camera_id, handle)
                    sig_buf = await handle.pop_diag_buffer("signal")
                    dark_buf = await handle.pop_diag_buffer("dark") if dark_frames > 0 else None

                    def _decode(buf: dict[str, Any] | None) -> np.ndarray | None:
                        if buf is None:
                            return None
                        raw_bytes = base64.b64decode(buf["data_b64"])
                        return np.frombuffer(raw_bytes, dtype=np.dtype(buf["dtype"])).reshape(tuple(buf["shape"]))

                    sig_stack = _decode(sig_buf)
                    if sig_buf is None or sig_stack is None:
                        return self._raise_missing_snr(camera_id)
                    dark_stack = _decode(dark_buf)
                    eff_px = (
                        float(px_um[0]) * int(sig_buf["gpu_bin_y"]),
                        float(px_um[1]) * int(sig_buf["gpu_bin_x"]),
                    )
                    analysis = await asyncio.to_thread(
                        compute_camera_snr_diagnostics,
                        sig_stack,
                        dark_frames=dark_stack,
                        camera_id=camera_id,
                        channel_id=ch_id,
                        profile_id=profile_id,
                        valid_bits=int(sig_buf["valid_bits"]),
                        exposure_time_ms=exp_ms,
                        pixel_size_um=eff_px,
                        output_dir=out_dir,
                        hardware_binning=int(sig_buf["hardware_binning"]),
                        gpu_bin_y=int(sig_buf["gpu_bin_y"]),
                        gpu_bin_x=int(sig_buf["gpu_bin_x"]),
                        gpu_pre_filter=str(sig_buf["gpu_pre_filter"]),
                        gpu_filter_size=int(sig_buf["gpu_filter_size"]),
                    )
                    return camera_id, analysis

                cam_analyses = dict(
                    await gather_all(*(_analyze_one(cid, h) for cid, h in cameras.items()), message="snr analysis")
                )
            except BaseException:
                with suppress(Exception):
                    await gather_all(*(h.capture_frames_raw(0) for h in cameras.values()), message="release snr")
                raise

        laser_summary = {
            ch_id: {"source": source, "power": profile.power.get(source)}
            for ch_id, lights in profile.channels.items()
            for source in lights.values()
        }
        report_path = await asyncio.to_thread(
            render_snr_html_report,
            report_id=report_id,
            timestamp=now,
            instrument_name=self.name,
            profile_id=profile_id,
            stage_xyz_um=stage_xyz,
            laser_summary=laser_summary,
            cameras=cam_analyses,
            output_dir=out_dir,
        )
        return SnrReportResult(
            report_id=report_id,
            timestamp=now.isoformat(),
            profile_id=profile_id,
            num_frames=num_frames,
            dark_frames=dark_frames,
            stage_xyz_um=stage_xyz,
            output_dir=str(out_dir),
            report_path=str(report_path),
            metrics_path=str(out_dir / "snr_metrics.json"),
            report_url=f"snr-reports/{report_id}",
            cameras={cid: cam.without_previews() for cid, cam in cam_analyses.items()},
        ).model_dump(mode="json")

    @staticmethod
    def _raise_missing_snr(camera_id: DeviceId) -> Any:
        raise RuntimeError(f"No signal frames buffered on camera {camera_id}")

    def get_snr_report_html(self, report_id: str) -> str:
        """Read a previously generated ``snr_report.html`` by ``report_id``."""
        return read_snr_report_html(self._system.store / self.name / "snr_diagnostics", report_id)
