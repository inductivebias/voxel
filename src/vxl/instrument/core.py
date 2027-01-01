import asyncio
import datetime
import getpass
import hashlib
import io
import json
import logging
import math
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Self

import numpy as np
from cloudpathlib import S3Path
from ome_zarr_writer import Compression, ScaleLevel
from pydantic import BaseModel, Field, ValidationError
from vxl_records import (
    AcquisitionManifest,
    AcquisitionOrigin,
    AcquisitionVolume,
    DatasetStatus,
    LocationStatus,
    PlannedVolume,
    StorageSpec,
    TrackerIds,
    VolumeStatus,
    VoxelRecords,
    new_image_id,
    resolve_subject,
)
from vxl_records.models.acquisition import LineScan
from vxlib.asyncio import settle
from vxlib.history import Change, HistoryState, UndoHistory
from vxlib.lifecycle import Teardown  # noqa: TC002 — runtime annotation alias
from vxlib.reactivity import Cell, Computed, Derived, Emitter, ReactiveQuery, Readable, Subscribable
from vxlib.schema import FrozenModel

from rigup import DeviceHandle, DeviceInterface, DeviceProps, PropResults, Result
from vxl.devices.axes import ContinuousAxisHandle, StepMode, TTLStepperConfig
from vxl.devices.axes.continuous import ContinuousScanInfo
from vxl.devices.camera import (
    CameraHandle,
    CaptureState,
    FrameNumbers,
    LiveResamplePlan,
    LiveResampleResult,
    SensorROI,
    StackIdentity,
)
from vxl.devices.camera.base import SnapshotFrameInfo, TriggerMode
from vxl.devices.daq.clocked import EdgePacing, GenerationCountDiscrepancy, Signals
from vxl.devices.daq.recording import FreeRunArm, FreeRunRecording, PositionRecorderHandle, RecordedPass, RecorderArm
from vxl.hal import HAL, CalibratedKeystone, CalibratedPixelSize, ContinuousScan, HardwareTopology
from vxl.preview import PreviewLayer, PreviewSourceEmission, PreviewViewport, preview_source_header
from vxl.preview.protocol import PreviewFrame, StagePosition
from vxl.system import Remote, System, remote_store_fingerprint

from .config import (
    AcquisitionTask,
    Bounds,
    ChannelConfig,
    ChannelPatch,
    InstrumentConfig,
    InstrumentDefaults,
    InstrumentPreset,
    InstrumentState,
    IterationOrder,
    Point2D,
    ProfileConfig,
    ProfilePatch,
    RoutingRule,
    TaskKind,
    TaskPatch,
    WriterPatch,
    XYDefinition,
    XYMode,
    ZRange,
)
from .direct_resample import build_live_resample_plan, write_direct_resample_records
from .errors import (
    InstrumentBusyError,
    OperationRejectedError,
    SettingsPersistenceError,
    StartupError,
    Violation,
    ViolationLoc,
)
from .free_run import (
    EVENTS_FILE,
    FreeRunOutputs,
    FreeRunPassInfo,
    free_run_outputs,
    frozen_sweeps,
    held_gate_signals,
    rest_signals,
    write_events,
)
from .jog import StageJog
from .laser_telemetry import LaserPowerRecorder
from .metadata import ExperimentMetadata, resolve_metadata_class
from .planning import resolve_xy, resolve_z
from .scanning import ContinuousPass, FreeRunPlan, plan_continuous_pass, plan_free_run_pass
from .snr import CameraSnrAnalysis, SnrReportResult, read_snr_report_html, render_snr_html_report
from .stage_camera import PairPictures, calibration_strips
from .store import PROMOTABLE_FIELDS, InstrumentStore

logger = logging.getLogger(__name__)


def _warn_frame_shortfalls(recorded: RecordedPass, counts: dict[str, int], expected: int) -> RecordedPass:
    """Require independent exposure evidence before accepting a camera timeout."""
    warnings = list(recorded.warnings)
    violations = list(recorded.violations)
    for camera_id, count in counts.items():
        if len(recorded.frames.get(camera_id, [])) != count:
            # A violation, not a raise, so scan.json still keeps the recorder evidence.
            violations.append(f"{camera_id}: captured {count} frames but exposure records disagree")
            continue
        warnings.append(f"{camera_id}: expected {expected} exposures, recorded {count}")
        warnings.append(
            f"{camera_id}: retained {count}/{expected} frames after frame timeout; "
            "use scan.json exposure positions to locate missing planes"
        )
    return recorded.model_copy(update={"warnings": warnings, "violations": violations})


def _reconcile_generation_count(
    recorded: RecordedPass, count: GenerationCountDiscrepancy, cameras: set[str], waveforms: set[str], frames: int
) -> RecordedPass:
    """Downgrade a one-cycle AO count shortfall to a warning only when independent records verify capture."""
    # Only camera-trigger waveforms are covered by these independent records.
    verified = (
        count.expected - count.generated == count.samples_per_cycle
        and count.expected == frames * count.samples_per_cycle
        and waveforms == cameras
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
                or bool(event["level"]) != bool(index % 2)
                or not previous_sample < sample < recorded.samples
            ):
                complete = False
                break
            previous_sample = sample
        matching_lines += int(complete)
    return matching_lines >= len(cameras)


async def _sync_camera_scan_direction(cameras: Mapping[str, CameraHandle], direction: Literal[1, -1]) -> None:
    """Hot-swap rolling-shutter readout direction to match serpentine scan direction when supported."""
    target = "Down" if direction == 1 else "Up"
    for camera_id, camera in cameras.items():
        prop = None
        with suppress(Exception):
            prop = (await camera.props.get("scan_direction")).ok.get("scan_direction")
        if prop is not None and prop.value != target and prop.options is not None and target in prop.options:
            res = await camera.props.set(scan_direction=target)
            if "scan_direction" not in res.ok:
                logger.warning("Failed to set scan_direction=%s on camera %s: %s", target, camera_id, res.results)


async def _nominal_calibration(camera: CameraHandle) -> dict[str, Any]:
    """Uncalibrated row timing: no Expose Out delay, and the line time from the readout time over the rows.

    ``sources`` says where each timing value of the pass comes from: ``"nominal"``, ``"reported"`` or
    ``"measured"``. It covers the frame end times too, which are the frame starts plus the exposure time set,
    and the readout order, which is taken to be top-down whatever the camera does.
    """
    line_time_s = 0.0
    readout_order = "top_down"
    readout_order_source = "nominal"
    with suppress(Exception):
        scan_dir = await camera.props.get_value("scan_direction")
        if scan_dir == "Up":
            readout_order = "bottom_up"
            readout_order_source = "reported"
        elif scan_dir == "Down":
            readout_order = "top_down"
            readout_order_source = "reported"
    with suppress(Exception):
        readout_ms = await camera.props.get_value("readout_time_ms")
        try:
            size = await camera.props.get_value("output_frame_size_px")
        except Exception:
            size = await camera.props.get_value("frame_size_px")
        rows = size["y"] if isinstance(size, Mapping) else size.y
        if readout_ms is not None and rows:
            # The time per stored row, after camera and software binning: the resampler delays each row of
            # the dataset by its index times this. The dataset's acquisition record
            # (tform/voxel/acquisition.json) gives the time per sensor row instead, which is smaller by both
            # binning factors.
            line_time_s = float(readout_ms) / 1000 / int(rows)
    return {
        "delta_s": 0.0,
        "line_time_s": line_time_s,
        "readout_order": readout_order,
        "source": "nominal",
        "sources": {
            "delta_s": "nominal",
            "line_time_s": "nominal",
            "readout_order": readout_order_source,
            "frame_end_s": "nominal",
        },
    }


async def _gather_hardware[T](*calls: Awaitable[T]) -> list[T]:
    """Finish every hardware call before reporting failures, so cleanup cannot race preparation."""
    results = await asyncio.gather(*calls, return_exceptions=True)
    if errors := [result for result in results if isinstance(result, BaseException)]:
        raise BaseExceptionGroup("Hardware operations failed", errors)
    return [result for result in results if not isinstance(result, BaseException)]


# How long a continuous pass may sit stopped short of its frames before it fails.
_PASS_STOP_GRACE_S = 1.0
_RECORDER_FINISH_TIMEOUT_S = 5.0
# How long free-running cameras may take to end their batch after stop_batch.
_FREE_RUN_STOP_TIMEOUT_S = 15.0
DEFAULT_DARK_FRAME_POST_SCAN_THRESHOLD_S = 600.0


@dataclass
class _DarkfieldTracker:
    """Tracks before/after dark-frame state for one ``(task, profile)`` group."""

    first_volume_index: int
    frames: int
    before_acquired_at: str
    threshold_s: float
    scan_started_mono: float = field(default_factory=time.monotonic)
    after_acquired_at: str | None = None
    task_scan_duration_s: float | None = None
    completed_volumes: list[int] = field(default_factory=list)

    def _paths(self, volume_index: int, profile_id: str, channel_id: str, tag: str) -> tuple[str, str]:
        vol_dir = f"{self.first_volume_index + 1:06d}"
        acq = f"volumes/{vol_dir}/{profile_id}/{channel_id}.ome.zarr/dark/{tag}.ome.zarr"
        rel = (
            f"dark/{tag}.ome.zarr"
            if volume_index == self.first_volume_index
            else f"../../../{vol_dir}/{profile_id}/{channel_id}.ome.zarr/dark/{tag}.ome.zarr"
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
        """Shared scalars plus per-channel paths; ``acquisition_*`` paths are relative to the acquisition root."""
        return {
            **self._base_meta(),
            "channels": {ch_id: self.channel_meta(volume_index, profile_id, ch_id) for ch_id in channel_ids},
        }


@dataclass
class _PassProgress:
    """What a continuous pass has armed so far, so teardown undoes exactly that."""

    prepared: bool = False
    recording: bool = False
    moving: bool = False
    moving_y: bool = False
    moving_z: bool = False
    finished: bool = False
    gates_held: bool = False
    """A free-run pass loaded held laser gates that must return to rest."""


def _write_json(target: Path | S3Path, payload: Mapping[str, Any]) -> None:
    if isinstance(target, Path):
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{json.dumps(payload, indent=2)}\n", encoding="utf-8")


async def _disable_lasers_and_halt(
    chans: Sequence["Illumination"], axis: ContinuousAxisHandle, *, halt: bool
) -> tuple[list[Any], list[Exception]]:
    """Disable every laser output, halting the scan axis in the same moment when ``halt`` is set.

    Returns the per-channel results and any halt failure.
    """
    disabling = asyncio.gather(*(ch.disable_laser_output() for ch in chans), return_exceptions=True)
    if not halt:
        return await disabling, []
    results, halted = await asyncio.gather(disabling, axis.halt(), return_exceptions=True)
    if isinstance(results, BaseException):
        raise results
    if isinstance(halted, BaseException):
        logger.error("cleanup: halting the scan axis failed", exc_info=halted)
        return results, [halted if isinstance(halted, Exception) else RuntimeError(str(halted))]
    return results, []


class AcquisitionRequest(BaseModel):
    """Parameters of an acquisition run. Shared by the instrument API and web request body."""

    storage: StorageSpec
    task_ids: list[str] | None = None
    operator: str | None = None
    continue_on_error: bool | None = None
    acquire_dark_frames: bool | None = None
    dark_frame_count: int | None = Field(default=None, ge=1, le=4096)


class AcquisitionPhase(StrEnum):
    """The current operational phase of an active acquisition."""

    POSITIONING = "positioning"
    CONFIGURING = "configuring"
    CAPTURING = "capturing"
    FINALIZING = "finalizing"
    PAUSED = "paused"
    STOPPING = "stopping"


class ActiveAcquisition(FrozenModel):
    """Transient execution progress linked to a durable acquisition manifest."""

    id: uuid.UUID
    manifest_revision: int = Field(ge=1)
    volume_index: int = Field(ge=0)
    phase: AcquisitionPhase
    pause_requested: bool = False
    frames_captured: int = Field(default=0, ge=0)
    raw_gb_s: float | None = None
    compressed_gb_s: float | None = None


class IdleActivity(FrozenModel):
    """No preview or capture is running."""

    kind: Literal["idle"] = "idle"


class PreviewActivity(FrozenModel):
    """Preview streams the listed channels."""

    kind: Literal["preview"] = "preview"
    channels: tuple[str, ...] = Field(min_length=1)


class CaptureActivity(FrozenModel):
    """A capture owns the hardware and streams the channels of the volume it is capturing."""

    kind: Literal["capture"] = "capture"
    channels: tuple[str, ...] = ()  # empty until the first volume is configured
    acquisition: ActiveAcquisition | None = None  # None until the durable manifest exists


# What the instrument is doing: the single source for preview and capture state.
Activity = Annotated[IdleActivity | PreviewActivity | CaptureActivity, Field(discriminator="kind")]


class SnapshotResult(FrozenModel):
    """Result returned by :meth:`Instrument.snapshot`."""

    timestamp: str
    profile_id: str
    stage_xyz_um: tuple[float, float, float] | None = None
    output_dir: str
    frames: dict[str, SnapshotFrameInfo]


class StageCameraCalibrationInfo(FrozenModel):
    """One of an instrument's stage-to-camera calibrations: its file's ID and the run and task it came from."""

    calibration_id: str
    acquired_at: str | None = None
    run_id: str | None = None
    task: str | None = None
    cameras: list[str] = Field(default_factory=list)
    has_offsets: bool = False
    has_keystone: bool = False
    report_url: str | None = None


class ScoutJobStatus(FrozenModel):
    """Status snapshot of an active or most-recent background scout sweep."""

    running: bool = False
    rows_done: int = 0
    rows_total: int = 0
    current_x_um: float | None = None
    current_y_um: float | None = None
    current_z_um: float | None = None
    z_positions_um: list[float] = Field(default_factory=list)
    on_tissue: bool | None = None
    latest_snr: float | None = None
    elapsed_s: float = 0.0
    eta_s: float | None = None
    samples_count: int = 0
    latest_overview_id: str | None = None
    strips_planned: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class Channel:
    """Runtime handles for one protocol channel.

    The channel config remains canonical in :class:`InstrumentState`; this object only holds the
    stable hardware handles resolved from that config.
    """

    uid: str
    camera: CameraHandle


@dataclass(frozen=True)
class Illumination:
    """One profile-selected laser, independent of every detection channel."""

    uid: str
    laser: DeviceHandle

    async def prepare_laser(self, modulation_mode: str) -> None:
        """Establish the profile's modulation mode with output inhibited."""
        await self.disable_laser_output()
        mode = self.laser.props.cached_model("modulation_mode")
        if mode is None or mode.value != modulation_mode:
            await self.laser.call("source_disable")
            await self.laser.call("set_modulation_mode", modulation_mode)
        await self.laser.call("source_enable", wait=True)

    async def enable_laser_output(self) -> None:
        """Permit output, waiting for deferred startup in source-only implementations."""
        await self.laser.call("output_enable", wait=True)

    async def disable_laser_output(self) -> None:
        """Inhibit output while retaining source permission."""
        await self.laser.call("output_disable")


def _error_text(error: BaseException) -> str:
    """An error's message, with an exception group's member messages in place of its summary."""
    if isinstance(error, BaseExceptionGroup):
        return "; ".join(_error_text(member) for member in error.exceptions)
    return str(error)


class Instrument:
    """An opened instrument: hardware, persisted acquisition state, and active-profile orchestration."""

    def __init__(self, store: InstrumentStore, *, records: VoxelRecords, system: System | None = None) -> None:
        self._cleanup_errors: list[Exception] = []
        """Construct an instrument from its store without opening hardware."""
        self._hal = HAL(store.config.hal, name=store.home.name)
        self._store = store
        self._records = records
        self._system = system if system is not None else System()
        self._remote_stores: dict[str, Remote] = {}
        self._active_profile_id = Cell[str](next(iter(self._store.value.imaging.profiles)))
        # Channels the user turned off for preview; reset whenever the active profile changes.
        self._preview_excluded = Cell[frozenset[str]](frozenset())
        self._preview_channels = Computed[tuple[str, ...]](
            self._store,
            self._active_profile_id,
            self._preview_excluded,
            fn=self._compute_preview_channels,
        )
        self._channels: dict[str, Channel] = {}
        self._preview_unsubs: list[Teardown] = []
        self._device_unsubs: list[Teardown] = []
        self._device_props_updates = Emitter[tuple[str, DeviceProps]]()
        self._preview = Emitter[PreviewSourceEmission]()
        self._stream_revision = Cell(0)
        self._preview_source_ids: dict[str, str] = {}
        self._preview_positions: dict[str, dict[int, StagePosition | None]] = {}
        self._viewport = PreviewViewport()
        self._activity = Cell[Activity](IdleActivity())
        self._busy = Derived(self._activity, fn=lambda activity: isinstance(activity, CaptureActivity))
        self._lock = asyncio.Lock()  # Serializes the hardware-driving state machine(s)
        self._history = UndoHistory()
        self._acq_task: asyncio.Task[None] | None = None  # the in-flight acquisition run, if any
        self._scout_task: asyncio.Task[None] | None = None
        self._scout_state: dict[str, Any] | None = None
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._continue_on_error_next = False
        self._jog = StageJog(
            lambda: {"x": self._hal.stage.x, "y": self._hal.stage.y, "z": self._hal.stage.z},
            busy=self._busy,
        )
        self._snapshot_active = False
        self._dark_frame_post_scan_threshold_s = DEFAULT_DARK_FRAME_POST_SCAN_THRESHOLD_S
        self.fov: ReactiveQuery[tuple[float, float]] = ReactiveQuery(fn=self._compute_current_fov)
        self.profile_fovs = Computed[dict[str, dict[str, Bounds]]](
            self._store,
            fn=self._compute_profile_fovs,
        )
        self.planned_volumes = Computed[list[PlannedVolume]](
            self._store,
            self.profile_fovs,
            fn=self._compute_volumes,
        )

    @classmethod
    def from_path(cls, home: Path | str, *, records: VoxelRecords, system: System | None = None) -> Self:
        """Load an instrument from disk without opening hardware."""
        return cls(InstrumentStore.load(home), records=records, system=system)

    @property
    def path(self) -> Path:
        """The instrument's on-disk home (``<name>.voxel/``)."""
        return self._store.home

    @property
    def config_path(self) -> Path:
        """The instrument's config file path (``<name>.voxel/config.yaml``)."""
        return self._store.home / "config.yaml"

    @property
    def config(self) -> InstrumentConfig:
        """The current persisted hardware definition and defaults."""
        return self._store.config

    @property
    def hardware_config(self) -> HardwareTopology:
        """Hardware topology without runtime device handles."""
        return self._hal.topology

    @property
    def hal_config(self) -> Readable[HardwareTopology]:
        """Persisted HAL topology as a reactive view, updated by ``update_optics``."""
        return self._store.hal_config

    @property
    def state(self) -> Readable[InstrumentState]:
        """Committed acquisition state as a read-only reactive view."""
        return self._store

    @property
    def default(self) -> Readable[InstrumentDefaults]:
        """Persisted defaults, updated by ``save_as_default``."""
        return self._store.default

    @property
    def active_profile_id(self) -> Readable[str]:
        """The selected profile's ID."""
        return self._active_profile_id

    @property
    def active_profile(self) -> ProfileConfig:
        """The selected profile's configuration."""
        return self._store.value.imaging.profiles[self._active_profile_id.value]

    @property
    def active_channels(self) -> Mapping[str, Channel]:
        """Runtime channels used by the active profile."""
        return {ch_id: self._channels[ch_id] for ch_id in self.active_profile.channels if ch_id in self._channels}

    @property
    def activity(self) -> Readable[Activity]:
        """What the instrument is doing: idle, previewing, or capturing, with that activity's details."""
        return self._activity

    @property
    def busy(self) -> Readable[bool]:
        """Whether a capture owns the hardware, so manual changes are rejected."""
        return self._busy

    @property
    def preview_channels(self) -> Readable[tuple[str, ...]]:
        """Active-profile channels that preview runs, in profile order."""
        return self._preview_channels

    @property
    def history(self) -> Readable[HistoryState]:
        """Next undo/redo labels for this instrument session."""
        return self._history.state

    @property
    def preview(self) -> Subscribable[PreviewSourceEmission]:
        """Mapped preview frames emitted by the instrument."""
        return self._preview

    @property
    def stream_revision(self) -> Readable[int]:
        """Session-local revision of the camera streams; it changes whenever earlier frames become stale."""
        return self._stream_revision

    @property
    def device_props(self) -> dict[str, DeviceProps]:
        """Latest successful property observations for every open device."""
        return {device_id: handle.props.cache for device_id, handle in self._hal.devices.items()}

    @property
    def device_interfaces(self) -> Mapping[str, DeviceInterface]:
        """Device interfaces discovered during startup."""
        return self._hal.device_interfaces

    @property
    def device_props_updates(self) -> Subscribable[tuple[str, DeviceProps]]:
        """Complete device property snapshots paired with their device IDs."""
        return self._device_props_updates

    @property
    def remote_stores(self) -> Mapping[str, Remote]:
        """Object stores configured identically on this process and every open camera host."""
        return dict(self._remote_stores)

    async def open(self) -> None:
        """Open hardware, validate compatibility, and apply the selected profile."""
        try:
            async with self._lock:
                await self._hal.open()
                self._device_unsubs = [
                    handle.props.subscribe(
                        lambda props, device_id=device_id: self._device_props_updates.emit((device_id, props))
                    )
                    for device_id, handle in self._hal.devices.items()
                ]
                for camera in self._hal.cameras.values():
                    for prop in (camera.pixel_size_um, camera.sensor_size_px):
                        self._device_unsubs.append(prop.subscribe(lambda _: self.profile_fovs.refresh()))
                await self._refresh_device_props()
                await self._validate_continuous_scan()
                self._validate_startup()
                self._channels = self._build_channels()
                await self._inhibit_laser_outputs()
                await self._discover_remote_stores()
                for camera in self._hal.cameras.values():
                    self.fov.add_triggers(camera.frame_area_um)
                await self._apply_profile(self._active_profile_id.value)
                for cam_id, camera in self._hal.cameras.items():
                    await self._subscribe_camera(cam_id, camera)
                await self.profile_fovs.refresh()
                await self.planned_volumes.refresh()
        except BaseException:
            try:
                await self.close()
            except Exception:
                logger.exception("Failed to clean up instrument after startup error")
            raise

    async def close(self) -> None:
        """Stop preview, close hardware, and clear history while retaining the selected profile."""
        await self._jog.stop()
        if self._scout_task is not None and not self._scout_task.done():
            self.cancel_scout()
            self._scout_task.cancel()
            with suppress(asyncio.CancelledError):
                await settle(self._scout_task)
        self._scout_task = None
        await self.stop_acquisition()
        self._preview_source_ids.clear()
        self._preview_positions.clear()
        for unsub in self._device_unsubs:
            unsub()
        self._device_unsubs = []
        results = list(await asyncio.gather(self.stop_preview(), return_exceptions=True))
        results.extend(
            await asyncio.gather(
                *(laser.call("source_disable") for laser in self._hal.lasers.values()), return_exceptions=True
            )
        )
        for unsub in self._preview_unsubs:
            unsub()
        self._preview_unsubs = []
        self.fov.clear_triggers()
        await self._hal.close()
        self._cleanup_errors.clear()
        await self._activity.set(IdleActivity())
        self._channels = {}
        self._remote_stores = {}
        async with self._lock:
            await self._history.clear()
        if errors := [result for result in results if isinstance(result, BaseException)]:
            raise BaseExceptionGroup("Instrument shutdown failed", errors)

    def _require_connected_hardware(self) -> None:
        offline = sorted(uid for uid, interface in self._hal.device_interfaces.items() if interface.is_fallback)
        if offline:
            raise OperationRejectedError(
                f"Hardware unavailable: {', '.join(offline)}. Power on the devices and reopen the instrument."
            )

    async def start_preview(self) -> None:
        """Start preview for the preview channels."""
        async with self._lock:
            await self._start_preview()

    async def stop_preview(self) -> None:
        """Stop preview if it is running."""
        async with self._lock:
            await self._stop_preview()

    async def _require_settled_routes(self, action: str) -> None:
        routing = self._hal.routing
        current = await asyncio.gather(*(dim.current_route() for dim in routing.values()))
        if unsettled := [uid for uid, route in zip(routing, current, strict=True) if route is None]:
            raise OperationRejectedError(f"Select a known, settled route before {action}: {', '.join(unsettled)}")

    @asynccontextmanager
    async def _stationary_capture(
        self, action: str
    ) -> AsyncIterator[tuple[list[Channel], list[Illumination], tuple[float, float, float] | None]]:
        """Lock instrument, prepare stationary hardware, and guard ``_snapshot_active``."""
        async with self._lock:
            self._require_connected_hardware()
            self._ensure_not_busy(action)
            if isinstance(self._activity.value, PreviewActivity):
                await self._stop_preview()
            channels = self.active_channels
            chans = [channels[uid] for uid in self._preview_channels.value if uid in channels] or list(
                channels.values()
            )
            if not chans:
                raise OperationRejectedError(f"No active channels available to {action}")
            await self._require_settled_routes(action)
            stage = self._hal.stage
            x, y, z = await asyncio.gather(stage.x.position.get(), stage.y.position.get(), stage.z.position.get())
            stage_xyz = (float(x), float(y), float(z)) if all(math.isfinite(v) for v in (x, y, z)) else None
            profile = self.active_profile
            laser_chans = self._profile_lasers(profile)
            await self._inhibit_laser_outputs()
            await _gather_hardware(*(ch.prepare_laser(profile.lasers[ch.laser.uid]) for ch in laser_chans))

            async def _reset_stepper() -> None:
                with suppress(NotImplementedError, RuntimeError):
                    await stage.scanning_axis.reset_ttl_stepper()

            await asyncio.gather(self._apply_signals(), self._reset_preview(), _reset_stepper())
            self._snapshot_active = True
            try:
                yield chans, laser_chans, stage_xyz
            finally:
                self._snapshot_active = False

    async def _capture_gated_burst(
        self,
        chans: Sequence[Channel],
        laser_chans: Sequence[Illumination],
        num_frames: int,
        *,
        slot_key: str,
        lasers_on: bool = True,
    ) -> None:
        """Arm cameras, optionally gate lasers on, trigger ``num_frames``, and inhibit lasers immediately."""
        captured = body_failed = False
        try:
            # Arm inside the try: if one camera fails, the not-captured cleanup frees the ones that armed.
            await _gather_hardware(*(ch.camera.arm_capture(num_frames) for ch in chans))
            if lasers_on:
                await _gather_hardware(*(ch.enable_laser_output() for ch in laser_chans))
                await asyncio.sleep(0.015)  # allow APC laser modulation loop to settle before exposure
            await self._start_signal_generators()
            captured = True
            await _gather_hardware(*(ch.camera.capture_frames_raw(num_frames, slot_key=slot_key) for ch in chans))
        except BaseException:
            body_failed = True  # let the original error propagate; cleanup failures below are only logged
            raise
        finally:
            laser_error: Exception | None = None
            if lasers_on:
                try:
                    await self._inhibit_laser_outputs()
                except Exception as exc:
                    logger.exception("Failed to inhibit laser outputs after gated capture")
                    laser_error = exc
            try:
                await self._stop_signal_generators()
            except Exception:
                logger.exception("Failed to stop signal generators after gated capture")
            if not captured:
                with suppress(Exception):
                    await _gather_hardware(*(ch.camera.capture_frames_raw(0) for ch in chans))
            if laser_error is not None and not body_failed:
                raise laser_error

    def _camera_optics_metadata(self, camera_id: str) -> dict[str, Any]:
        """Structured optics & pixel-size metadata (theoretical and measured) for one detection camera."""
        det = self._hal.topology.detection.get(camera_id)
        optics = self._hal.topology.optics
        meta: dict[str, Any] = (
            optics.describe_camera(det.tube_lens if det is not None else None) if optics is not None else {}
        )
        if det is None:
            return meta
        meta["magnification"] = det.magnification
        cam = self._hal.cameras.get(camera_id)
        sensor_px = cam.pixel_size_um.value if cam is not None else None
        theoretical = (
            {"row": float(sensor_px.y / det.magnification), "column": float(sensor_px.x / det.magnification)}
            if sensor_px is not None
            else None
        )
        if theoretical is not None:
            meta["theoretical_pixel_size_um"] = theoretical
        if (cal := det.calibrated_pixel_size_um) is not None:
            measured = {"row": float(cal.row_um), "column": float(cal.col_um)}
            meta["measured_pixel_size_um"] = measured
            meta["effective_pixel_size_um"] = measured
            meta["pixel_size_source"] = "calibrated"
            if cal.calibration_id is not None:
                meta["calibration_id"] = cal.calibration_id
            if cal.sha256 is not None:
                meta["calibration_sha256"] = cal.sha256
            if cal.sensor_to_stage is not None:
                meta["sensor_to_stage"] = cal.sensor_to_stage
            if cal.keystone is not None:
                meta["keystone"] = cal.keystone.model_dump(mode="json")
            if cal.reference_camera is not None:
                meta["reference_camera"] = cal.reference_camera
            if cal.offset_origin_um is not None:
                meta["offset_origin_um"] = cal.offset_origin_um
            if cal.offset_center_um is not None:
                meta["offset_center_um"] = cal.offset_center_um
            if cal.accepted_at is not None:
                meta["calibration_accepted_at"] = cal.accepted_at
            if (optics is not None and cal.o3 is not None and cal.o3 != optics.o3) or (
                cal.tube_lens is not None and cal.tube_lens != det.tube_lens
            ):
                meta["calibration_optics_mismatch"] = True
        else:
            if theoretical is not None:
                meta["effective_pixel_size_um"] = theoretical
            meta["pixel_size_source"] = "theoretical"
        return meta

    def _camera_frame_extent_um(self, camera_id: str, frame_area_um: Any) -> tuple[float, float]:
        """Convert sensor-space ROI ``frame_area_um`` into sample-space ``(width_um, height_um)``."""
        det = self._hal.topology.detection[camera_id]
        if (cal := det.calibrated_pixel_size_um) is not None:
            cam = self._hal.cameras.get(camera_id)
            sensor_px = cam.pixel_size_um.value if cam is not None else None
            if sensor_px is not None and sensor_px.x > 0 and sensor_px.y > 0:
                return (
                    float(frame_area_um.x * cal.col_um / sensor_px.x),
                    float(frame_area_um.y * cal.row_um / sensor_px.y),
                )
        return (float(frame_area_um.x / det.magnification), float(frame_area_um.y / det.magnification))

    async def _apply_topology_update(self, candidate: HardwareTopology) -> HardwareTopology:
        """Persist an updated topology to ``config.yaml`` and refresh magnification/pixel-size derived state."""
        updated_hal = await self._store.update_hal(candidate)
        self._hal.update_topology(updated_hal)
        await self.profile_fovs.refresh()
        if self._hal.cameras:
            await self.fov.get()
        return updated_hal

    async def update_optics(
        self,
        *,
        o3: str | None = None,
        tube_lenses: Mapping[str, str] | None = None,
    ) -> HardwareTopology:
        """Update the installed O3 objective and/or per-camera tube lenses, persist to ``config.yaml``,
        and recompute all magnification-dependent pixel sizes, FOVs, and planned volumes."""
        async with self._lock:
            self._ensure_not_busy("update optics")
            topology = self._hal.topology
            optics = topology.optics
            if optics is None:
                raise OperationRejectedError("Instrument has no hal.optics catalog configured.")
            if o3 is not None and o3 not in optics.objectives:
                raise OperationRejectedError(f"Unknown O3 objective '{o3}' (available: {sorted(optics.objectives)}).")
            new_optics = optics.model_copy(update={"o3": o3}) if o3 is not None else optics

            new_detection = dict(topology.detection)
            for camera_id, tl in (tube_lenses or {}).items():
                if camera_id not in new_detection:
                    raise OperationRejectedError(f"Unknown detection camera '{camera_id}'.")
                if tl not in new_optics.tube_lenses:
                    raise OperationRejectedError(
                        f"Unknown tube lens '{tl}' (available: {sorted(new_optics.tube_lenses)})."
                    )
                new_detection[camera_id] = new_detection[camera_id].model_copy(update={"tube_lens": tl})

            # `HardwareTopology` derives `detection[cam].magnification` for every camera with a `tube_lens`.
            # Accepted calibrated pixel sizes remain active until explicitly cleared (UI warns on mismatch).
            candidate = topology.model_copy(update={"optics": new_optics, "detection": new_detection})
            return await self._apply_topology_update(candidate)

    async def accept_stage_camera_calibration(
        self, calibration_id: str, *, camera_ids: Sequence[str] | None = None
    ) -> HardwareTopology:
        """Accept measured sensor pixel sizes from a stage-to-camera calibration into ``config.yaml``."""
        async with self._lock:
            self._ensure_not_busy("accept calibration")
            if calibration_id not in {path.stem for path in self._stage_camera_dir.glob("stage-camera-*.json")}:
                raise FileNotFoundError(f"Stage-to-camera calibration '{calibration_id}' not found")
            cal_path = self._stage_camera_dir / f"{calibration_id}.json"
            raw_bytes = cal_path.read_bytes()
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            record = json.loads(raw_bytes.decode("utf-8"))
            cameras = record.get("cameras")
            if not isinstance(cameras, dict) or not cameras:
                raise OperationRejectedError(f"Calibration '{calibration_id}' contains no solved cameras.")
            topology = self._hal.topology
            selected = list(cameras.keys()) if camera_ids is None else list(camera_ids)
            new_detection = dict(topology.detection)
            accepted_at = datetime.datetime.now(tz=datetime.UTC).isoformat()
            o3_id = topology.optics.o3 if topology.optics is not None else None
            offsets_by_cam = {
                str(entry["camera"]): entry
                for entry in record.get("camera_offsets") or []
                if isinstance(entry, dict) and isinstance(entry.get("camera"), str)
            }
            applied = 0
            for cam_id in selected:
                if cam_id not in new_detection:
                    if camera_ids is not None:
                        raise OperationRejectedError(f"Unknown detection camera '{cam_id}'.")
                    continue
                cam_record = cameras.get(cam_id)
                px = (
                    (cam_record or {}).get("geometry", {}).get("sensor_pixel_um")
                    if isinstance(cam_record, dict)
                    else None
                )
                if not isinstance(px, dict) or "row" not in px or "column" not in px:
                    raise OperationRejectedError(
                        f"Calibration '{calibration_id}' has no measured sensor_pixel_um for '{cam_id}'."
                    )
                sensor_to_stage = None
                keystone_model: CalibratedKeystone | None = None
                if isinstance(cam_record, dict):
                    raw_s2s = cam_record.get("sensor_to_stage")
                    raw_c2s = cam_record.get("camera_to_stage")
                    if (
                        isinstance(raw_s2s, list)
                        and len(raw_s2s) == 3
                        and all(isinstance(r, list) and len(r) == 2 for r in raw_s2s)
                    ):
                        sensor_to_stage = [[float(r[0]), float(r[1])] for r in raw_s2s]
                    elif (
                        isinstance(raw_c2s, list)
                        and len(raw_c2s) == 3
                        and all(isinstance(r, list) and len(r) == 3 for r in raw_c2s)
                    ):
                        sensor_to_stage = [[float(r[1]), float(r[2])] for r in raw_c2s]
                    raw_ks = cam_record.get("keystone")
                    if isinstance(raw_ks, dict):
                        with suppress(ValueError, TypeError, KeyError):
                            keystone_model = CalibratedKeystone(
                                center_yx_px=[float(v) for v in raw_ks["center_yx_px"]],
                                scale_yx_px=[float(v) for v in raw_ks["scale_yx_px"]],
                                row_coeffs_px=[float(v) for v in raw_ks["row_coeffs_px"]],
                                col_coeffs_px=[float(v) for v in raw_ks["col_coeffs_px"]],
                                joint_sensor_to_stage=[
                                    [float(r[0]), float(r[1])] for r in raw_ks["joint_sensor_to_stage"]
                                ],
                            )
                det = new_detection[cam_id]
                offset_entry = offsets_by_cam.get(cam_id)
                ref_cam = (
                    str(offset_entry["reference"])
                    if offset_entry is not None and isinstance(offset_entry.get("reference"), str)
                    else None
                )
                raw_off_org = offset_entry.get("offset_origin_um") if offset_entry is not None else None
                raw_off_ctr = offset_entry.get("offset_center_um") if offset_entry is not None else None
                off_org = (
                    [float(v) for v in raw_off_org]
                    if isinstance(raw_off_org, list)
                    and len(raw_off_org) == 3
                    and all(isinstance(v, int | float) for v in raw_off_org)
                    else None
                )
                off_ctr = (
                    [float(v) for v in raw_off_ctr]
                    if isinstance(raw_off_ctr, list)
                    and len(raw_off_ctr) == 3
                    and all(isinstance(v, int | float) for v in raw_off_ctr)
                    else None
                )
                new_detection[cam_id] = det.model_copy(
                    update={
                        "calibrated_pixel_size_um": CalibratedPixelSize(
                            row_um=float(px["row"]),
                            col_um=float(px["column"]),
                            calibration_id=calibration_id,
                            sha256=sha256,
                            sensor_to_stage=sensor_to_stage,
                            keystone=keystone_model,
                            accepted_at=accepted_at,
                            o3=o3_id,
                            tube_lens=det.tube_lens,
                            reference_camera=ref_cam,
                            offset_origin_um=off_org,
                            offset_center_um=off_ctr,
                        )
                    }
                )
                applied += 1
            if applied == 0:
                raise OperationRejectedError(
                    f"Calibration '{calibration_id}' matched none of this instrument's detection cameras."
                )
            candidate = topology.model_copy(update={"detection": new_detection})
            return await self._apply_topology_update(candidate)

    async def clear_calibrated_pixel_size(self, camera_id: str) -> HardwareTopology:
        """Clear a camera's accepted measured pixel size so it reverts to optical theoretical pixel size."""
        async with self._lock:
            self._ensure_not_busy("clear calibrated pixel size")
            topology = self._hal.topology
            if camera_id not in topology.detection:
                raise OperationRejectedError(f"Unknown detection camera '{camera_id}'.")
            new_detection = dict(topology.detection)
            new_detection[camera_id] = new_detection[camera_id].model_copy(update={"calibrated_pixel_size_um": None})
            candidate = topology.model_copy(update={"detection": new_detection})
            return await self._apply_topology_update(candidate)

    async def _camera_capture_info(self, cam: CameraHandle) -> tuple[tuple[float, float], float]:
        """Return the sample-space (y, x) pixel size in µm and the exposure in ms for a stationary capture.

        A snapshot is not part of a plan, so there is no ``LineScan.camera_sampling_yz`` to resolve; use the
        effective (calibrated if present, else magnification-derived) pixel size including hardware binning.
        """
        det = self._hal.topology.detection[cam.uid]
        pixel_size, binning, exp_val = await asyncio.gather(
            cam.pixel_size_um.get(), cam.props.get_value("binning"), cam.props.get_value("exposure_time_ms")
        )
        b = int(binning) if isinstance(binning, (int, float)) and binning >= 1 else 1
        eff_y, eff_x = det.effective_pixel_size_um(pixel_size.y, pixel_size.x)
        px_um = (eff_y * b, eff_x * b)
        if not isinstance(exp_val, (int, float)):
            logger.warning("Camera %s returned exposure_time_ms=%r; recording 10 ms", cam.uid, exp_val)
            return px_um, 10.0
        return px_um, float(exp_val)

    async def _laser_summary(self, laser_chans: Sequence[Illumination]) -> dict[str, dict[str, Any]]:
        lasers = self.active_profile.lasers
        fields = ("wavelength", "source_power_setpoint_mw", "output_level_percent")
        results = await asyncio.gather(*(ch.laser.props.get(*fields) for ch in laser_chans))
        return {
            ch.uid: {
                **{k: res.ok[k].value if k in res.ok else None for k in fields},
                "modulation_mode": lasers.get(ch.uid, "software"),
            }
            for ch, res in zip(laser_chans, results, strict=True)
        }

    async def snapshot(self, *, save_tiff: bool = True) -> SnapshotResult:
        """Capture one laser-gated frame per active channel, optionally save calibrated TIFFs, and keep displayed."""
        async with self._stationary_capture("take a snapshot") as (chans, laser_chans, stage_xyz):
            profile_id = self._active_profile_id.value
            await self._capture_gated_burst(chans, laser_chans, 1, slot_key="snapshot", lasers_on=True)
            now = datetime.datetime.now()
            snap_dir = self._system.store / self.path.stem / "snapshots" / now.strftime("%Y%m%d")
            pos_part = (
                f"_x{round(stage_xyz[0])}um_y{round(stage_xyz[1])}um_z{round(stage_xyz[2])}um"
                if stage_xyz is not None
                else ""
            )
            base_meta = {
                "instrument": self.path.stem,
                "profile_id": profile_id,
                "timestamp": now.isoformat(),
                "stage_xyz_um": list(stage_xyz) if stage_xyz is not None else None,
                "lasers": await self._laser_summary(laser_chans),
            }

            async def _process_one(ch: Channel) -> tuple[str, SnapshotFrameInfo]:
                px_um, exp_ms = await self._camera_capture_info(ch.camera)
                fname = (
                    f"snapshot_{now:%Y%m%d_%H%M%S}_{profile_id}_{ch.uid}_{ch.camera.uid}"
                    f"{pos_part}_{round(exp_ms)}ms.tif"
                )
                meta = {
                    **base_meta,
                    "channel_id": ch.uid,
                    "camera_id": ch.camera.uid,
                    "exposure_time_ms": exp_ms,
                    "pixel_size_um": list(px_um),
                    "optics": self._camera_optics_metadata(ch.camera.uid),
                }
                info = await ch.camera.process_snapshot(
                    slot_key="snapshot",
                    save_path=str(snap_dir / fname) if save_tiff else None,
                    pixel_size_um=px_um,
                    metadata=meta,
                )
                return ch.uid, info

            processed = await _gather_hardware(*(_process_one(ch) for ch in chans))

        logger.info("Captured single-frame snapshot (%d channels) -> %s", len(chans), snap_dir)
        return SnapshotResult(
            timestamp=now.isoformat(),
            profile_id=profile_id,
            stage_xyz_um=stage_xyz,
            output_dir=str(snap_dir),
            frames=dict(processed),
        )

    async def run_snr_diagnostics(
        self, *, num_frames: int = 32, dark_frames: int = 8, report_url_for: Callable[[str], str] | None = None
    ) -> SnrReportResult:
        """Capture stationary signal/dark frames, compute SNR/bleaching diagnostics, and write ``snr_report.html``."""
        if not 2 <= num_frames <= 256:
            raise OperationRejectedError("num_frames must be between 2 and 256")
        if not (dark_frames == 0 or 2 <= dark_frames <= 128):
            raise OperationRejectedError("dark_frames must be 0 or between 2 and 128")

        async with self._stationary_capture("run stationary SNR diagnostics") as (chans, laser_chans, stage_xyz):
            profile_id = self._active_profile_id.value
            try:
                await self._capture_gated_burst(chans, laser_chans, num_frames, slot_key="signal", lasers_on=True)
                if dark_frames > 0:
                    await self._capture_gated_burst(chans, laser_chans, dark_frames, slot_key="dark", lasers_on=False)
                now = datetime.datetime.now()
                report_id = f"snr_{now:%Y%m%d_%H%M%S}_{profile_id}"
                out_dir = self._system.store / self.path.stem / "snr_diagnostics" / report_id

                async def _analyze_one(ch: Channel) -> tuple[str, CameraSnrAnalysis]:
                    px_um, exp_ms = await self._camera_capture_info(ch.camera)
                    return ch.camera.uid, await ch.camera.analyze_snr_buffer(
                        output_dir=str(out_dir),
                        channel_id=ch.uid,
                        profile_id=profile_id,
                        pixel_size_um=px_um,
                        exposure_ms=exp_ms,
                    )

                cam_analyses = dict(await _gather_hardware(*(_analyze_one(ch) for ch in chans)))
            except BaseException:
                # Release any signal/dark stack still buffered on a camera (up to GBs per camera).
                with suppress(Exception):
                    await _gather_hardware(*(ch.camera.capture_frames_raw(0) for ch in chans))
                raise
            laser_summary = await self._laser_summary(laser_chans)

        report_path = await asyncio.to_thread(
            render_snr_html_report,
            report_id=report_id,
            timestamp=now,
            instrument_name=self.path.stem,
            profile_id=profile_id,
            stage_xyz_um=stage_xyz,
            laser_summary=laser_summary,
            cameras=cam_analyses,
            output_dir=out_dir,
        )
        logger.info("Completed stationary SNR & photobleaching diagnostics -> %s", report_path)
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
            report_url=report_url_for(report_id) if report_url_for is not None else str(report_path),
            cameras={cid: cam.without_previews() for cid, cam in cam_analyses.items()},
        )

    def get_snr_report_html(self, report_id: str) -> str:
        """Read a previously generated ``snr_report.html`` by ``report_id``."""
        return read_snr_report_html(self._system.store / self.path.stem / "snr_diagnostics", report_id)

    def task_scan_defaults(
        self,
        task_id: str = "scout-roi",
        *,
        default_spacing: float = 4.0,
        default_dwell: float = 2.5,
        default_y_pitch: float = 624.0 * 0.9,
    ) -> tuple[float, float, float, str]:
        """Return ``(spacing_um, dwell_time_ms, y_pitch_um, profile_id)`` from ``task_id`` or active defaults."""
        plan = self._store.value.plan
        existing = next((t for t in plan if t.id == task_id), plan[0] if plan else None)
        profile = existing.profiles[0] if existing and existing.profiles else self._active_profile_id.value
        fov_bounds = list(self.profile_fovs.value.get(profile, {}).values())
        fov_y_pitch = min(b.height for b in fov_bounds) * 0.9 if fov_bounds else default_y_pitch
        spacing, dwell, y_pitch = default_spacing, default_dwell, fov_y_pitch
        if existing is not None and existing.scan is not None:
            spacing = float(existing.scan.spacing)
            if existing.scan.dwell_time_ms is not None:
                dwell = float(existing.scan.dwell_time_ms)
            if existing.scan.y_stack is not None:
                y_pitch = float(existing.scan.y_stack.step)
            elif existing.scan.strips and len(existing.scan.strips) > 1:
                ys = sorted({round(s.y, 3) for s in existing.scan.strips})
                if len(ys) > 1:
                    y_pitch = float(ys[1] - ys[0])
        return spacing, dwell, y_pitch, profile

    async def upsert_roi_task(
        self,
        envelope: Any,
        *,
        task_id: str = "scout-roi",
        spacing_um: float | None = None,
        dwell_time_ms: float | None = None,
        y_pitch_um: float | None = None,
        profile: str | None = None,
    ) -> AcquisitionTask:
        """Build a strip-clipped ROI task from ``envelope`` and update or append ``task_id`` in ``state.json``."""
        from vxl.instrument.roi_planner import plan_roi_task  # noqa: PLC0415

        t_spacing, t_dwell, t_y_pitch, t_profile = self.task_scan_defaults(task_id)
        use_spacing = float(spacing_um) if spacing_um is not None else t_spacing
        use_dwell = float(dwell_time_ms) if dwell_time_ms is not None else t_dwell
        use_pitch = float(y_pitch_um) if y_pitch_um is not None else t_y_pitch
        use_profile = profile or t_profile
        x_min = min(b[0] for b in envelope.x_bounds_um)
        x_max = max(b[1] for b in envelope.x_bounds_um)
        x_max_q = round(x_min + max(1, math.ceil((x_max - x_min) / use_spacing - 1e-9)) * use_spacing, 6)
        template = LineScan(start=x_min, end=x_max_q, spacing=use_spacing, dwell_time_ms=use_dwell)
        task = plan_roi_task(
            task_id=task_id,
            profile=use_profile,
            envelope=envelope,
            template_scan=template,
            y_pitch_um=use_pitch,
        )
        if any(t.id == task_id for t in self._store.value.plan):
            await self.update_task(
                task_id,
                TaskPatch(
                    xy=task.xy,
                    scan=task.scan,
                    profiles=task.profiles,
                    z=task.z,
                    traversal=task.traversal,
                ),
            )
        else:
            await self.add_task(task)
        return task

    @asynccontextmanager
    async def _continuous_laser_gates(self, profile: ProfileConfig, laser_ids: Collection[str]) -> AsyncIterator[None]:
        """Hold DAQ-gated lasers high on the scan generator during continuous Overview/Scout sweeps."""
        scan_hw = self._hal.topology.continuous_scan
        needs_gate = (
            scan_hw is not None
            and scan_hw.generator in self._hal.signal_generators
            and scan_hw.generator in profile.sync
            and any(profile.lasers.get(uid) == "hardware" for uid in laser_ids)
        )
        if not needs_gate or scan_hw is None:
            yield
            return
        generator = self._hal.signal_generators[scan_hw.generator]
        await generator.stop()
        await generator.load(held_gate_signals(profile.sync[scan_hw.generator], gates=set(laser_ids)))
        await generator.start()
        try:
            yield
        finally:
            with suppress(Exception):
                for warning in await self._rest_scan_generator():
                    logger.warning("continuous laser gate rest: %s", warning)

    def scout_status(self) -> ScoutJobStatus:
        """Return the current or most recent background scout job status."""
        job = self._scout_state
        if job is None:
            return ScoutJobStatus(running=False)
        running = bool(job["running"])
        rows_done = int(job["rows_done"])
        rows_total = int(job["rows_total"])
        started_mono = job.get("started_mono")
        elapsed_s = (
            max(0.0, time.monotonic() - float(started_mono))
            if running and started_mono is not None
            else float(job.get("elapsed_s", 0.0))
        )
        eta_s: float | None = None
        if running and rows_total > 0:
            if rows_done > 0:
                eta_s = (elapsed_s / rows_done) * max(0, rows_total - rows_done)
            elif job.get("est_row_s"):
                eta_s = max(0.0, float(job["est_row_s"]) * rows_total - elapsed_s)
        return ScoutJobStatus(
            running=running,
            rows_done=rows_done,
            rows_total=rows_total,
            current_x_um=job.get("current_x_um"),
            current_y_um=job.get("current_y_um"),
            current_z_um=job.get("current_z_um"),
            z_positions_um=list(job.get("z_positions_um", [])),
            on_tissue=job.get("on_tissue"),
            latest_snr=job.get("latest_snr"),
            elapsed_s=elapsed_s,
            eta_s=eta_s,
            samples_count=int(job.get("samples_count", 0)),
            latest_overview_id=job.get("latest_overview_id"),
            strips_planned=int(job.get("strips_planned", 0)),
            warnings=list(job.get("warnings", [])),
            error=job.get("error"),
        )

    def cancel_scout(self) -> ScoutJobStatus:
        """Signal any running scout sweep to stop cleanly after the current move."""
        if self._scout_state is not None and (ev := self._scout_state.get("cancel_event")) is not None:
            ev.set()
        return self.scout_status()

    async def _camera_y_fov_um(self, camera_id: str, camera: Any) -> float | None:
        """Resolve specimen-space stage-Y FOV in µm for ``camera_id`` from ``frame_area_um`` and topology."""
        path = self._hal.topology.detection.get(camera_id)
        if path is None or not hasattr(camera, "frame_area_um"):
            return None
        sheet_axis, cos_theta = self._sheet_projection_params()
        with suppress(Exception):
            area = await camera.frame_area_um.get()
            w, h = self._camera_frame_extent_um(camera_id, area)
            w, h = (h * cos_theta, w) if sheet_axis == "y" else (w * cos_theta, h)
            if path.rotation_deg % 180 != 0:
                w, h = h, w
            if h > 0:
                return h
        return None

    @asynccontextmanager
    async def _scout_hardware_session(
        self,
        *,
        profile_id: str | None,
        laser_id: str | None,
        laser_power_mw: float | None,
        exposure_ms: float | None,
        prelocked: bool,
    ) -> AsyncIterator[tuple[ProfileConfig, str, Any, list[Illumination]]]:
        """Acquire capture ownership, configure scout camera/lasers, and restore settings on exit."""
        if not prelocked:
            self._require_connected_hardware()
            async with self._lock:
                self._ensure_not_busy("run a scout sweep")
                await self._stop_preview()
                await self._activity.set(CaptureActivity())
                await self._jog.stop()

        prev_exp: float | None = None
        prev_powers: list[tuple[Any, float]] = []
        camera: Any = None
        try:
            use_pid = profile_id or self._active_profile_id.value
            if use_pid != self._active_profile_id.value:
                await self._apply_profile(use_pid)
            profile = self._store.value.imaging.profiles[use_pid]
            state = self._store.value
            camera_id = next(
                (
                    state.imaging.channels[ch_id].detection
                    for ch_id in profile.channels
                    if ch_id in state.imaging.channels
                ),
                next(iter(self._hal.cameras)),
            )
            camera = self._hal.cameras[camera_id]
            lasers = (
                [Illumination(laser_id, self._hal.lasers[laser_id])]
                if laser_id and laser_id in self._hal.lasers
                else self._profile_lasers(profile)
            )
            if exposure_ms is not None and hasattr(camera, "props"):
                with suppress(Exception):
                    prev_exp = await camera.props.get_value("exposure_time_ms")
                    await camera.props.set(exposure_time_ms=float(exposure_ms))
            await self._inhibit_laser_outputs()
            for ch in lasers:
                await ch.prepare_laser(profile.lasers.get(ch.uid, "software"))
                if laser_power_mw is not None and hasattr(ch.laser, "props"):
                    with suppress(Exception):
                        old_p = await ch.laser.props.get_value("source_power_setpoint_mw")
                        if old_p is not None:
                            prev_powers.append((ch.laser, float(old_p)))
                        await ch.laser.props.set(source_power_setpoint_mw=float(laser_power_mw))
            async with self._continuous_laser_gates(profile, [ch.uid for ch in lasers]):
                yield profile, camera_id, camera, lasers
        finally:
            with suppress(Exception):
                await self._inhibit_laser_outputs()
            if prev_exp is not None and camera is not None and hasattr(camera, "props"):
                with suppress(Exception):
                    await camera.props.set(exposure_time_ms=float(prev_exp))
            for ldev, old_p in prev_powers:
                with suppress(Exception):
                    await ldev.props.set(source_power_setpoint_mw=old_p)
            await self._activity.set(IdleActivity())

    async def run_scout(
        self,
        cfg: Any,
        *,
        overview_path: Path | None = None,
        profile_id: str | None = None,
        laser_id: str | None = None,
        laser_power_mw: float | None = None,
        exposure_ms: float | None = None,
        save_plan: bool = True,
        task_id: str = "scout-roi",
        spacing_um: float = 4.0,
        dwell_time_ms: float = 2.5,
        on_row: Callable[..., None] | None = None,
        on_live: Callable[..., None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        cancel_event: asyncio.Event | None = None,
        resolve_z_if_empty: bool = False,
        _prelocked: bool = False,
    ) -> tuple[list[Any], Any | None, AcquisitionTask | None]:
        """Execute a hardware-locked continuous scout sweep, write OME-Zarr overview, and optionally upsert ROI."""
        from dataclasses import replace  # noqa: PLC0415

        from vxl.instrument.overview import remove_live_overview_snapshot, write_live_overview_snapshot  # noqa: PLC0415
        from vxl.instrument.scout import LiveOverviewGrid, run_continuous_scout, write_overview_omezarr  # noqa: PLC0415

        samples: list[Any] = []
        envelope: Any | None = None
        async with self._scout_hardware_session(
            profile_id=profile_id,
            laser_id=laser_id,
            laser_power_mw=laser_power_mw,
            exposure_ms=exposure_ms,
            prelocked=_prelocked,
        ) as (_profile, camera_id, camera, lasers):
            try:
                sheet_axis: Literal["x", "y"] = self._store.value.output.sheet_axis or "y"
                dyn_y_fov = await self._camera_y_fov_um(camera_id, camera)
                cfg = replace(
                    cfg,
                    sheet_axis=sheet_axis,
                    y_fov_um=dyn_y_fov if dyn_y_fov is not None else cfg.y_fov_um,
                )
                if resolve_z_if_empty or not cfg.z_positions_um:
                    cfg = replace(cfg, z_positions_um=(float(await self._hal.stage.z.get_position()),))
                strip_profiles: list[Any] = []
                live_grid = (
                    LiveOverviewGrid(
                        x_range_um=cfg.x_range_um,
                        y_range_um=cfg.y_range_um,
                        y_fov_um=cfg.y_fov_um,
                        y_step_um=cfg.y_step_um,
                        x_step_um=cfg.x_step_um,
                        y_pixel_um=cfg.y_pixel_um,
                    )
                    if overview_path is not None
                    else None
                )
                est_rows = max(1, math.ceil((cfg.y_range_um[1] - cfg.y_range_um[0]) / cfg.y_step_um - 1e-9) + 1)
                snap_state = [0.0, 0, est_rows]

                def _emit_snap(force: bool = False) -> None:
                    if overview_path is None or live_grid is None:
                        return
                    now = time.monotonic()
                    if not force and now - snap_state[0] < 1.0:
                        return
                    snap_state[0] = now
                    write_live_overview_snapshot(
                        live_grid.to_array(),
                        target=overview_path,
                        x_lo=min(cfg.x_range_um),
                        y_lo=min(cfg.y_range_um),
                        z_um=float(cfg.z_positions_um[0]),
                        z_step=float(cfg.y_fov_um),
                        pixel_x_um=float(live_grid.x_step_um),
                        pixel_y_um=float(live_grid.y_step_um),
                        row_idx=int(snap_state[1]),
                        total=int(snap_state[2]),
                    )

                def _handle_live(sample: Any, prof: Any) -> None:
                    if live_grid is not None and prof is not None:
                        live_grid.add_profile(sample.x_um, sample.y_um, prof)
                        _emit_snap(force=False)
                    if on_live is not None:
                        on_live(sample, prof)

                def _handle_row(idx: int, total: int, y_um: float, z_um: float, rs: list[Any]) -> None:
                    snap_state[1], snap_state[2] = idx, total
                    _emit_snap(force=True)
                    if on_row is not None:
                        on_row(idx, total, y_um, z_um, rs)

                _emit_snap(force=True)
                samples, envelope = await run_continuous_scout(
                    stage=self._hal.stage,
                    camera=camera,
                    lasers=lasers,
                    cfg=cfg,
                    on_row=_handle_row,
                    on_live=_handle_live,
                    on_warning=on_warning,
                    cancel_event=cancel_event,
                    strip_profiles_out=strip_profiles,
                )
                if overview_path is not None:
                    await asyncio.to_thread(
                        write_overview_omezarr,
                        samples,
                        cfg=cfg,
                        target=overview_path,
                        strip_profiles=strip_profiles,
                    )
            finally:
                if overview_path is not None:
                    remove_live_overview_snapshot(overview_path)

        planned_task: AcquisitionTask | None = None
        if save_plan and not (cancel_event is not None and cancel_event.is_set()) and envelope is not None:
            planned_task = await self.upsert_roi_task(
                envelope,
                task_id=task_id,
                spacing_um=spacing_um,
                dwell_time_ms=dwell_time_ms,
                y_pitch_um=cfg.y_fov_um * 0.9,
                profile=profile_id or self._active_profile_id.value,
            )
        return samples, envelope, planned_task

    async def start_scout(
        self,
        cfg: Any,
        *,
        overview_path: Path,
        laser_id: str | None = None,
        laser_power_mw: float | None = None,
        exposure_ms: float | None = None,
        task_id: str = "scout-roi",
        spacing_um: float = 4.0,
        dwell_time_ms: float = 2.5,
        resolve_z_if_empty: bool = False,
    ) -> ScoutJobStatus:
        """Start a background scout sweep under ``self._lock`` and return its initial status."""
        if self._scout_task is not None and not self._scout_task.done():
            return self.scout_status()
        self._require_connected_hardware()
        async with self._lock:
            self._ensure_not_busy("start a scout sweep")
            await self._stop_preview()
            await self._activity.set(CaptureActivity())
            await self._jog.stop()

        cancel_event = asyncio.Event()
        n_y_est = max(1, math.ceil((cfg.y_range_um[1] - cfg.y_range_um[0]) / cfg.y_step_um - 1e-9) + 1)
        n_z_est = max(1, len(cfg.z_positions_um)) if not resolve_z_if_empty and cfg.z_positions_um else 1
        est_row_s = abs(cfg.x_range_um[1] - cfg.x_range_um[0]) / max(cfg.speed_um_s, 1.0) + 2.0
        overview_id = overview_path.name.removesuffix(".ome.zarr")
        job: dict[str, Any] = {
            "running": True,
            "started_mono": time.monotonic(),
            "elapsed_s": 0.0,
            "est_row_s": est_row_s,
            "rows_done": 0,
            "rows_total": n_y_est * n_z_est,
            "current_x_um": None,
            "current_y_um": None,
            "current_z_um": float(cfg.z_positions_um[0]) if not resolve_z_if_empty and cfg.z_positions_um else None,
            "z_positions_um": [] if resolve_z_if_empty else [float(z) for z in cfg.z_positions_um],
            "on_tissue": None,
            "latest_snr": None,
            "samples_count": 0,
            "latest_overview_id": overview_id,
            "strips_planned": 0,
            "warnings": [],
            "error": None,
            "cancel_event": cancel_event,
        }
        self._scout_state = job

        def _on_live(sample: Any, _prof: Any) -> None:
            job["current_x_um"] = sample.x_um
            job["current_y_um"] = sample.y_um
            job["current_z_um"] = sample.z_um
            if not job["z_positions_um"]:
                job["z_positions_um"] = [sample.z_um]
            job["latest_snr"] = sample.snr
            job["on_tissue"] = sample.snr >= cfg.snr_threshold and (sample.p99 - sample.bg_mean) >= cfg.min_delta

        def _on_row(idx: int, total: int, y_um: float, z_um: float, rs: list[Any]) -> None:
            job["rows_done"] = idx
            job["rows_total"] = total
            job["current_y_um"] = y_um
            job["current_z_um"] = z_um
            job["samples_count"] = int(job["samples_count"]) + len(rs)

        async def _runner() -> None:
            try:
                _, _, task = await self.run_scout(
                    cfg,
                    overview_path=overview_path,
                    laser_id=laser_id,
                    laser_power_mw=laser_power_mw,
                    exposure_ms=exposure_ms,
                    save_plan=True,
                    task_id=task_id,
                    spacing_um=spacing_um,
                    dwell_time_ms=dwell_time_ms,
                    on_row=_on_row,
                    on_live=_on_live,
                    on_warning=job["warnings"].append,
                    cancel_event=cancel_event,
                    resolve_z_if_empty=resolve_z_if_empty,
                    _prelocked=True,
                )
                if task is not None and task.scan is not None:
                    job["strips_planned"] = len(task.scan.strips or ())
            except Exception as exc:
                job["error"] = str(exc)
            finally:
                job["elapsed_s"] = max(0.0, time.monotonic() - float(job["started_mono"]))
                job["running"] = False

        self._scout_task = asyncio.create_task(_runner())
        return self.scout_status()

    async def set_preview_channels(self, channel_ids: Collection[str]) -> None:
        """Choose which active-profile channels preview runs, restarting a running preview with them.

        A running preview stops when no channel remains.
        """
        async with self._lock:
            self._ensure_not_busy("change the preview channels")
            channels = self.active_profile.channels
            if unknown := sorted(set(channel_ids) - set(channels)):
                raise OperationRejectedError(f"Not in the active profile: {', '.join(unknown)}")
            excluded = frozenset(uid for uid in channels if uid not in channel_ids)
            if excluded == self._preview_excluded.value:
                return
            previewing = isinstance(self._activity.value, PreviewActivity)
            if previewing:
                await self._stop_preview()
            await self._preview_excluded.set(excluded)
            if previewing and self._preview_channels.value:
                await self._start_preview()

    def update_viewport(self, viewport: PreviewViewport | None = None) -> None:
        """Update the active cameras' viewport, or reapply it when omitted."""
        self._viewport = viewport if viewport is not None else self._viewport
        self._apply_viewport(self.active_channels)

    async def get_device_properties(self, device_id: str, names: Collection[str] | None = None) -> PropResults:
        """Read named device properties, or every introspected property when ``names`` is omitted."""
        handle = self._device(device_id)
        if names is None:
            return await handle.props.refresh()
        return await handle.props.get(*names)

    async def set_device_properties(self, device_id: str, properties: Mapping[str, Any]) -> PropResults:
        """Apply user edits and autosave selected accepted values in the active profile."""
        async with self._lock:
            self._ensure_not_busy("set device properties")
            results = await self._device(device_id).props.set(**properties)
            await self._autosave_properties(device_id, results)
            return results

    async def execute_device_command(
        self,
        device_id: str,
        command: str,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> Result[Any]:
        """Execute a user command; persist applied ROIs for active-profile cameras."""
        async with self._lock:
            self._ensure_not_busy("execute a device command")
            result = await self._device(device_id).run_command(command, *args, **dict(kwargs or {}))
            if (
                result.is_ok
                and command in {"update_roi", "reset_roi"}
                and device_id in self._hal.cameras
                and self._channel_for_camera(device_id) is not None
            ):
                roi = SensorROI.model_validate(result.unwrap())
                profile = self.active_profile
                await self._persist_device_edit(
                    device_id,
                    profile.model_copy(update={"rois": {**profile.rois, device_id: roi}}),
                )
            return result

    async def move_stage(
        self,
        *,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        wait: bool = False,
    ) -> None:
        """Move the supplied stage axes in micrometers, optionally waiting for completion."""
        async with self._lock:
            self._ensure_not_busy("move the stage")
            stage = self._hal.stage
            moves = [
                axis.move_abs(position, wait=wait)
                for axis, position in ((stage.x, x), (stage.y, y), (stage.z, z))
                if position is not None
            ]
            await asyncio.gather(*moves)

    async def jog_stage(self, velocity: tuple[float, float, float]) -> None:
        """Apply one controller update: x, y, z as fractions of full jog speed in ``[-1, 1]``."""
        await self._jog.command(velocity)

    async def set_routing_rule(
        self,
        dimension: str,
        rule: RoutingRule,
        *,
        edit_id: uuid.UUID | None = None,
    ) -> Change[RoutingRule | None]:
        """Persist a rule without moving hardware; edit_id groups consecutive replacements of this dimension."""
        return await self._undoable_edit(
            "Set routing rule",
            lambda: rule,
            partial(self._write_routing_rule, dimension),
            edit_id=edit_id,
        )

    async def select_route(self, dimension: str, route: str) -> None:
        """Select a route without changing the persisted rule."""
        async with self._lock:
            self._ensure_not_busy("select route")
            self._routing_scope(dimension)
            if route not in self._hal.topology.optical_routing.root[dimension].routes:
                raise OperationRejectedError(f"No optical route '{dimension}.{route}'")
            await self._ensure_routes({dimension: route})

    async def apply_routing_rule(self, dimension: str | None = None) -> None:
        """Read the current XY position and apply one dimension's rule, or all rules, once."""
        async with self._lock:
            self._ensure_not_busy("apply routing rule")
            dimensions = self._routing_scope(dimension)
            if not dimensions:
                return
            stage = self._hal.stage
            x, y = await asyncio.gather(stage.x.position.get(), stage.y.position.get())
            routes = self._store.value.resolve_routes(self._hal.topology, x=x, y=y)
            if missing := [uid for uid in dimensions if uid not in routes]:
                raise OperationRejectedError(f"No routing rule for: {', '.join(missing)}")
            await self._ensure_routes({uid: routes[uid] for uid in dimensions})

    async def set_active_profile(self, profile_id: str) -> str:
        """Apply a saved profile to hardware, restarting preview if it was running."""
        async with self._lock:
            self._ensure_not_busy("select the active profile")
            if profile_id == self._active_profile_id.value:
                return profile_id  # already active — avoid preview flicker and hardware churn
            async with self._pause_preview_for_reconfiguration():
                await self._apply_profile(profile_id)
            return profile_id

    async def apply_settings(self) -> None:
        """Apply the active profile's saved device properties and camera ROIs to hardware."""
        async with self._lock:
            self._ensure_not_busy("apply device settings")
            async with self._pause_preview_for_reconfiguration():
                await self._apply_settings()

    async def update_signals(self, generator_uid: str, signals: Signals) -> None:
        """Apply a signal-generator configuration and save it in the active profile."""
        async with self._lock:
            self._ensure_idle("update synchronized outputs")
            handle = self._hal.signal_generators.get(generator_uid)
            if handle is None:
                raise OperationRejectedError(f"Signal generator '{generator_uid}' not provisioned")
            await handle.load(signals)
            await self._update_active_profile_config(
                self.active_profile.model_copy(update={"sync": {**self.active_profile.sync, generator_uid: signals}})
            )

    async def update_profile(self, patch: ProfilePatch) -> Change[tuple[str, ProfilePatch]]:
        """Persist active-profile fields and return their change with the profile ID."""
        return await self._undoable_edit(
            "Update the active profile",
            lambda: (self._active_profile_id.value, patch),
            self._write_profile,
        )

    async def update_channel(self, channel_id: str, patch: ChannelPatch) -> Change[ChannelPatch]:
        """Persist channel fields and return their committed change."""
        return await self._undoable_edit(
            "Update a channel",
            lambda: patch,
            partial(self._write_channel, channel_id),
        )

    async def update_output(self, patch: WriterPatch) -> Change[WriterPatch]:
        """Persist output settings and return their committed change."""
        return await self._undoable_edit("Update output settings", lambda: patch, self._write_output)

    async def update_metadata(self, **fields: Any) -> Change[dict[str, Any]]:
        """Merge metadata fields and return the schema-validated change."""
        return await self._undoable_edit(
            "Update metadata",
            lambda: {**self._store.value.metadata, **fields},
            self._write_metadata,
        )

    async def set_metadata_schema(self, schema: type[ExperimentMetadata] | str) -> None:
        """Change the metadata schema and clear history.

        Retain compatible field values; use schema defaults if validation fails.
        """
        async with self._lock:
            self._ensure_not_busy("change the metadata schema")
            cls = resolve_metadata_class(schema) if isinstance(schema, str) else schema
            carried = {k: v for k, v in self._store.value.metadata.items() if k in cls.model_fields}
            try:
                metadata = cls.model_validate(carried).model_dump()
            except ValidationError:
                metadata = cls().model_dump()
            await self._store.update(metadata_cls=cls, metadata=metadata)
            await self._history.clear()

    async def save_as_default(self, include: Collection[str] = PROMOTABLE_FIELDS) -> None:
        """Save selected baseline fields as instrument defaults.

        ``include`` defaults to all ``PROMOTABLE_FIELDS``; other defaults remain unchanged.
        """
        async with self._lock:
            self._ensure_not_busy("save instrument defaults")
            await self._store.save_as_default(include)

    async def restore_default(self, include: Collection[str] = PROMOTABLE_FIELDS) -> None:
        """Restore selected instrument defaults and clear history.

        ``include`` defaults to all ``PROMOTABLE_FIELDS``; the plan, metadata, and excluded fields remain unchanged.
        """
        async with self._lock:
            self._ensure_not_busy("restore instrument defaults")
            await self._store.restore_default(include)
            await self._history.clear()

    async def apply_preset(self, preset: InstrumentPreset) -> None:
        """Replace reusable state from a preset while idle and clear history.

        Retain specimen metadata when its schema is unchanged; otherwise use the new schema's defaults.
        """
        async with self._lock:
            self._ensure_idle("apply an instrument preset")
            active_profile_id = self._active_profile_id.value
            next_profile_id = (
                active_profile_id
                if active_profile_id in preset.imaging.profiles
                else next(iter(preset.imaging.profiles))
            )
            await self._store.apply_preset(preset)
            await self._history.clear()
            await self._active_profile_id.set(next_profile_id)
            await self._preview_excluded.set(frozenset())

    async def add_task(self, task: AcquisitionTask) -> Change[list[AcquisitionTask]]:
        """Append a task and return the resulting plan change."""

        def prepare() -> list[AcquisitionTask]:
            plan = self._store.value.plan
            if any(existing.id == task.id for existing in plan):
                raise OperationRejectedError(f"Task '{task.id}' already exists")
            return [*plan, task]

        return await self._undoable_edit("Add task", prepare, self._write_plan)

    async def add_stage_camera_task(
        self,
        *,
        volume_um: float = 500.0,
        shift_um: float | None = None,
        shift_x_um: float = 100.0,
        shift_y_um: float = 220.0,
        shift_z_um: float = 90.0,
        spacing_um: float = 1.0,
        dwell_time_ms: float = 20.0,
    ) -> AcquisitionTask:
        """Add a stage-to-camera calibration task around the stage's current position, for the active profile.

        The task acquires the target under the objective as five short X strips: one centred on it
        (``x ± volume_um / 2``), one shifted along each of Y, Z and X, and the first again. Running it solves
        and reports the calibration.

        Args:
            volume_um: Length of each strip along X, rounded up to whole ``spacing_um``.
            shift_um: Optional uniform shift along all three stage axes (overrides per-axis shifts when given).
            shift_x_um: Shift along X for the ``x`` strip when ``shift_um`` is not given.
            shift_y_um: Shift along Y for the ``y`` strip when ``shift_um`` is not given.
            shift_z_um: Shift along Z for the ``z`` strip when ``shift_um`` is not given.
            spacing_um: Plane spacing along X.
            dwell_time_ms: Time the stage takes to cross one ``spacing_um`` on a free-run instrument.
        """
        scan = self._hal.topology.continuous_scan
        if scan is None or scan.axis != "x":
            raise OperationRejectedError("A stage-to-camera calibration needs continuous X scans")
        position = await self._stage_position()
        try:
            strips = calibration_strips(
                **position,
                volume_um=math.ceil(volume_um / spacing_um - 1e-9) * spacing_um,
                shift_um=shift_um,
                shift_x_um=shift_x_um,
                shift_y_um=shift_y_um,
                shift_z_um=shift_z_um,
            )
        except ValueError as error:
            raise OperationRejectedError(str(error)) from error
        first = next(iter(strips.values()))
        task = AcquisitionTask(
            id=f"stage-camera-{uuid.uuid4().hex[:8]}",
            kind=TaskKind.STAGE_CAMERA_CALIBRATION,
            xy=XYDefinition(mode=XYMode.EXPLICIT_POINTS, points=[Point2D(x=position["x"], y=position["y"])]),
            scan=LineScan(
                start=first.x_start,
                end=first.x_end,
                spacing=spacing_um,
                dwell_time_ms=dwell_time_ms,
                strips=list(strips.values()),
            ),
            profiles=[self._active_profile_id.value],
            z=ZRange(start=position["z"], end=position["z"]),
            save_2d_image=False,
        )
        await self.add_task(task)
        return task

    @property
    def _stage_camera_dir(self) -> Path:
        return self._system.store / self.path.stem / "stage_camera"

    def stage_camera_calibrations(self) -> list[StageCameraCalibrationInfo]:
        """This instrument's stage-to-camera calibrations, newest first."""
        found = []
        for path in sorted(self._stage_camera_dir.glob("stage-camera-*.json"), reverse=True):
            record = json.loads(path.read_text(encoding="utf-8"))
            raw_cameras = record.get("cameras")
            cameras = list(raw_cameras.keys()) if isinstance(raw_cameras, dict) else []
            raw_offsets = record.get("camera_offsets")
            has_offsets = isinstance(raw_offsets, list) and len(raw_offsets) > 0
            has_keystone = isinstance(raw_cameras, dict) and any(
                isinstance(entry, dict) and isinstance(entry.get("keystone"), dict) for entry in raw_cameras.values()
            )
            found.append(
                StageCameraCalibrationInfo(
                    calibration_id=path.stem,
                    acquired_at=record.get("acquired_at"),
                    run_id=record.get("run_id"),
                    task=record.get("task"),
                    cameras=cameras,
                    has_offsets=has_offsets,
                    has_keystone=has_keystone,
                )
            )
        return found

    def get_stage_camera_report_html(self, calibration_id: str) -> str:
        """Read the report of one of this instrument's stage-to-camera calibrations."""
        # Matched against the folder's own files, so an ID can never name a path outside it.
        if calibration_id not in {path.stem for path in self._stage_camera_dir.glob("stage-camera-*.html")}:
            raise FileNotFoundError(f"Stage-to-camera calibration '{calibration_id}' not found")
        return (self._stage_camera_dir / f"{calibration_id}.html").read_text(encoding="utf-8")

    async def _stage_position(self) -> dict[str, float]:
        """The stage's reported position along x, y and z."""
        stage = self._hal.stage
        x, y, z = await _gather_hardware(stage.x.get_position(), stage.y.get_position(), stage.z.get_position())
        return {"x": float(x), "y": float(y), "z": float(z)}

    def _is_stage_camera_strip(self, volume: PlannedVolume) -> bool:
        """Whether the volume belongs to a stage-to-camera calibration, which is solved on the frames as acquired."""
        return any(
            task.id == volume.task and task.kind is TaskKind.STAGE_CAMERA_CALIBRATION for task in self._store.value.plan
        )

    async def _solve_stage_camera_calibrations(self, manifest: AcquisitionManifest) -> None:
        """Log the finished run, then solve and report every stage-to-camera calibration it acquired.

        A failure is logged and leaves the run complete, since ``vxl calibrate-stage`` can solve it again.
        """
        from vxl.cli.calibrate import calibrate_run  # noqa: PLC0415 — break cli <-> instrument import cycle

        run_dir = self._system.resolve_storage(manifest.storage).target
        logger.info("Acquisition complete: %d volumes → %s", len(manifest.volumes), run_dir)
        plan = manifest.state_snapshot.get("plan")
        calibration_tasks = {
            task_id
            for entry in (plan if isinstance(plan, list) else ())
            if isinstance(entry, dict)
            and entry.get("kind") == TaskKind.STAGE_CAMERA_CALIBRATION
            and isinstance(task_id := entry.get("id"), str)
        }
        tasks = list(dict.fromkeys(volume.task for volume in manifest.volumes if volume.task in calibration_tasks))
        if not tasks:
            return
        if not isinstance(run_dir, Path):
            logger.error("Stage-to-camera calibrations are solved from local storage, not %r", run_dir)
            return
        loop = asyncio.get_running_loop()

        def on_pair(camera_id: str, channel_id: str, a: str, b: str, pictures: PairPictures) -> None:
            # Called on the solver's thread; emit the live two-color calculated overlap as pairs arrive.
            logger.info("Stage-to-camera calibration: %s registered %s → %s", camera_id, a, b)
            asyncio.run_coroutine_threadsafe(
                self._emit_calibration_overlay(channel_id, pictures.reference[0], pictures.after[0]), loop
            )

        for task_id in tasks:
            try:
                files = await asyncio.to_thread(
                    calibrate_run, run_dir, task=task_id, output=self._stage_camera_dir, on_pair=on_pair
                )
                logger.info("Stage-to-camera calibration %s → %s", files.calibration_id, files.record)
                await self._show_expected_vs_calculated(files.results, files.channels)
            except Exception:
                logger.exception("Could not solve the stage-to-camera calibration of task %s", task_id)

    @staticmethod
    def _normalize_pair_u16(reference: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Scale two 2D images onto one shared (1%, 99.8%) uint16 range so additive green+magenta never saturates."""
        low, high = (float(v) for v in np.percentile(np.stack([reference, other]), (1.0, 99.8)))
        span = max(high - low, 1e-9)

        def scale(image: np.ndarray) -> np.ndarray:
            return np.clip((image - low) / span * 65535.0, 0.0, 65535.0).astype(np.uint16)

        return scale(reference), scale(other)

    async def _emit_calibration_overlay(self, channel_id: str, reference: np.ndarray, other: np.ndarray) -> None:
        """Emit two normalized channels (green ref + magenta other) into Voxel's additive WebGPU preview."""
        overlay_channels = (f"{channel_id}:cal_ref", f"{channel_id}:cal_other")
        if self._activity.value.kind == "capture":
            current = self._capture_activity()
            if current.channels != overlay_channels:
                await self._activity.set(current.model_copy(update={"channels": overlay_channels}))
        ref_u16, other_u16 = self._normalize_pair_u16(reference, other)
        self._schedule_output_preview(overlay_channels[0], ref_u16, stream_id="stage-camera-calibration")
        self._schedule_output_preview(overlay_channels[1], other_u16, stream_id="stage-camera-calibration")

    async def _show_expected_vs_calculated(
        self,
        results: Mapping[str, Any],
        channels: Mapping[str, str],
        *,
        expected_hold_s: float = 0.9,
        calculated_hold_s: float = 1.1,
    ) -> None:
        """Step through each camera's primary strip pairs in WebGPU: expected (theoretical) then calculated overlap."""
        for camera_id, result in results.items():
            channel_id = channels.get(camera_id)
            if not channel_id or not result.pictures:
                continue
            origin_pairs = [(k, v) for k, v in result.pictures.items() if k[0] == "origin"]
            chosen = origin_pairs or list(result.pictures.items())[:4]
            for _, pictures in chosen:
                first = pictures.expected[0] if pictures.expected is not None else pictures.before[0]
                await self._emit_calibration_overlay(channel_id, pictures.reference[0], first)
                await asyncio.sleep(expected_hold_s)
                await self._emit_calibration_overlay(channel_id, pictures.reference[0], pictures.after[0])
                await asyncio.sleep(calculated_hold_s)

    async def update_task(
        self,
        task_id: str,
        patch: TaskPatch,
        *,
        edit_id: uuid.UUID | None = None,
    ) -> Change[AcquisitionTask]:
        """Patch one task without changing its plan position."""

        def prepare() -> AcquisitionTask:
            for existing in self._store.value.plan:
                if existing.id == task_id:
                    return AcquisitionTask.model_validate({**existing.model_dump(), **patch.changes()})
            raise OperationRejectedError(f"No such task '{task_id}'")

        return await self._undoable_edit("Update task", prepare, self._write_task, edit_id=edit_id)

    async def remove_tasks(self, task_ids: Sequence[str]) -> Change[list[AcquisitionTask]]:
        """Remove tasks as one undoable plan edit."""

        def prepare() -> list[AcquisitionTask]:
            plan = self._store.value.plan
            known = {task.id for task in plan}
            if unknown := [task_id for task_id in task_ids if task_id not in known]:
                raise OperationRejectedError("; ".join(f"No such task '{tid}'" for tid in unknown))
            removed = set(task_ids)
            return [task for task in plan if task.id not in removed]

        return await self._undoable_edit("Remove tasks", prepare, self._write_plan)

    async def reorder_tasks(self, task_ids: Sequence[str]) -> Change[list[AcquisitionTask]]:
        """Replace the task order as one undoable plan edit."""

        def prepare() -> list[AcquisitionTask]:
            plan = self._store.value.plan
            current = {task.id: task for task in plan}
            if len(task_ids) != len(set(task_ids)) or set(task_ids) != set(current):
                raise OperationRejectedError("Task order must contain every task ID exactly once")
            return [current[task_id] for task_id in task_ids]

        return await self._undoable_edit("Reorder tasks", prepare, self._write_plan)

    async def undo(self) -> None:
        """Undo the last recorded edit without driving hardware."""
        async with self._lock:
            self._ensure_not_busy("undo")
            await self._history.undo()

    async def redo(self) -> None:
        """Replay the next recorded edit without driving hardware."""
        async with self._lock:
            self._ensure_not_busy("redo")
            await self._history.redo()

    @property
    def continue_on_error_next(self) -> bool:
        """Whether the next accepted acquisition uses diagnostic best-effort execution."""
        return self._continue_on_error_next

    async def set_continue_on_error_next(self, enabled: bool) -> None:
        async with self._lock:
            self._ensure_not_busy("change next acquisition options")
            self._continue_on_error_next = enabled
            logger.warning("Next acquisition diagnostic continue-on-error: %s", enabled)

    async def start_acquisition(self, request: AcquisitionRequest) -> AcquisitionManifest:
        """Start a background acquisition and return its durable manifest.

        Capture the requested tasks, or all tasks if omitted, in traversal order. Validate camera storage
        access before creating the acquisition record; progress is published through ``activity``.
        """
        self._require_connected_hardware()
        storage = request.storage
        # Snapshot state and enter the capture activity in one locked transition, so an edit cannot commit
        # between planning and freezing the run state. The lock is released before preflight and capture; the
        # busy capture then rejects every other state transition.
        async with self._lock:
            if self._busy.value:
                raise InstrumentBusyError("An acquisition is already in progress")
            state = self._store.value
            continue_on_error = (
                self._continue_on_error_next if request.continue_on_error is None else request.continue_on_error
            )
            known = {task.id for task in state.plan}
            selected = None if request.task_ids is None else set(request.task_ids)
            if selected is not None and (unknown := selected - known):
                raise OperationRejectedError("; ".join(f"No such task '{task_id}'" for task_id in sorted(unknown)))
            overrides = {
                k: v
                for k, v in (
                    ("acquire_dark_frames", request.acquire_dark_frames),
                    ("dark_frame_count", request.dark_frame_count),
                )
                if v is not None
            }
            volumes = [
                AcquisitionVolume.model_validate({**volume.model_dump(), **overrides})
                for volume in self.planned_volumes.value
                if selected is None or volume.task in selected
            ]
            if not volumes:
                raise OperationRejectedError("No tasks planned — add tasks before acquiring")
            if violations := await self._pass_violations(volumes):
                raise OperationRejectedError("; ".join(violations))
            await self._stop_preview()
            await self._activity.set(CaptureActivity())
            # Manual jogging must never move the stage once a capture owns it.
            await self._jog.stop()
        try:
            # Preflight: every camera in the plan must be able to write `storage`, tested on its own node
            # (round-trip write). Any failure raises here — before a manifest, motion, or capture.
            detections = {
                state.imaging.channels[ch_id].detection
                for v in volumes
                for ch_id in state.imaging.profiles[v.profile].channels
                if ch_id in state.imaging.channels
            }
            cameras = [self._hal.cameras[d] for d in detections if d in self._hal.cameras]
            await asyncio.gather(*(cam.check_writable(storage) for cam in cameras))

            created_at = datetime.datetime.now(tz=datetime.UTC)
            subject_id, entered_subject_id = resolve_subject(state.metadata.get("subject_id"), created_at=created_at)
            manifest = AcquisitionManifest(
                id=uuid.uuid4(),
                tracker=TrackerIds(
                    subject_id=subject_id,
                    entered_subject_id=entered_subject_id,
                    section=str(state.metadata.get("section") or "").strip() or None,
                ),
                instrument=self.path.stem,
                origin=AcquisitionOrigin(
                    host=self._system.hostname(),
                    operator=request.operator or getpass.getuser(),
                ),
                created_at=created_at,
                storage=storage,
                continue_on_error=continue_on_error,
                state_snapshot=state.model_dump(mode="json"),
                hardware_snapshot=self._hal.topology.model_dump(mode="json"),
                volumes=volumes,
            )
            await self._records.acquisitions.create(manifest)
            try:
                await self._records.logs.open_acquisition_window(manifest.id)
            except Exception:
                logger.exception("Failed to open the log window for acquisition %s", manifest.id)
            manifest = await self._records.acquisitions.start_acquisition(manifest.id)
            self._continue_on_error_next = False
        except BaseException:
            await self._activity.set(IdleActivity())
            raise

        self._resume_event.set()
        acquisition = ActiveAcquisition(
            id=manifest.id,
            manifest_revision=manifest.revision,
            volume_index=0,
            phase=AcquisitionPhase.CONFIGURING,
        )
        await self._activity.set(CaptureActivity(acquisition=acquisition))
        self._acq_task = asyncio.create_task(self._execute_acquisition(manifest))
        return manifest

    def _running_acquisition(self) -> tuple[CaptureActivity, ActiveAcquisition]:
        if (task := self._acq_task) is None or task.done():
            raise OperationRejectedError("No acquisition is running")
        activity = self._activity.value
        if not isinstance(activity, CaptureActivity) or activity.acquisition is None:
            raise OperationRejectedError("No acquisition is running")
        return activity, activity.acquisition

    async def _set_pause_requested(
        self, activity: CaptureActivity, acquisition: ActiveAcquisition, pause_requested: bool
    ) -> None:
        if acquisition.pause_requested != pause_requested:
            updated = acquisition.model_copy(update={"pause_requested": pause_requested})
            await self._activity.set(activity.model_copy(update={"acquisition": updated}))

    async def pause_acquisition(self) -> None:
        """Pause the active acquisition after the current volume finishes."""
        activity, acquisition = self._running_acquisition()
        if acquisition.phase in (AcquisitionPhase.STOPPING, AcquisitionPhase.PAUSED):
            raise OperationRejectedError("Acquisition cannot be paused in its current state")
        self._resume_event.clear()
        await self._set_pause_requested(activity, acquisition, True)

    async def resume_acquisition(self) -> None:
        """Resume a paused acquisition or cancel a pending pause request."""
        activity, acquisition = self._running_acquisition()
        if acquisition.phase is AcquisitionPhase.STOPPING or (
            acquisition.phase is not AcquisitionPhase.PAUSED and not acquisition.pause_requested
        ):
            raise OperationRejectedError("Acquisition is not paused")
        self._resume_event.set()
        await self._set_pause_requested(activity, acquisition, False)

    async def stop_acquisition(self) -> None:
        """Cancel the active acquisition and await its cleanup."""
        if (task := self._acq_task) is not None and not task.done():
            activity = self._activity.value
            if (
                isinstance(activity, CaptureActivity)
                and (acquisition := activity.acquisition) is not None
                and acquisition.phase is not AcquisitionPhase.STOPPING
            ):
                stopping = acquisition.model_copy(update={"phase": AcquisitionPhase.STOPPING, "pause_requested": False})
                await self._activity.set(activity.model_copy(update={"acquisition": stopping}))
                task.cancel()
            self._resume_event.set()
            with suppress(asyncio.CancelledError):
                await settle(task)

    async def wait_acquisition(self) -> None:
        """Wait for acquisition completion, or return immediately if none has started."""
        if (task := self._acq_task) is not None:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise

    async def _discover_remote_stores(self) -> None:
        """Materialize the conservative object-store intersection across all camera hosts."""
        local = self._system.remotes
        reported = await asyncio.gather(
            *(camera.remote_stores() for camera in self._hal.cameras.values()),
            return_exceptions=True,
        )
        available = {
            name
            for name, remote in local.items()
            if all(
                not isinstance(camera_stores, BaseException)
                and camera_stores.get(name) == remote_store_fingerprint(remote.connection)
                for camera_stores in reported
            )
        }
        self._remote_stores = {name: local[name] for name in sorted(available)}
        for camera_id, camera_stores in zip(self._hal.cameras, reported, strict=True):
            if isinstance(camera_stores, BaseException):
                logger.warning("Could not discover remote stores for camera %s: %s", camera_id, camera_stores)

    def _validate_startup(self) -> None:
        """Validate persisted state against hardware capabilities established by HAL."""
        violations = [
            *self._laser_modulation_violations(),
            *self._autosave_policy_violations(self._hal.device_interfaces),
            *self._profile_interface_violations(self._hal.device_interfaces),
            *self._signal_port_violations(),
            *self._stage_position_violations(),
        ]
        if violations:
            raise StartupError(violations)

    def _imaging_laser_ids(self) -> set[str]:
        imaging = self._store.value.imaging
        return {uid for profile in imaging.profiles.values() for uid in profile.lasers}

    def _laser_modulation_violations(self) -> list[Violation]:
        violations = []
        for profile_id, profile in self._store.value.imaging.profiles.items():
            for uid, requested in profile.lasers.items():
                laser = self._hal.lasers.get(uid)
                if laser is None:
                    continue
                mode = laser.props.cached_model("modulation_mode")
                if mode is None or requested not in (mode.options or []):
                    violations.append(
                        Violation(
                            code="imaging.laser.modulation_unsupported",
                            msg=f"Imaging laser '{uid}' does not support {requested} modulation.",
                            loc=("imaging", "profiles", profile_id, "lasers", uid),
                        )
                    )
        return violations

    def _autosave_policy_violations(self, interfaces: Mapping[str, DeviceInterface]) -> list[Violation]:
        """Reject explicit autosave names that cannot be persisted as writable properties."""
        topology = self._hal.topology
        groups = [(None, topology.devices), *((uid, node.devices) for uid, node in topology.nodes.items())]
        violations = []
        for node_id, devices in groups:
            for device_id, config in devices.items():
                interface = interfaces.get(device_id)
                if config.autosave == "*" or interface is None or interface.is_fallback:
                    continue
                loc: ViolationLoc = ("hal", "devices", device_id, "autosave")
                if node_id is not None:
                    loc = ("hal", "nodes", node_id, "devices", device_id, "autosave")
                for index, name in enumerate(config.autosave):
                    info = interface.properties.get(name)
                    if info is None or info.access != "rw":
                        violations.append(
                            Violation(
                                code="device.autosave.not_writable",
                                msg=f"Autosave requires a writable property: '{device_id}.{name}'.",
                                loc=(*loc, index),
                            )
                        )
        return violations

    def _profile_interface_violations(self, interfaces: Mapping[str, DeviceInterface]) -> list[Violation]:
        interfaces = {uid: interface for uid, interface in interfaces.items() if not interface.is_fallback}
        offline = {uid for uid, interface in self._hal.device_interfaces.items() if interface.is_fallback}
        violations = []
        for profile_id, profile in self._store.value.imaging.profiles.items():
            profile_loc = ("state", "imaging", "profiles", profile_id)
            for uid in profile.sync:
                interface = interfaces.get(uid)
                if interface is not None and interface.type != "signal_generator":
                    violations.append(
                        Violation(
                            code="imaging.profile.sync.not_signal_generator",
                            msg=f"Device '{uid}' is a '{interface.type}', not a signal generator.",
                            loc=(*profile_loc, "sync", uid),
                        )
                    )

            for device_id, props in ((uid, props) for uid, props in profile.props.items() if uid not in offline):
                interface = interfaces.get(device_id)
                if interface is None:
                    violations.append(
                        Violation(
                            code="imaging.profile.props.device_unavailable",
                            msg=f"Settings target device '{device_id}' is unavailable.",
                            loc=(*profile_loc, "props", device_id),
                        )
                    )
                    continue
                for prop in props:
                    info = interface.properties.get(prop)
                    if info is None:
                        violations.append(
                            Violation(
                                code="imaging.profile.props.property_missing",
                                msg=f"Device '{device_id}' has no property '{prop}'.",
                                loc=(*profile_loc, "props", device_id, prop),
                            )
                        )
                    elif info.access != "rw":
                        violations.append(
                            Violation(
                                code="imaging.profile.props.property_read_only",
                                msg=f"Property '{device_id}.{prop}' is read-only.",
                                loc=(*profile_loc, "props", device_id, prop),
                            )
                        )

            for device_id, commands in (
                (uid, commands) for uid, commands in profile.setup.items() if uid not in offline
            ):
                interface = interfaces.get(device_id)
                if interface is None:
                    violations.append(
                        Violation(
                            code="imaging.profile.setup.device_unavailable",
                            msg=f"Setup target device '{device_id}' is unavailable.",
                            loc=(*profile_loc, "setup", device_id),
                        )
                    )
                    continue
                for index, command in enumerate(commands):
                    if command.attr not in interface.commands:
                        violations.append(
                            Violation(
                                code="imaging.profile.setup.command_missing",
                                msg=f"Device '{device_id}' has no command '{command.attr}'.",
                                loc=(*profile_loc, "setup", device_id, index, "attr"),
                            )
                        )
        return violations

    def _signal_port_violations(self) -> list[Violation]:
        """Check profile waveforms against ports discovered by HAL."""
        profiles = self._store.value.imaging.profiles
        violations = []
        for profile_id, profile in profiles.items():
            for uid, signals in profile.sync.items():
                if (generator := self._hal.signal_generators.get(uid)) is None:
                    continue
                ports = generator.ports.value
                if ports is None:
                    raise RuntimeError(f"HAL has not initialized ports for signal generator '{uid}'")
                for port in sorted(signals.waveforms.keys() - ports.keys()):
                    violations.append(
                        Violation(
                            code="imaging.profile.sync.port_missing",
                            msg=f"Signal generator '{uid}' has no port '{port}'.",
                            loc=(
                                "state",
                                "imaging",
                                "profiles",
                                profile_id,
                                "sync",
                                uid,
                                "waveforms",
                                port,
                            ),
                        )
                    )
        return violations

    def _stage_position_violations(self) -> list[Violation]:
        """Check task positions against the stage bounds validated by HAL."""
        stage = self._hal.stage
        limits: dict[str, tuple[float, float]] = {}
        for axis, handle in (("x", stage.x), ("y", stage.y), ("z", stage.z)):
            lower, upper = handle.lower_limit.value, handle.upper_limit.value
            if lower is None or upper is None:
                raise RuntimeError(f"HAL has not initialized the {axis}-axis limits")
            limits[axis] = (lower, upper)
        violations = []

        def check(value: float, axis: str, loc: ViolationLoc, label: str) -> None:
            lower, upper = limits[axis]
            if not lower <= value <= upper:
                violations.append(
                    Violation(
                        code="state.stage_position.out_of_bounds",
                        msg=f"{label} ({value}) is outside the {axis}-axis range [{lower}, {upper}].",
                        loc=loc,
                    )
                )

        task_indices = {task.id: index for index, task in enumerate(self._store.value.plan)}
        for volume_index, volume in enumerate(self._compute_volumes()):
            task_loc = ("state", "plan", task_indices[volume.task])
            label = f"Task '{volume.task}' volume {volume_index + 1}"
            check(volume.x, "x", (*task_loc, "xy"), f"{label} x")
            check(volume.y, "y", (*task_loc, "xy"), f"{label} y")
            check(volume.z_start, "z", (*task_loc, "z", "start"), f"{label} z start")
            check(volume.z_end, "z", (*task_loc, "z", "end"), f"{label} z end")
        return violations

    async def _validate_continuous_scan(self) -> None:
        """Check the continuous-scan devices can pace, scan, and record every profile's pass."""
        if (scan := self._hal.topology.continuous_scan) is None:
            return
        loc: ViolationLoc = ("hal", "continuous_scan")
        violations: list[Violation] = []

        def violation(code: str, msg: str, at: ViolationLoc) -> None:
            violations.append(Violation(code=f"hal.continuous_scan.{code}", msg=msg, loc=at))

        generator = self._hal.signal_generators.get(scan.generator)
        pacing = None if generator is None else await generator.get_edge_pacing()
        if generator is None:
            violation("generator", f"'{scan.generator}' is not a signal generator.", (*loc, "generator"))
        elif pacing is None:
            # Free-run passes need it too: the planner places plane boundaries on divided encoder edges.
            violation("edge_pacing", f"Signal generator '{scan.generator}' has no edge source.", (*loc, "generator"))
        recorder = self._hal.recorders.get(scan.recorder)
        markers: dict[str, str] = {}
        if recorder is None:
            violation("recorder", f"'{scan.recorder}' is not a position recorder.", (*loc, "recorder"))
        else:
            markers = await recorder.get_markers()
            # Both devices filter the same encoder terminal, and NI keeps one filter per terminal.
            if pacing is not None and (await recorder.get_encoder_a()).lower() == pacing.source.lower():
                if await recorder.get_filter_s() != pacing.filter_s:
                    violation(
                        "filter_mismatch",
                        f"Recorder '{scan.recorder}' and generator '{scan.generator}' filter encoder "
                        f"'{pacing.source}' differently.",
                        loc,
                    )
            elif pacing is not None:
                violation(
                    "encoder_source",
                    f"Generator '{scan.generator}' divides '{pacing.source}', not the encoder "
                    f"recorder '{scan.recorder}' records.",
                    loc,
                )
        if await getattr(self._hal.stage, scan.axis).get_continuous_scan_info() is None:
            violation(
                "scanner",
                f"Stage {scan.axis} axis cannot scan continuously.",
                ("hal", "stage", scan.axis),
            )

        imaging = self._store.value.imaging
        for profile_id, profile in imaging.profiles.items():
            at: ViolationLoc = ("state", "imaging", "profiles", profile_id)
            if set(profile.sync) != {scan.generator}:
                violation(
                    "profile_sync",
                    f"Profile '{profile_id}' must sync exactly the scan generator '{scan.generator}'.",
                    (*at, "sync"),
                )
            cameras = {imaging.channels[ch].detection for ch in profile.channels if ch in imaging.channels}
            if recorder is not None and (unmarked := sorted(cameras - set(markers))):
                violation(
                    "markers",
                    f"Profile '{profile_id}' images {', '.join(unmarked)} without a recorder marker.",
                    (*at, "channels"),
                )
        if violations:
            raise StartupError(violations)

    async def _refresh_device_props(self) -> None:
        """Best-effort hydration of every device's latest-successful property cache."""
        devices = list(self._hal.devices.items())
        results = await asyncio.gather(
            *(handle.props.refresh() for _, handle in devices),
            return_exceptions=True,
        )
        for (device_id, _), result in zip(devices, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                logger.warning("Could not refresh properties for device %s: %s", device_id, result)
                continue
            failed = [name for name, prop_result in result.results.items() if not prop_result.is_ok]
            if failed:
                logger.warning("Could not refresh properties %s for device %s", failed, device_id)

    def _build_channels(self) -> dict[str, Channel]:
        return {
            uid: Channel(
                uid=uid,
                camera=self._hal.cameras[config.detection],
            )
            for uid, config in self._store.value.imaging.channels.items()
        }

    def _device(self, device_id: str) -> DeviceHandle:
        try:
            return self._hal.devices[device_id]
        except KeyError:
            raise KeyError(f"Device '{device_id}' not found") from None

    def _channel_config(self, channel_id: str) -> ChannelConfig:
        return self._store.value.imaging.channels[channel_id]

    def _channel_for_camera(self, camera_id: str) -> str | None:
        for ch_id in self.active_profile.channels:
            config = self._store.value.imaging.channels.get(ch_id)
            if config is not None and config.detection == camera_id and ch_id in self._channels:
                return ch_id
        return None

    def _settable_devices(self) -> set[str]:
        return self._store.value.imaging.get_profile_settable_devices(
            self._active_profile_id.value,
            self._hal.topology,
        )

    def _ensure_not_busy(self, operation: str) -> None:
        if self._busy.value:
            raise InstrumentBusyError(f"Unable to {operation} while a capture is running")

    def _ensure_idle(self, operation: str) -> None:
        activity = self._activity.value
        if not isinstance(activity, IdleActivity):
            raise InstrumentBusyError(f"Unable to {operation} while {activity.kind} is running")

    async def _inhibit_laser_outputs(self) -> None:
        await _gather_hardware(*(laser.call("output_disable") for laser in self._hal.lasers.values()))

    @asynccontextmanager
    async def _pause_preview_for_reconfiguration(self) -> AsyncIterator[None]:
        """Inhibit output and pause preview; resume with the preview channels only after success.

        Caller holds the lock.
        """
        was_previewing = isinstance(self._activity.value, PreviewActivity)
        if was_previewing:
            await self._stop_preview()
        await self._inhibit_laser_outputs()
        try:
            yield
        except BaseException:
            try:
                await self._inhibit_laser_outputs()
            except Exception:
                logger.exception("Failed to inhibit output after reconfiguration failure")
            raise
        if was_previewing:
            await self._start_preview()

    async def _start_preview(self) -> None:
        """Start preview for the preview channels. Caller holds ``self._lock``."""
        self._require_connected_hardware()
        if not isinstance(self._activity.value, IdleActivity):
            logger.warning("Preview or Acquisition already running")
            return
        channels = self.active_channels
        chans = [channels[uid] for uid in self._preview_channels.value if uid in channels]
        if not chans:
            raise OperationRejectedError("No channels to preview")
        await self._require_settled_routes("starting preview")
        self._preview_source_ids.clear()
        self._preview_positions.clear()

        laser_chans = self._profile_lasers(self.active_profile)
        try:
            await self._inhibit_laser_outputs()
            await _gather_hardware(*(ch.prepare_laser(self.active_profile.lasers[ch.laser.uid]) for ch in laser_chans))
            await _gather_hardware(*(ch.camera.start_preview() for ch in chans))
            await self._reset_preview()
            with suppress(NotImplementedError, RuntimeError):
                axis = self._hal.stage.scanning_axis
                if await axis.props.get_value("ttl_stepping_available"):
                    await axis.reset_ttl_stepper()
            await _gather_hardware(*(ch.enable_laser_output() for ch in laser_chans))
            await self._start_signal_generators()
            await self._activity.set(PreviewActivity(channels=tuple(ch.uid for ch in chans)))
        except BaseException:
            try:
                await self._teardown_preview(chans)
            except Exception:
                logger.exception("Preview startup cleanup failed")
            raise
        logger.info("Preview started (%d channels)", len(chans))

    async def _stop_preview(self) -> None:
        """Stop a running preview while retaining valid cached preview sources. Caller holds ``self._lock``.

        Does nothing unless preview is running, so it never ends a capture.
        """
        activity = self._activity.value
        if not isinstance(activity, PreviewActivity):
            return
        try:
            await self._teardown_preview([self._channels[uid] for uid in activity.channels])
        finally:
            await self._activity.set(IdleActivity())
        logger.info("Preview stopped")

    async def _teardown_preview(self, chans: Sequence[Channel]) -> None:
        """Inhibit output, stop generation, then stop the cameras; finish every step before reporting failures."""
        laser_chans = self._all_lasers()
        results = await asyncio.gather(*(ch.disable_laser_output() for ch in laser_chans), return_exceptions=True)
        results.extend(await asyncio.gather(self._stop_signal_generators(), return_exceptions=True))
        results.extend(await asyncio.gather(*(ch.camera.stop_preview() for ch in chans), return_exceptions=True))
        if errors := [result for result in results if isinstance(result, BaseException)]:
            raise BaseExceptionGroup("Preview shutdown failed", errors)

    async def _reset_preview(self) -> None:
        """Invalidate preview, establish every new camera source identity, then resume delivery."""
        self._preview_source_ids.clear()
        self._preview_positions.clear()
        await self._stream_revision.set(self._stream_revision.value + 1)
        cameras = {channel.camera.uid: channel.camera for channel in self.active_channels.values()}
        source_ids = await asyncio.gather(*(camera.reset_preview_stream() for camera in cameras.values()))
        self._preview_source_ids = dict(zip(cameras, source_ids, strict=True))

    def _apply_viewport(self, channels: Mapping[str, Channel]) -> None:
        for ch_id, ch in channels.items():
            rot = self._hal.topology.detection[self._channel_config(ch_id).detection].rotation_deg
            ch.camera.preview_viewport.update(self._viewport.to_sensor_space(rot) if rot else self._viewport)

    async def _subscribe_camera(self, cam_id: str, camera: CameraHandle) -> None:
        async def forward_overview(frame: bytes) -> None:
            await self._emit_preview_frame(cam_id, PreviewLayer.OVERVIEW, frame)

        async def forward_viewport(frame: bytes) -> None:
            await self._emit_preview_frame(cam_id, PreviewLayer.VIEWPORT, frame)

        self._preview_unsubs.append(camera.subscribe("preview", forward_overview))
        self._preview_unsubs.append(camera.subscribe("preview_viewport", forward_viewport))

    async def _emit_preview_frame(self, camera_id: str, layer: PreviewLayer, frame: bytes) -> None:
        """Reject stale camera streams, then map one packed source frame onto its active channel."""
        try:
            source = preview_source_header(frame)
        except ValueError:
            logger.warning("Dropping invalid preview source packet from %s", camera_id, exc_info=True)
            return
        if source.camera_id != camera_id or source.source_stream_id != self._preview_source_ids.get(camera_id):
            return
        if (channel_id := self._channel_for_camera(camera_id)) is None:
            return
        position = self._preview_position(camera_id, source.frame_idx)
        await self._preview.emit((channel_id, layer, frame, position))

    def _preview_position(self, camera_id: str, frame_idx: int) -> StagePosition | None:
        positions = self._preview_positions.setdefault(camera_id, {})
        if frame_idx > max(positions, default=-1):
            stage = self._hal.stage
            x, y, z = stage.x.position.value, stage.y.position.value, stage.z.position.value
            position = None
            if (
                (not isinstance(self._activity.value, IdleActivity) or self._snapshot_active)
                and x is not None
                and y is not None
                and z is not None
                and all(math.isfinite(value) for value in (x, y, z))
            ):
                position = StagePosition(x=x, y=y, z=z)
            positions[frame_idx] = position
            # Retain recent captures for late detail packets; never re-anchor an older unknown frame.
            if len(positions) > 16:
                del positions[min(positions)]
        return positions.get(frame_idx)

    def _routing_scope(self, dimension: str | None) -> list[str]:
        if dimension is None:
            return list(self._hal.routing)
        if dimension not in self._hal.routing:
            raise OperationRejectedError(f"No routing dimension '{dimension}'")
        return [dimension]

    async def _ensure_routes(self, routes: Mapping[str, str]) -> None:
        """Under the Instrument lock, select only unsettled or different routes."""
        if not routes:
            return
        requested = list(routes.items())
        current = await asyncio.gather(*(self._hal.routing[uid].current_route() for uid, _ in requested))
        routes = {uid: route for (uid, route), actual in zip(requested, current, strict=True) if actual != route}
        if not routes:
            return

        async with self._pause_preview_for_reconfiguration():
            await _gather_hardware(*(self._hal.routing[uid].select(route) for uid, route in routes.items()))

    async def _apply_profile(self, profile_id: str) -> None:
        """Drive hardware to a saved profile config and invalidate the previous preview stream.

        The hardware steps read the active profile via the Cell, so the id is set first and rolled back
        on failure — it always names the last fully-applied profile. Requires exclusive access, guaranteed
        either by holding ``self._lock`` (the ``set_active_profile`` path) or by a busy capture (the
        ``start_acquisition`` loop, where every other transition bails). A new profile previews all its channels.
        """
        if profile_id not in self._store.value.imaging.profiles:
            raise OperationRejectedError(f"No such profile '{profile_id}'")
        previous_id = self._active_profile_id.value
        await self._active_profile_id.set(profile_id)
        try:
            await self._reset_preview()
            await self._apply_filters()
            await self._apply_settings()
            await self._run_setup_commands()
            await self._apply_signals()
            self.update_viewport()
        except Exception:
            await self._active_profile_id.set(previous_id)
            raise
        if profile_id != previous_id:
            await self._preview_excluded.set(frozenset())

    def _all_lasers(self) -> list[Illumination]:
        return [Illumination(uid, laser) for uid, laser in self._hal.lasers.items()]

    def _profile_lasers(self, profile: ProfileConfig) -> list[Illumination]:
        return [Illumination(uid, self._hal.lasers[uid]) for uid in profile.lasers]

    async def _apply_settings(self) -> None:
        """Apply the active profile's saved settings. Caller owns the runtime transition."""
        profile = self.active_profile
        if invalid := set(profile.props) - self._settable_devices():
            msg = f"devices not settable for profile '{self._active_profile_id.value}': {sorted(invalid)}"
            raise OperationRejectedError(msg)
        capturing = isinstance(self._activity.value, CaptureActivity)

        async def _apply_device_props(device_id: str, props: Mapping[str, Any]) -> None:
            handle = self._hal.devices[device_id]
            interface = self._hal.device_interfaces[device_id]
            if interface.is_fallback:
                props = {
                    name: value
                    for name, value in props.items()
                    if name in interface.properties and interface.properties[name].access == "rw"
                }
            if capturing and device_id in self._hal.cameras:
                props = {
                    name: value
                    for name, value in props.items()
                    if (cached := handle.props.cached_model(name)) is None or cached.value != value
                }
            if not props:
                return
            result = await handle.props.set(**props)
            if not result.is_ok:
                failed = sorted(name for name, prop_result in result.results.items() if not prop_result.is_ok)
                raise OperationRejectedError(f"Unable to apply properties {failed} to device '{device_id}'")

        await asyncio.gather(
            *(_apply_device_props(device_id, profile.props[device_id]) for device_id in sorted(profile.props))
        )
        coros = []
        for ch_id, ch in self.active_channels.items():
            roi = profile.rois.get(self._channel_config(ch_id).detection)
            if not capturing:
                coros.append(ch.camera.update_roi(roi) if roi is not None else ch.camera.reset_roi())
                continue
            current_roi = ch.camera.roi.value
            if roi is not None:
                if current_roi != roi:
                    coros.append(ch.camera.update_roi(roi))
            else:
                sensor_size = ch.camera.sensor_size_px.value
                full_roi = SensorROI(w=sensor_size.x, h=sensor_size.y) if sensor_size is not None else None
                if full_roi is None or current_roi != full_roi:
                    coros.append(ch.camera.reset_roi())
        if coros:
            await asyncio.gather(*coros)
        await self.fov.get()

    async def _apply_filters(self) -> None:
        desired: dict[str, str] = {}
        for ch_id in self.active_channels:
            desired.update(self._channel_config(ch_id).filters)
        await asyncio.gather(*(self._hal.fws[fw_id].select(label, wait=True) for fw_id, label in desired.items()))

    async def _apply_signals(self) -> None:
        for uid, signals in self.active_profile.sync.items():
            await self._hal.signal_generators[uid].load(signals)

    async def _start_signal_generators(self, repeat: int | None = None) -> None:
        handles = [self._hal.signal_generators[uid] for uid in self.active_profile.sync]
        await _gather_hardware(*(h.start() if repeat is None else h.start(repeat) for h in handles))

    async def _stop_signal_generators(self) -> None:
        handles = [self._hal.signal_generators[uid] for uid in self.active_profile.sync]
        await _gather_hardware(*(h.stop() for h in handles))

    async def _run_setup_commands(self) -> None:
        for device_id, commands in self.active_profile.setup.items():
            if self._hal.device_interfaces[device_id].is_fallback:
                continue
            result = await self._hal.devices[device_id].run_commands(commands)
            if not result.is_ok:
                failed = sorted(name for name, command_result in result.results.items() if not command_result.is_ok)
                raise OperationRejectedError(f"Setup commands {failed} failed for device '{device_id}'")

    async def _update_active_profile_config(self, profile: ProfileConfig) -> None:
        imaging = self._store.value.imaging
        profile_id = self._active_profile_id.value
        imaging = imaging.model_copy(update={"profiles": {**imaging.profiles, profile_id: profile}})
        await self._store.update(imaging=imaging)

    async def _autosave_properties(self, device_id: str, results: PropResults) -> None:
        """Persist selected user edits only; workflow writes use device handles directly."""
        selection = self._hal.topology.device_configs[device_id].autosave
        if (
            not selection
            or device_id not in self._settable_devices()
            or self._hal.device_interfaces[device_id].is_fallback
        ):
            return
        interface = self._hal.device_interfaces[device_id]
        updates = {
            name: model.value
            for name, model in results.ok.items()
            if (info := interface.properties.get(name)) is not None
            and info.access == "rw"
            and (selection == "*" or name in selection)
        }
        if updates:
            profile = self.active_profile
            props = {**profile.props, device_id: {**profile.props.get(device_id, {}), **updates}}
            await self._persist_device_edit(device_id, profile.model_copy(update={"props": props}))

    async def _persist_device_edit(self, device_id: str, profile: ProfileConfig) -> None:
        """Report persistence failures after an accepted hardware edit without rolling it back."""
        try:
            await self._update_active_profile_config(profile)
        except OSError as error:
            msg = f"Device '{device_id}' accepted the change, but profile settings could not be saved: {error}"
            raise SettingsPersistenceError(msg) from error

    async def _undoable_edit[T](
        self,
        label: str,
        prepare: Callable[[], T],
        write: Callable[[T], Awaitable[Change[T]]],
        *,
        edit_id: uuid.UUID | None = None,
    ) -> Change[T]:
        """Prepare, persist, and record under the undo/redo lock; return the writer's change.

        Writers return committed values and never record history or reacquire the lock.
        """
        async with self._lock:
            self._ensure_not_busy(label.lower())
            change = await write(prepare())
            await self._history.record(label, change, write, merge_key=edit_id)
            return change

    async def _write_routing_rule(self, dimension: str, rule: RoutingRule | None) -> Change[RoutingRule | None]:
        self._routing_scope(dimension)
        routing = dict(self._store.value.routing)
        before = routing.pop(dimension, None)
        if rule is not None:
            routing[dimension] = rule
        await self._store.update(routing=routing)
        return Change(before=before, after=self._store.value.routing.get(dimension))

    async def _write_profile(self, value: tuple[str, ProfilePatch]) -> Change[tuple[str, ProfilePatch]]:
        profile_id, patch = value
        if "lasers" in patch.model_fields_set:
            self._ensure_idle("change profile lasers")
            for uid, requested in patch.lasers.items():
                laser = self._hal.lasers.get(uid)
                mode = laser.props.cached_model("modulation_mode") if laser is not None else None
                if mode is None or requested not in (mode.options or []):
                    raise OperationRejectedError(f"Laser '{uid}' does not support {requested} modulation")
        imaging = self._store.value.imaging
        if profile_id not in imaging.profiles:
            raise OperationRejectedError(f"No such profile '{profile_id}'")
        profile = imaging.profiles[profile_id]
        before = ProfilePatch.model_validate(profile.model_dump(include=patch.model_fields_set))
        updated = profile.model_copy(update=patch.changes())
        await self._store.update(
            imaging=imaging.model_copy(update={"profiles": {**imaging.profiles, profile_id: updated}})
        )
        after = ProfilePatch.model_validate(
            self._store.value.imaging.profiles[profile_id].model_dump(include=patch.model_fields_set)
        )
        return Change(before=(profile_id, before), after=(profile_id, after))

    async def _write_channel(self, channel_id: str, patch: ChannelPatch) -> Change[ChannelPatch]:
        imaging = self._store.value.imaging
        if channel_id not in imaging.channels:
            raise OperationRejectedError(f"No such channel '{channel_id}'")
        channel = imaging.channels[channel_id]
        before = ChannelPatch.model_validate(channel.model_dump(include=patch.model_fields_set))
        updated = channel.model_copy(update=patch.changes())
        await self._store.update(
            imaging=imaging.model_copy(update={"channels": {**imaging.channels, channel_id: updated}})
        )
        after = ChannelPatch.model_validate(
            self._store.value.imaging.channels[channel_id].model_dump(include=patch.model_fields_set)
        )
        return Change(before=before, after=after)

    async def _write_output(self, patch: WriterPatch) -> Change[WriterPatch]:
        before = WriterPatch.model_validate(self._store.value.output.model_dump(include=patch.model_fields_set))
        await self._store.update(output=self._store.value.output.model_copy(update=patch.changes()))
        after = WriterPatch.model_validate(self._store.value.output.model_dump(include=patch.model_fields_set))
        return Change(before=before, after=after)

    async def _write_metadata(self, metadata: dict[str, Any]) -> Change[dict[str, Any]]:
        state = self._store.value
        try:
            validated = state.metadata_cls.model_validate(metadata).model_dump()
        except ValidationError as e:
            raise OperationRejectedError("; ".join(err["msg"] for err in e.errors())) from e
        await self._store.update(metadata=validated)
        return Change(before=state.metadata, after=self._store.value.metadata)

    async def _write_plan(self, plan: list[AcquisitionTask]) -> Change[list[AcquisitionTask]]:
        before = self._store.value.plan
        await self._store.update(plan=plan)
        return Change(before=before, after=self._store.value.plan)

    async def _write_task(self, task: AcquisitionTask) -> Change[AcquisitionTask]:
        plan = list(self._store.value.plan)
        for index, current in enumerate(plan):
            if current.id == task.id:
                plan[index] = task
                await self._store.update(plan=plan)
                return Change(before=current, after=self._store.value.plan[index])
        raise OperationRejectedError(f"No such task '{task.id}'")

    def _compute_preview_channels(self) -> tuple[str, ...]:
        """Active-profile channels the user has not turned off for preview."""
        # A preset replaces the profiles a moment before the active profile follows.
        profile = self._store.value.imaging.profiles.get(self._active_profile_id.value)
        if profile is None:
            return ()
        excluded = self._preview_excluded.value
        return tuple(uid for uid in profile.channels if uid not in excluded)

    def _sheet_projection_params(self) -> tuple[str, float]:
        output = self._store.value.output
        sheet_axis = output.sheet_axis or "y"
        cos_theta = abs(math.cos(math.radians(float(output.sheet_angle_deg or 62.0))))
        return sheet_axis, cos_theta

    def _compute_profile_fovs(self) -> dict[str, dict[str, Bounds]]:
        """Resolve each saved profile ROI into specimen-space detection FOVs."""
        imaging = self._store.value.imaging
        sheet_axis, cos_theta = self._sheet_projection_params()
        fovs: dict[str, dict[str, Bounds]] = {}
        for profile_id, profile in imaging.profiles.items():
            profile_fovs: dict[str, Bounds] = {}
            for channel_id in profile.channels:
                channel = imaging.channels.get(channel_id)
                if channel is None:
                    continue
                camera_id = channel.detection
                if camera_id in profile_fovs:
                    continue
                camera = self._hal.cameras.get(camera_id)
                if camera is None or (pixel_size := camera.pixel_size_um.value) is None:
                    continue
                if (sensor_size := camera.sensor_size_px.value) is None:
                    continue
                roi = profile.rois.get(camera_id)
                x, y, width_px, height_px = (
                    (roi.x, roi.y, roi.w, roi.h) if roi is not None else (0, 0, sensor_size.x, sensor_size.y)
                )
                path = self._hal.topology.detection[camera_id]
                factor_y, factor_x = path.effective_pixel_size_um(pixel_size.y, pixel_size.x)
                cx = (x + width_px / 2 - sensor_size.x / 2) * factor_x
                cy = (y + height_px / 2 - sensor_size.y / 2) * factor_y
                width, height = width_px * factor_x, height_px * factor_y
                if sheet_axis == "y":
                    cx, cy, width, height = cy * cos_theta, cx, height * cos_theta, width
                else:
                    cx, width = cx * cos_theta, width * cos_theta
                match path.rotation_deg % 360:
                    case 90:
                        cx, cy, width, height = -cy, cx, height, width
                    case 180:
                        cx, cy = -cx, -cy
                    case 270:
                        cx, cy, width, height = cy, -cx, height, width
                profile_fovs[camera_id] = Bounds(
                    min=Point2D(x=cx - width / 2, y=cy - height / 2),
                    max=Point2D(x=cx + width / 2, y=cy + height / 2),
                )
            fovs[profile_id] = profile_fovs
        return fovs

    async def _compute_current_fov(self) -> tuple[float, float]:
        if not self._hal.cameras:
            raise RuntimeError("Instrument is not open")
        detection = self._hal.topology.detection
        sheet_axis, cos_theta = self._sheet_projection_params()
        fovs: list[tuple[float, float]] = []
        for ch_id, channel in self.active_channels.items():
            frame_area = await channel.camera.frame_area_um.get()
            cam_id = self._channel_config(ch_id).detection
            path = detection[cam_id]
            w, h = self._camera_frame_extent_um(cam_id, frame_area)
            w, h = (h * cos_theta, w) if sheet_axis == "y" else (w * cos_theta, h)
            if path.rotation_deg % 180 != 0:
                w, h = h, w
            fovs.append((w, h))
        active_id = self._active_profile_id.value
        if fovs:
            if not all(f == fovs[0] for f in fovs):
                logger.warning("Profile '%s' cameras disagree on FOV; using bounding box", active_id)
            return (max(w for w, _ in fovs), max(h for _, h in fovs))

        envelope = Bounds.envelope(self.profile_fovs.value.get(active_id, {}).values())
        return (0.0, 0.0) if envelope is None else (envelope.width, envelope.height)

    def _compute_volumes(self) -> list[PlannedVolume]:
        """Resolve persisted task definitions into ordered executable volumes."""
        state = self._store.value
        fovs = self.profile_fovs.value
        planned_volumes = []
        for task in state.plan:
            if task.scan is not None and task.scan.strips is not None:
                pairs = (
                    ((strip, profile) for strip in task.scan.strips for profile in task.profiles)
                    if task.iteration is IterationOrder.POSITION_MAJOR
                    else ((strip, profile) for profile in task.profiles for strip in task.scan.strips)
                )
                for strip, profile in pairs:
                    routes = state.resolve_routes(self._hal.topology, x=strip.x_start, y=strip.y)
                    strip_scan = task.scan.model_copy(
                        update={
                            "start": strip.x_start,
                            "end": strip.x_end,
                            "y_stack": None,
                            "z_stack": None,
                            "strips": [strip],
                        }
                    )
                    planned_volumes.append(
                        PlannedVolume(
                            task=task.id,
                            profile=profile,
                            x=strip.x_start,
                            y=strip.y,
                            z_start=strip.z,
                            z_step=task.scan.spacing,
                            scan=strip_scan,
                            scan_direction=strip.direction,
                            z_end=strip.z,
                            routes=routes,
                            acquire_dark_frames=task.acquire_dark_frames,
                            dark_frame_count=task.dark_frame_count,
                            save_2d_image=task.save_2d_image,
                        )
                    )
                continue
            bounds = [bound for profile_id in task.profiles for bound in fovs.get(profile_id, {}).values()]
            tile_width = min((bound.width for bound in bounds), default=0.0)
            tile_height = min((bound.height for bound in bounds), default=0.0)
            positions = resolve_xy(
                task.xy,
                width=tile_width,
                height=tile_height,
                traversal=task.traversal,
            )
            y_directions: dict[int, Literal[1, -1]] = {}
            if task.scan is not None and task.scan.y_stack is not None:
                positions = [Point2D(x=task.xy.points[0].x, y=y) for y in task.scan.y_stack.positions]
                can_reverse = task.scan.overview or self._scan_is_free_run(task.scan)
                if task.scan.y_stack.serpentine and can_reverse:
                    y_directions = {i: (-1 if i % 2 else 1) for i in range(len(positions))}
            resolved = [
                (
                    point,
                    resolve_z(task.z, point),
                    state.resolve_routes(self._hal.topology, x=point.x, y=point.y),
                    y_directions.get(idx, 1),
                )
                for idx, point in enumerate(positions)
            ]
            if task.scan is not None and task.scan.z_stack is not None:
                resolved = [
                    (point, ZRange(start=plane, end=plane), routes, direction)
                    for plane in task.scan.z_stack.positions
                    for point, _hold, routes, direction in resolved
                ]
            if task.iteration is IterationOrder.POSITION_MAJOR:
                ordered = (
                    (point, z, routes, direction, profile)
                    for point, z, routes, direction in resolved
                    for profile in task.profiles
                )
            else:
                ordered = (
                    (point, z, routes, direction, profile)
                    for profile in task.profiles
                    for point, z, routes, direction in resolved
                )
            planned_volumes.extend(
                PlannedVolume(
                    task=task.id,
                    profile=profile,
                    x=point.x,
                    y=point.y,
                    z_start=z.start,
                    z_step=task.scan.spacing if task.scan else state.imaging.profiles[profile].z_step,
                    scan=task.scan,
                    scan_direction=1 if direction >= 0 else -1,
                    z_end=z.end,
                    routes=routes,
                    acquire_dark_frames=task.acquire_dark_frames,
                    dark_frame_count=task.dark_frame_count,
                    save_2d_image=task.save_2d_image,
                )
                for point, z, routes, direction, profile in ordered
            )
        return planned_volumes

    async def _writer_throughput_gb_s(self) -> tuple[float | None, float | None]:
        """Aggregate live ``(raw_gb_s, compressed_gb_s)`` across active cameras."""
        results = await asyncio.gather(
            *(cam.writer_throughput_gb_s() for cam in self._hal.cameras.values()),
            return_exceptions=True,
        )
        raw_total, comp_total = 0.0, 0.0
        has_raw, has_comp = False, False
        for res in results:
            if isinstance(res, tuple):
                raw_total += res[0]
                has_raw = True
                if res[1] is not None:
                    comp_total += res[1]
                    has_comp = True
        return (round(raw_total, 2) if has_raw else None, round(comp_total, 2) if has_comp else None)

    async def _update_acquisition(
        self,
        manifest: AcquisitionManifest,
        *,
        volume_index: int | None = None,
        phase: AcquisitionPhase | None = None,
        pause_requested: bool | None = None,
        frames_captured: int | None = None,
    ) -> ActiveAcquisition:
        capture = self._capture_activity()
        current = capture.acquisition
        if current is None:
            raise RuntimeError("cannot update acquisition state when no run is active")
        if current.id != manifest.id:
            raise RuntimeError("active acquisition does not match the running manifest")
        next_phase = current.phase if phase is None else phase
        if next_phase is AcquisitionPhase.CAPTURING or (frames_captured is not None and frames_captured > 0):
            raw_gb_s, compressed_gb_s = await self._writer_throughput_gb_s()
        else:
            raw_gb_s, compressed_gb_s = current.raw_gb_s, current.compressed_gb_s
        updated = ActiveAcquisition(
            id=current.id,
            manifest_revision=manifest.revision,
            volume_index=current.volume_index if volume_index is None else volume_index,
            phase=next_phase,
            pause_requested=current.pause_requested if pause_requested is None else pause_requested,
            frames_captured=current.frames_captured if frames_captured is None else frames_captured,
            raw_gb_s=raw_gb_s,
            compressed_gb_s=compressed_gb_s,
        )
        await self._activity.set(capture.model_copy(update={"acquisition": updated}))
        return updated

    def _capture_activity(self) -> CaptureActivity:
        activity = self._activity.value
        if not isinstance(activity, CaptureActivity):
            raise RuntimeError("no capture is running")
        return activity

    async def _resolve_voxel_size_yx(
        self, volume: PlannedVolume, camera_id: str, camera: CameraHandle
    ) -> tuple[float, float] | None:
        if volume.scan is not None and (sampling := volume.scan.resolve_camera_sampling_yz(camera_id)) is not None:
            return (sampling.z, sampling.y)
        det = self._hal.topology.detection.get(camera_id)
        if det is None or (cal := det.calibrated_pixel_size_um) is None:
            return None
        binning = await camera.props.get_value("binning")
        b = int(binning) if isinstance(binning, (int, float)) and binning >= 1 else 1
        return (cal.row_um * b, cal.col_um * b)

    async def _await_pause_if_requested(self, manifest: AcquisitionManifest, volume_index: int) -> None:
        if self._resume_event.is_set() or volume_index + 1 >= len(manifest.volumes):
            return
        await self._update_acquisition(manifest, phase=AcquisitionPhase.PAUSED, pause_requested=False)
        logger.info("Acquisition paused after strip %d of %d", volume_index + 1, len(manifest.volumes))
        await self._resume_event.wait()
        logger.info("Acquisition resumed at strip %d of %d", volume_index + 2, len(manifest.volumes))

    async def _ensure_darkfield_started(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        first_volume_index: int,
        trackers: dict[tuple[str, str], _DarkfieldTracker],
    ) -> _DarkfieldTracker | None:
        key = (volume.task, volume.profile)
        if not volume.acquire_dark_frames:
            return None
        if key not in trackers:
            before_ts = await self._capture_dark_frames(
                manifest, volume, first_volume_index=first_volume_index, phase_tag="before"
            )
            trackers[key] = _DarkfieldTracker(
                first_volume_index=first_volume_index,
                frames=volume.dark_frame_count,
                before_acquired_at=before_ts,
                threshold_s=self._dark_frame_post_scan_threshold_s,
            )
        return trackers[key]

    async def _finish_darkfield_group(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        tracker: _DarkfieldTracker,
    ) -> AcquisitionManifest:
        tracker.task_scan_duration_s = round(time.monotonic() - tracker.scan_started_mono, 3)
        if tracker.task_scan_duration_s >= self._dark_frame_post_scan_threshold_s and not self._cleanup_errors:
            tracker.after_acquired_at = await self._capture_dark_frames(
                manifest, volume, first_volume_index=tracker.first_volume_index, phase_tag="after"
            )
        return await self._finalize_darkfield_metadata(manifest, volume.profile, tracker)

    def _make_laser_telemetry(self, manifest: AcquisitionManifest) -> LaserPowerRecorder:
        def telemetry_context() -> dict[str, Any]:
            activity = self._activity.value
            active = activity.acquisition if isinstance(activity, CaptureActivity) else None
            if active is None:
                return {"activity": activity.kind}
            volume = manifest.volumes[active.volume_index]
            return {
                "volume_index": active.volume_index,
                "task": volume.task,
                "profile": volume.profile,
                "phase": active.phase,
            }

        return LaserPowerRecorder(
            self._system.resolve_storage(manifest.storage).target / "laser_power.jsonl",
            self._hal.lasers,
            self._hal.device_interfaces,
            acquisition_id=str(manifest.id),
            context=telemetry_context,
        )

    @staticmethod
    def _premove_target(
        manifest: AcquisitionManifest, volume_index: int, *, closing_darkfield: bool
    ) -> PlannedVolume | None:
        if closing_darkfield or volume_index + 1 >= len(manifest.volumes):
            return None
        candidate = manifest.volumes[volume_index + 1]
        return candidate if candidate.scan is not None and not candidate.scan.overview else None

    async def _execute_acquisition(self, manifest: AcquisitionManifest) -> None:  # noqa: C901
        """Execute every volume in a running manifest and finalize the acquisition."""
        diagnostics: list[dict[str, Any]] = []
        last_vol = {(vol.task, vol.profile): idx for idx, vol in enumerate(manifest.volumes) if vol.acquire_dark_frames}
        trackers: dict[tuple[str, str], _DarkfieldTracker] = {}
        telemetry = self._make_laser_telemetry(manifest)
        try:
            await telemetry.start()
            volume_index = 0
            while volume_index < len(manifest.volumes):
                vol = manifest.volumes[volume_index]
                if vol.scan is not None and vol.scan.overview:
                    end_index = volume_index + 1
                    while end_index < len(manifest.volumes):
                        nxt = manifest.volumes[end_index]
                        if (
                            nxt.task != vol.task
                            or nxt.profile != vol.profile
                            or nxt.scan is None
                            or not nxt.scan.overview
                        ):
                            break
                        end_index += 1
                    manifest = await self._execute_overview_group(manifest, volume_index, end_index)
                    volume_index = end_index
                    continue
                key = (vol.task, vol.profile)
                tracker = await self._ensure_darkfield_started(manifest, vol, volume_index, trackers)
                next_volume = self._premove_target(
                    manifest, volume_index, closing_darkfield=key in trackers and volume_index == last_vol[key]
                )
                try:
                    manifest = await self._execute_volume(
                        manifest, volume_index, darkfield=tracker, next_volume=next_volume
                    )
                    if tracker is not None:
                        tracker.completed_volumes.append(volume_index)
                except Exception as error:
                    if not manifest.continue_on_error or self._cleanup_errors:
                        raise
                    manifest = await self._records.acquisitions.get(manifest.id)
                    if manifest.volumes[volume_index].status is not VolumeStatus.FAILED:
                        raise
                    volume = manifest.volumes[volume_index]
                    diagnostics.append(
                        {
                            "volume_index": volume_index,
                            "task": volume.task,
                            "profile": volume.profile,
                            "kind": type(error).__name__,
                            "message": str(error),
                            "time": datetime.datetime.now(tz=datetime.UTC).isoformat(),
                        }
                    )
                    target = self._system.resolve_storage(manifest.storage).target / "diagnostics.json"
                    await asyncio.to_thread(_write_json, target, {"continue_on_error": True, "errors": diagnostics})
                    logger.exception(
                        "Diagnostic acquisition: strip %d failed; cleanup succeeded, continuing to the next strip",
                        volume_index + 1,
                    )
                if key in trackers and volume_index == last_vol[key]:
                    manifest = await self._finish_darkfield_group(manifest, vol, trackers[key])
                paused_at = time.monotonic()
                await self._await_pause_if_requested(manifest, volume_index)
                for open_tracker in trackers.values():  # operator pauses are not scan time
                    open_tracker.scan_started_mono += time.monotonic() - paused_at
                volume_index += 1
            manifest = await self._records.acquisitions.complete_acquisition(manifest.id)
            await self._update_acquisition(manifest)
            await self._solve_stage_camera_calibrations(manifest)
        except asyncio.CancelledError:
            try:
                manifest = await self._records.acquisitions.cancel_acquisition(manifest.id)
                await self._update_acquisition(manifest)
            except Exception:
                logger.exception("Failed to persist cancellation for acquisition %s", manifest.id)
            raise
        except Exception as error:
            try:
                manifest = await self._records.acquisitions.fail_acquisition(manifest.id, error)
                await self._update_acquisition(manifest)
            except Exception:
                logger.exception("Failed to persist failure for acquisition %s", manifest.id)
            logger.exception("Acquisition aborted")
        finally:
            await telemetry.stop(status=str(manifest.status))
            # Keep each camera's writer ring resident across acquisitions so subsequent runs reuse
            # its workers and shared memory unless the batch geometry changes (or the instrument closes).
            if not self._cleanup_errors:
                await self._activity.set(IdleActivity())
            else:
                await self._update_acquisition(manifest, phase=AcquisitionPhase.STOPPING, pause_requested=False)
            self._resume_event.set()
            self._acq_task = None
            try:
                await self._records.logs.close_acquisition_window(manifest.id)
            except Exception:
                logger.exception("Failed to close the log window for acquisition %s", manifest.id)

    async def _capture_dark_frames(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        *,
        first_volume_index: int,
        phase_tag: Literal["before", "after"],
    ) -> str:
        """Collect ``volume.dark_frame_count`` dark frames (all lasers off) into ``dark/<phase_tag>.ome.zarr``."""
        num_frames = volume.dark_frame_count
        channels = {uid: self._channels[uid] for uid in self._store.value.imaging.profiles[volume.profile].channels}
        dark_settings = self._store.value.output.model_copy(update={"skip_empty_chunks": False})
        base_subpath = PurePosixPath("volumes", f"{first_volume_index + 1:06d}", volume.profile)
        logger.info(
            "Capturing %d %s-scan dark frames (all lasers off) for task %s / profile %s",
            num_frames,
            phase_tag,
            volume.task,
            volume.profile,
        )
        await self._update_acquisition(
            manifest, volume_index=first_volume_index, phase=AcquisitionPhase.CONFIGURING, frames_captured=0
        )
        capture_error: BaseException | None = None
        try:
            await self._inhibit_laser_outputs()
            await self._apply_profile(volume.profile)
            async with self._lock:
                await self._ensure_routes(volume.routes)
            await self._inhibit_laser_outputs()
            dark_voxel_yx = {
                ch_id: await self._resolve_voxel_size_yx(volume, self._channel_config(ch_id).detection, ch.camera)
                for ch_id, ch in channels.items()
            }
            await _gather_hardware(
                *(
                    ch.camera.open_stack(
                        storage=manifest.storage,
                        subpath=base_subpath / f"{ch_id}.ome.zarr" / "dark" / phase_tag,
                        num_frames=num_frames,
                        z_step=volume.z_step,
                        magnification=self._hal.topology.detection[cfg.detection].magnification,
                        settings=dark_settings,
                        voxel_size_yx=dark_voxel_yx[ch_id],
                        channel_label=f"{cfg.label or ch_id} (dark {phase_tag})",
                        channel_color="FFFFFF",
                    )
                    for ch_id, ch in channels.items()
                    for cfg in (self._channel_config(ch_id),)
                )
            )
            await self._capture_batches(
                manifest,
                volume,
                channels,
                dark_settings.batch_z,
                num_frames=num_frames,
                enable_lasers=False,
                report_progress=False,
            )
        except BaseException as error:
            capture_error = error
        finally:
            with suppress(Exception):
                await self._stop_signal_generators()
            close_errors = await self._close_stacks(list(channels.values()))
            self._cleanup_errors.extend(close_errors)
        if capture_error is not None:
            raise capture_error
        if close_errors:
            raise ExceptionGroup(
                f"dark-frame ({phase_tag}) stack close failed for task {volume.task} / profile {volume.profile}",
                close_errors,
            )
        return datetime.datetime.now(tz=datetime.UTC).isoformat()

    async def _finalize_darkfield_metadata(
        self,
        manifest: AcquisitionManifest,
        profile_id: str,
        tracker: _DarkfieldTracker,
    ) -> AcquisitionManifest:
        """Persist final before/after darkfield metadata into OME-Zarr, ``scan.json``, and manifest records."""
        if not tracker.completed_volumes:
            return manifest
        channels = {uid: self._channels[uid] for uid in self._store.value.imaging.profiles[profile_id].channels}
        channel_ids = list(channels)
        vol_subpaths = {v: PurePosixPath("volumes", f"{v + 1:06d}", profile_id) for v in tracker.completed_volumes}
        vol_metas = {v: tracker.volume_meta(v, profile_id, channel_ids) for v in tracker.completed_volumes}
        await _gather_hardware(
            *(
                ch.camera.update_dataset_darkfield(
                    storage=manifest.storage,
                    subpath=vol_subpaths[v] / ch_id,
                    darkfield=vol_metas[v]["channels"][ch_id],
                )
                for v in tracker.completed_volumes
                for ch_id, ch in channels.items()
            )
        )
        scan_targets = [
            (self._system.resolve_storage(manifest.storage, vol_subpaths[v]).target / "scan.json", vol_metas[v])
            for v in tracker.completed_volumes
        ]

        def _patch_all_scan_jsons() -> None:
            for scan_json, darkfield in scan_targets:
                if scan_json.exists():
                    raw = json.loads(scan_json.read_text(encoding="utf-8"))
                    raw["darkfield"] = darkfield
                    _write_json(scan_json, raw)

        await asyncio.to_thread(_patch_all_scan_jsons)
        manifest = await self._records.acquisitions.set_volumes_darkfield(manifest.id, vol_metas)
        await self._update_acquisition(manifest)
        return manifest

    async def _execute_overview_group(  # noqa: C901, PLR0915
        self,
        manifest: AcquisitionManifest,
        start_index: int,
        end_index: int,
    ) -> AcquisitionManifest:
        """Execute an overview XY task as one laser-on continuous sweep, writing a single 2D overview OME-Zarr."""
        from vxl.instrument.overview import (  # noqa: PLC0415
            CameraOverviewGeometry,
            OverviewConfig,
            run_daq_overview_pass,
            run_overview_pass,
        )

        vols = manifest.volumes[start_index:end_index]
        first = vols[0]
        if first.scan is None:
            raise RuntimeError("Overview volume has no scan plan")
        scan = first.scan
        profile = self._store.value.imaging.profiles[first.profile]
        channels = {uid: self._channels[uid] for uid in profile.channels}
        lasers = self._profile_lasers(profile)

        y_positions = tuple(v.y for v in vols)
        y_step = (
            scan.y_stack.step
            if scan.y_stack is not None
            else (abs(y_positions[1] - y_positions[0]) if len(y_positions) > 1 else 500.0)
        )
        dwell_s = (scan.dwell_time_ms if scan.dwell_time_ms is not None else 1.0) / 1000.0
        px_x_um, px_y_um = scan.resolved_overview_pixel_xy
        speed_um_s = px_x_um / max(dwell_s, 1e-6)
        sheet_angle_deg = float(self._store.value.output.sheet_angle_deg or 62.0)
        sheet_axis = self._store.value.output.sheet_axis or "y"
        compensate_rolling_shutter = bool(self._store.value.output.compensate_rolling_shutter)
        cam_geom: dict[str, CameraOverviewGeometry] = {}
        y_fov_um: float | None = None
        for ch_id, ch in channels.items():
            cam_id = self._channel_config(ch_id).detection
            frame_area = await ch.camera.frame_area_um.get()
            stage_w_um, stage_h_um = self._camera_frame_extent_um(cam_id, frame_area)
            readout_s = 0.0
            with suppress(Exception):
                raw_ro = await ch.camera.props.get_value("readout_time_ms")
                if raw_ro is not None:
                    readout_s = max(0.0, float(raw_ro) / 1000.0)
            # Derive per-frame pixel size from frame_area_um / frame.shape so hardware binning,
            # gpu_bin_x/y, and preview downscaling are all accounted for automatically.
            cam_geom[ch_id] = CameraOverviewGeometry(
                frame_area_um=(stage_w_um, stage_h_um),
                readout_time_s=readout_s,
            )
            if y_fov_um is None:
                # sheet_axis="y" means camera rows (y) are the tilted sheet and cols (x) span stage Y.
                y_fov_um = stage_w_um if sheet_axis == "y" else stage_h_um
        resolved_y_fov_um = y_fov_um if y_fov_um is not None else 624.0
        subpath = PurePosixPath("volumes", f"{start_index + 1:06d}", first.profile)
        out_dir = self._system.resolve_storage(manifest.storage, subpath).target
        if not isinstance(out_dir, Path):
            raise RuntimeError(f"2D overview requires local filesystem storage, got {type(out_dir).__name__}")
        out_dir.mkdir(parents=True, exist_ok=True)
        targets = {ch_id: out_dir / f"{ch_id}.overview.ome.zarr" for ch_id in channels}

        manifest = await self._records.acquisitions.start_volume(manifest.id, volume_index=start_index)
        await self._update_acquisition(
            manifest,
            volume_index=start_index,
            phase=AcquisitionPhase.CAPTURING,
            frames_captured=0,
        )

        overview_warnings = ["overview mode: single 2D pass with lasers held on; stage speed may vary during ramps"]
        completed_rows = 0
        progress_tasks: list[asyncio.Task[None]] = []
        progress_lock = asyncio.Lock()

        async def _mark_row_done(row_num: int) -> None:
            nonlocal manifest, completed_rows
            async with progress_lock:
                vol_idx = start_index + row_num - 1
                if start_index <= vol_idx < end_index and vol_idx >= start_index + completed_rows:
                    manifest = await self._records.acquisitions.complete_volume(
                        manifest.id,
                        volume_index=vol_idx,
                        warnings=overview_warnings,
                    )
                    completed_rows = row_num
                    next_idx = vol_idx + 1
                    if next_idx < end_index:
                        manifest = await self._records.acquisitions.start_volume(manifest.id, volume_index=next_idx)
                    await self._update_acquisition(
                        manifest,
                        volume_index=min(next_idx, end_index - 1),
                        phase=AcquisitionPhase.CAPTURING,
                        frames_captured=row_num,
                    )

        def _on_overview_row(row_idx: int, _total: int, _y: float) -> None:
            progress_tasks.append(asyncio.create_task(_mark_row_done(row_idx)))

        cfg = OverviewConfig(
            x_range_um=(float(scan.start), float(scan.end)),
            y_positions_um=y_positions,
            y_step_um=float(y_step),
            z_um=float(first.z_start),
            serpentine=bool(scan.y_stack.serpentine) if scan.y_stack is not None else True,
            speed_um_s=float(speed_um_s),
            acceleration_um_s2=6000.0,
            ramptime_ms=50.0,
            pixel_um=px_x_um,
            pixel_x_um=px_x_um,
            pixel_y_um=px_y_um,
            y_fov_um=resolved_y_fov_um,
            sheet_angle_deg=sheet_angle_deg,
            sheet_axis=sheet_axis,
            compensate_rolling_shutter=compensate_rolling_shutter,
            camera_geometry=cam_geom,
        )
        try:
            await self._inhibit_laser_outputs()
            await self._apply_profile(first.profile)
            await _gather_hardware(*(ch.prepare_laser(profile.lasers[ch.laser.uid]) for ch in lasers))
            scan_hw = self._hal.topology.continuous_scan
            async with self._continuous_laser_gates(profile, [ch.uid for ch in lasers]):
                if scan_hw is not None and scan_hw.mode == "free_run" and scan_hw.recorder in self._hal.recorders:
                    exposure_s_by_cam: dict[str, float] = {}
                    mag_by_cam: dict[str, float] = {}
                    ch_map: dict[str, tuple[str, Any]] = {}
                    for ch_id, ch in channels.items():
                        cam_id = self._channel_config(ch_id).detection
                        ch_map[ch_id] = (cam_id, ch.camera)
                        mag_by_cam[cam_id] = float(self._hal.topology.detection[cam_id].magnification)
                        exp_ms = await ch.camera.props.get_value("exposure_time_ms")
                        exposure_s_by_cam[cam_id] = float(exp_ms) / 1000.0 if exp_ms is not None else 0.001

                    def _on_overview_preview(ch_id: str, frame: np.ndarray) -> None:
                        self._schedule_output_preview(ch_id, frame, stream_id="overview-live")

                    written = await run_daq_overview_pass(
                        stage=self._hal.stage,
                        channels=ch_map,
                        lasers=lasers,
                        recorder=self._hal.recorders[scan_hw.recorder],
                        storage=manifest.storage,
                        tmp_base_subpath=subpath,
                        tmp_base_dir=out_dir,
                        cfg=cfg,
                        targets=targets,
                        exposure_s_by_cam=exposure_s_by_cam,
                        magnification_by_cam=mag_by_cam,
                        on_row=_on_overview_row,
                        on_preview=_on_overview_preview,
                    )
                else:
                    written = await run_overview_pass(
                        stage=self._hal.stage,
                        cameras={ch_id: ch.camera for ch_id, ch in channels.items()},
                        lasers=lasers,
                        cfg=cfg,
                        targets=targets,
                        on_row=_on_overview_row,
                    )
            if progress_tasks:
                await asyncio.gather(*progress_tasks)
        finally:
            for t in progress_tasks:
                if not t.done():
                    t.cancel()
            if progress_tasks:
                await asyncio.gather(*progress_tasks, return_exceptions=True)
            await self._inhibit_laser_outputs()

        for idx in range(start_index + completed_rows, end_index):
            if idx > start_index:
                manifest = await self._records.acquisitions.start_volume(manifest.id, volume_index=idx)
            manifest = await self._records.acquisitions.complete_volume(
                manifest.id,
                volume_index=idx,
                warnings=overview_warnings,
            )
        await self._update_acquisition(manifest)
        logger.info(
            "Overview pass complete: %d strips → %s (%.1fx%.1f µm/px)",
            len(vols),
            list(written.values()),
            px_x_um,
            px_y_um,
        )
        return manifest

    async def _execute_volume(
        self,
        manifest: AcquisitionManifest,
        volume_index: int,
        *,
        darkfield: _DarkfieldTracker | None = None,
        next_volume: PlannedVolume | None = None,
    ) -> AcquisitionManifest:
        """Execute and persist the complete lifecycle of one manifest volume.

        Cleanup inhibits laser output, stops DAQ generation, resets the stepper, and finalizes writers.
        """
        volume = manifest.volumes[volume_index]
        manifest = await self._records.acquisitions.start_volume(manifest.id, volume_index=volume_index)
        await self._update_acquisition(
            manifest,
            volume_index=volume_index,
            phase=AcquisitionPhase.CONFIGURING,
            frames_captured=0,
        )
        channels = {uid: self._channels[uid] for uid in self._store.value.imaging.profiles[volume.profile].channels}
        scanning_axis = self._volume_scan_axis(volume)
        num_frames = volume.frames_total
        batch_z = self._store.value.output.batch_z
        subpath = PurePosixPath(
            "volumes",
            f"{volume_index + 1:06d}",
            volume.profile,
        )
        frames_done = 0
        capture_warnings: list[str] = []
        capture_error: BaseException | None = None
        planned: ContinuousPass | None = None
        progress = _PassProgress() if self._uses_continuous(volume) else None
        direct_resample_out: dict[str, tuple[str, LiveResamplePlan, LiveResampleResult, FreeRunOutputs, str]] = {}
        try:
            await self._inhibit_laser_outputs()
            await self._apply_profile(volume.profile)
            planned = await self._plan_pass(volume) if progress is not None else None
            profile = self._store.value.imaging.profiles[volume.profile]
            await _gather_hardware(
                *(ch.prepare_laser(profile.lasers[ch.laser.uid]) for ch in self._profile_lasers(profile))
            )
            await self._update_acquisition(manifest, phase=AcquisitionPhase.POSITIONING)
            await self._position_volume(volume, planned, progress)
            await self._update_acquisition(manifest, phase=AcquisitionPhase.CONFIGURING)
            async with self._lock:
                await self._ensure_routes(volume.routes)
            if planned is None and num_frames > 1:
                await scanning_axis.configure_ttl_stepper(TTLStepperConfig(step_mode=StepMode.RELATIVE))
                await scanning_axis.queue_relative_move(volume.z_step)
            frames = (
                {ch_id: planned.free_run.max_frames[self._channel_config(ch_id).detection] for ch_id in channels}
                if planned is not None and planned.free_run is not None
                else None
            )
            live_resample_plans = (
                await self._build_live_resample_plans(manifest, volume, subpath, channels, planned)
                if planned is not None and self._should_direct_gpu_resample(volume, planned)
                else None
            )
            manifest = await self._open_stacks(
                manifest,
                volume_index,
                subpath,
                channels,
                darkfield=darkfield,
                frames=frames,
                live_resample_plans=live_resample_plans,
            )
            await self._update_acquisition(manifest, phase=AcquisitionPhase.CAPTURING)

            if planned is not None and progress is not None:
                capture_warnings = await self._capture_continuous(
                    manifest,
                    volume,
                    subpath,
                    channels,
                    planned,
                    progress,
                    darkfield=darkfield,
                    volume_index=volume_index,
                    live_resample_plans=live_resample_plans,
                    direct_resample_out=direct_resample_out,
                )
                frames_done = num_frames
                # _await_pass reports actual saved frames, including tolerated shortfalls.
            else:
                frames_done = await self._capture_batches(manifest, volume, channels, batch_z)
        except BaseException as error:
            capture_error = error

        active = None
        try:
            active = self._capture_activity().acquisition
            if active is not None and active.phase is not AcquisitionPhase.STOPPING:
                await self._update_acquisition(manifest, phase=AcquisitionPhase.FINALIZING)
        except BaseException as error:
            capture_error = capture_error or error
        finally:
            stopping_or_paused = active is not None and (
                active.pause_requested or active.phase is AcquisitionPhase.STOPPING
            )
            pre_move_target = next_volume if capture_error is None and not stopping_or_paused else None
            cleanup = asyncio.create_task(
                self._teardown_capture(list(channels.values()), scanning_axis, progress, next_volume=pre_move_target)
            )
            try:
                cleanup_errors = await settle(cleanup)
            except asyncio.CancelledError as error:
                cleanup_errors = cleanup.result()
                capture_error = capture_error or error
            except Exception as error:
                cleanup_errors = [error]
            self._cleanup_errors.extend(cleanup_errors)
        if capture_error is None and not cleanup_errors:
            try:
                await self._finalize_volume_resample(
                    manifest, volume, subpath, planned, list(channels), direct_resample_out
                )
                manifest = await self._records.acquisitions.complete_volume(
                    manifest.id, volume_index=volume_index, warnings=capture_warnings
                )
                await self._update_acquisition(manifest)
                logger.info("Captured %d frames: task %s / profile %s", num_frames, volume.task, volume.profile)
                return manifest
            except BaseException as error:
                capture_error = error

        has_frames = bool(
            frames_done or (progress is not None and progress.moving) or (active is not None and active.frames_captured)
        )
        await self._persist_volume_failure(
            manifest,
            volume_index=volume_index,
            volume=volume,
            capture_error=capture_error,
            cleanup_errors=cleanup_errors,
            has_frames=has_frames,
        )
        if capture_error is not None:
            for error in cleanup_errors:
                logger.error(
                    "Cleanup also failed for task %s / profile %s", volume.task, volume.profile, exc_info=error
                )
            raise capture_error.with_traceback(capture_error.__traceback__)
        raise ExceptionGroup(
            f"capture cleanup failed for task {volume.task} / profile {volume.profile}", cleanup_errors
        )

    async def _persist_volume_failure(
        self,
        manifest: AcquisitionManifest,
        *,
        volume_index: int,
        volume: AcquisitionVolume,
        capture_error: BaseException | None,
        cleanup_errors: Sequence[Exception],
        has_frames: bool,
    ) -> None:
        location_status = LocationStatus.FAILED if cleanup_errors else LocationStatus.AVAILABLE
        dataset_status = DatasetStatus.PARTIAL if has_frames else DatasetStatus.FAILED
        try:
            terminalize = (
                self._records.acquisitions.cancel_volume
                if isinstance(capture_error, asyncio.CancelledError)
                else self._records.acquisitions.fail_volume
            )
            manifest = await terminalize(
                manifest.id,
                volume_index=volume_index,
                dataset_status=dataset_status,
                location_status=location_status,
            )
            await self._update_acquisition(manifest)
        except Exception:
            logger.exception("Failed to persist volume failure for task %s / profile %s", volume.task, volume.profile)

    async def _finalize_volume_resample(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        subpath: PurePosixPath,
        planned: ContinuousPass | None,
        channel_ids: Sequence[str],
        direct_resample_out: Mapping[str, tuple[str, LiveResamplePlan, LiveResampleResult, FreeRunOutputs, str]],
    ) -> None:
        if direct_resample_out:
            pass_dir = self._system.resolve_storage(manifest.storage, subpath).target
            if isinstance(pass_dir, Path):
                for ch_id, (cid, plan, res, outs, dtype_str) in direct_resample_out.items():
                    await asyncio.to_thread(
                        write_direct_resample_records,
                        pass_dir=pass_dir,
                        channel_id=ch_id,
                        camera_id=cid,
                        plan=plan,
                        result=res,
                        outputs=outs,
                        dtype_str=dtype_str,
                    )
        elif not self._is_stage_camera_strip(volume):
            await self._maybe_live_resample(manifest, subpath, planned, channel_ids)

    async def _maybe_live_resample(
        self,
        manifest: AcquisitionManifest,
        subpath: PurePosixPath,
        planned: ContinuousPass | None,
        channel_ids: Sequence[str],
    ) -> None:
        if planned is not None and planned.free_run is not None and self._store.value.output.live_resample:
            if self._store.value.output.use_gpu:
                active_cams = {self._channel_config(ch_id).detection for ch_id in channel_ids}
                results = await asyncio.gather(
                    *(self._hal.cameras[cid].release_writer() for cid in active_cams if cid in self._hal.cameras),
                    return_exceptions=True,
                )
                for res in results:
                    if isinstance(res, Exception):
                        logger.warning("Failed to release camera writer before live resample: %s", res)
            loop = asyncio.get_running_loop()
            await asyncio.to_thread(self._finalize_live_resample, manifest, subpath, channel_ids, loop)

    def _schedule_output_preview(
        self,
        channel_id: str,
        frame: np.ndarray,
        *,
        stream_id: str,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Pack a 2D output frame (overview or resampled C1 plane) and emit it to the FOV preview stream."""
        if frame.ndim != 2 or not frame.size:
            return
        arr = frame if frame.dtype == np.uint16 else np.clip(np.round(frame), 0, 65535).astype(np.uint16)
        base_channel_id = channel_id.split(":cal_", 1)[0]
        cam_id = (
            self._channel_config(base_channel_id).detection
            if base_channel_id in self._store.value.imaging.channels
            else base_channel_id
        )
        frame_idx = int(time.monotonic() * 1000)
        packed = PreviewFrame.from_source(
            arr,
            camera_id=cam_id,
            source_stream_id=stream_id,
            layer=PreviewLayer.OVERVIEW,
            frame_idx=frame_idx,
            viewport=PreviewViewport(),
            target_width=1024,
            valid_bits=16,
        ).pack()
        emission: PreviewSourceEmission = (channel_id, PreviewLayer.OVERVIEW, packed, None)
        if loop is not None:
            asyncio.run_coroutine_threadsafe(self._preview.emit(emission), loop)
        else:
            asyncio.create_task(self._preview.emit(emission))  # noqa: RUF006

    def _finalize_live_resample(
        self,
        manifest: AcquisitionManifest,
        subpath: PurePosixPath,
        channel_ids: Sequence[str],
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Move S1 stacks into ``sensor-stream/``, resample to C1 at the pass root, and optionally prune S1."""
        from vxl.cli.resample import resample_pass  # noqa: PLC0415 — break cli <-> instrument import cycle

        output = self._store.value.output
        pass_dir = self._system.resolve_storage(manifest.storage, subpath).target
        if not isinstance(pass_dir, Path):
            raise TypeError(f"Live resampling requires local storage, got {pass_dir!r}")
        sensor_dir = pass_dir / "sensor-stream"
        sensor_dir.mkdir(parents=True, exist_ok=True)
        moved_pairs: list[tuple[Path, Path]] = []
        for ch_id in channel_ids:
            zarr_name = f"{ch_id}.ome.zarr"
            src = pass_dir / zarr_name
            dst = sensor_dir / zarr_name
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(src), str(dst))
                moved_pairs.append((src, dst))
        last_preview_t: dict[str, float] = {}

        def _on_plane(ch_id: str, plane: np.ndarray) -> None:
            now = time.monotonic()
            if now - last_preview_t.get(ch_id, 0.0) < 0.066:
                return
            last_preview_t[ch_id] = now
            with suppress(Exception):
                self._schedule_output_preview(ch_id, plane, stream_id="live-resample", loop=loop)

        try:
            resample_pass(
                pass_dir,
                source_dir=sensor_dir,
                discard_source=not output.keep_sensor_stream,
                output=pass_dir,
                output_frame="stage" if output.deskew else "camera",
                fallback_sheet_angle_deg=output.sheet_angle_deg,
                sheet_axis=output.sheet_axis,
                apply_keystone=output.apply_keystone,
                compensate_rolling_shutter=output.compensate_rolling_shutter,
                use_gpu=output.use_gpu,
                output_settings=output,
                on_plane=_on_plane if loop is not None else None,
                stdout=io.StringIO(),
            )
        except BaseException:
            for orig_src, moved_dst in moved_pairs:
                if moved_dst.exists() and not orig_src.exists():
                    with suppress(Exception):
                        shutil.move(str(moved_dst), str(orig_src))
            raise
        if not output.keep_sensor_stream:
            shutil.rmtree(sensor_dir, ignore_errors=True)

    async def _capture_batches(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        channels: Mapping[str, Channel],
        batch_z: int,
        *,
        num_frames: int | None = None,
        enable_lasers: bool = True,
        report_progress: bool = True,
    ) -> int:
        total = volume.frames_total if num_frames is None else num_frames
        if enable_lasers:
            signals = self._store.value.imaging.profiles[volume.profile].sync.values()
            period = max((float(s.duration) + float(s.rest_time) for s in signals), default=1.0)
            trigger_mode = TriggerMode.ON
        else:
            exposures = await asyncio.gather(
                *(ch.camera.props.get_value("exposure_time_ms") for ch in channels.values())
            )
            period = max((float(exposure) / 1000 for exposure in exposures), default=1.0)
            trigger_mode = TriggerMode.OFF
        for batch_idx in range(math.ceil(total / batch_z)):
            frames = min(batch_z, total - batch_idx * batch_z)
            await _gather_hardware(*(ch.camera.begin_batch(frames, trigger_mode) for ch in channels.values()))
            if batch_idx == 0 and enable_lasers:
                await _gather_hardware(
                    *(
                        ch.enable_laser_output()
                        for ch in self._profile_lasers(self._store.value.imaging.profiles[volume.profile])
                    )
                )
            if enable_lasers:
                await self._start_signal_generators(repeat=frames)
            try:
                async with asyncio.timeout(30.0 + 2 * frames * period):
                    while True:
                        states = await asyncio.gather(*(ch.camera.capture_state() for ch in channels.values()))
                        if all(state is CaptureState.DONE for state in states):
                            break
                        await asyncio.sleep(0.05)
            finally:
                if enable_lasers:
                    await self._stop_signal_generators()
            if report_progress:
                await self._update_acquisition(manifest, frames_captured=min((batch_idx + 1) * batch_z, total))
        return total

    def _should_direct_gpu_resample(self, volume: PlannedVolume, planned: ContinuousPass | None) -> bool:
        """True when free-run capture should stream raw frames straight into the camera GPU resampler."""
        from ome_zarr_writer.resample_gpu import gpu_resample_available  # noqa: PLC0415

        output = self._store.value.output
        return (
            planned is not None
            and planned.free_run is not None
            and output.live_resample
            and output.direct_gpu_resample
            and output.use_gpu
            and not output.keep_sensor_stream
            and not self._is_stage_camera_strip(volume)
            and gpu_resample_available()
        )

    async def _build_live_resample_plans(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        subpath: PurePosixPath,
        channels: Mapping[str, Channel],
        planned: ContinuousPass,
    ) -> dict[str, LiveResamplePlan]:
        """Compute per-channel C1 output geometry before capture starts for in-flight Straight-to-GPU resampling."""
        free = planned.free_run
        if free is None:
            return {}
        output = self._store.value.output
        scan = self._continuous_scan()
        raw_axis = volume.scan.axis if volume.scan is not None else scan.axis
        scan_axis: Literal["x", "y", "z"] = "x" if raw_axis == "x" else "y" if raw_axis == "y" else "z"
        direction: Literal[1, -1] = 1 if planned.end >= planned.start else -1
        first_boundary = (
            (volume.scan.end if direction == -1 else volume.scan.start) if volume.scan is not None else volume.z_start
        )
        stage_position = await self._stage_position()
        target = self._system.resolve_storage(manifest.storage, subpath).target
        pass_dir = target if isinstance(target, Path) else None

        plans: dict[str, LiveResamplePlan] = {}
        for ch_id, ch in channels.items():
            cam_id = self._channel_config(ch_id).detection
            cam = ch.camera
            roi = await cam.roi.get()
            cam_bin = max(1, int(await cam.props.get_value("binning")))
            gpu_bin_y = max(1, int(await cam.props.get_value("gpu_bin_y")))
            gpu_bin_x = max(1, int(await cam.props.get_value("gpu_bin_x")))
            raw_h = max(1, roi.h // cam_bin)
            raw_w = max(1, roi.w // cam_bin)
            binned_h = max(1, raw_h // gpu_bin_y)
            binned_w = max(1, raw_w // gpu_bin_x)
            exposure_s = float(await cam.props.get_value("exposure_time_ms")) / 1000.0
            row_timing = await _nominal_calibration(cam)

            voxel_yx = await self._resolve_voxel_size_yx(volume, cam_id, cam)
            if voxel_yx is None:
                px = await cam.pixel_size_um.get()
                mag = self._hal.topology.detection[cam_id].magnification
                voxel_yx = (float(px.y) * cam_bin / mag, float(px.x) * cam_bin / mag)

            det_geom = self._hal.topology.detection[cam_id].acquisition_geometry
            src_origin = None
            src_shear_xz = 0.0
            src_shear_yz = 0.0
            if det_geom is not None:
                pos = {"x": volume.x, "y": volume.y, "z": volume.z_start}
                if volume.scan is not None:
                    pos[scan_axis] = volume.scan.start
                src_origin = det_geom.writer_origin(pos)
                src_shear_xz = det_geom.shear_xz
                src_shear_yz = det_geom.shear_yz

            plans[ch_id] = build_live_resample_plan(
                pass_dir=pass_dir,
                channel_id=ch_id,
                binned_shape_yx=(binned_h, binned_w),
                raw_voxel_yx=voxel_yx,
                roi_offset_yx=(roi.y, roi.x),
                binning_yx=(cam_bin * gpu_bin_y, cam_bin * gpu_bin_x),
                optics_meta=self._camera_optics_metadata(cam_id),
                stage_position_um=stage_position,
                scan_axis=scan_axis,
                first_boundary=first_boundary,
                n_planes=free.n_planes,
                plane_spacing=free.plane_spacing,
                direction=direction,
                planned_speed=planned.speed,
                exposure_s=exposure_s,
                row_timing=row_timing,
                output=output,
                save_2d_image=volume.save_2d_image,
                source_origin=src_origin,
                source_shear_xz=src_shear_xz,
                source_shear_yz=src_shear_yz,
                in_stage_coordinates=det_geom is not None,
            )
        return plans

    async def _open_stacks(
        self,
        manifest: AcquisitionManifest,
        volume_index: int,
        subpath: PurePosixPath,
        channels: Mapping[str, Channel],
        *,
        darkfield: _DarkfieldTracker | None = None,
        frames: Mapping[str, int] | None = None,
        live_resample_plans: Mapping[str, LiveResamplePlan] | None = None,
    ) -> AcquisitionManifest:
        """Open every channel's dataset for the volume and register where each is written.

        ``frames`` sizes each channel's dataset instead of the volume's frame count, as the bound
        on a free-running camera's frames.

        Each camera is handed what its node needs to write the dataset's acquisition record when the
        stack closes: the image ID minted here, the run's ``acq-`` ID, the volume and the stage axes.
        """
        volume = manifest.volumes[volume_index]
        settings = self._store.value.output
        if (
            frames is not None
            and not live_resample_plans
            and settings.live_resample
            and not settings.keep_sensor_stream
            and not self._is_stage_camera_strip(volume)
        ):
            # S1 is only a temporary L0 input for resampling; skip its pyramid, compression, and GPU pass.
            settings = settings.model_copy(
                update={
                    "max_level": ScaleLevel.L0,
                    "compression": Compression.NONE,
                    "skip_empty_chunks": False,
                    "use_gpu": False,
                }
            )
        if manifest.tracker is None or (acquisition_id := manifest.tracker.acquisition_id) is None:
            raise RuntimeError("the running acquisition has no acq- ID to record its datasets under")
        opened_at = datetime.datetime.now(tz=datetime.UTC)
        image_ids = {ch_id: new_image_id(opened_at) for ch_id in channels}

        voxel_size_by_channel = {
            ch_id: await self._resolve_voxel_size_yx(volume, self._channel_config(ch_id).detection, ch.camera)
            for ch_id, ch in channels.items()
        }

        def stack_kwargs(ch_id: str) -> dict[str, Any]:
            channel = self._channel_config(ch_id)
            geometry = self._hal.topology.detection[channel.detection].acquisition_geometry
            kwargs: dict[str, Any] = {
                "channel_label": channel.label or ch_id,
                "channel_color": "FFFFFF" if channel.colormap == "white" else channel.colormap.lstrip("#").upper(),
                "identity": StackIdentity(
                    image_id=image_ids[ch_id],
                    acquisition_id=acquisition_id,
                    volume=f"{volume_index + 1:06d}",
                    # Without a calibrated geometry the dataset's origin is its own, not a stage position.
                    image_axes_to_stage=(
                        None if geometry is None else dict(zip("zyx", geometry.stage_axes, strict=True))
                    ),
                    # Only a free-run pass lists the camera frames that never arrived.
                    dropped_frames_file=EVENTS_FILE if frames is not None else None,
                ),
            }
            if (vyx := voxel_size_by_channel[ch_id]) is not None:
                kwargs["voxel_size_yx"] = vyx
            if darkfield is not None:
                kwargs["darkfield"] = darkfield.channel_meta(volume_index, volume.profile, ch_id)
            if geometry is not None:
                scan_axis = volume.scan.axis if volume.scan else "z"
                if geometry.stage_axes[0] != scan_axis:
                    raise OperationRejectedError(
                        f"Detection '{channel.detection}' geometry maps stack z to stage {geometry.stage_axes[0]}, "
                        f"but this volume scans stage {scan_axis}"
                    )
                position = {"x": volume.x, "y": volume.y, "z": volume.z_start}
                if volume.scan is not None:
                    position[scan_axis] = volume.scan.start
                kwargs.update(
                    origin=geometry.writer_origin(position), shear_xz=geometry.shear_xz, shear_yz=geometry.shear_yz
                )
            return kwargs

        # Validate every channel before any writer starts opening a dataset.
        kwargs_by_channel = {ch_id: stack_kwargs(ch_id) for ch_id in channels}
        suppress_raw_preview = bool(
            frames is not None
            and settings.live_resample
            and not live_resample_plans
            and not self._is_stage_camera_strip(volume)
        )
        opened = await _gather_hardware(
            *(
                ch.camera.open_stack(
                    storage=manifest.storage,
                    subpath=subpath / ch_id,
                    num_frames=volume.frames_total if frames is None else frames[ch_id],
                    z_step=volume.z_step,
                    magnification=self._hal.topology.detection[self._channel_config(ch_id).detection].magnification,
                    settings=settings,
                    live_resample=None if live_resample_plans is None else live_resample_plans.get(ch_id),
                    emit_preview=not suppress_raw_preview,
                    **kwargs_by_channel[ch_id],
                )
                for ch_id, ch in channels.items()
            )
        )
        locations = dict(zip(channels, opened, strict=True))
        await self._activity.set(self._capture_activity().model_copy(update={"channels": tuple(channels)}))
        await self._reset_preview()
        manifest = await self._records.acquisitions.register_datasets(
            manifest.id,
            volume_index=volume_index,
            locations=locations,
            image_ids=image_ids,
        )
        await self._update_acquisition(manifest)
        return manifest

    async def _plan_pass(self, volume: PlannedVolume) -> ContinuousPass:
        planned, violations = await self._plan_volume_pass(volume)
        if planned is None:
            raise OperationRejectedError("; ".join(violations))
        return planned

    async def _pass_violations(self, volumes: Sequence[PlannedVolume]) -> list[str]:
        """Every reason a planned volume's continuous pass cannot run, once per task and profile."""
        found: dict[str, None] = {}
        for volume in volumes:
            if not self._uses_continuous(volume):
                continue
            if self._free_runs(volume) and volume.scan is not None and self._free_run_dwell_ms(volume.scan) is None:
                found[f"Task '{volume.task}': free-run line scans need dwell_time_ms or target_frame_rate_hz"] = None
                continue
            if not self._free_runs(volume):
                profile = self._store.value.imaging.profiles[volume.profile]
                if forced := self._forced_free_run_cameras(profile):
                    cams = ", ".join(forced)
                    found[
                        f"Task '{volume.task}' / profile '{volume.profile}': "
                        f"TTL-triggered mode is unavailable because {cams} has free_run=true in config.yaml"
                    ] = None
                    continue
            # Camera timing must be queried after this volume's profile has been applied.
            if volume.scan is not None and self._needs_applied_timing(volume):
                scan = self._hal.topology.continuous_scan
                if scan is None or scan.axis != volume.scan.axis:
                    found["X-Scan axis must match the configured encoder axis"] = None
                for message in await self._hold_violations(volume):
                    found[message] = None
                continue
            _, violations = await self._plan_volume_pass(volume)
            for violation in violations:
                found[f"Task '{volume.task}' / profile '{volume.profile}': {violation}"] = None
        return list(found)

    async def _position_stack_axes(self, volume: PlannedVolume, progress: "_PassProgress | None") -> None:
        """Position Z (whenever it is not the scan axis) and stacked Y axes with emission inhibited."""
        if volume.scan is None:
            return
        for name, target, stack in (
            ("z", volume.z_start, volume.scan.z_stack),
            ("y", volume.y, volume.scan.y_stack),
        ):
            if name == volume.scan.axis:
                continue
            if name != "z" and stack is None and volume.scan.strips is None:
                continue
            axis = getattr(self._hal.stage, name)
            if abs(await axis.get_position() - target) <= 1e-6:
                continue
            if progress is not None:
                setattr(progress, f"moving_{name}", True)
            await axis.move_abs(target, wait=True)
            if progress is not None:
                setattr(progress, f"moving_{name}", False)

    async def _halt_stack_axes(self, progress: "_PassProgress | None") -> list[Exception]:
        errors: list[Exception] = []
        if progress is not None:
            for name in ("y", "z"):
                if getattr(progress, f"moving_{name}"):
                    try:
                        await getattr(self._hal.stage, name).halt()
                    except Exception as error:
                        errors.append(error)
        return errors

    async def _position_volume(
        self, volume: PlannedVolume, planned: ContinuousPass | None, progress: "_PassProgress | None"
    ) -> None:
        if planned is not None and progress is not None:
            # Close a previous pass's window before any return-to-start movement.
            progress.prepared = True
            await self._volume_scan_axis(volume).reset_continuous_scan()
        if volume.scan is not None and planned is not None:
            if violations := await self._hold_violations(volume):
                raise OperationRejectedError("; ".join(violations))
            await self._position_stack_axes(volume, progress)
            if violations := await self._hold_violations(volume, positioned=True):
                raise OperationRejectedError("; ".join(violations))
            if progress is not None:
                progress.moving = True
            await self._volume_scan_axis(volume).move_abs(planned.start, wait=True)
            if progress is not None:
                progress.moving = False
        else:
            await _gather_hardware(
                self._hal.stage.x.move_abs(volume.x, wait=True),
                self._hal.stage.y.move_abs(volume.y, wait=True),
                self._hal.stage.z.move_abs(volume.z_start if planned is None else planned.start, wait=True),
            )

    def _uses_continuous(self, volume: PlannedVolume) -> bool:
        scan = self._hal.topology.continuous_scan
        return volume.scan is not None or (scan is not None and scan.axis == "z")

    @staticmethod
    def _free_run_dwell_ms(scan: Any) -> float | None:
        if scan.dwell_time_ms is not None:
            return scan.dwell_time_ms
        if scan.target_frame_rate_hz is not None and scan.target_frame_rate_hz > 0:
            return 1000.0 / scan.target_frame_rate_hz
        return None

    def _needs_applied_timing(self, volume: PlannedVolume) -> bool:
        """Whether planning queries camera timing, which is valid only once the volume's profile is applied."""
        if volume.scan is None:
            return False
        if self._free_runs(volume):
            return self._free_run_dwell_ms(volume.scan) is not None
        return volume.scan.target_frame_rate_hz is None and volume.scan.camera_rate_fraction is not None

    def _scan_is_free_run(self, scan: LineScan | None) -> bool:
        """Whether ``scan`` runs in free-run mode (per-task override, else ``hal.continuous_scan.mode``)."""
        hw = self._hal.topology.continuous_scan
        if scan is None or hw is None:
            return False
        effective = scan.mode if scan.mode is not None else hw.mode
        return effective == "free_run"

    def _free_runs(self, volume: PlannedVolume) -> bool:
        """Line tasks follow their effective scan mode; legacy Z volumes always stay triggered."""
        return self._scan_is_free_run(volume.scan)

    def _forced_free_run_cameras(self, profile: ProfileConfig) -> list[str]:
        """Cameras in ``profile`` configured with ``init.free_run=True`` (cannot run TTL-triggered)."""
        topo = self._hal.topology
        all_devices = {
            **topo.devices,
            **{uid: cfg for node in topo.nodes.values() for uid, cfg in node.devices.items()},
        }
        cam_ids = sorted({self._channel_config(ch_id).detection for ch_id in profile.channels})
        return [
            cid for cid in cam_ids if (dev := all_devices.get(cid)) is not None and dev.init.get("free_run") is True
        ]

    def _volume_scan_axis(self, volume: PlannedVolume) -> ContinuousAxisHandle:
        return getattr(self._hal.stage, volume.scan.axis if volume.scan else "z")

    async def _hold_violations(self, volume: PlannedVolume, *, positioned: bool = False) -> list[str]:
        if volume.scan is None:
            return []
        violations = []
        for name, target in (("x", volume.x), ("y", volume.y), ("z", volume.z_start)):
            if name == volume.scan.axis:
                continue
            axis = getattr(self._hal.stage, name)
            position = await axis.get_position()
            stacked = (
                volume.scan.strips is not None
                or (name == "y" and volume.scan.y_stack is not None)
                or (name == "z" and volume.scan.z_stack is not None)
            )
            auto_positioned = stacked or name == "z"
            repositioned = auto_positioned and not positioned
            if auto_positioned:
                lower, upper = await asyncio.gather(axis.get_lower_limit(), axis.get_upper_limit())
                if not lower <= target <= upper:
                    kind = "stacked" if stacked else "held"
                    violations.append(f"{kind} {name.upper()} target {target:g} µm is outside [{lower:g}, {upper:g}]")
            if await axis.is_moving() or (not repositioned and abs(position - target) > 1.0):
                violations.append(f"held {name.upper()} must already be stationary at {target:g} µm (now {position:g})")
        return violations

    async def _camera_rate_limits(self, profile: ProfileConfig) -> tuple[dict[str, float], list[str]]:
        """Each profile camera's acquisition rate limit at its applied settings, or why it is unavailable."""
        rates: dict[str, float] = {}
        errors: list[str] = []
        camera_ids = sorted({self._channel_config(uid).detection for uid in profile.channels})
        results = await asyncio.gather(
            *(self._hal.cameras[cid].props.get_value("acquisition_rate_limit_hz") for cid in camera_ids),
            return_exceptions=True,
        )
        for camera_id, limit in zip(camera_ids, results, strict=True):
            if isinstance(limit, BaseException):
                errors.append(f"camera '{camera_id}' timing query failed: {limit}")
            elif limit is None or not math.isfinite(float(limit)) or float(limit) <= 0:
                errors.append(f"camera '{camera_id}' has no valid acquisition timing")
            else:
                rates[camera_id] = float(limit)
        if errors or not rates:
            return {}, errors or ["scan profile has no camera timing"]
        return rates, []

    async def _camera_scan_rate(
        self, profile: ProfileConfig, fraction: float, speed_tolerance: float
    ) -> tuple[float | None, list[str]]:
        rates, errors = await self._camera_rate_limits(profile)
        if errors:
            return None, errors
        return min(rates.values()) * fraction / (1 + speed_tolerance), []

    async def _ttl_sample_rate(self, scan: ContinuousScan) -> tuple[float | None, list[str]]:
        """The recorder's DI sample rate, which bounds how short a stage TTL pulse it can see."""
        try:
            rate = float(await self._hal.recorders[scan.recorder].props.get_value("sample_rate_hz"))
        except Exception as error:
            return None, [f"recorder '{scan.recorder}' does not report its DI sample rate (sample_rate_hz): {error}"]
        if not math.isfinite(rate) or rate <= 0:
            return None, [f"recorder '{scan.recorder}' reports an invalid DI sample rate {rate:g} Hz"]
        return rate, []

    async def _scan_capabilities(
        self, volume: PlannedVolume, scan: ContinuousScan
    ) -> tuple[ContinuousScanInfo, EdgePacing, tuple[float, float]]:
        axis = self._volume_scan_axis(volume)
        info = await axis.get_continuous_scan_info()
        pacing = await self._hal.signal_generators[scan.generator].get_edge_pacing()
        if info is None or pacing is None:
            raise RuntimeError("the continuous-scan axis and generator lost the capabilities checked at startup")
        if volume.scan is not None and volume.scan.overview and info.acceleration < 6000.0:
            # Overview mode runs at 10 mm/s and needs >= 5.13 mm/s^2 for a 1 s runway.
            try:
                await axis.props.set(scan_acceleration=6000.0)
                refreshed = await axis.get_continuous_scan_info()
                if refreshed is not None:
                    info = refreshed
            except Exception as exc:
                logger.warning("Failed to raise overview scan acceleration: %s", exc)
        return info, pacing, (await axis.get_lower_limit(), await axis.get_upper_limit())

    async def _plan_free_run_pass(
        self, volume: PlannedVolume, scan: ContinuousScan, profile: ProfileConfig
    ) -> tuple[ContinuousPass | None, list[str]]:
        """Plan a free-run line pass: speed comes from dwell_time_ms or target_frame_rate_hz."""
        dwell_ms = self._free_run_dwell_ms(volume.scan) if volume.scan is not None else None
        if volume.scan is None or dwell_ms is None:
            return None, ["free-run line scans need dwell_time_ms or target_frame_rate_hz"]
        violations = await self._hold_violations(volume)
        rates, timing_errors = await self._camera_rate_limits(profile)
        violations.extend(timing_errors)
        ttl_rate, ttl_errors = await self._ttl_sample_rate(scan)
        violations.extend(ttl_errors)
        if set(profile.sync) != {scan.generator}:
            violations.append(f"line scan profile must sync exactly generator '{scan.generator}'")
        elif self._has_stage_waveforms(profile.sync[scan.generator]):
            violations.append("line scan profiles must not contain stage-step waveforms")
        elif frozen := frozen_sweeps(
            profile.sync[scan.generator], gates=set(profile.lasers), cameras=set(self._hal.cameras)
        ):
            violations.append(
                f"free-run holds every output but the laser gates still, so {', '.join(frozen)} would stop sweeping; "
                "use a profile without those waveforms"
            )
        if violations or ttl_rate is None:
            return None, violations
        info, pacing, limits = await self._scan_capabilities(volume, scan)
        planned, violations = plan_free_run_pass(
            start=volume.scan.end if volume.scan_direction == -1 else volume.scan.start,
            spacing=volume.scan.spacing,
            planes=volume.frames_total,
            dwell_time_s=dwell_ms / 1000,
            frame_rates_hz=rates,
            ttl_sample_rate_hz=ttl_rate,
            scan=scan,
            info=info,
            pacing=pacing,
            limits=limits,
            runway_s=volume.scan.runway_s,
            direction=volume.scan_direction,
            allow_short_runway=volume.scan.overview,
        )
        if planned is not None and planned.free_run is not None:
            for warning in planned.free_run.warnings:
                logger.warning("Task '%s' / profile '%s': %s", volume.task, volume.profile, warning)
        return planned, violations

    def _has_stage_waveforms(self, signals: Signals) -> bool:
        stage = self._hal.topology.stage
        return bool({stage.x, stage.y, stage.z}.intersection(signals.waveforms))

    async def _plan_volume_pass(self, volume: PlannedVolume) -> tuple[ContinuousPass | None, list[str]]:
        scan = self._hal.topology.continuous_scan
        if scan is None:
            return None, ["line scans require an encoder-paced continuous_scan hardware configuration"]
        if volume.scan is not None and volume.scan.axis != scan.axis:
            return None, [f"the DAQ encoder is configured for {scan.axis.upper()}, not {volume.scan.axis.upper()}"]
        profile = self._store.value.imaging.profiles[volume.profile]
        if self._free_runs(volume):
            return await self._plan_free_run_pass(volume, scan, profile)
        violations = await self._hold_violations(volume)
        if forced := self._forced_free_run_cameras(profile):
            violations.append(
                f"TTL-triggered mode is unavailable because {', '.join(forced)} has free_run=true in config.yaml"
            )
        camera_rate = volume.scan.target_frame_rate_hz if volume.scan is not None else None
        if volume.scan is not None and camera_rate is None and volume.scan.camera_rate_fraction is not None:
            camera_rate, timing_errors = await self._camera_scan_rate(
                profile, volume.scan.camera_rate_fraction, scan.speed_tolerance
            )
            violations.extend(timing_errors)
        if set(profile.sync) != {scan.generator}:
            violations.append(f"line scan profile must sync exactly generator '{scan.generator}'")
        violations.extend(await self._scan_signal_violations(volume, profile, scan, camera_rate))
        if violations:
            return None, violations
        info, pacing, limits = await self._scan_capabilities(volume, scan)
        return plan_continuous_pass(
            z_start=volume.scan.start if volume.scan else volume.z_start,
            z_step=volume.z_step,
            runway_s=volume.scan.runway_s if volume.scan else None,
            camera_rate_hz=camera_rate,
            frames=volume.frames_total,
            signals=self._store.value.imaging.profiles[volume.profile].sync[scan.generator],
            scan=scan,
            info=info,
            pacing=pacing,
            limits=limits,
        )

    async def _scan_signal_violations(
        self, volume: PlannedVolume, profile: ProfileConfig, scan: ContinuousScan, camera_rate: float | None
    ) -> list[str]:
        if volume.scan is None or (signals := profile.sync.get(scan.generator)) is None:
            return []
        violations: list[str] = []
        if self._has_stage_waveforms(signals):
            violations.append("line scan profiles must not contain stage-step waveforms")
        period = float(signals.duration) + float(signals.rest_time)
        if volume.scan.target_frame_rate_hz is not None:
            period = max(
                1 / volume.scan.target_frame_rate_hz,
                (float(signals.duration) + scan.rearm_margin_s + 1 / float(signals.sample_rate))
                * (1 + scan.speed_tolerance),
            )
        fastest_period_ms = 1000 * period / (1 + scan.speed_tolerance)
        fastest_rate_hz = 1000 / fastest_period_ms
        check_exposure = camera_rate is None or volume.scan.target_frame_rate_hz is not None
        check_camera_limit = check_exposure and self._active_profile_id.value == volume.profile
        seen_cameras: set[str] = set()
        for channel_id in profile.channels:
            camera_id = self._store.value.imaging.channels[channel_id].detection
            if camera_id not in signals.waveforms:
                violations.append(f"camera '{camera_id}' needs a trigger waveform")
            if camera_id in seen_cameras:
                continue
            seen_cameras.add(camera_id)
            exposure = profile.props.get(camera_id, {}).get("exposure_time_ms")
            if exposure is None:
                exposure = await self._hal.cameras[camera_id].props.get_value("exposure_time_ms")
            if check_exposure and float(exposure) >= fastest_period_ms:
                violations.append(f"camera '{camera_id}' exposure must be shorter than {fastest_period_ms:g} ms")
            if check_camera_limit:
                try:
                    limit_hz = await self._hal.cameras[camera_id].props.get_value("acquisition_rate_limit_hz")
                except Exception:
                    limit_hz = None
                if (
                    limit_hz is not None
                    and math.isfinite(float(limit_hz))
                    and float(limit_hz) > 0
                    and fastest_rate_hz > float(limit_hz)
                ):
                    violations.append(
                        f"camera '{camera_id}' max acquisition rate ({float(limit_hz):g} Hz) is slower than "
                        f"{fastest_rate_hz:g} Hz ({1000 / float(limit_hz):g} ms > {fastest_period_ms:g} ms)"
                    )
        return violations

    def _continuous_scan(self) -> ContinuousScan:
        if (scan := self._hal.topology.continuous_scan) is None:
            raise RuntimeError("this instrument has no continuous scan configured")
        return scan

    async def _capture_continuous(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        subpath: PurePosixPath,
        channels: Mapping[str, Channel],
        planned: ContinuousPass,
        progress: "_PassProgress",
        *,
        darkfield: _DarkfieldTracker | None = None,
        volume_index: int = 0,
        live_resample_plans: Mapping[str, LiveResamplePlan] | None = None,
        direct_resample_out: dict[str, tuple[str, LiveResamplePlan, LiveResampleResult, FreeRunOutputs, str]]
        | None = None,
    ) -> list[str]:
        """Capture the volume in one constant-speed pass: free-running when the plan has a free-run part.

        The plan decides, not the instrument's mode: legacy Z volumes stay triggered on a free-run instrument.
        ``progress`` tells teardown what to undo if any step fails.
        """
        if planned.free_run is not None:
            return await self._capture_free_run(
                manifest,
                volume,
                subpath,
                channels,
                planned,
                progress,
                darkfield=darkfield,
                volume_index=volume_index,
                live_resample_plans=live_resample_plans,
                direct_resample_out=direct_resample_out,
            )
        return await self._capture_triggered(
            manifest, volume, subpath, channels, planned, progress, darkfield=darkfield, volume_index=volume_index
        )

    async def _capture_triggered(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        subpath: PurePosixPath,
        channels: Mapping[str, Channel],
        planned: ContinuousPass,
        progress: "_PassProgress",
        *,
        darkfield: _DarkfieldTracker | None = None,
        volume_index: int = 0,
    ) -> list[str]:
        """Capture every frame of the volume in one encoder-paced pass and record where each was taken.

        Recording and the cameras are armed before the generator, and the generator before motion, so the
        first encoder edge after the move starts is the first edge everything counts.
        """
        scan = self._continuous_scan()
        axis = self._volume_scan_axis(volume)
        generator = self._hal.signal_generators[scan.generator]
        recorder = self._hal.recorders[scan.recorder]
        info = await axis.get_continuous_scan_info()
        if info is None:
            raise RuntimeError(f"stage {scan.axis} axis cannot scan continuously")

        stage_position = await self._stage_position()
        progress.prepared = True
        prepared = await axis.prepare_continuous_scan(planned.start, planned.speed)
        if planned.window is not None:
            await axis.arm_scan_window(*planned.window)
        progress.recording = True
        await recorder.arm(
            RecorderArm(
                filter_s=planned.division.filter_s,
                origin=prepared["origin"],
                edge_spacing=info.edge_spacing,
                frames=planned.division.cycles,
                spacing=volume.z_step,
                first_exposure=planned.first_exposure,
                speed=planned.speed,
                active_markers=sorted({ch.camera.uid for ch in channels.values()}),
            )
        )
        await _gather_hardware(*(ch.camera.begin_batch(planned.division.cycles) for ch in channels.values()))
        await _gather_hardware(
            *(
                ch.enable_laser_output()
                for ch in self._profile_lasers(self._store.value.imaging.profiles[volume.profile])
            )
        )
        pacing = await generator.start_paced(planned.division)
        await recorder.mark_motion()
        progress.moving = True
        await axis.start_continuous_scan(planned.end)
        try:
            shortfalls = await self._await_pass(channels, axis, planned, manifest)
            generation_count = await generator.wait_until_done(planned.timeout_s, reconcile_count=True)
        except Exception as capture_error:
            # Preserve the recorder's count/spacing evidence before teardown discards it.
            # Inhibit emission and halt motion first; normal teardown retries any failures.
            report: dict[str, Any] = {
                "window": planned.window,
                "error": str(capture_error),
                "start": planned.start,
                "end": planned.end,
                "speed": planned.speed,
                "division": planned.division.model_dump(),
                "first_exposure": planned.first_exposure,
                "pacing": pacing,
                "prepared": prepared,
            }
            await _disable_lasers_and_halt(self._all_lasers(), axis, halt=True)
            try:
                await axis.disarm_scan_window()
            except Exception:
                logger.exception("Could not close scan window; teardown will retry")
            try:
                await self._stop_signal_generators()
                try:
                    recorded = await recorder.finish(_RECORDER_FINISH_TIMEOUT_S)
                    progress.recording = False
                    report["recorded"] = recorded.model_dump(mode="json")
                    if recorded.violations:
                        report["recorder_error"] = "Recorded pass is invalid: " + "; ".join(recorded.violations)
                except Exception as recorder_error:
                    report["recorder_error"] = str(recorder_error)
                target = self._system.resolve_storage(manifest.storage, subpath).target / "scan_failure.json"
                await asyncio.to_thread(_write_json, target, report)
                logger.warning("Continuous scan diagnostics: %s", report.get("recorder_error", "recording saved"))
            except Exception:
                logger.exception("Could not save continuous scan failure diagnostics")
            raise

        # Inhibit emission before potentially waiting for serial retries while closing the window.
        await self._inhibit_laser_outputs()
        await axis.disarm_scan_window()
        recorded = await recorder.finish(_RECORDER_FINISH_TIMEOUT_S)
        progress.recording = False
        if generation_count is not None:
            recorded = _reconcile_generation_count(
                recorded,
                generation_count,
                {self._channel_config(uid).detection for uid in channels},
                set(self._store.value.imaging.profiles[volume.profile].sync[scan.generator].waveforms),
                planned.division.cycles,
            )
        if shortfalls:
            recorded = _warn_frame_shortfalls(
                recorded,
                {self._channel_config(uid).detection: count for uid, count in shortfalls.items()},
                planned.division.cycles,
            )
        final_error = None
        try:
            final = await axis.finish_continuous_scan(planned.end)
            progress.finished = True
        except Exception as error:
            final_error = error
            final = {"error": str(error)}
        camera_sampling_yz = (
            {cam_id: sampling.model_dump() for cam_id, sampling in volume.scan.camera_sampling_yz.items()}
            if volume.scan is not None
            else None
        )
        record = {
            "task": volume.task,
            "profile": volume.profile,
            "axis": getattr(self._hal.topology.stage, volume.scan.axis if volume.scan else "z"),
            "stage_position_um": stage_position,
            "line_scan": volume.scan.model_dump() if volume.scan else None,
            "camera_sampling_yz": camera_sampling_yz,
            "optics": {
                cam_id: self._camera_optics_metadata(cam_id)
                for cam_id in dict.fromkeys(self._channel_config(ch_id).detection for ch_id in channels)
            },
            "darkfield": (
                darkfield.volume_meta(volume_index, volume.profile, list(channels)) if darkfield is not None else None
            ),
            "plan": {
                "window": planned.window,
                "z_start": volume.z_start,
                "z_step": volume.z_step,
                "start": planned.start,
                "end": planned.end,
                "speed": planned.speed,
                "division": planned.division.model_dump(),
                "first_exposure": planned.first_exposure,
            },
            "scan_info": info.model_dump(),
            "pacing": pacing,
            "prepared": prepared,
            "final": final,
            "captured_frame_shortfalls": shortfalls or {},
            "recorded": recorded.model_dump(mode="json"),
            "generation_count": generation_count.model_dump() if generation_count is not None else None,
        }
        target = self._system.resolve_storage(manifest.storage, subpath).target / "scan.json"
        await asyncio.to_thread(_write_json, target, record)
        if final_error is not None:
            raise final_error
        if recorded.errors:
            raise RuntimeError("Recorded pass is invalid: " + "; ".join(recorded.errors))
        if recorded.warnings:
            logger.warning("Continuous scan completed with warnings: %s", "; ".join(recorded.warnings))
        return recorded.warnings

    async def _capture_free_run(
        self,
        manifest: AcquisitionManifest,
        volume: PlannedVolume,
        subpath: PurePosixPath,
        channels: Mapping[str, Channel],
        planned: ContinuousPass,
        progress: "_PassProgress",
        *,
        darkfield: _DarkfieldTracker | None = None,
        volume_index: int = 0,
        live_resample_plans: Mapping[str, LiveResamplePlan] | None = None,
        direct_resample_out: dict[str, tuple[str, LiveResamplePlan, LiveResampleResult, FreeRunOutputs, str]]
        | None = None,
    ) -> list[str]:
        """Capture one free-run pass and time-tag every frame on the recorder's clock.

        The recorder is armed first so it counts every exposure; then the laser gates are held high,
        each camera starts on its internal trigger (with ``camera_1_leads``, the profile's first
        camera free-runs and the others wait for the triggers its Expose Out restarts), and the axis
        moves. Each camera streams into its dataset until the axis stops, keeping on through dropped
        frames unless ``stop_on_frame_drop`` is set. Afterwards every frame is placed on its exposure
        by frame number and ``scan.json`` and ``scan_events.npz`` record the pass.
        """
        scan = self._continuous_scan()
        if (free := planned.free_run) is None:
            raise RuntimeError("a free-run continuous scan needs a free-run plan")
        axis = self._volume_scan_axis(volume)
        generator = self._hal.signal_generators[scan.generator]
        recorder = self._hal.recorders[scan.recorder]
        info = await axis.get_continuous_scan_info()
        if info is None:
            raise RuntimeError(f"stage {scan.axis} axis cannot scan continuously")
        profile = self._store.value.imaging.profiles[volume.profile]
        # Each camera's S1 dataset, in profile channel order; the first camera leads when synchronized.
        camera_channels: dict[str, str] = {}
        for ch_id in channels:
            camera_channels.setdefault(self._channel_config(ch_id).detection, ch_id)
        camera_ids = list(camera_channels)
        if missing := sorted(set(camera_ids) - set(free.max_frames)):
            raise RuntimeError(f"the free-run plan has no frame bound for cameras {missing}")
        cameras = {camera_id: self._hal.cameras[camera_id] for camera_id in camera_ids}
        exposures = await asyncio.gather(*(camera.props.get_value("exposure_time_ms") for camera in cameras.values()))
        exposure_s = {camera_id: float(exp) / 1000 for camera_id, exp in zip(cameras, exposures, strict=True)}
        direction: Literal[1, -1] = 1 if planned.end >= planned.start else -1
        await _sync_camera_scan_direction(cameras, direction)
        start = (
            (volume.scan.end if direction == -1 else volume.scan.start) if volume.scan is not None else volume.z_start
        )

        stage_position = await self._stage_position()
        progress.prepared = True
        prepared = await axis.prepare_continuous_scan(planned.start, planned.speed)
        if planned.window is not None:
            await axis.arm_scan_window(*planned.window)
        progress.recording = True
        await recorder.arm_free_run(
            FreeRunArm(
                filter_s=free.ttl_division.filter_s,
                origin=prepared["origin"],
                edge_spacing=info.edge_spacing,
                speed=planned.speed,
                plane_spacing=free.plane_spacing,
                first_boundary=start,
                n_planes=free.n_planes,
                direction=direction,
                ttl_line=scan.ttl_line,
                max_frames={camera_id: free.max_frames[camera_id] for camera_id in camera_ids},
                expose_out_s=exposure_s,
                # Twice the X4 counts of the whole travel absorbs dither at rest and at the ends.
                max_trace_entries=2 * math.ceil(abs(planned.end - planned.start) / (info.edge_spacing / 4)) + 100_000,
            )
        )
        progress.gates_held = True
        await generator.load(held_gate_signals(profile.sync[scan.generator], gates=set(profile.lasers)))
        await _gather_hardware(*(ch.enable_laser_output() for ch in self._profile_lasers(profile)))
        # A DI TTL comes from the generator's encoder divider, which plays one held cycle per TTL.
        pacing: dict[str, Any] = {}
        if scan.ttl_line is not None:
            pacing = await generator.start_paced(free.ttl_division)
        else:
            await generator.start()
        await _gather_hardware(*(cameras[cid].begin_batch(free.max_frames[cid], TriggerMode.OFF) for cid in camera_ids))
        await recorder.mark_motion()
        progress.moving = True
        await axis.start_continuous_scan(planned.end)
        trace_cursor = 0
        try:
            trace_cursor = await self._await_free_run_pass(
                cameras,
                axis,
                planned,
                manifest,
                stop_on_drop=scan.stop_on_frame_drop,
                recorder=recorder if live_resample_plans else None,
            )
        except Exception as capture_error:
            await _disable_lasers_and_halt(self._all_lasers(), axis, halt=True)
            try:
                recording, numbers, _, _ = await self._end_free_run(cameras, axis, recorder, progress)
                outputs = await self._free_run_outputs(volume, planned, free, recording, numbers, camera_channels)
                report = {"error": _error_text(capture_error), "prepared": prepared, "pacing": pacing}
                await self._write_free_run(manifest, subpath, outputs, report, name="scan_failure.json")
            except Exception:
                logger.exception("Could not save free-run scan failure diagnostics; teardown retries cleanup")
            raise

        recording, numbers, rest_warnings, stop_errors = await self._end_free_run(cameras, axis, recorder, progress)
        outputs = await self._free_run_outputs(volume, planned, free, recording, numbers, camera_channels)
        if stop_errors:
            report = {"error": "; ".join(map(_error_text, stop_errors)), "prepared": prepared, "pacing": pacing}
            await self._write_free_run(manifest, subpath, outputs, report, name="scan_failure.json")
            raise stop_errors[0]
        final, final_error = await self._finish_scan_axis(axis, planned, progress)
        record = {
            "task": volume.task,
            "profile": volume.profile,
            "axis": getattr(self._hal.topology.stage, volume.scan.axis if volume.scan else "z"),
            "stage_position_um": stage_position,
            "line_scan": volume.scan.model_dump() if volume.scan else None,
            "optics": {cam_id: self._camera_optics_metadata(cam_id) for cam_id in camera_ids},
            "darkfield": (
                darkfield.volume_meta(volume_index, volume.profile, list(channels)) if darkfield is not None else None
            ),
            "plan": {
                "window": planned.window,
                "start": planned.start,
                "end": planned.end,
                "speed": planned.speed,
                "ttl_division": free.ttl_division.model_dump(),
                "n_planes": free.n_planes,
                "max_frames": free.max_frames,
                "warnings": list(free.warnings),
            },
            "scan_info": info.model_dump(),
            "pacing": pacing,
            "prepared": prepared,
            "final": final,
        }
        await self._write_free_run(manifest, subpath, outputs, record, name="scan.json")
        if live_resample_plans:
            await self._finish_direct_gpu_resample(
                cameras,
                camera_ids,
                camera_channels,
                recording,
                trace_cursor,
                outputs,
                live_resample_plans,
                direct_resample_out,
            )
        await self._update_acquisition(
            manifest, frames_captured=min((len(numbers[cid].numbers) for cid in camera_ids), default=0)
        )
        if final_error is not None:
            raise final_error
        if outputs.errors:
            raise RuntimeError("Free-run pass is invalid: " + "; ".join(outputs.errors))
        warnings = [*free.warnings, *rest_warnings, *outputs.warnings]
        if warnings:
            logger.warning("Free-run pass completed with warnings: %s", "; ".join(warnings))
        return warnings

    async def _finish_direct_gpu_resample(
        self,
        cameras: Mapping[str, CameraHandle],
        camera_ids: Sequence[str],
        camera_channels: Mapping[str, str],
        recording: FreeRunRecording,
        trace_cursor: int,
        outputs: FreeRunOutputs,
        live_resample_plans: Mapping[str, LiveResamplePlan],
        direct_resample_out: dict[str, tuple[str, LiveResamplePlan, LiveResampleResult, FreeRunOutputs, str]] | None,
    ) -> None:
        enc_t_tail = recording.encoder_t_s[trace_cursor:]
        enc_um_tail = recording.encoder_position[trace_cursor:]
        if not enc_t_tail and recording.encoder_t_s:
            enc_t_tail = recording.encoder_t_s[-1:]
            enc_um_tail = recording.encoder_position[-1:]
        fin_results = await _gather_hardware(
            *(
                cameras[cid].finish_live_resample(recording.exposure_s.get(cid, []), enc_t_tail, enc_um_tail)
                for cid in camera_ids
            )
        )
        if direct_resample_out is not None:
            for cid, res in zip(camera_ids, fin_results, strict=True):
                ch_id = camera_channels[cid]
                if ch_id in live_resample_plans:
                    dtype_str = str(await cameras[cid].props.get_value("pixel_type"))
                    direct_resample_out[ch_id] = (cid, live_resample_plans[ch_id], res, outputs, dtype_str)

    async def _write_free_run(
        self,
        manifest: AcquisitionManifest,
        subpath: PurePosixPath,
        outputs: FreeRunOutputs,
        record: Mapping[str, Any],
        *,
        name: str,
    ) -> None:
        """Write ``scan_events.npz`` and the scan record ``name`` with its free-run block beside the datasets."""
        target = self._system.resolve_storage(manifest.storage, subpath).target
        await asyncio.to_thread(write_events, target / EVENTS_FILE, outputs.events)
        payload = {**record, "mode": "free_run", "free_run": outputs.block, "recorded": outputs.summary}
        await asyncio.to_thread(_write_json, target / name, payload)

    async def _await_free_run_pass(
        self,
        cameras: Mapping[str, CameraHandle],
        axis: ContinuousAxisHandle,
        planned: ContinuousPass,
        manifest: AcquisitionManifest,
        *,
        stop_on_drop: bool,
        recorder: PositionRecorderHandle | None = None,
    ) -> int:
        """Wait for the axis to finish the pass while every camera keeps collecting.

        When ``recorder`` is given (Straight-to-GPU resample mode), streams incremental encoder &
        exposure timing deltas to each camera every 20 ms while the stage moves, and returns the
        last encoder trace cursor streamed.

        Raises:
            RuntimeError: A camera failed or reached its frame bound before the axis stopped, or
                dropped a frame while ``stop_on_drop`` is set.
            TimeoutError: The axis is still moving after the planned timeout.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + planned.timeout_s
        progress_camera = next(iter(cameras.values()))
        last_count = -1
        trace_cursor = 0
        exp_cursors: dict[str, int] = dict.fromkeys(cameras, 0)
        poll_s = 0.02 if recorder is not None else 0.05
        while await axis.continuous_scan_moving():
            states = await asyncio.gather(*(camera.capture_state() for camera in cameras.values()))
            for camera_id, state in zip(cameras, states, strict=True):
                if state is not CaptureState.COLLECTING:
                    raise RuntimeError(
                        f"camera '{camera_id}' stopped collecting ({state}) before the pass ended; "
                        "its frame bound is too small for this pass"
                    )
            if stop_on_drop:
                for camera_id, camera in cameras.items():
                    if dropped := await camera.dropped_frames():
                        raise RuntimeError(
                            f"camera '{camera_id}' dropped {dropped} frames and stop_on_frame_drop is set"
                        )
            if recorder is not None:
                delta = await recorder.read_live_free_run(trace_cursor, exp_cursors)
                trace_cursor = delta.trace_next
                exp_cursors = dict(delta.exposure_next)
                if delta.trace_t_s or any(delta.exposure_s.get(cid) for cid in cameras):
                    await _gather_hardware(
                        *(
                            camera.push_resample_timing(
                                delta.exposure_s.get(cid, []),
                                delta.trace_t_s,
                                delta.trace_um,
                            )
                            for cid, camera in cameras.items()
                        )
                    )
            if (count := await progress_camera.captured_frames()) != last_count:
                await self._update_acquisition(manifest, frames_captured=count)
                last_count = count
            if loop.time() > deadline:
                raise TimeoutError(f"the free-run pass did not finish within {planned.timeout_s:g} s")
            await asyncio.sleep(poll_s)
        return trace_cursor

    async def _finish_scan_axis(
        self, axis: ContinuousAxisHandle, planned: ContinuousPass, progress: "_PassProgress"
    ) -> tuple[Any, Exception | None]:
        """The axis's final readback, or the error finishing raised; the caller raises it once evidence is saved."""
        try:
            final = await axis.finish_continuous_scan(planned.end)
        except Exception as error:
            return {"error": str(error)}, error
        progress.finished = True
        return final, None

    async def _end_free_run(
        self,
        cameras: Mapping[str, CameraHandle],
        axis: ContinuousAxisHandle,
        recorder: PositionRecorderHandle,
        progress: "_PassProgress",
    ) -> tuple[FreeRunRecording, dict[str, FrameNumbers], list[str], list[Exception]]:
        """Inhibit light, stop the cameras, return the gates to rest, and collect the recording."""
        # Inhibit laser emission immediately before waiting up to 15 s for cameras to drain.
        await self._inhibit_laser_outputs()
        stop_errors: list[Exception] = []
        try:
            await _gather_hardware(*(camera.stop_batch() for camera in cameras.values()))
            await self._await_cameras_done(list(cameras.values()))
        except Exception as error:
            stop_errors.append(error)
        await axis.disarm_scan_window()
        await self._stop_signal_generators()
        rest_warnings = await self._rest_scan_generator()
        progress.gates_held = False
        recording = await recorder.finish_free_run(_RECORDER_FINISH_TIMEOUT_S)
        progress.recording = False
        numbers = {camera_id: await camera.frame_numbers() for camera_id, camera in cameras.items()}
        return recording, numbers, rest_warnings, stop_errors

    async def _await_cameras_done(self, cameras: Sequence[CameraHandle]) -> None:
        """Wait until every camera's batch has ended, raising any camera capture failure."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _FREE_RUN_STOP_TIMEOUT_S
        while True:
            states = await asyncio.gather(*(camera.capture_state() for camera in cameras), return_exceptions=True)
            if all(state is CaptureState.DONE or isinstance(state, BaseException) for state in states):
                if errors := [
                    state if isinstance(state, Exception) else RuntimeError(str(state))
                    for state in states
                    if isinstance(state, BaseException)
                ]:
                    raise errors[0] if len(errors) == 1 else ExceptionGroup("camera capture failed", errors)
                return
            if loop.time() > deadline:
                raise TimeoutError(f"free-running cameras did not stop within {_FREE_RUN_STOP_TIMEOUT_S:g} s")
            await asyncio.sleep(0.02)

    async def _release_held_gates(self, progress: "_PassProgress | None") -> list[Exception]:
        """Return held free-run laser gates to rest; report rather than raise a failure."""
        if progress is None or not progress.gates_held:
            return []
        try:
            for warning in await self._rest_scan_generator():
                logger.warning("cleanup: %s", warning)
        except Exception as error:
            logger.exception("cleanup: returning the laser gates to rest failed")
            return [error]
        progress.gates_held = False
        return []

    async def _rest_scan_generator(self) -> list[str]:
        """Play one rest cycle so held lines return to rest, then reload the profile's signals.

        Returns a warning instead when the generator cannot play a single cycle (an input-triggered
        generator); its lines then hold their last level until its next cycle, with laser output
        already inhibited.
        """
        scan = self._continuous_scan()
        generator = self._hal.signal_generators[scan.generator]
        signals = self.active_profile.sync[scan.generator]
        warnings: list[str] = []
        await generator.stop()
        await generator.load(rest_signals(signals))
        try:
            await generator.start(1)
            await generator.wait_until_done(float(signals.duration) + float(signals.rest_time) + 1.0)
        except (NotImplementedError, RuntimeError, ValueError) as error:
            warnings.append(
                f"generator '{scan.generator}' could not play a rest cycle ({error}); its lines hold their "
                "last level until its next cycle"
            )
        finally:
            await generator.stop()
            await generator.load(signals)
        return warnings

    async def _free_run_outputs(
        self,
        volume: PlannedVolume,
        planned: ContinuousPass,
        free: FreeRunPlan,
        recording: FreeRunRecording,
        numbers: Mapping[str, FrameNumbers],
        camera_channels: Mapping[str, str],
    ) -> FreeRunOutputs:
        scan = self._continuous_scan()
        cam_ids = list(camera_channels)
        exposures, calibrations = await asyncio.gather(
            asyncio.gather(*(self._hal.cameras[cid].props.get_value("exposure_time_ms") for cid in cam_ids)),
            asyncio.gather(*(_nominal_calibration(self._hal.cameras[cid]) for cid in cam_ids)),
        )
        exposure_s = {cid: float(exp) / 1000 for cid, exp in zip(cam_ids, exposures, strict=True)}
        calibration = dict(zip(cam_ids, calibrations, strict=True))
        return free_run_outputs(
            recording,
            numbers,
            info=FreeRunPassInfo(
                plane_spacing_um=free.plane_spacing,
                dwell_time_ms=free.dwell_time_s * 1000,
                stage_speed_um_s=planned.speed,
                scan_axis=volume.scan.axis if volume.scan is not None else scan.axis,
                scan_direction=1 if planned.end >= planned.start else -1,
                ttl_source="di" if scan.ttl_line is not None else "virtual",
                sync=scan.camera_sync,
                output_frame="stage",
                save_2d_image=volume.save_2d_image,
            ),
            channels=camera_channels,
            exposure_s=exposure_s,
            calibration=calibration,
        )

    async def _await_pass(
        self,
        channels: Mapping[str, Channel],
        axis: ContinuousAxisHandle,
        planned: ContinuousPass,
        manifest: AcquisitionManifest,
    ) -> dict[str, int] | None:
        """Wait for the pass; tolerate at most 1% (capped at 10) missing frames after motion ends."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + planned.timeout_s
        stopped_at: float | None = None
        progress_camera = next(iter(channels.values())).camera
        next_progress = 0.0
        last_count = -1
        while True:
            if loop.time() >= next_progress:
                count = min(planned.division.cycles, await progress_camera.captured_frames())
                if count != last_count:
                    await self._update_acquisition(manifest, frames_captured=count)
                    last_count = count
                next_progress = loop.time() + 0.2
            states = await asyncio.gather(
                *(ch.camera.capture_state() for ch in channels.values()), return_exceptions=True
            )
            moving = await axis.continuous_scan_moving()
            shortfalls: dict[str, int] = {}
            for (uid, ch), state in zip(channels.items(), states, strict=True):
                if isinstance(state, BaseException):
                    # Remote device exceptions arrive wrapped as RuntimeError. Only a no-frame
                    # timeout is recoverable; writer failures and ring overruns remain fatal.
                    if moving or "delivered no frame within" not in str(state) or "Frame timeout" not in str(state):
                        raise state
                    count = await ch.camera.captured_frames()
                    if not 0 < planned.division.cycles - count <= min(10, planned.division.cycles // 100):
                        raise state
                    shortfalls[uid] = count
            if (
                not moving
                and all(
                    state is CaptureState.DONE or uid in shortfalls for uid, state in zip(channels, states, strict=True)
                )
                and shortfalls
            ):
                await self._update_acquisition(manifest, frames_captured=min(shortfalls.values()))
                return shortfalls
            if not moving and all(state is CaptureState.DONE for state in states):
                await self._update_acquisition(manifest, frames_captured=planned.division.cycles)
                return None
            now = loop.time()
            if not moving:
                stopped_at = now if stopped_at is None else stopped_at
                # Let the camera's 10 s no-frame poll settle before assessing a small
                # shortfall. Small test/diagnostic passes retain the existing fast failure.
                grace = max(_PASS_STOP_GRACE_S, 15.0) if planned.division.cycles >= 100 else _PASS_STOP_GRACE_S
                if now - stopped_at > grace:
                    raise RuntimeError(
                        f"the scan axis stopped before every camera had its {planned.division.cycles} frames"
                    )
            if now > deadline:
                raise TimeoutError(f"the continuous pass did not finish within {planned.timeout_s:g} s")
            await asyncio.sleep(0.05)

    async def _abort_pass(self, progress: "_PassProgress", axis: ContinuousAxisHandle) -> list[Exception]:
        """Discard an unfinished pass's recording and restore the scan axis, attempting both."""
        errors: list[Exception] = []
        if progress.recording:
            try:
                await self._hal.recorders[self._continuous_scan().recorder].abort()
            except Exception as error:
                logger.exception("cleanup: aborting the position recorder failed")
                errors.append(error)
        if progress.prepared:
            try:
                await axis.reset_continuous_scan()
            except Exception as error:
                logger.exception("cleanup: resetting the continuous scan failed")
                errors.append(error)
        return errors

    async def _teardown_capture(
        self,
        chans: list[Channel],
        scanning_axis: ContinuousAxisHandle,
        progress: "_PassProgress | None" = None,
        next_volume: PlannedVolume | None = None,
    ) -> list[Exception]:
        """Inhibit output, stop DAQ, reset the stepper, then drain and close every writer.

        After a continuous pass that did not finish, the scan axis also halts together with the laser outputs,
        and the recorder and the axis's scan settings are reset once the DAQ has stopped.

        Attempt every cleanup step and report failures so the caller cannot mark the volume complete.

        Close runs in the background on each node; this polls ``capture_state`` until every camera
        reports ``CLOSED``. Each poll is a short RPC, so a hung/dead node surfaces via its timeout
        rather than blocking cleanup indefinitely.
        """

        def _report(
            label: str, targets: Sequence[Channel | Illumination], results: list[Any], *, collect: bool = False
        ) -> list[Exception]:
            errors: list[Exception] = []
            for ch, result in zip(targets, results, strict=True):
                if isinstance(result, BaseException):
                    logger.error("cleanup: %s failed for %s", label, ch.uid, exc_info=result)
                    if collect:
                        errors.append(result if isinstance(result, Exception) else RuntimeError(str(result)))
            return errors

        unfinished = progress is not None and not progress.finished
        halt = unfinished and progress is not None and progress.moving
        laser_chans = self._all_lasers()
        laser_results, errors = await _disable_lasers_and_halt(laser_chans, scanning_axis, halt=halt)
        window_errors: list[Exception] = []
        if progress is not None:
            try:
                # Lasers are inhibited and halt was attempted before serial retries.
                await scanning_axis.disarm_scan_window()
            except Exception as error:
                logger.exception("cleanup: closing the scan window failed")
                window_errors.append(error)
        errors[:0] = window_errors
        errors[:0] = _report("disable_laser_output", laser_chans, laser_results, collect=True)
        errors.extend(await self._halt_stack_axes(progress))
        try:
            await self._stop_signal_generators()
        except Exception as error:
            logger.exception("cleanup: stopping signal generators failed")
            errors.append(error)
        errors.extend(await self._release_held_gates(progress))
        if unfinished and progress is not None:
            errors.extend(await self._abort_pass(progress, scanning_axis))
        try:
            if await scanning_axis.props.get_value("ttl_stepping_available"):
                await scanning_axis.reset_ttl_stepper()
        except NotImplementedError:
            pass
        except Exception as error:
            errors.append(error)
        # Only overlap next-strip Y/Z pre-move with stack closing once lasers are off, window disarmed, and DAQ stopped.
        if next_volume is not None and next_volume.scan is not None and not errors:
            return errors + await self._close_stacks_and_premove(chans, next_volume)
        return errors + await self._close_stacks(chans)

    async def _close_stacks_and_premove(self, chans: list[Channel], next_volume: PlannedVolume) -> list[Exception]:
        pre_move_progress = _PassProgress()
        pre_move = asyncio.create_task(self._position_stack_axes(next_volume, pre_move_progress))
        try:
            close_errors = await self._close_stacks(chans)
        except BaseException:
            if not pre_move.done():
                pre_move.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await pre_move
            await self._halt_stack_axes(pre_move_progress)
            raise
        try:
            await pre_move
        except asyncio.CancelledError:
            await self._halt_stack_axes(pre_move_progress)
            raise
        except Exception as error:
            logger.warning(
                "Overlapped Y/Z pre-move before next strip failed; next strip will retry positioning: %s",
                error,
            )
        return close_errors

    async def _close_stacks(self, chans: list[Channel]) -> list[Exception]:
        errors: list[Exception] = []
        close_results = await asyncio.gather(*(ch.camera.close_stack() for ch in chans), return_exceptions=True)
        errors.extend(
            result if isinstance(result, Exception) else RuntimeError(str(result))
            for result in close_results
            if isinstance(result, BaseException)
        )
        pending = [ch for ch, result in zip(chans, close_results, strict=True) if not isinstance(result, BaseException)]
        deadline = asyncio.get_running_loop().time() + self._store.value.output.io_timeout_s
        while pending:
            if asyncio.get_running_loop().time() >= deadline:
                errors.append(TimeoutError("Camera writers did not close before the I/O deadline"))
                break
            states = await asyncio.gather(*(ch.camera.capture_state() for ch in pending), return_exceptions=True)
            still_closing = []
            for ch, state in zip(pending, states, strict=True):
                if isinstance(state, BaseException):
                    logger.error("cleanup: close_stack failed for %s", ch.uid, exc_info=state)
                    errors.append(state if isinstance(state, Exception) else RuntimeError(str(state)))
                elif state is not CaptureState.CLOSED:
                    still_closing.append(ch)
            pending = still_closing
            if pending:
                await asyncio.sleep(0.05)
        return errors
