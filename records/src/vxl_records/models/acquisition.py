"""Durable acquisition manifests."""

import datetime
import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, Field, JsonValue, SerializerFunctionWrapHandler, model_serializer, model_validator

from vxl_records.errors import InvalidTransitionError, ManifestNotFoundError

from ._base import RecordModel
from .dataset import Dataset, DatasetStatus
from .identity import acq_id_for
from .location import LocationStatus
from .storage import StorageSpec

type ChannelName = Annotated[str, Field(min_length=1)]


class AcquisitionStatus(StrEnum):
    """Lifecycle state of an acquisition."""

    PREPARING = "preparing"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class VolumeStatus(StrEnum):
    """Lifecycle state of one planned task/profile volume."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


_ACQUISITION_TRANSITIONS = {
    AcquisitionStatus.PREPARING: {
        AcquisitionStatus.RUNNING,
        AcquisitionStatus.FAILED,
        AcquisitionStatus.CANCELLED,
        AcquisitionStatus.INTERRUPTED,
    },
    AcquisitionStatus.RUNNING: {
        AcquisitionStatus.COMPLETED,
        AcquisitionStatus.FAILED,
        AcquisitionStatus.CANCELLED,
        AcquisitionStatus.INTERRUPTED,
    },
}
_VOLUME_TRANSITIONS = {
    VolumeStatus.PENDING: {
        VolumeStatus.RUNNING,
        VolumeStatus.FAILED,
        VolumeStatus.CANCELLED,
        VolumeStatus.SKIPPED,
    },
    VolumeStatus.RUNNING: {
        VolumeStatus.COMPLETED,
        VolumeStatus.FAILED,
        VolumeStatus.CANCELLED,
    },
}


class AcquisitionOrigin(RecordModel):
    """The controller and operator that initiated an acquisition."""

    host: str = Field(min_length=1)
    operator: str = Field(min_length=1)


class AcquisitionFailure(RecordModel):
    """A persisted, transport-safe acquisition failure."""

    kind: str = Field(min_length=1)
    message: str = Field(min_length=1)


class YScanRows(RecordModel):
    """Inclusive Y sweep positions, with a physical step in micrometres."""

    start: float = Field(allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)
    step: float = Field(default=500, gt=0, allow_inf_nan=False)
    serpentine: bool = False

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.end < self.start:
            raise ValueError("Y end must be at least Y start")
        return self

    @property
    def positions(self) -> list[float]:
        count = math.floor((self.end - self.start) / self.step + 1e-9) + 1
        return [self.start + i * self.step for i in range(count)]


class ZScanPlanes(RecordModel):
    """Inclusive physical Z planes for an X scan, in micrometres."""

    start: float = Field(allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)
    step: float = Field(default=200, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        if self.end < self.start:
            raise ValueError("Z end must be at least Z start")
        return self

    @property
    def positions(self) -> list[float]:
        count = math.floor((self.end - self.start) / self.step + 1e-9) + 1
        return [self.start + i * self.step for i in range(count)]


class CameraSamplingYZ(RecordModel):
    """Per-camera specimen-space (y, z) sampling in micrometres for line-scan volumes."""

    y: float = Field(gt=0, allow_inf_nan=False)
    z: float = Field(gt=0, allow_inf_nan=False)


_DEFAULT_CAM1_YZ = CameraSamplingYZ(y=0.195, z=0.169)
_DEFAULT_CAM2_YZ = CameraSamplingYZ(y=0.293, z=0.254)


def default_camera_sampling_yz(camera_id: str, index: int = 0) -> CameraSamplingYZ:
    """Return the MOBI oblique rig's reference (y, z) sampling in µm for a camera; never applied automatically.

    A name ending in 1 or 2 picks that camera; otherwise ``index`` 1 picks camera 2.
    """
    key = camera_id.strip().lower()
    if key.endswith("2") or (not key.endswith("1") and index == 1):
        return _DEFAULT_CAM2_YZ
    return _DEFAULT_CAM1_YZ


class ScanStrip(RecordModel):
    """One pre-planned X sweep at a specific (y, z) with its own X bounds and direction."""

    y: float = Field(allow_inf_nan=False)
    z: float = Field(allow_inf_nan=False)
    x_start: float = Field(allow_inf_nan=False)
    x_end: float = Field(allow_inf_nan=False)
    direction: Literal[1, -1] = 1

    @model_validator(mode="after")
    def _check_x_bounds(self) -> Self:
        if self.x_end <= self.x_start:
            raise ValueError("strip x_end must exceed x_start")
        return self


class LineScan(RecordModel):
    """Positive, encoder-paced sweep in micrometres; the acquisition end is exclusive.

    On a triggered instrument, ``target_frame_rate_hz`` or else ``camera_rate_fraction`` sets the speed. On
    a free-run instrument the cameras run on their own timers and ``dwell_time_ms`` sets it instead: the
    time the stage takes to cross one ``spacing``, so speed = spacing / dwell time. Each mode ignores the
    other's fields, so a task keeps its settings when the instrument's mode changes.
    """

    axis: Literal["x", "y", "z"] = "x"
    mode: Literal["free_run", "triggered"] | None = None
    start: float = Field(allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)
    spacing: float = Field(gt=0, allow_inf_nan=False)
    camera_sampling_yz: dict[str, CameraSamplingYZ] = Field(default_factory=dict)
    runway_s: float = Field(default=0.3, gt=0, allow_inf_nan=False)
    camera_rate_fraction: float | None = Field(default=0.95, gt=0, lt=1, allow_inf_nan=False)
    target_frame_rate_hz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    dwell_time_ms: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    y_stack: YScanRows | None = None
    z_stack: ZScanPlanes | None = None
    strips: list[ScanStrip] | None = None
    overview: bool = False
    overview_pixel_um: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    overview_pixel_x_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    overview_pixel_y_um: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @property
    def resolved_overview_pixel_xy(self) -> tuple[float, float]:
        """Return `(pixel_x_um, pixel_y_um)` for 2D overview output."""
        return (
            float(self.overview_pixel_x_um if self.overview_pixel_x_um is not None else self.overview_pixel_um),
            float(self.overview_pixel_y_um if self.overview_pixel_y_um is not None else self.overview_pixel_um),
        )

    def resolve_camera_sampling_yz(self, camera_id: str) -> CameraSamplingYZ | None:
        """Return the configured (y, z) sampling in µm, or ``None`` to keep the magnification-derived size."""
        return self.camera_sampling_yz.get(camera_id)

    @model_validator(mode="after")
    def _check_window(self) -> Self:
        if self.y_stack is not None and self.axis != "x":
            raise ValueError("a Y array requires X sweeps")
        if self.z_stack is not None and self.axis != "x":
            raise ValueError("a Z stack requires X sweeps")
        if self.strips is not None:
            if self.axis != "x":
                raise ValueError("per-row strips require X sweeps")
            if not self.strips:
                raise ValueError("strips must not be empty")
            for strip in self.strips:
                if strip.x_end <= strip.x_start:
                    raise ValueError("each strip x_end must exceed x_start")
        if self.end <= self.start:
            raise ValueError("line scan end must exceed start")
        return self

    @property
    def frames_total(self) -> int:
        return max(1, math.ceil((self.end - self.start) / self.spacing - 1e-9))


class PlannedVolume(RecordModel):
    """One fully resolved volume in acquisition order."""

    task: str = Field(min_length=1)
    profile: str = Field(min_length=1)
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)
    z_start: float = Field(allow_inf_nan=False)
    z_step: float = Field(gt=0, allow_inf_nan=False)
    z_end: float = Field(allow_inf_nan=False)
    routes: dict[str, str] = Field(default_factory=dict)
    scan: LineScan | None = None
    scan_direction: Literal[1, -1] = 1
    acquire_dark_frames: bool = False
    dark_frame_count: int = Field(default=256, ge=1, le=4096)
    save_2d_image: bool = True

    @model_validator(mode="after")
    def _check_z_range(self) -> Self:
        if self.z_end < self.z_start:
            raise ValueError("volume end must be greater than or equal to start")
        return self

    @property
    def frames_total(self) -> int:
        """Number of frames in this resolved volume."""
        if self.scan is not None:
            return self.scan.frames_total
        return int((self.z_end - self.z_start) / self.z_step) + 1


class AcquisitionVolume(PlannedVolume):
    """One manifest volume and its acquisition outcome."""

    status: VolumeStatus = VolumeStatus.PENDING
    datasets: dict[ChannelName, Dataset] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    darkfield: dict[str, JsonValue] | None = None

    def transition(self, status: VolumeStatus) -> Self:
        """Return this volume in a valid next lifecycle state."""
        if status == self.status:
            return self
        if status not in _VOLUME_TRANSITIONS.get(self.status, set()):
            raise InvalidTransitionError(f"volume cannot transition from {self.status} to {status}")
        return self.model_copy(update={"status": status})

    def register_datasets(self, datasets: Mapping[str, Dataset]) -> Self:
        """Add channel datasets without replacing a conflicting registration."""
        registered = dict(self.datasets)
        for channel, dataset in datasets.items():
            if current := registered.get(channel):
                if current != dataset:
                    raise InvalidTransitionError(f"dataset already registered for channel '{channel}'")
            else:
                registered[channel] = dataset
        return self.model_copy(update={"datasets": registered})

    def complete(self) -> Self:
        """Complete this volume and make all of its datasets available."""
        datasets = {
            channel: dataset.terminalize(DatasetStatus.COMPLETED, LocationStatus.AVAILABLE)
            for channel, dataset in self.datasets.items()
        }
        return self.model_copy(update={"datasets": datasets}).transition(VolumeStatus.COMPLETED)

    def terminalize(
        self,
        status: VolumeStatus,
        *,
        dataset_status: DatasetStatus,
        location_status: LocationStatus,
    ) -> Self:
        """Finish a failed or cancelled volume and its unfinished datasets."""
        if status not in {VolumeStatus.FAILED, VolumeStatus.CANCELLED}:
            raise ValueError("a terminalized volume must be failed or cancelled")
        if dataset_status not in {DatasetStatus.PARTIAL, DatasetStatus.FAILED}:
            raise ValueError("a failed or cancelled volume requires partial or failed datasets")
        if location_status not in {LocationStatus.AVAILABLE, LocationStatus.FAILED}:
            raise ValueError("a failed or cancelled volume requires available or failed locations")
        datasets = {
            channel: dataset.terminalize(dataset_status, location_status)
            if dataset.status in {DatasetStatus.PENDING, DatasetStatus.WRITING}
            else dataset
            for channel, dataset in self.datasets.items()
        }
        volume = self.model_copy(update={"datasets": datasets})
        return volume.transition(status) if volume.status in {VolumeStatus.PENDING, VolumeStatus.RUNNING} else volume


class TrackerIds(RecordModel):
    """What a run is known by to tools that follow an image through later processing.

    ``subject_id`` is the subject the run is recorded under: the operator's entry made ID-safe, or an
    ``unknown-...`` placeholder when the entry had no letter or digit. ``entered_subject_id`` is the entry as
    typed, kept only when it is not what was recorded. ``section`` is free text naming the physical slab.
    ``acquisition_id`` is the ``acq-...`` form of the manifest's ``id``, set when the acquisition starts.

    Fields that are ``None`` are left out when the manifest is serialized.
    """

    acquisition_id: str | None = None
    subject_id: str = Field(min_length=1)
    entered_subject_id: str | None = None
    section: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return {name: value for name, value in handler(self).items() if value is not None}


class AcquisitionManifest(RecordModel):
    """The versioned, durable description and outcome of one acquisition.

    ``tracker`` is ``None`` only in manifests written before it was recorded.
    """

    schema_version: Literal["1.0"] = "1.0"
    id: UUID
    tracker: TrackerIds | None = None
    revision: int = Field(default=1, ge=1)
    instrument: str = Field(min_length=1)
    origin: AcquisitionOrigin
    status: AcquisitionStatus = AcquisitionStatus.PREPARING
    created_at: AwareDatetime
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None
    failure: AcquisitionFailure | None = None
    continue_on_error: bool = False
    storage: StorageSpec
    state_snapshot: dict[str, JsonValue]
    hardware_snapshot: dict[str, JsonValue]
    volumes: list[AcquisitionVolume] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_manifest(self) -> Self:
        if self.started_at is not None and self.started_at < self.created_at:
            raise ValueError("started_at must not precede created_at")
        if self.ended_at is not None and self.ended_at < (self.started_at or self.created_at):
            raise ValueError("ended_at must not precede the acquisition")
        return self

    def transition(
        self,
        status: AcquisitionStatus,
        *,
        at: datetime.datetime,
        failure: AcquisitionFailure | None = None,
    ) -> Self:
        """Return this manifest in a valid next lifecycle state."""
        if status == self.status:
            return self
        if status not in _ACQUISITION_TRANSITIONS.get(self.status, set()):
            raise InvalidTransitionError(f"acquisition cannot transition from {self.status} to {status}")
        if status in {AcquisitionStatus.FAILED, AcquisitionStatus.INTERRUPTED} and failure is None:
            raise InvalidTransitionError(f"{status} requires failure details")
        if status not in {AcquisitionStatus.FAILED, AcquisitionStatus.INTERRUPTED} and failure is not None:
            raise InvalidTransitionError(f"{status} cannot carry failure details")

        changes: dict[str, object] = {"status": status, "failure": failure}
        if status is AcquisitionStatus.RUNNING:
            changes["started_at"] = at
            if self.tracker is not None:
                changes["tracker"] = self.tracker.model_copy(update={"acquisition_id": acq_id_for(self.id, at)})
        elif status in {
            AcquisitionStatus.COMPLETED,
            AcquisitionStatus.FAILED,
            AcquisitionStatus.CANCELLED,
            AcquisitionStatus.INTERRUPTED,
        }:
            changes["ended_at"] = at
        return self.model_copy(update=changes)

    def start(self, at: datetime.datetime) -> Self:
        """Start this acquisition."""
        return self.transition(AcquisitionStatus.RUNNING, at=at)

    def complete(self, at: datetime.datetime) -> Self:
        """Complete this acquisition."""
        return self.transition(AcquisitionStatus.COMPLETED, at=at)

    def fail(self, failure: AcquisitionFailure, at: datetime.datetime) -> Self:
        """Fail this acquisition and terminalize every unfinished volume."""
        volumes = [
            volume.transition(VolumeStatus.FAILED)
            if volume.status is VolumeStatus.RUNNING
            else volume.transition(VolumeStatus.SKIPPED)
            if volume.status is VolumeStatus.PENDING
            else volume
            for volume in self.volumes
        ]
        return self.model_copy(update={"volumes": volumes}).transition(
            AcquisitionStatus.FAILED,
            at=at,
            failure=failure,
        )

    def cancel(self, at: datetime.datetime) -> Self:
        """Cancel this acquisition and every unfinished volume."""
        volumes = [
            volume.transition(VolumeStatus.CANCELLED)
            if volume.status in {VolumeStatus.PENDING, VolumeStatus.RUNNING}
            else volume
            for volume in self.volumes
        ]
        return self.model_copy(update={"volumes": volumes}).transition(AcquisitionStatus.CANCELLED, at=at)

    def start_volume(self, volume_index: int) -> Self:
        """Start one volume in the immutable acquisition order."""
        volume = self._get_volume(volume_index).transition(VolumeStatus.RUNNING)
        return self._replace_volume(volume_index, volume)

    def register_datasets(self, volume_index: int, datasets: Mapping[str, Dataset]) -> Self:
        """Register the channel datasets for one volume."""
        volume = self._get_volume(volume_index).register_datasets(datasets)
        return self._replace_volume(volume_index, volume)

    def set_volumes_darkfield(self, darkfields: Mapping[int, Mapping[str, JsonValue]]) -> Self:
        """Attach or update darkfield calibration metadata for one or more volumes."""
        volumes = list(self.volumes)
        for volume_index, darkfield in darkfields.items():
            volumes[volume_index] = self._get_volume(volume_index).model_copy(update={"darkfield": dict(darkfield)})
        return self.model_copy(update={"volumes": volumes})

    def complete_volume(self, volume_index: int, *, warnings: list[str] | None = None) -> Self:
        """Complete one volume and all of its datasets."""
        volume = self._get_volume(volume_index).complete()
        if warnings:
            volume = volume.model_copy(update={"warnings": list(dict.fromkeys([*volume.warnings, *warnings]))})
        return self._replace_volume(volume_index, volume)

    def terminalize_volume(
        self,
        volume_index: int,
        status: VolumeStatus,
        *,
        dataset_status: DatasetStatus,
        location_status: LocationStatus,
    ) -> Self:
        """Fail or cancel one volume and terminalize its unfinished datasets."""
        volume = self._get_volume(volume_index).terminalize(
            status,
            dataset_status=dataset_status,
            location_status=location_status,
        )
        return self._replace_volume(volume_index, volume)

    def _get_volume(self, volume_index: int) -> AcquisitionVolume:
        if not 0 <= volume_index < len(self.volumes):
            raise ManifestNotFoundError(f"volume not found: index={volume_index}")
        return self.volumes[volume_index]

    def _replace_volume(self, volume_index: int, volume: AcquisitionVolume) -> Self:
        volumes = list(self.volumes)
        volumes[volume_index] = volume
        return self.model_copy(update={"volumes": volumes})
