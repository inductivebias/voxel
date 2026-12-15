"""The state of a SPIM instrument: what the operator edits, saved in ``state.json``."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, Self, TypedDict

from ome_zarr_writer import Compression, DownscaleType, ScaleLevel, WriterSettings
from pydantic import Field, PositiveFloat, model_validator
from vxlib.issues import Problems

from vxl.instrument.config import (
    InstrumentConfig,
    NotDefault,
)
from vxl.instrument.state import InstrumentState, ProfileFields, ProfileId, StageFollowRule

from .codes import SPIMIssueCode
from .config import SPIMConfig, SPIMProfile
from .task import SPIMTask, TaskDefaults


class WriterFields(TypedDict, total=False):
    """The fields of the :class:`WriterSettings` that an edit may change, each one optional."""

    max_level: ScaleLevel
    shard_frame_chunks: int
    batch_frames: int
    compression: Compression
    compression_level: int | None
    compression_shuffle: Literal["noshuffle", "shuffle", "bitshuffle"] | None
    skip_empty_chunks: bool
    downscale_type: DownscaleType
    target_shard_gb: float
    use_gpu: bool


class DarkfieldFields(TypedDict, total=False):
    """The fields of darkfield settings that an edit may change, each one optional."""

    darkfield_frames: int
    darkfield_post_scan_threshold_s: float


class SPIMProfileFields(ProfileFields, total=False):
    """The fields of a SPIM profile that an update may change, each one optional."""

    spacing: PositiveFloat
    target_frame_rate_hz: PositiveFloat | None


class SPIMState(InstrumentState, frozen=True):
    """The state of a SPIM instrument, which the app saves in `state.json` in the instrument's folder. `default.yaml`
    holds the same fields, except `plan`, the tasks to run."""

    task: TaskDefaults
    writer: WriterSettings = Field(default_factory=WriterSettings)
    profiles: Mapping[ProfileId, SPIMProfile] = Field(min_length=1)
    plan: Annotated[Sequence[SPIMTask], NotDefault] = Field(default_factory=list)
    darkfield_frames: int = Field(default=0, ge=0)
    darkfield_post_scan_threshold_s: float = Field(default=600.0, gt=0)
    continue_on_error_next: bool = False

    @model_validator(mode="after")
    def _check_darkfield_frames(self) -> Self:
        if self.darkfield_frames == 1:
            raise ValueError("darkfield_frames must be 0 or >= 2 (a single dark frame cannot separate read noise)")
        return self

    def problems(self, config: InstrumentConfig) -> Problems:
        if not isinstance(config, SPIMConfig):
            raise TypeError(f"a SPIMState is for a SPIMConfig, not a {type(config).__name__}")
        problems = self.task.problems(config).under("task")
        problems += super().problems(config)
        problems += self._follow_problems(config).under("positions")
        for index, task in enumerate(self.plan):
            problems += task.problems(config).under("plan", index)
        return problems

    def _follow_problems(self, config: SPIMConfig) -> Problems:
        """Each device that follows the axis that a capture moves."""
        problems = Problems()
        for device, position in self.positions.items():
            if isinstance(position, StageFollowRule) and position.axis == config.scan.axis:
                msg = f"A capture moves '{position.axis}', so '{device}' cannot follow it; follow a tiled axis."
                problems.add(SPIMIssueCode.POSITIONS_FOLLOWS_SCAN_AXIS, msg, device, "axis")
        return problems
