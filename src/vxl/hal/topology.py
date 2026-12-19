"""Static microscope hardware topology models and validation."""

import logging
import math
from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, RootModel, StringConstraints, field_validator, model_validator
from vxlib.schema import FrozenModel, identifier
from vxlib.vector import Vec3D

from rigup import DeviceConfig, RigConfig

from .errors import Violation, ViolationLoc, assignment_violations

logger = logging.getLogger(__name__)

type StageAxisName = Literal["x", "y", "z"]
type StageAxisLabel = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4)]


class StageAxes(FrozenModel):
    """Device uids of Voxel's logical stage axes: x and y span the tile grid, z is the stack (scan) axis."""

    x: str
    y: str
    z: str
    labels: dict[StageAxisName, StageAxisLabel] = Field(
        default_factory=dict,
        description="Names operators use for the physical axes, shown instead of the logical letters",
    )

    @model_validator(mode="after")
    def _validate_distinct_labels(self) -> Self:
        # Unlabeled axes keep their letters, so labeling z "X" alone would show two X axes.
        seen: dict[str, StageAxisName] = {}
        for axis in ("x", "y", "z"):
            if (other := seen.setdefault(self.label(axis).casefold(), axis)) != axis:
                raise ValueError(f"stage axes '{other}' and '{axis}' would both be labeled '{self.label(axis)}'")
        return self

    def label(self, axis: StageAxisName) -> str:
        """Return the name operators know ``axis`` by: its label, else the upper-case logical letter."""
        return self.labels.get(axis, axis.upper())


class OpticalAssembly(FrozenModel):
    aux_devices: list[str] = Field(default_factory=list)
    routing: set[str] = Field(default_factory=set)


class AcquisitionGeometry(FrozenModel):
    """Calibrated mapping from logical stage coordinates (µm) to stored image coordinates.

    ``stage_axes`` names the stage axes corresponding to stored (stack z, camera y,
    camera x). It does not rotate pixels or infer an oblique angle. Only configure
    this when those axes are calibrated to the image basis; ``rotation_deg`` is a
    preview display setting and is deliberately not used here.
    """

    stage_axes: tuple[StageAxisName, StageAxisName, StageAxisName]
    offset: Vec3D = Field(default_factory=lambda: Vec3D(z=0, y=0, x=0))
    shear_xz: float = Field(default=0.0, allow_inf_nan=False)
    shear_yz: float = Field(default=0.0, allow_inf_nan=False)

    @field_validator("stage_axes")
    @classmethod
    def _distinct_axes(
        cls, value: tuple[StageAxisName, StageAxisName, StageAxisName]
    ) -> tuple[StageAxisName, StageAxisName, StageAxisName]:
        if len(set(value)) != 3:
            raise ValueError("stage_axes must be a permutation of x, y, z")
        return value

    @field_validator("offset")
    @classmethod
    def _finite_offset(cls, value: Vec3D) -> Vec3D:
        if not all(math.isfinite(v) for v in (value.z, value.y, value.x)):
            raise ValueError("geometry offset must be finite")
        return value

    def writer_origin(self, position: Mapping[str, float]) -> Vec3D:
        """Pre-shear origin whose final affine-transformed anchor is the mapped stage position."""
        z, y, x = (position[axis] for axis in self.stage_axes)
        z, y, x = z + self.offset.z, y + self.offset.y, x + self.offset.x
        return Vec3D(z=z, y=y - self.shear_yz * z, x=x - self.shear_xz * z)


class DetectionAssembly(OpticalAssembly):
    filter_wheels: list[str]
    magnification: float = Field(..., gt=0, description="Optical magnification of the detection path")
    rotation_deg: int = Field(0, description="Camera rotation relative to stage axes (multiple of 90)")
    acquisition_geometry: AcquisitionGeometry | None = Field(
        default=None, description="Calibrated stage/image mapping; absent means image-local origin and no shear"
    )

    @field_validator("rotation_deg")
    @classmethod
    def _validate_rotation(cls, v: int) -> int:
        if v % 90 != 0:
            raise ValueError(f"rotation_deg must be a multiple of 90, got {v}")
        return v

    @field_validator("filter_wheels")
    @classmethod
    def _validate_unique_filter_wheels(cls, value: list[str]) -> list[str]:
        if duplicates := sorted({uid for uid in value if value.count(uid) > 1}):
            raise ValueError(f"filter wheels must be unique (duplicates: {duplicates})")
        return value


class IlluminationAssembly(OpticalAssembly): ...


type DiscreteAxisPositions = dict[str, str]
type RouteByDimension = dict[str, str]
type RoutingSelectorOwners = dict[str, RouteByDimension]


class OpticalRouteDefinition(FrozenModel):
    """Selector assignments and an optional display label for one optical route."""

    selectors: DiscreteAxisPositions = Field(min_length=1)
    label: str | None = None


class SelectRoutingDefinition(FrozenModel):
    """A dimension whose route is selected explicitly in instrument state."""

    type: Literal["select"]
    routes: dict[str, OpticalRouteDefinition] = Field(min_length=1)


class SplitRoutingDefinition(FrozenModel):
    """A spatial split with configuration-owned axis and selector assignments."""

    type: Literal["split-x", "split-y"]
    routes: dict[str, OpticalRouteDefinition]

    @property
    def axis(self) -> Literal["x", "y"]:
        """Stage axis used to resolve the split."""
        return "x" if self.type == "split-x" else "y"

    @model_validator(mode="after")
    def validate_distinct_sides(self) -> Self:
        if self.routes.keys() != {"lower", "upper"}:
            raise ValueError("Split routing must define exactly 'lower' and 'upper' routes")
        if self.routes["lower"].selectors == self.routes["upper"].selectors:
            raise ValueError("Split routing sides must define different selector positions")
        return self


type RoutingDefinition = Annotated[SelectRoutingDefinition | SplitRoutingDefinition, Field(discriminator="type")]


class OpticalRouting(RootModel[dict[Annotated[str, identifier("Routing dimension")], RoutingDefinition]]):
    """Configured selection strategies and selector positions, keyed by dimension."""

    model_config = ConfigDict(frozen=True)


class ContinuousScan(FrozenModel):
    """Encoder wiring for continuous line tasks and legacy Z-volume scans.

    ``axis`` identifies the physical stage axis exporting its encoder. In ``triggered`` mode the generator
    divides its edges into camera cycles and the recorder latches exposure positions. Speed is task sampling
    (or legacy ``z_step``) divided by the profile's ``duration + rest_time``. Default Z preserves legacy
    behavior.

    In ``free_run`` mode, line tasks run their cameras on internal timers and the divided encoder edges
    only mark plane boundaries (stage TTLs); each line task's ``dwell_time_ms`` sets the speed. Legacy
    Z volumes, which have no line task, stay triggered. ``ttl_line`` and ``camera_sync`` apply only to
    free-run line tasks.
    """

    axis: Literal["x", "y", "z"] = "z"
    generator: str = Field(description="Signal generator that divides the scan axis's encoder edges")
    recorder: str = Field(description="Position recorder that latches the encoder position of each exposure")
    lead_in_edges: int = Field(
        default=4, ge=2, description="Fewest encoder edges between the pass start and the first cycle"
    )
    rearm_margin_s: float = Field(default=0.001, ge=0, description="Idle time each cycle needs before the next trigger")
    speed_tolerance: float = Field(
        default=0.05, ge=0, lt=1, description="Fraction by which the axis may run faster than the planned speed"
    )
    mode: Literal["triggered", "free_run"] = Field(
        default="triggered",
        description="triggered: encoder edges trigger every camera frame; free_run: cameras free-run and "
        "encoder-derived stage TTLs mark plane boundaries",
    )
    ttl_line: str | None = Field(
        default=None,
        description="Recorder DI line carrying the divided-encoder stage TTL in free-run mode; "
        "None records encoder-derived (virtual) TTLs only",
    )
    camera_sync: Literal["independent", "camera_1_leads"] = Field(
        default="independent",
        description="Free-run camera timing: each camera on its own timer, or camera 1's exposure output "
        "triggering the others",
    )
    stop_on_frame_drop: bool = Field(
        default=False, description="Free-run only: fail the pass at the first dropped frame instead of recording it"
    )


class HardwareTopology(RigConfig, frozen=True):
    """The hardware blueprint: a rig (``devices`` + ``nodes``, inherited) plus the microscope wiring
    (stage axes, optical assemblies, and routing). Immutable — loaded once, never edited at runtime."""

    stage: StageAxes
    detection: dict[str, DetectionAssembly]
    illumination: dict[str, IlluminationAssembly]
    optical_routing: OpticalRouting = Field(default_factory=lambda: OpticalRouting({}))
    continuous_scan: ContinuousScan | None = None

    @property
    def device_uids(self) -> set[str]:
        node_devices = {did for node in self.nodes.values() for did in node.devices}
        return node_devices | set(self.devices.keys())

    @property
    def device_configs(self) -> dict[str, DeviceConfig]:
        configs = dict(self.devices)
        for node in self.nodes.values():
            configs.update(node.devices)
        return configs

    @property
    def filter_wheels(self) -> set[str]:
        fws: set[str] = set()
        for path in self.detection.values():
            fws.update(path.filter_wheels)
        return fws

    def check_discrete_axis_positions(self, positions: DiscreteAxisPositions, *, loc: ViolationLoc) -> list[Violation]:
        """Check device references and requested labels without importing device classes."""
        violations = []
        for device_uid, position in positions.items():
            device = self.device_configs.get(device_uid)
            if device is None:
                violations.append(
                    Violation(
                        code="discrete_axis.device_missing",
                        msg=f"Device '{device_uid}' is not configured.",
                        loc=(*loc, device_uid),
                    )
                )
                continue

            slots = device.init.get("slots")
            if not isinstance(slots, Mapping):
                violations.append(
                    Violation(
                        code="discrete_axis.positions_missing",
                        msg=f"Device '{device_uid}' does not declare discrete-axis positions.",
                        loc=(*loc, device_uid),
                    )
                )
                continue

            configured: set[str] = set()
            for slot in slots.values():
                if isinstance(slot, str):
                    configured.add(slot)
                elif isinstance(slot, Mapping) and isinstance(label := slot.get("label"), str):
                    configured.add(label)

            if position not in configured:
                violations.append(
                    Violation(
                        code="discrete_axis.position_missing",
                        msg=(
                            f"Position '{position}' is not configured for device '{device_uid}' "
                            f"(available: {sorted(configured)})."
                        ),
                        loc=(*loc, device_uid),
                    )
                )
        return violations

    def semantic_violations(self, *, loc: ViolationLoc = ("hal",)) -> list[Violation]:
        """Return all statically knowable relationships that conflict within the HAL config."""
        return [
            *self._stage_violations(loc),
            *self._assembly_violations(loc),
            *self._optical_routing_violations(loc),
            *self._continuous_scan_violations(loc),
        ]

    def _continuous_scan_violations(self, loc: ViolationLoc) -> list[Violation]:
        if (scan := self.continuous_scan) is None:
            return []
        devices = self.device_uids
        violations = [
            Violation(
                code="hal.continuous_scan.device_missing",
                msg=f"Continuous scan {role} '{uid}' is not a configured device.",
                loc=(*loc, "continuous_scan", role),
            )
            for role, uid in (("generator", scan.generator), ("recorder", scan.recorder))
            if uid not in devices
        ]
        if scan.mode == "free_run" and scan.camera_sync == "camera_1_leads":
            # An input-triggered generator cannot play a rest cycle after the pass, so the laser gate lines would
            # stay at their held-high level with only the lasers' software disable between them and emission.
            # Allow this once the rest levels can be written with a static output task.
            violations.append(
                Violation(
                    code="hal.continuous_scan.camera_sync",
                    msg="camera_1_leads is not available yet: after the pass the laser gate lines cannot be "
                    "returned to rest.",
                    loc=(*loc, "continuous_scan", "camera_sync"),
                )
            )
        return violations

    def _stage_violations(self, loc: ViolationLoc) -> list[Violation]:
        devices = self.device_uids
        violations = []

        # Explicit mapping ensures type-safety and allows safe IDE refactoring
        stage_axes = {"x": self.stage.x, "y": self.stage.y, "z": self.stage.z}

        for axis_name, axis_device in stage_axes.items():
            if axis_device not in devices:
                violations.append(
                    Violation(
                        code="hal.stage.device_missing",
                        msg=f"Stage axis '{axis_name}' references missing device '{axis_device}'.",
                        loc=(*loc, "stage", axis_name),
                    )
                )

        return violations

    def _assembly_violations(self, loc: ViolationLoc) -> list[Violation]:
        devices = self.device_uids
        violations = []

        for assembly_id, assembly in self.detection.items():
            if assembly_id not in devices:
                violations.append(
                    Violation(
                        code="hal.detection.device_missing",
                        msg=f"Detection assembly '{assembly_id}' has no matching device.",
                        loc=(*loc, "detection", assembly_id),
                    )
                )
            for index, fw in enumerate(assembly.filter_wheels):
                if fw not in devices:
                    violations.append(
                        Violation(
                            code="hal.detection.filter_wheel_missing",
                            msg=f"Filter wheel '{fw}' is not configured.",
                            loc=(*loc, "detection", assembly_id, "filter_wheels", index),
                        )
                    )
            for index, aux in enumerate(assembly.aux_devices):
                if aux not in devices:
                    violations.append(
                        Violation(
                            code="hal.detection.aux_device_missing",
                            msg=f"Auxiliary device '{aux}' is not configured.",
                            loc=(*loc, "detection", assembly_id, "aux_devices", index),
                        )
                    )

        for assembly_id, assembly in self.illumination.items():
            if assembly_id not in devices:
                violations.append(
                    Violation(
                        code="hal.illumination.device_missing",
                        msg=f"Illumination assembly '{assembly_id}' has no matching device.",
                        loc=(*loc, "illumination", assembly_id),
                    )
                )
            for index, aux in enumerate(assembly.aux_devices):
                if aux not in devices:
                    violations.append(
                        Violation(
                            code="hal.illumination.aux_device_missing",
                            msg=f"Auxiliary device '{aux}' is not configured.",
                            loc=(*loc, "illumination", assembly_id, "aux_devices", index),
                        )
                    )

        return violations

    def _optical_routing_violations(self, loc: ViolationLoc) -> list[Violation]:
        assembly_violations, referenced_dimensions = self._assembly_routing_violations(loc)
        topology_violations, selector_owners = self._routing_topology_violations(loc, referenced_dimensions)
        return [
            *assembly_violations,
            *topology_violations,
            *self._selector_ownership_violations(loc, selector_owners),
        ]

    def _assembly_routing_violations(self, loc: ViolationLoc) -> tuple[list[Violation], set[str]]:
        violations = []
        referenced_dimensions: set[str] = set()
        assembly_groups = (("detection", self.detection), ("illumination", self.illumination))
        for assembly_type, assemblies in assembly_groups:
            for assembly_id, assembly in assemblies.items():
                for dimension in assembly.routing:
                    if dimension not in self.optical_routing.root:
                        violations.append(
                            Violation(
                                code="hal.optical_routing.participation.dimension_missing",
                                msg=f"Routing dimension '{dimension}' is not configured.",
                                loc=(*loc, assembly_type, assembly_id, "routing", dimension),
                            )
                        )
                        continue
                    referenced_dimensions.add(dimension)
        return violations, referenced_dimensions

    def _routing_topology_violations(
        self,
        loc: ViolationLoc,
        referenced_dimensions: set[str],
    ) -> tuple[list[Violation], RoutingSelectorOwners]:
        violations = []
        selector_owners: RoutingSelectorOwners = {}
        for dimension, definition in self.optical_routing.root.items():
            routes = definition.routes
            if dimension not in referenced_dimensions:
                violations.append(
                    Violation(
                        code="hal.optical_routing.dimension_unused",
                        msg=f"Routing dimension '{dimension}' is not used by any optical assembly.",
                        loc=(*loc, "optical_routing", dimension),
                    )
                )

            first_route, first_positions = next(iter(routes.items()))
            expected_selectors = first_positions.selectors.keys()
            routes_loc = (*loc, "optical_routing", dimension, "routes")
            for route, positions in routes.items():
                if route != first_route:
                    violations.extend(
                        assignment_violations(
                            expected=expected_selectors,
                            assigned=positions.selectors,
                            loc=(*routes_loc, route, "selectors"),
                            code="hal.optical_routing.route.selector",
                            label="selector",
                        )
                    )
                violations.extend(
                    self.check_discrete_axis_positions(
                        positions.selectors,
                        loc=(*routes_loc, route, "selectors"),
                    )
                )
                for selector_uid in positions.selectors:
                    selector_owners.setdefault(selector_uid, {}).setdefault(dimension, route)
        return violations, selector_owners

    def _selector_ownership_violations(
        self,
        loc: ViolationLoc,
        selector_owners: RoutingSelectorOwners,
    ) -> list[Violation]:
        violations = []
        for selector_uid, owners in selector_owners.items():
            first_dimension = next(iter(owners))
            for dimension, route in list(owners.items())[1:]:
                routes_loc = (*loc, "optical_routing", dimension, "routes")
                violations.append(
                    Violation(
                        code="hal.optical_routing.selector_shared",
                        msg=(
                            f"Selector '{selector_uid}' is also used by routing dimension "
                            f"'{first_dimension}'; selectors may belong to only one dimension."
                        ),
                        loc=(*routes_loc, route, "selectors", selector_uid),
                    )
                )
            if selector_uid in self.filter_wheels:
                for dimension, route in owners.items():
                    routes_loc = (*loc, "optical_routing", dimension, "routes")
                    violations.append(
                        Violation(
                            code="hal.optical_routing.selector_is_filter_wheel",
                            msg=f"Selector '{selector_uid}' is already assigned as a filter wheel.",
                            loc=(*routes_loc, route, "selectors", selector_uid),
                        )
                    )
        return violations
