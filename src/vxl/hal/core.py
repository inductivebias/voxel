"""Microscope hardware runtime and typed device inventory."""

import asyncio
import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter

from rigup import BuildConfig, DeviceConfig, DeviceHandle, DeviceInterface, NodeConfig, Rig, RigConfig
from vxl.devices.axes import ContinuousAxisHandle
from vxl.devices.axes.discrete.base import DiscreteAxisState
from vxl.devices.axes.discrete.handle import DiscreteAxisHandle
from vxl.devices.camera import CameraHandle
from vxl.devices.daq.clocked import SignalGeneratorHandle
from vxl.devices.daq.recording import PositionRecorderHandle

from .errors import HALError, HALStartupError, Violation, ViolationLoc
from .topology import HardwareTopology, OpticalRouteDefinition

logger = logging.getLogger(__name__)

_CAMERA_GEOMETRY_PROPERTIES = ("pixel_size_um", "sensor_size_px")
_SELECTOR_LABELS = TypeAdapter(dict[int, str | None])


@dataclass(frozen=True)
class Stage:
    x: ContinuousAxisHandle
    y: ContinuousAxisHandle
    z: ContinuousAxisHandle

    @property
    def scanning_axis(self) -> ContinuousAxisHandle:
        return self.z


@dataclass(frozen=True)
class RouteDimension:
    """Observe and select hardware routes; rule evaluation and acquisition belong to Instrument."""

    uid: str
    selectors: Mapping[str, DiscreteAxisHandle]
    _definitions: Mapping[str, OpticalRouteDefinition]

    async def select(self, route: str) -> None:
        """Select and verify a route, awaiting every selector and reporting all ordinary failures."""
        definition = self._definitions.get(route)
        if definition is None:
            raise HALError(f"No optical route '{self.uid}.{route}'")
        # Resolve every handle before issuing any movement.
        selections = [(uid, self.selectors[uid], position) for uid, position in definition.selectors.items()]

        async def select_and_verify(handle: DiscreteAxisHandle, position: str) -> None:
            await handle.select(position, wait=True)
            actual = await self._read_position(handle)
            if actual != position:
                raise HALError(f"Selector did not settle at {position!r}; settled label is {actual!r}")

        results = await asyncio.gather(
            *(select_and_verify(handle, position) for _, handle, position in selections),
            return_exceptions=True,
        )
        errors: list[Exception] = []
        for (uid, _, _), result in zip(selections, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                result.add_note(f"Routing dimension '{self.uid}', selector '{uid}'")
                errors.append(result)
        if errors:
            raise ExceptionGroup(f"Routing selection failed for '{self.uid}'", errors)

    async def current_route(self) -> str | None:
        """Read selectors now; return a route only when stationary and uniquely matched.

        Moving or unlabeled selectors and ambiguous/unmatched positions return
        ``None``. Read failures propagate instead of using stale cached values.
        """
        labels = await asyncio.gather(*(self._read_position(handle) for handle in self.selectors.values()))
        if any(label is None for label in labels):
            return None
        positions = dict(zip(self.selectors, labels, strict=True))
        matches = [
            name
            for name, route in self._definitions.items()
            if all(positions[uid] == position for uid, position in route.selectors.items())
        ]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    async def _read_position(handle: DiscreteAxisHandle) -> str | None:
        """Resolve a stationary feedback position to its configured label."""
        props = await handle.props.get("state", "labels")
        state = DiscreteAxisState.model_validate(props["state"].unwrap().value)
        labels = _SELECTOR_LABELS.validate_python(props["labels"].unwrap().value)
        return labels.get(state.position) if not state.is_moving and state.position is not None else None


def _simulated_axis_fallback(
    init: Mapping[str, Any],
    *,
    scan_edge_spacing: float | None,
    scan_max_speed: float | None = None,
) -> BuildConfig:
    """Build a ``SimulatedContinuousAxis`` fallback config from axis init kwargs."""
    speed = float(init.get("speed") or 5000.0)
    return BuildConfig(
        target="vxl.devices.axes.simulated.SimulatedContinuousAxis",
        init={
            "units": str(init.get("units", "um")),
            "lower_limit": -100_000.0,
            "upper_limit": 200_000.0,
            "speed": speed,
            "acceleration": float(init.get("acceleration") or 100000.0),
            "scan_edge_spacing": scan_edge_spacing,
            "scan_acceleration": float(init.get("scan_acceleration") or 20000.0),
            "scan_max_speed": scan_max_speed if scan_max_speed is not None else max(speed, 5000.0),
        },
    )


def _default_device_fallback(cfg: DeviceConfig) -> BuildConfig | None:
    """Synthesize a simulated fallback ``BuildConfig`` for known hardware drivers when offline."""
    if cfg.fallback is not None:
        return cfg.fallback
    init = cfg.init
    match cfg.target:
        case "vxl_drivers.axes.zaber.ZaberHub" | "vxl_drivers.axes.newport_xps.NewportXpsHub":
            return BuildConfig(target="rigup.Device", init={})
        case "vxl_drivers.axes.zaber.ZaberLinearAxis":
            scan_edge_spacing = (
                float(init["scan_scale_period"]) / int(init["scan_interpolation"])
                if "scan_scale_period" in init and "scan_interpolation" in init
                else None
            )
            return _simulated_axis_fallback(init, scan_edge_spacing=scan_edge_spacing)
        case "vxl_drivers.axes.newport_xps.NewportXpsAxis":
            raw_spacing = init.get("scan_edge_spacing")
            raw_max_speed = init.get("scan_max_speed")
            return _simulated_axis_fallback(
                init,
                scan_edge_spacing=float(raw_spacing) if raw_spacing is not None else None,
                scan_max_speed=float(raw_max_speed) if raw_max_speed else None,
            )
        case "vxl_drivers.axes.fw212c.FW212C" if "slots" in init:
            return BuildConfig(
                target="vxl.devices.axes.simulated.SimulatedDiscreteAxis",
                init={"slots": init["slots"]},
            )
        case (
            "vxl_drivers.lasers.luxx.LuxxSource"
            | "vxl_drivers.lasers.obis.ObisSource"
            | "vxl_drivers.lasers.obis.source.ObisSource"
        ):
            wavelength = float(init.get("wavelength_nm") or init.get("wavelength") or 488.0)
            return BuildConfig(
                target="vxl.devices.laser.simulated.SimulatedLaserSource",
                init={
                    "wavelength": wavelength,
                    "max_power_mw": 200.0,
                    "power_setpoint_mw": 20.0,
                    "modulation_modes": ["software", "digital"],
                },
            )
        case "vxl.devices.daq.hub_ni.NiDaqmx":
            return BuildConfig(
                target="vxl.devices.daq.SimulatedDaqmx",
                init={"device_name": str(init.get("device_name", "SimDev"))},
            )
        case "vxl.devices.daq.clocked.ni.NiSignalGenerator" if "hub" in init and "ports" in init:
            trigger = init.get("trigger")
            edge_source = trigger.get("edge_source") if isinstance(trigger, Mapping) else None
            edge_filter_us = float(trigger.get("edge_filter_us", 0.0)) if isinstance(trigger, Mapping) else 0.0
            return BuildConfig(
                target="vxl.devices.daq.SimulatedSignalGenerator",
                init={
                    "hub": init["hub"],
                    "ports": init["ports"],
                    "edge_source": edge_source,
                    "edge_filter_us": edge_filter_us,
                },
            )
        case "vxl.devices.daq.recording.ni.NiPositionRecorder" if "markers" in init:
            return BuildConfig(
                target="vxl.devices.daq.recording.simulated.SimulatedPositionRecorder",
                init={
                    "markers": init["markers"],
                    "encoder_a": init.get("encoder_a", "pfi1"),
                    "filter_us": float(init.get("filter_us", 0.0)),
                },
            )
        case target if target.startswith("vxl_drivers.cameras."):
            return BuildConfig(
                target="vxl.devices.camera.simulated.SimulatedCamera",
                init={
                    "start_delay_s": 0.0,
                    "stop_delay_s": 0.0,
                    "frame_source": {
                        "pattern": "gradient_x",
                        "sensor_size_px": {"x": 3200, "y": 3200},
                        "pixel_size_um": {"x": 6.5, "y": 6.5},
                    },
                },
            )
        case _:
            return None


def _with_simulated_fallbacks(topology: HardwareTopology) -> RigConfig:
    """Attach default simulated fallbacks to hardware device configs so offline components degrade gracefully."""

    def _enrich(devices: Mapping[str, DeviceConfig]) -> dict[str, DeviceConfig]:
        return {
            uid: cfg.model_copy(update={"fallback": fb}) if (fb := _default_device_fallback(cfg)) is not None else cfg
            for uid, cfg in devices.items()
        }

    return RigConfig(
        devices=_enrich(topology.devices),
        nodes={
            node_id: NodeConfig(kind=node.kind, address=node.address, devices=_enrich(node.devices))
            for node_id, node in topology.nodes.items()
        },
    )


class HAL:
    """Runtime hardware abstraction: opens the rig and exposes typed device handles."""

    def __init__(self, topology: HardwareTopology, name: str = "VoxelHAL") -> None:
        self._topology = topology
        self._rig = Rig(_with_simulated_fallbacks(topology), name)

        self.cameras: dict[str, CameraHandle] = {}
        self.lasers: dict[str, DeviceHandle] = {}
        self.continuous_axes: dict[str, ContinuousAxisHandle] = {}
        self.discrete_axes: dict[str, DiscreteAxisHandle] = {}
        self.fws: dict[str, DiscreteAxisHandle] = {}
        self.routing: dict[str, RouteDimension] = {}
        self.signal_generators: dict[str, SignalGeneratorHandle] = {}
        self.recorders: dict[str, PositionRecorderHandle] = {}
        self._device_interfaces: dict[str, DeviceInterface] = {}
        self._stage: Stage | None = None

    @property
    def topology(self) -> HardwareTopology:
        return self._topology

    def update_topology(self, topology: HardwareTopology) -> None:
        """Adopt a validated topology update (e.g. detection tube-lens / O3 selection)."""
        self._topology = topology

    @property
    def rig(self) -> Rig:
        return self._rig

    @property
    def devices(self) -> dict[str, DeviceHandle]:
        return self.rig.devices

    @property
    def device_interfaces(self) -> Mapping[str, DeviceInterface]:
        """Interfaces retained from the successful startup inspection."""
        return dict(self._device_interfaces)

    @property
    def stage(self) -> Stage:
        if self._stage is None:
            raise RuntimeError("HAL is not open — stage is unavailable")
        return self._stage

    async def open(self) -> None:
        violations: list[Violation] = []
        try:
            await self._rig.open()
            violations.extend(self._build_violations())
            interface_violations, interface_unavailable = await self._inspect_and_classify_devices()
            violations.extend(interface_violations)
            unavailable = set(self.rig.build_errors) | interface_unavailable
            violations.extend(self._compatibility_violations(unavailable))
            property_violations = await asyncio.gather(
                self._camera_geometry_violations(),
                self._stage_limit_violations(),
                self._signal_port_violations(),
            )
            for group in property_violations:
                violations.extend(group)
            if not violations:
                self._resolve_stage()
                self._resolve_routing()
        except BaseException:
            await self.close()
            raise
        if violations:
            await self.close()
            raise HALStartupError(violations)

    async def close(self) -> None:
        preview_results = await asyncio.gather(
            *(camera.close_preview_updates() for camera in self.cameras.values()), return_exceptions=True
        )
        await self._rig.close()
        self._stage = None
        self.routing.clear()
        self._device_interfaces = {}
        self.cameras.clear()
        self.lasers.clear()
        self.continuous_axes.clear()
        self.discrete_axes.clear()
        self.fws.clear()
        self.signal_generators.clear()
        self.recorders.clear()
        if errors := [result for result in preview_results if isinstance(result, Exception)]:
            raise ExceptionGroup("Camera subscription shutdown failed", errors)

    def _build_violations(self) -> list[Violation]:
        return [
            Violation(
                code=f"build.{error.error_type}",
                msg=f"Device '{uid}' failed to build: {error.message}",
                loc=("hal", "devices", uid),
            )
            for uid, error in self.rig.build_errors.items()
        ]

    async def _inspect_and_classify_devices(self) -> tuple[list[Violation], set[str]]:
        """Inspect and classify every built device, collecting independent interface failures."""
        devices = list(self.rig.devices.items())
        interfaces = await asyncio.gather(
            *(handle.interface() for _, handle in devices),
            return_exceptions=True,
        )
        violations = []
        unavailable = set()
        for (uid, handle), interface in zip(devices, interfaces, strict=True):
            if isinstance(interface, BaseException):
                if not isinstance(interface, Exception):
                    raise interface
                unavailable.add(uid)
                violations.append(
                    Violation(
                        code="hal.device.interface",
                        msg=f"Unable to inspect device '{uid}': {interface}",
                        loc=("hal", "devices", uid),
                    )
                )
                continue

            self._device_interfaces[uid] = interface

            match interface.type:
                case "camera":
                    self.cameras[uid] = CameraHandle.wrap(handle)
                case "signal_generator":
                    self.signal_generators[uid] = SignalGeneratorHandle.wrap(handle)
                case "position_recorder":
                    self.recorders[uid] = PositionRecorderHandle.wrap(handle)
                case "laser":
                    self.lasers[uid] = handle
                case "continuous_axis":
                    self.continuous_axes[uid] = ContinuousAxisHandle.wrap(handle)
                case "discrete_axis":
                    self.discrete_axes[uid] = DiscreteAxisHandle.wrap(handle)
                case _:
                    logger.debug("Uncategorized device '%s' of type '%s'", uid, interface.type)

        self.fws.update(
            (uid, self.discrete_axes[uid]) for uid in self._topology.filter_wheels if uid in self.discrete_axes
        )
        return violations, unavailable

    async def _camera_geometry_violations(self) -> list[Violation]:
        """Read the camera geometry required at startup, collecting transport and property failures."""
        cameras = list(self.cameras.items())
        results = await asyncio.gather(
            *(camera.props.get(*_CAMERA_GEOMETRY_PROPERTIES) for _, camera in cameras),
            return_exceptions=True,
        )
        violations = []
        for (uid, _), result in zip(cameras, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                violations.append(
                    Violation(
                        code="hal.camera.geometry",
                        msg=f"Unable to read camera geometry for '{uid}': {result}",
                        loc=("hal", "devices", uid),
                    )
                )
                continue

            for property_name in _CAMERA_GEOMETRY_PROPERTIES:
                if property_name not in result:
                    violations.append(
                        Violation(
                            code="hal.camera.geometry",
                            msg=f"Camera '{uid}' did not return required property '{property_name}'.",
                            loc=("hal", "devices", uid, property_name),
                        )
                    )
                    continue
                property_result = result[property_name]
                if property_result.is_ok:
                    continue
                try:
                    property_result.unwrap()
                except RuntimeError as exc:
                    violations.append(
                        Violation(
                            code="hal.camera.geometry",
                            msg=f"Unable to read required camera property '{property_name}' for '{uid}': {exc}",
                            loc=("hal", "devices", uid, property_name),
                        )
                    )
        return violations

    async def _stage_limit_violations(self) -> list[Violation]:
        """Read and validate assigned stage bounds without depending on instrument state."""
        stage = self._topology.stage
        requests = []
        for axis, uid in (("x", stage.x), ("y", stage.y), ("z", stage.z)):
            # Build, interface, and role validation already report unavailable/incorrect axes.
            if (handle := self.continuous_axes.get(uid)) is not None:
                requests.extend(((axis, "lower", handle.get_lower_limit()), (axis, "upper", handle.get_upper_limit())))
        results = await asyncio.gather(*(request for _, _, request in requests), return_exceptions=True)
        limits: dict[str, dict[str, float]] = {}
        violations = []
        for (axis, bound, _), result in zip(requests, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                violations.append(
                    Violation(
                        code="hal.stage.limit_unavailable",
                        msg=f"Unable to read the {axis}-axis {bound} limit: {result}",
                        loc=("hal", "stage", axis, bound),
                    )
                )
            else:
                limits.setdefault(axis, {})[bound] = result

        for axis, bounds in limits.items():
            if "lower" not in bounds or "upper" not in bounds:
                continue
            lower, upper = bounds["lower"], bounds["upper"]
            if lower > upper:
                violations.append(
                    Violation(
                        code="hal.stage.limits_invalid",
                        msg=f"The {axis}-axis lower limit ({lower}) exceeds its upper limit ({upper}).",
                        loc=("hal", "stage", axis),
                    )
                )
        return violations

    async def _signal_port_violations(self) -> list[Violation]:
        """Discover every signal generator's ports into its shared property cache."""
        uids = sorted(self.signal_generators)
        results = await asyncio.gather(
            *(self.signal_generators[uid].get_ports() for uid in uids),
            return_exceptions=True,
        )
        violations = []
        for uid, result in zip(uids, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                violations.append(
                    Violation(
                        code="hal.signal_generator.ports",
                        msg=f"Unable to read ports for signal generator '{uid}': {result}",
                        loc=("hal", "devices", uid, "ports"),
                    )
                )
        return violations

    def _compatibility_violations(self, unavailable: set[str]) -> list[Violation]:
        """Return all role and topology conflicts detectable from the built device inventory."""
        return [
            *self._camera_path_violations(unavailable),
            *self._laser_path_violations(unavailable),
            *self._stage_violations(unavailable),
            *self._filter_wheel_violations(unavailable),
            *self._routing_selector_violations(unavailable),
            *self._aux_reserved_violations(),
        ]

    def _resolve_stage(self) -> None:
        """Publish composite runtime handles after every startup check succeeds."""
        self._stage = Stage(
            x=self.continuous_axes[self._topology.stage.x],
            y=self.continuous_axes[self._topology.stage.y],
            z=self.continuous_axes[self._topology.stage.z],
        )

    def _resolve_routing(self) -> None:
        self.routing = {
            uid: RouteDimension(
                uid=uid,
                selectors={
                    selector: self.discrete_axes[selector]
                    for route in definition.routes.values()
                    for selector in route.selectors
                },
                _definitions=definition.routes,
            )
            for uid, definition in self._topology.optical_routing.root.items()
        }

    def _camera_path_violations(self, unavailable: set[str]) -> list[Violation]:
        violations = []
        camera_ids = set(self.cameras.keys())
        detection_ids = set(self._topology.detection.keys())
        if missing := camera_ids - detection_ids:
            violations.append(
                Violation(
                    code="hal.camera.missing_detection_path",
                    msg=f"Cameras without detection paths: {missing}",
                    loc=("hal", "detection"),
                )
            )
        if invalid := detection_ids - camera_ids - unavailable:
            violations.append(
                Violation(
                    code="hal.detection.not_camera",
                    msg=f"Detection paths referencing non-camera devices: {invalid}",
                    loc=("hal", "detection"),
                )
            )
        return violations

    def _laser_path_violations(self, unavailable: set[str]) -> list[Violation]:
        violations = []
        laser_ids = set(self.lasers.keys())
        illumination_ids = set(self._topology.illumination.keys())
        if missing := laser_ids - illumination_ids:
            violations.append(
                Violation(
                    code="hal.laser.missing_illumination_path",
                    msg=f"Lasers without illumination paths: {missing}",
                    loc=("hal", "illumination"),
                )
            )
        if invalid := illumination_ids - laser_ids - unavailable:
            violations.append(
                Violation(
                    code="hal.illumination.not_laser",
                    msg=f"Illumination paths referencing non-laser devices: {invalid}",
                    loc=("hal", "illumination"),
                )
            )
        return violations

    def _stage_violations(self, unavailable: set[str]) -> list[Violation]:
        stage_cfg = self._topology.stage
        if invalid := {stage_cfg.x, stage_cfg.y, stage_cfg.z} - set(self.continuous_axes.keys()) - unavailable:
            return [
                Violation(
                    code="hal.stage.not_continuous_axis",
                    msg=f"Stage axes are not continuous_axis devices: {invalid}",
                    loc=("hal", "stage"),
                )
            ]
        return []

    def _filter_wheel_violations(self, unavailable: set[str]) -> list[Violation]:
        return self._discrete_axis_role_violations(
            self._topology.filter_wheels,
            unavailable,
            code="hal.filter_wheel.not_discrete_axis",
            label="Filter wheels",
            loc=("hal", "detection"),
        )

    def _routing_selector_violations(self, unavailable: set[str]) -> list[Violation]:
        selectors = {
            selector_uid
            for definition in self._topology.optical_routing.root.values()
            for route in definition.routes.values()
            for selector_uid in route.selectors
        }
        return self._discrete_axis_role_violations(
            selectors,
            unavailable,
            code="hal.optical_routing.selector.not_discrete_axis",
            label="Optical-routing selectors",
            loc=("hal", "optical_routing"),
        )

    def _discrete_axis_role_violations(
        self,
        configured: Collection[str],
        unavailable: set[str],
        *,
        code: str,
        label: str,
        loc: ViolationLoc,
    ) -> list[Violation]:
        if invalid := set(configured) - self.discrete_axes.keys() - unavailable:
            return [
                Violation(
                    code=code,
                    msg=f"{label} are not discrete_axis devices: {invalid}",
                    loc=loc,
                )
            ]
        return []

    def _aux_reserved_violations(self) -> list[Violation]:
        # Centralized check for all aux devices across all paths
        reserved = (
            set(self.cameras.keys())
            | set(self.lasers.keys())
            | set(self._topology.filter_wheels)
            | {self._topology.stage.x, self._topology.stage.y, self._topology.stage.z}
            | set(self.signal_generators.keys())
        )

        violations = []
        path_groups = [("detection", self._topology.detection), ("illumination", self._topology.illumination)]
        for path_type, paths in path_groups:
            for path_id, path in paths.items():
                for aux in path.aux_devices:
                    if aux in reserved:
                        violations.append(
                            Violation(
                                code="hal.aux.reserved",
                                msg=f"Aux device '{aux}' in {path_type} path '{path_id}' is a reserved type.",
                                loc=("hal", path_type, path_id, "aux_devices"),
                            )
                        )
        return violations
