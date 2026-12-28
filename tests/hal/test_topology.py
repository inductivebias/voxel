import pytest
from pydantic import ValidationError
from vxlib.vector import Vec3D

from rigup import DeviceConfig
from vxl.hal.topology import (
    AcquisitionGeometry,
    ContinuousScan,
    DetectionAssembly,
    HardwareTopology,
    IlluminationAssembly,
    OpticalRouting,
    StageAxes,
)


def _hal_config(
    *,
    optical_routing: object | None = None,
    illumination_routing: set[str] | None = None,
) -> HardwareTopology:
    devices = {
        uid: DeviceConfig(target="builtins.object")
        for uid in ("camera", "laser", "transmitted", "x_axis", "y_axis", "z_axis")
    }
    devices["selector"] = DeviceConfig(
        target="vxl.devices.axes.simulated.SimulatedDiscreteAxis",
        init={"slots": {0: "left", 1: "right"}},
    )
    devices["ni_selector"] = DeviceConfig(
        target="vxl.devices.axes.discrete.ni.NiDiscreteAxis",
        init={"slots": {0: {"pin": "ao0", "label": "sample"}}},
    )
    devices["route_selector"] = DeviceConfig(
        target="vxl.devices.axes.simulated.SimulatedDiscreteAxis",
        init={"slots": {0: "left", 1: "right"}},
    )
    payload = {
        "devices": devices,
        "stage": StageAxes(x="x_axis", y="y_axis", z="z_axis"),
        "detection": {
            "camera": DetectionAssembly(
                filter_wheels=["selector"],
                magnification=1,
                rotation_deg=0,
            )
        },
        "illumination": {
            "laser": IlluminationAssembly(routing=illumination_routing or set()),
            "transmitted": IlluminationAssembly(),
        },
    }
    if optical_routing is not None:
        payload["optical_routing"] = optical_routing
    return HardwareTopology.model_validate(payload)


def test_topology_rejects_unknown_fields() -> None:
    topology = _hal_config()
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        HardwareTopology.model_validate({**topology.model_dump(), "stgae": topology.stage})


def test_stage_axis_labels_default_to_the_logical_letters() -> None:
    stage = _hal_config().stage

    assert stage.labels == {}
    assert [stage.label(axis) for axis in ("x", "y", "z")] == ["X", "Y", "Z"]


def test_stage_axis_labels_replace_logical_letters_and_round_trip() -> None:
    topology = _hal_config()
    payload = topology.model_dump()
    payload["stage"]["labels"] = {"x": "Z", "z": " X "}

    labeled = HardwareTopology.model_validate(payload)

    assert [labeled.stage.label(axis) for axis in ("x", "y", "z")] == ["Z", "Y", "X"], "labels are stripped"
    assert HardwareTopology.model_validate(labeled.model_dump()) == labeled


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ({"w": "W"}, "Input should be 'x', 'y' or 'z'"),
        ({"z": "  "}, "at least 1 character"),
        ({"z": "Scan1"}, "at most 4 characters"),
        ({"z": "X"}, "stage axes 'x' and 'z' would both be labeled 'X'"),
        ({"x": "Pan", "y": "pan"}, "stage axes 'x' and 'y' would both be labeled 'pan'"),
    ],
)
def test_stage_axis_labels_reject_unknown_axes_and_ambiguous_names(labels: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        StageAxes.model_validate({"x": "x_axis", "y": "y_axis", "z": "z_axis", "labels": labels})


def test_optical_routing_config_uses_named_routes_with_selector_assignments() -> None:
    payload = {
        "excitation_side": {
            "type": "split-x",
            "routes": {
                "lower": {
                    "label": "Left illumination",
                    "selectors": {"excitation_selector": "left", "beam_selector": "sample"},
                },
                "upper": {
                    "label": "Right illumination",
                    "selectors": {"excitation_selector": "right", "beam_selector": "sample"},
                },
            },
        }
    }

    routing = OpticalRouting.model_validate(payload)

    assert routing.model_dump() == payload


def test_optical_routing_dimension_must_define_a_route() -> None:
    message = "at least 1 item"
    with pytest.raises(ValidationError, match=message):
        OpticalRouting.model_validate({"excitation_side": {"type": "select", "routes": {}}})


def test_optical_route_must_define_a_selector() -> None:
    with pytest.raises(ValidationError, match="at least 1 item"):
        OpticalRouting.model_validate({"excitation_side": {"type": "select", "routes": {"left": {"selectors": {}}}}})


def test_empty_optical_routing_config_is_valid() -> None:
    assert OpticalRouting.model_validate({}).root == {}


def test_assembly_routing_is_a_set_of_dimensions() -> None:
    assembly = IlluminationAssembly.model_validate({"routing": ["excitation_side", "excitation_side"]})

    assert assembly.routing == {"excitation_side"}


def test_filter_wheel_lists_reject_duplicates() -> None:
    with pytest.raises(ValidationError, match="filter wheels must be unique"):
        DetectionAssembly(filter_wheels=["selector", "selector"], magnification=1, rotation_deg=0)


def test_discrete_axis_positions_are_checked_against_device_slots() -> None:
    hal = _hal_config()

    assert (
        hal.check_discrete_axis_positions(
            {"selector": "left", "ni_selector": "sample"},
            loc=("positions",),
        )
        == []
    )
    assert [
        (violation.code, violation.loc, violation.msg)
        for violation in hal.check_discrete_axis_positions({"missing": "left"}, loc=("positions",))
    ] == [("discrete_axis.device_missing", ("positions", "missing"), "Device 'missing' is not configured.")]
    assert [
        (violation.code, violation.loc, violation.msg)
        for violation in hal.check_discrete_axis_positions({"selector": "center"}, loc=("positions",))
    ] == [
        (
            "discrete_axis.position_missing",
            ("positions", "selector"),
            "Position 'center' is not configured for device 'selector' (available: ['left', 'right']).",
        )
    ]


def test_optical_routes_validate_their_discrete_axis_positions() -> None:
    routing = {"excitation_side": {"type": "select", "routes": {"left": {"selectors": {"route_selector": "missing"}}}}}

    violations = _hal_config(
        optical_routing=routing,
        illumination_routing={"excitation_side"},
    ).semantic_violations()

    assert [(violation.code, violation.loc) for violation in violations] == [
        (
            "discrete_axis.position_missing",
            ("hal", "optical_routing", "excitation_side", "routes", "left", "selectors", "route_selector"),
        )
    ]


def test_optical_routes_must_use_the_same_selectors() -> None:
    routing = {
        "excitation_side": {
            "type": "select",
            "routes": {
                "left": {"selectors": {"route_selector": "left", "ni_selector": "sample"}},
                "right": {"selectors": {"route_selector": "right"}},
            },
        }
    }
    hal = _hal_config(
        optical_routing=routing,
        illumination_routing={"excitation_side"},
    )

    assert [(violation.code, violation.loc) for violation in hal.semantic_violations()] == [
        (
            "hal.optical_routing.route.selector.missing",
            ("hal", "optical_routing", "excitation_side", "routes", "right", "selectors", "ni_selector"),
        )
    ]


def test_assemblies_must_reference_configured_routing_dimensions_and_routes() -> None:
    routing = {"excitation_side": {"type": "select", "routes": {"left": {"selectors": {"route_selector": "left"}}}}}
    hal = _hal_config(
        optical_routing=routing,
        illumination_routing={"missing_dimension"},
    )

    assert [(violation.code, violation.loc) for violation in hal.semantic_violations()] == [
        (
            "hal.optical_routing.participation.dimension_missing",
            ("hal", "illumination", "laser", "routing", "missing_dimension"),
        ),
        (
            "hal.optical_routing.dimension_unused",
            ("hal", "optical_routing", "excitation_side"),
        ),
    ]


def test_routing_selectors_have_exclusive_ownership() -> None:
    routing = {
        "excitation_side": {"type": "select", "routes": {"left": {"selectors": {"route_selector": "left"}}}},
        "detection_view": {"type": "select", "routes": {"primary": {"selectors": {"route_selector": "right"}}}},
    }
    payload = _hal_config(
        optical_routing=routing,
        illumination_routing={"excitation_side", "detection_view"},
    )

    assert [(violation.code, violation.loc) for violation in payload.semantic_violations()] == [
        (
            "hal.optical_routing.selector_shared",
            ("hal", "optical_routing", "detection_view", "routes", "primary", "selectors", "route_selector"),
        )
    ]


def test_routing_selector_cannot_also_be_a_filter_wheel() -> None:
    routing = {"excitation_side": {"type": "select", "routes": {"left": {"selectors": {"selector": "left"}}}}}
    hal = _hal_config(
        optical_routing=routing,
        illumination_routing={"excitation_side"},
    )

    assert [(violation.code, violation.loc) for violation in hal.semantic_violations()] == [
        (
            "hal.optical_routing.selector_is_filter_wheel",
            ("hal", "optical_routing", "excitation_side", "routes", "left", "selectors", "selector"),
        )
    ]


def test_acquisition_geometry_requires_calibrated_distinct_axes():
    with pytest.raises(ValidationError, match="permutation"):
        AcquisitionGeometry(stage_axes=("x", "x", "z"))
    with pytest.raises(ValidationError, match="finite"):
        AcquisitionGeometry(stage_axes=("z", "y", "x"), offset=Vec3D(z=float("inf"), y=0, x=0))
    geometry = AcquisitionGeometry(stage_axes=("x", "y", "z"), shear_xz=0.5)
    origin = geometry.writer_origin({"x": 37000, "y": 5000, "z": 100})
    assert origin.z == 37000
    assert origin.y == 5000
    assert origin.x + geometry.shear_xz * origin.z == 100


@pytest.mark.parametrize("mode", ["free_run", "triggered"])
def test_continuous_scan_rejects_removed_camera_1_leads_sync_mode(mode: str) -> None:
    with pytest.raises(ValidationError, match="independent"):
        ContinuousScan.model_validate(
            {"generator": "laser", "recorder": "camera", "mode": mode, "camera_sync": "camera_1_leads"}
        )
    scan = ContinuousScan.model_validate(
        {"generator": "laser", "recorder": "camera", "mode": mode, "camera_sync": "independent"}
    )
    assert scan.camera_sync == "independent"


def test_detection_optics_derives_magnification_from_relay_o3_and_tube_lens() -> None:
    base = _hal_config().model_dump(mode="python")
    base["optics"] = {
        "relay_magnification": 0.984,
        "o3": "olympus_20x",
        "objectives": {
            "olympus_20x": {
                "label": "Olympus 20x 1.0NA",
                "focal_length_mm": 9.0,
                "na": 1.0,
                "nominal_magnification": 20.0,
            },
            "nikon_25x": {
                "label": "Nikon 25x 1.1NA",
                "focal_length_mm": 8.0,
                "na": 1.1,
                "nominal_magnification": 25.0,
            },
        },
        "tube_lenses": {
            "mamiya_300": {"label": "Mamiya 300mm f2.8", "focal_length_mm": 300.0},
            "mamiya_200": {"label": "Mamiya 200mm f2.8", "focal_length_mm": 200.0},
            "hasselblad_250": {"label": "Hasselblad 250mm f4 Tele-Tessar", "focal_length_mm": 250.0},
            "nikon_105": {"label": "Nikon 105mm f1.4", "focal_length_mm": 105.0},
        },
    }
    # Omit magnification — HardwareTopology derives it automatically from optics + tube_lens.
    base["detection"]["camera"] = {"filter_wheels": ["selector"], "tube_lens": "mamiya_300", "rotation_deg": 0}
    hal = HardwareTopology.model_validate(base)
    assert hal.semantic_violations() == []
    assert hal.detection["camera"].magnification == pytest.approx(0.984 * 300.0 / 9.0)

    # Swapping O3 recomputes magnification automatically.
    base["optics"]["o3"] = "nikon_25x"
    base["detection"]["camera"]["tube_lens"] = "hasselblad_250"
    hal_nikon = HardwareTopology.model_validate(base)
    assert hal_nikon.detection["camera"].magnification == pytest.approx(0.984 * 250.0 / 8.0)

    # Metadata description carries full lens info.
    assert hal_nikon.optics is not None
    meta = hal_nikon.optics.describe_camera("hasselblad_250")
    assert meta["tube_lens"] == "hasselblad_250"
    assert meta["tube_lens_label"] == "Hasselblad 250mm f4 Tele-Tessar"
    assert meta["o3_label"] == "Nikon 25x 1.1NA"
    assert meta["magnification"] == pytest.approx(0.984 * 250.0 / 8.0)


def test_detection_optics_reports_unknown_or_unconfigured_tube_lens() -> None:
    hal_no_optics = _hal_config()
    bad_no_optics = hal_no_optics.model_copy(
        update={
            "detection": {
                "camera": hal_no_optics.detection["camera"].model_copy(update={"tube_lens": "mamiya_300"}),
            }
        }
    )
    assert [v.code for v in bad_no_optics.semantic_violations()] == ["hal.detection.optics_missing"]

    base = _hal_config().model_dump(mode="python")
    base["optics"] = {
        "relay_magnification": 0.984,
        "o3": "olympus_20x",
        "objectives": {"olympus_20x": {"label": "Olympus 20x", "focal_length_mm": 9.0}},
        "tube_lenses": {"mamiya_300": {"label": "Mamiya 300mm", "focal_length_mm": 300.0}},
    }
    base["detection"]["camera"]["tube_lens"] = "unknown_tl"
    hal_unknown = HardwareTopology.model_validate(base)
    assert [v.code for v in hal_unknown.semantic_violations()] == ["hal.detection.tube_lens_missing"]
