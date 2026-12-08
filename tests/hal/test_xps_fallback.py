import pytest

from rigup import BuildConfig, DeviceConfig
from vxl.devices.axes.continuous.base import ContinuousScanInfo
from vxl.hal.core import HAL, _default_device_fallback
from vxl.hal.topology import HardwareTopology, StageAxes

_HUB = "vxl_drivers.axes.newport_xps.NewportXpsHub"
_AX = "vxl_drivers.axes.newport_xps.NewportXpsAxis"
_SIM = "vxl.devices.axes.simulated.SimulatedContinuousAxis"
_SCAN = {"hub": "h", "group": "G3", "units": "mm", "scan_edge_spacing": 0.004, "scan_max_speed": 25e3}


@pytest.mark.parametrize(
    ("init", "checks"),
    [
        ({"hub": "h", "group": "G1"}, {"units": "um", "speed": 5000.0, "scan_edge_spacing": None}),
        ({"hub": "h", "group": "G1", "speed": 8000.0, "scan_edge_spacing": 1.0}, {"scan_max_speed": 8000.0}),
        (_SCAN, {"units": "mm", "scan_max_speed": 25e3}),
    ],
)
def test_xps_axis_fallback(init: dict[str, object], checks: dict[str, object]) -> None:
    fb = _default_device_fallback(DeviceConfig(target=_AX, init=init))
    assert fb is not None
    assert fb.target == _SIM
    assert {k: fb.init[k] for k in checks} == checks


def test_xps_hub_and_explicit_fallback() -> None:
    assert _default_device_fallback(DeviceConfig(target=_HUB, init={"host": "127.0.0.1"})) == BuildConfig(
        target="rigup.Device", init={}
    )
    exp = BuildConfig(target=_SIM, init={"units": "um", "lower_limit": -500.0, "upper_limit": 500.0})
    assert _default_device_fallback(DeviceConfig(target=_AX, init={"hub": "h", "group": "G1"}, fallback=exp)) == exp


async def test_offline_xps_hal_open() -> None:
    z = {"hub": "h", "group": "G3", "scan_edge_spacing": 0.5, "scan_acceleration": 12e3, "scan_max_speed": 15e3}
    devs = {
        "h": DeviceConfig(target=_HUB, init={"host": "127.0.0.1", "port": 1, "timeout_s": 0.1}),
        "x": DeviceConfig(target=_AX, init={"hub": "h", "group": "G1", "speed": 10e3}),
        "y": DeviceConfig(target=_AX, init={"hub": "h", "group": "G2"}),
        "z": DeviceConfig(target=_AX, init=z),
    }
    hal = HAL(HardwareTopology(devices=devs, stage=StageAxes(x="x", y="y", z="z"), detection={}, illumination={}))
    await hal.open()
    try:
        assert set(hal.continuous_axes) == {"x", "y", "z"}
        assert await hal.stage.x.get_continuous_scan_info() is None
        exp_scan = ContinuousScanInfo(edge_spacing=0.5, acceleration=12e3, max_speed=15e3)
        assert await hal.stage.z.get_continuous_scan_info() == exp_scan
        assert await hal.stage.x.get_speed() == 10e3
    finally:
        await hal.close()
