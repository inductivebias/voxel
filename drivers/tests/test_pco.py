import importlib
import sys
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from vxl.devices.camera.base import SensorReadout


class FakeSdk:
    """Stands in for the vendor SDK: each query answers with a dict, or raises the exception it is given."""

    def __init__(self) -> None:
        self.output_format: dict[str, Any] | Exception = {"format": 0}
        self.line_timing: dict[str, Any] | Exception = {"parameter": "on", "line time": 2e-5}

    def get_camera_description(self) -> dict[str, int]:
        return {"max. horizontal resolution standard": 2048, "max. vertical resolution standard": 2048}

    def get_interface_output_format(self, interface: str) -> dict[str, Any]:
        assert interface == "edge"
        if isinstance(self.output_format, Exception):
            raise self.output_format
        return self.output_format

    def get_cmos_line_timing(self) -> dict[str, Any]:
        if isinstance(self.line_timing, Exception):
            raise self.line_timing
        return self.line_timing


@pytest.fixture
def pco_camera(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, FakeSdk]]:
    """A ``PCOCamera`` on a fake ``pco`` package, which the driver imports when it is loaded."""
    sdk = FakeSdk()
    package = ModuleType("pco")
    vars(package).update(Camera=lambda interface: SimpleNamespace(interface=interface, sdk=sdk, close=lambda: None))
    monkeypatch.setitem(sys.modules, "pco", package)
    monkeypatch.delitem(sys.modules, "vxl_drivers.cameras.pco", raising=False)
    driver = importlib.import_module("vxl_drivers.cameras.pco")
    try:
        yield driver.PCOCamera("camera_1"), sdk
    finally:
        # Loaded against the fake package, so it must not outlive it.
        sys.modules.pop("vxl_drivers.cameras.pco", None)


@pytest.mark.parametrize(
    ("output_format", "line_timing", "expected"),
    [
        (
            {"format": 0},
            {"parameter": "on", "line time": 2e-5},
            SensorReadout(sensor_mode="light sheet forward", line_time_s=2e-5),
        ),
        ({"format": 512}, {"parameter": "off", "line time": 2e-5}, SensorReadout(sensor_mode="rolling out")),
        ({"format": 0}, {"parameter": "on", "line time": 0.0}, SensorReadout(sensor_mode="light sheet forward")),
        ({"format": 4096}, {"parameter": "on", "line time": 2e-5}, SensorReadout(line_time_s=2e-5)),
        (ValueError("not supported"), {"line time": 2e-5}, SensorReadout()),
        ({"format": 1024}, ValueError("not supported"), SensorReadout(sensor_mode="rolling down")),
    ],
    ids=[
        "line-timing-on",
        "line-timing-off",
        "zero-line-time",
        "unknown-format-code",
        "format-refused-and-no-on-off-answer",
        "line-timing-refused",
    ],
)
def test_sensor_readout_reports_only_what_the_camera_answers_and_never_raises(
    pco_camera: tuple[Any, FakeSdk],
    output_format: dict[str, Any] | Exception,
    line_timing: dict[str, Any] | Exception,
    expected: SensorReadout,
) -> None:
    camera, sdk = pco_camera
    sdk.output_format = output_format
    sdk.line_timing = line_timing

    assert camera.sensor_readout == expected
