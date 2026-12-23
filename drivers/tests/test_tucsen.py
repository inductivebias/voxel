"""Hardware-free tests for the Tucsen driver and the hardware-test-platform template."""

import ctypes
import sys
import types
from enum import Enum
from pathlib import Path

import numpy as np
import pytest
from vxl_drivers.cameras.tucsen import TucsenCamera

from rigup import DeviceConfig
from vxl._utils.files import load_and_validate_yaml
from vxl.devices.camera.base import TriggerMode, TriggerPolarity
from vxl.hal.core import HAL
from vxl.instrument import InstrumentConfig

W, H, HEADER = 8, 4, 16
I32 = ctypes.c_int32
TEMPLATE = Path(__file__).parents[2] / "src/vxl/station/templates/builtins/hardware-test-platform.voxel.yaml"


def _struct(name: str, fields: list[tuple[str, type]]) -> type[ctypes.Structure]:
    return type(name, (ctypes.Structure,), {"_fields_": fields})


class FakeTUCam(types.ModuleType):
    """The names TucsenCamera uses from Tucsen's TUCam.py (same enum values) over one in-memory camera."""

    TUCAMRET = Enum("TUCAMRET", {"TUCAMRET_SUCCESS": 0x1, "TUCAMRET_TIMEOUT": 0x80000208})
    TUCAM_IDINFO = Enum("TUCAM_IDINFO", {"TUIDI_CURRENT_WIDTH": 0x0A, "TUIDI_CURRENT_HEIGHT": 0x0B})
    TUCAM_IDPROP = Enum("TUCAM_IDPROP", {"TUIDP_EXPOSURETM": 0x01})
    TUCAM_CAPTURE_MODES = Enum("TUCAM_CAPTURE_MODES", {"TUCCM_SEQUENCE": 0x00, "TUCCM_TRIGGER_STANDARD": 0x01})
    TUCAM_TRIGGER_EXP = Enum("TUCAM_TRIGGER_EXP", {"TUCTE_EXPTM": 0x00, "TUCTE_WIDTH": 0x01})
    TUCAM_TRIGGER_EDGE = Enum("TUCAM_TRIGGER_EDGE", {"TUCTD_RISING": 0x01, "TUCTD_FAILING": 0x00})
    TUFRM_FORMATS = Enum("TUFRM_FORMATS", {"TUFRM_FMT_USUAl": 0x11})
    TUCAM_INIT = _struct("TUCAM_INIT", [("uiCamCount", ctypes.c_uint32), ("pstrConfigPath", ctypes.c_char_p)])
    TUCAM_OPEN = _struct("TUCAM_OPEN", [("uiIdxOpen", ctypes.c_uint32), ("hIdxTUCam", ctypes.c_void_p)])
    TUCAM_VALUE_INFO = _struct(
        "TUCAM_VALUE_INFO",
        [("nID", I32), ("nValue", I32), ("pText", ctypes.c_char_p), ("nTextSize", I32)],
    )
    TUCAM_TRIGGER_ATTR = _struct(
        "TUCAM_TRIGGER_ATTR",
        [(f, I32) for f in ("nTgrMode", "nExpMode", "nEdgeMode", "nDelayTm", "nFrames", "nBufFrames")],
    )
    TUCAM_FRAME = _struct(
        "TUCAM_FRAME",
        [
            ("usHeader", ctypes.c_ushort),
            ("usWidth", ctypes.c_ushort),
            ("usHeight", ctypes.c_ushort),
            ("ucElemBytes", ctypes.c_ubyte),
            ("ucFormatGet", ctypes.c_ubyte),
            ("uiImgSize", ctypes.c_uint),
            ("uiRsdSize", ctypes.c_uint),
            ("pBuffer", ctypes.c_void_p),
        ],
    )

    def __init__(self, cameras: int = 1) -> None:
        super().__init__("TUCam")
        self.cameras, self.calls, self.exposure_ms, self.trigger = cameras, [], 0.0, {}
        self.failing: set[str] = set()
        self.image = np.arange(W * H, dtype=np.uint16).reshape(H, W)
        self.raw = ctypes.create_string_buffer(HEADER + self.image.nbytes)
        ctypes.memmove(ctypes.addressof(self.raw) + HEADER, self.image.ctypes.data, self.image.nbytes)

    def _ok(self, name: str) -> Enum:
        self.calls.append(name)
        return self.TUCAMRET["TUCAMRET_TIMEOUT" if name in self.failing else "TUCAMRET_SUCCESS"]

    def TUCAM_Api_Init(self, init, _timeout_ms):  # noqa: N802
        init.contents.uiCamCount = self.cameras

    def TUCAM_Api_Uninit(self):  # noqa: N802
        self._ok("Api_Uninit")

    def TUCAM_Dev_Open(self, opened):  # noqa: N802
        opened.contents.hIdxTUCam = 1

    def TUCAM_Dev_GetInfo(self, _h, info):  # noqa: N802
        info.contents.nValue = {0x0A: W, 0x0B: H}[info.contents.nID]
        return self._ok("Dev_GetInfo")

    def TUCAM_Cap_GetTrigger(self, _h, attr):  # noqa: N802
        attr.contents.nDelayTm = 3
        return self._ok("Cap_GetTrigger")

    def TUCAM_Cap_SetTrigger(self, _h, attr):  # noqa: N802
        self.trigger = {name: getattr(attr, name) for name, _ in attr._fields_}
        return self._ok("Cap_SetTrigger")

    def TUCAM_Prop_GetValue(self, _h, _prop, value, _chn):  # noqa: N802
        value.contents.value = self.exposure_ms
        return self._ok("Prop_GetValue")

    def TUCAM_Prop_SetValue(self, _h, _prop, value, _chn):  # noqa: N802
        self.exposure_ms = value.value
        return self._ok("Prop_SetValue")

    def TUCAM_Buf_WaitForFrame(self, _h, frame, _timeout_ms):  # noqa: N802
        f = frame.contents
        f.usHeader, f.usWidth, f.usHeight, f.ucElemBytes = HEADER, W, H, 2
        f.uiImgSize, f.pBuffer = self.image.nbytes, ctypes.addressof(self.raw)
        return self._ok("Buf_WaitForFrame")

    def __getattr__(self, name: str):
        if not name.startswith("TUCAM_"):
            raise AttributeError(name)
        return lambda *_args: self._ok(name.removeprefix("TUCAM_"))


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> FakeTUCam:
    fake = FakeTUCam()
    monkeypatch.setitem(sys.modules, "TUCam", fake)
    return fake


def test_missing_sdk_fails_at_build_not_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "TUCam", None)
    with pytest.raises(ImportError):
        TucsenCamera("camera")


def test_missing_camera_releases_sdk(sdk: FakeTUCam) -> None:
    sdk.cameras = 0
    with pytest.raises(RuntimeError, match="index 0 not found"):
        TucsenCamera("camera")
    assert sdk.calls == ["Api_Uninit"]


@pytest.mark.parametrize(
    ("mode", "polarity", "tgr_mode", "edge"),
    [
        (TriggerMode.ON, TriggerPolarity.RISING_EDGE, 0x01, 0x01),
        (TriggerMode.ON, TriggerPolarity.FALLING_EDGE, 0x01, 0x00),
        (TriggerMode.OFF, TriggerPolarity.RISING_EDGE, 0x00, 0x01),
    ],
)
def test_trigger_acquisition(sdk: FakeTUCam, mode, polarity, tgr_mode: int, edge: int) -> None:
    camera = TucsenCamera("camera")
    assert (camera.sensor_size_px.x, camera.sensor_size_px.y) == (W, H)
    camera.exposure_time_ms = 10.0
    assert camera.exposure_time_ms == 10.0
    sdk.calls.clear()

    camera.start(trigger_mode=mode, trigger_polarity=polarity)
    np.testing.assert_array_equal(camera.grab_frame_owned(), sdk.image)
    assert camera.stream_info is not None
    assert camera.stream_info.frame_index == 1
    camera.close()

    # Exposure from software, the camera's own trigger delay kept, one buffered frame per edge.
    assert sdk.trigger == {
        "nTgrMode": tgr_mode,
        "nExpMode": 0x00,
        "nEdgeMode": edge,
        "nDelayTm": 3,
        "nFrames": 0,
        "nBufFrames": 1,
    }
    assert sdk.calls == [
        "Cap_SetTrigger",
        "Buf_Alloc",
        "Cap_Start",
        "Buf_WaitForFrame",
        "Buf_AbortWait",
        "Cap_Stop",
        "Buf_Release",
        "Dev_Close",
        "Api_Uninit",
    ]


def test_frame_size_mismatch_and_sdk_errors_raise(sdk: FakeTUCam) -> None:
    camera = TucsenCamera("camera")
    camera.start()
    sdk.image = sdk.image[:, :4].copy()  # e.g. the camera left in an 8-bit mode
    with pytest.raises(RuntimeError, match="expected 64 B"):
        camera.grab_frame_owned()
    sdk.failing.add("Prop_SetValue")
    with pytest.raises(RuntimeError, match="TUCAM_Prop_SetValue failed"):
        camera.exposure_time_ms = 5.0


def _template() -> InstrumentConfig:
    config = load_and_validate_yaml(TEMPLATE, InstrumentConfig)
    assert not config.semantic_violations()
    return config


def test_template_wires_real_daq_to_tucsen_trigger() -> None:
    devices = _template().hal.devices
    assert devices["nidaq_1"].target == "vxl.devices.daq.hub_ni.NiDaqmx"
    assert devices["ao_main"].target == "vxl.devices.daq.clocked.ni.NiSignalGenerator"
    assert devices["ao_main"].init["ports"] == {"camera": "ao21"}
    assert devices["camera"].target == "vxl_drivers.cameras.tucsen_gentl.TucsenGenTLCamera"
    simulated = {uid for uid, cfg in devices.items() if ".simulated." in cfg.target}
    assert simulated == set(devices) - {"nidaq_1", "ao_main", "camera"}


def test_template_trigger_timing() -> None:
    profile = _template().default.imaging.profiles["trigger_test"]
    signals = profile.sync["ao_main"]
    ttl = signals.arrays()["camera"]
    rate = float(signals.sample_rate)
    high = ttl > 2.5
    rising = np.flatnonzero(np.diff(np.r_[False, high].astype(int)) == 1)

    period_ms = 1000 / signals.frame_frequency
    width_ms = high.sum() / rate * 1000
    exposure_ms = profile.props["camera"]["exposure_time_ms"]
    assert rising.tolist() == [0]  # one rising edge per cycle, at the counter's cycle start
    assert ttl.max() == 5.0
    assert ttl[-1] == 0.0  # low again before the next cycle's edge
    assert (period_ms, width_ms, exposure_ms) == (100.0, 10.0, 10)
    assert period_ms - exposure_ms >= 50  # leaves well over the Libra's full-frame readout before the next edge


async def test_template_builds_with_simulated_daq(sdk: FakeTUCam) -> None:
    config = _template().hal
    devices = dict(config.devices)
    devices["nidaq_1"] = DeviceConfig(target="vxl.devices.daq.SimulatedDaqmx", init={"device_name": "Dev3"})
    devices["ao_main"] = devices["ao_main"].model_copy(update={"target": "vxl.devices.daq.SimulatedSignalGenerator"})
    devices["camera"] = devices["camera"].model_copy(update={"target": "vxl_drivers.cameras.tucsen.TucsenCamera"})
    hal = HAL(config.model_copy(update={"devices": devices}))
    await hal.open()
    try:
        assert set(hal.cameras) == {"camera"}
        assert await hal.signal_generators["ao_main"].get_ports() == {"camera": "ao21"}
        assert "Dev_GetInfo" in sdk.calls
    finally:
        await hal.close()
    assert sdk.calls[-2:] == ["Dev_Close", "Api_Uninit"]
