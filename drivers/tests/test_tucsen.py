"""Hardware-free tests for the Tucsen driver."""

import ctypes
import sys
import types
from enum import Enum

import numpy as np
import pytest
from vxl_drivers.cameras.tucsen import TucsenCamera

from vxl.devices.camera.base import TriggerMode, TriggerPolarity

W, H, HEADER = 8, 4, 16
I32 = ctypes.c_int32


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
