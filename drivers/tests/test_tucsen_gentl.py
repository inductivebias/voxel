"""Hardware-free tests for the Tucsen GenTL driver."""

import ctypes
import struct

import numpy as np
import pytest
from vxl_drivers.cameras import tucsen_gentl
from vxl_drivers.cameras.tucsen_gentl import TucsenGenTLCamera

from vxl.devices.camera.base import SensorROI, TriggerMode, TriggerPolarity

W, H = 8, 4


class FakeGenTL:
    """In-memory fake GenTL producer matching the subset of C calls used by TucsenGenTLCamera."""

    def __init__(
        self, *, cameras: int = 1, serial: bytes = b"RBSI-TEST", model: bytes = b"Libra 5514 Pro-100G"
    ) -> None:
        self.cameras = cameras
        self.serial = serial
        self.model = model
        self.calls: list[str] = []
        self.regs: dict[int, bytes] = {
            tucsen_gentl._REG_WIDTH_MAX: struct.pack(">I", W),
            tucsen_gentl._REG_HEIGHT_MAX: struct.pack(">I", H),
            tucsen_gentl._REG_WIDTH: struct.pack(">I", W),
            tucsen_gentl._REG_HEIGHT: struct.pack(">I", H),
            tucsen_gentl._REG_OFFSET_X: struct.pack(">I", 0),
            tucsen_gentl._REG_OFFSET_Y: struct.pack(">I", 0),
            tucsen_gentl._REG_SENSOR_OP_MODE: struct.pack(">I", 0),
            tucsen_gentl._REG_DYNAMIC: struct.pack(">I", 2),
            tucsen_gentl._REG_ANALOG_GAIN: struct.pack(">I", 0),
            tucsen_gentl._REG_PIXEL_FORMAT: struct.pack(">I", 0x0105),
            tucsen_gentl._REG_BINNING: struct.pack(">I", 0),
            tucsen_gentl._REG_EXPOSURE_TIME: struct.pack(">I", 10_000),
            tucsen_gentl._REG_FRAME_RATE: struct.pack(">f", 80.0),
            tucsen_gentl._REG_MAX_FRAME_RATE: struct.pack(">f", 670.0),
        }
        self._buf_ptrs: list[tuple[int, int]] = []
        self._queued: list[int] = []
        self.image: np.ndarray = np.arange(W * H, dtype=np.uint16).reshape(H, W)

    def _ok(self, name: str) -> int:
        self.calls.append(name)
        return 0

    def GCInitLib(self) -> int:  # noqa: N802
        return self._ok("GCInitLib")

    def GCCloseLib(self) -> int:  # noqa: N802
        return self._ok("GCCloseLib")

    def TLOpen(self, tl_ptr) -> int:  # noqa: N802
        tl_ptr._obj.value = 1
        return self._ok("TLOpen")

    def TLClose(self, _tl) -> int:  # noqa: N802
        return self._ok("TLClose")

    def TLUpdateInterfaceList(self, _tl, changed_ptr, _timeout) -> int:  # noqa: N802
        changed_ptr._obj.value = 1
        return self._ok("TLUpdateInterfaceList")

    def TLGetNumInterfaces(self, _tl, num_ptr) -> int:  # noqa: N802
        num_ptr._obj.value = 1 if self.cameras > 0 else 0
        return self._ok("TLGetNumInterfaces")

    def TLGetInterfaceID(self, _tl, _idx, buf, sz_ptr) -> int:  # noqa: N802
        buf.value = b"if0"
        sz_ptr._obj.value = 4
        return self._ok("TLGetInterfaceID")

    def TLOpenInterface(self, _tl, _if_id, iface_ptr) -> int:  # noqa: N802
        iface_ptr._obj.value = 2
        return self._ok("TLOpenInterface")

    def IFClose(self, _iface) -> int:  # noqa: N802
        return self._ok("IFClose")

    def IFUpdateDeviceList(self, _iface, changed_ptr, _timeout) -> int:  # noqa: N802
        changed_ptr._obj.value = 1
        return self._ok("IFUpdateDeviceList")

    def IFGetNumDevices(self, _iface, num_ptr) -> int:  # noqa: N802
        num_ptr._obj.value = self.cameras
        return self._ok("IFGetNumDevices")

    def IFGetDeviceID(self, _iface, idx, buf, sz_ptr) -> int:  # noqa: N802
        buf.value = f"device{idx.value}".encode()
        sz_ptr._obj.value = len(buf.value) + 1
        return self._ok("IFGetDeviceID")

    def IFGetDeviceInfo(self, _iface, _dev_id, cmd, _dtype, buf, sz_ptr) -> int:  # noqa: N802
        value = self.model if cmd.value == tucsen_gentl._DEVICE_INFO_MODEL else self.serial
        buf.value = value
        sz_ptr._obj.value = len(value) + 1
        return self._ok("IFGetDeviceInfo")

    def IFOpenDevice(self, _iface, _dev_id, _access, dev_ptr) -> int:  # noqa: N802
        dev_ptr._obj.value = 3
        return self._ok("IFOpenDevice")

    def DevClose(self, _dev) -> int:  # noqa: N802
        return self._ok("DevClose")

    def DevGetPort(self, _dev, port_ptr) -> int:  # noqa: N802
        port_ptr._obj.value = 4
        return self._ok("DevGetPort")

    def GCReadPort(self, _port, addr, buf, _sz) -> int:  # noqa: N802
        buf.raw = self.regs[addr.value]
        return 0

    def GCWritePort(self, _port, addr, buf, sz) -> int:  # noqa: N802
        self.regs[addr.value] = buf.raw[: sz._obj.value]
        return 0

    def DevGetDataStreamID(self, _dev, _idx, buf, sz_ptr) -> int:  # noqa: N802
        buf.value = b"ds0"
        sz_ptr._obj.value = 4
        return self._ok("DevGetDataStreamID")

    def DevOpenDataStream(self, _dev, _ds_id, ds_ptr) -> int:  # noqa: N802
        ds_ptr._obj.value = 5
        return self._ok("DevOpenDataStream")

    def DSClose(self, _ds) -> int:  # noqa: N802
        return self._ok("DSClose")

    def GCRegisterEvent(self, _ds, _ev_id, ev_ptr) -> int:  # noqa: N802
        ev_ptr._obj.value = 6
        return self._ok("GCRegisterEvent")

    def GCUnregisterEvent(self, _ds, _ev_id) -> int:  # noqa: N802
        return self._ok("GCUnregisterEvent")

    def DSAnnounceBuffer(self, _ds, ptr, _sz, user_ptr, bh_ptr) -> int:  # noqa: N802
        idx = len(self._buf_ptrs)
        self._buf_ptrs.append((ptr.value, user_ptr.value or 0))
        bh_ptr._obj.value = 100 + idx
        return self._ok("DSAnnounceBuffer")

    def DSQueueBuffer(self, _ds, bh) -> int:  # noqa: N802
        self._queued.append(bh.value)
        return self._ok("DSQueueBuffer")

    def DSStartAcquisition(self, _ds, _flags, _count) -> int:  # noqa: N802
        return self._ok("DSStartAcquisition")

    def DSStopAcquisition(self, _ds, _flags) -> int:  # noqa: N802
        return self._ok("DSStopAcquisition")

    def DSFlushQueue(self, _ds, _op) -> int:  # noqa: N802
        self._queued.clear()
        return self._ok("DSFlushQueue")

    def DSRevokeBuffer(self, _ds, _bh, _buf_ptr, _user_ptr) -> int:  # noqa: N802
        return self._ok("DSRevokeBuffer")

    def EventGetData(self, _ev, data_ptr, _sz_ptr, _timeout) -> int:  # noqa: N802
        bh = self._queued.pop(0)
        ptr, user_idx = self._buf_ptrs[bh - 100]
        ctypes.memmove(ptr, self.image.ctypes.data, self.image.nbytes)
        arr = ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_uint64 * 2)).contents
        arr[0] = bh
        arr[1] = user_idx
        return self._ok("EventGetData")


@pytest.fixture
def gentl(monkeypatch: pytest.MonkeyPatch) -> FakeGenTL:
    fake = FakeGenTL()
    monkeypatch.setattr(tucsen_gentl, "_load_cti", lambda _path: fake)
    return fake


def test_open_missing_camera_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGenTL(cameras=0)
    monkeypatch.setattr(tucsen_gentl, "_load_cti", lambda _path: fake)
    with pytest.raises(RuntimeError, match="No Tucsen GenTL cameras found"):
        TucsenGenTLCamera("camera")
    assert "GCCloseLib" in fake.calls


def test_properties_and_grab(gentl: FakeGenTL, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(tucsen_gentl.time, "perf_counter", lambda: clock[0])
    cam = TucsenGenTLCamera("camera", buffer_count=2)
    try:
        assert (cam.sensor_size_px.x, cam.sensor_size_px.y) == (W, H)
        assert cam.serial == "RBSI-TEST"
        assert cam.model == "Libra 5514 Pro-100G"
        assert cam.sensor_readout.sensor_mode == "Dynamic"
        assert cam.pixel_format == "MONO16"
        assert cam.exposure_time_ms == pytest.approx(10.0)
        cam.exposure_time_ms = 25.0
        assert cam.exposure_time_ms == pytest.approx(25.0)

        cam.start(trigger_mode=TriggerMode.ON, trigger_polarity=TriggerPolarity.FALLING_EDGE)
        assert struct.unpack(">I", gentl.regs[tucsen_gentl._REG_TRIGGER_MODE])[0] == tucsen_gentl._TRIGGER_MODE_STANDARD
        assert struct.unpack(">I", gentl.regs[tucsen_gentl._REG_TRIGGER_EDGE])[0] == tucsen_gentl._TRIGGER_EDGE_FALLING
        assert (
            struct.unpack(">I", gentl.regs[tucsen_gentl._REG_TRIGGER_OUTPUT_SIGNAL])[0]
            == tucsen_gentl._TRIGGER_OUTPUT_SIGNAL_EXPOSURE_START
        )
        assert struct.unpack(">Q", gentl.regs[tucsen_gentl._REG_TRIGGER_OUTPUT_DELAY])[0] == 0
        assert (
            struct.unpack(">Q", gentl.regs[tucsen_gentl._REG_TRIGGER_OUTPUT_WIDTH])[0]
            == tucsen_gentl._TRIGGER_OUTPUT_WIDTH_NS
        )

        frame = cam.grab_frame_owned()
        np.testing.assert_array_equal(frame, gentl.image)
        assert cam.stream_info is not None
        assert cam.stream_info.frame_index == 1
        assert cam.stream_info.frame_rate_fps == 0.0
        assert cam.stream_info.data_rate_mbs == 0.0

        # Simulate 4 frames over a 0.5 s window -> steady 8.0 fps
        for _ in range(4):
            clock[0] += 0.125
            cam.grab_frame_owned()
        info = cam.stream_info
        assert info is not None
        assert info.frame_index == 5
        assert info.frame_rate_fps == pytest.approx(8.0)
        assert info.data_rate_mbs == pytest.approx(info.frame_rate_fps * cam.frame_size_mb)

        with pytest.raises(RuntimeError, match="Stop preview/acquisition"):
            cam.pixel_format = "MONO8"
        with pytest.raises(RuntimeError, match="Stop preview/acquisition"):
            cam.binning = 2
        with pytest.raises(RuntimeError, match="Stop preview/acquisition"):
            cam.update_roi(SensorROI(x=0, y=0, w=W, h=H))

        cam.stop()
        assert cam.stream_info is None

        for fmt in ("MONO8", "MONO10", "MONO12", "MONO16"):
            cam.pixel_format = fmt
            assert cam.pixel_format == fmt

        cam.binning = 2
        assert cam.binning == 2
        assert (cam.frame_size_px.x, cam.frame_size_px.y) == (W // 2, H // 2)
        cam.pixel_format = "MONO8"
        gentl.image = np.arange((W // 2) * (H // 2), dtype=np.uint8).reshape(H // 2, W // 2)
        cam.start(trigger_mode=TriggerMode.OFF, trigger_polarity=TriggerPolarity.RISING_EDGE)
        binned = cam.grab_frame_owned()
        assert binned.dtype == np.uint8
        np.testing.assert_array_equal(binned, gentl.image)
        cam.stop()
    finally:
        cam.close()
    assert gentl.calls[-1] == "GCCloseLib"


def test_roi_cropping(monkeypatch: pytest.MonkeyPatch) -> None:
    full_w, full_h = 4608, 3072
    fake = FakeGenTL()
    fake.regs[tucsen_gentl._REG_WIDTH_MAX] = struct.pack(">I", full_w)
    fake.regs[tucsen_gentl._REG_HEIGHT_MAX] = struct.pack(">I", full_h)
    fake.regs[tucsen_gentl._REG_WIDTH] = struct.pack(">I", full_w)
    fake.regs[tucsen_gentl._REG_HEIGHT] = struct.pack(">I", full_h)
    monkeypatch.setattr(tucsen_gentl, "_load_cti", lambda _path: fake)

    cam = TucsenGenTLCamera("camera", buffer_count=2)
    try:
        grid = cam.roi_grid
        assert (grid.h.min, grid.h.max, grid.h.step) == (256, full_w, 32)
        assert (grid.v.min, grid.v.max, grid.v.step) == (32, full_h, 32)

        applied = cam.update_roi(SensorROI(x=100, y=50, w=2000, h=1000))
        assert applied == cam.roi
        assert applied.w % 32 == 0
        assert applied.h % 32 == 0
        assert applied.x % 32 == 0
        assert applied.y % 32 == 0
        assert (cam.frame_size_px.x, cam.frame_size_px.y) == (applied.w, applied.h)

        # Reset back to full sensor
        reset = cam.reset_roi()
        assert reset == SensorROI(x=0, y=0, w=full_w, h=full_h)

        # Soft DeviceReset writes 0 to 0x021290
        cam.reset_device()
        assert struct.unpack(">I", fake.regs[tucsen_gentl._REG_DEVICE_RESET])[0] == 0
    finally:
        cam.close()


def test_dynamic_mode_and_analog_gain(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeGenTL()
    monkeypatch.setattr(tucsen_gentl, "_load_cti", lambda _path: fake)

    cam = TucsenGenTLCamera("camera", buffer_count=2)
    try:
        # In MONO16 (Dynamic op_mode=0), dynamic_mode is writable and analog_gain is locked
        assert cam.dynamic_mode == "HDR"
        cam.dynamic_mode = "LowGain"
        assert cam.dynamic_mode == "LowGain"
        assert struct.unpack(">I", fake.regs[tucsen_gentl._REG_DYNAMIC])[0] == 1

        # @enumerated ignores invalid options before reaching the setter
        cam.dynamic_mode = "Bogus"
        assert cam.dynamic_mode == "LowGain"

        with pytest.raises(RuntimeError, match="analog_gain is locked"):
            cam.analog_gain = "Gain2"

        # Switching to MONO12 (Standard op_mode=1) unlocks analog_gain and locks dynamic_mode
        cam.pixel_format = "MONO12"
        cam.analog_gain = "Gain3"
        assert cam.analog_gain == "Gain3"
        assert struct.unpack(">I", fake.regs[tucsen_gentl._REG_ANALOG_GAIN])[0] == 3
        assert cam.acquisition_rate_limit_hz == cam.max_frame_rate_hz

        cam.analog_gain = "Gain9"
        assert cam.analog_gain == "Gain3"

        with pytest.raises(RuntimeError, match="requires MONO16"):
            cam.dynamic_mode = "HighGain"
    finally:
        cam.close()
