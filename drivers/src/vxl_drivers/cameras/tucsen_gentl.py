"""Tucsen sCMOS camera driver over GenTL (Samadhi CXP), written for the Libra 5514 Pro-100G.

Talks directly to the Samadhi GenTL producer (``/usr/lib/samadhi_cxp.cti``) via ``ctypes`` so no
``libTUCam.so.1`` or ``TUCam.py`` is required on Linux.
"""

import ctypes
import struct
import threading
import time
from contextlib import suppress
from pathlib import Path

import numpy as np
from vxlib.vector import IVec2D, Vec2D

from rigup import describe, enumerated, numeric, numeric_int
from vxl.devices.camera.base import (
    Camera,
    IntRange,
    PixelFormat,
    ROIGrid,
    SensorReadout,
    SensorROI,
    StreamInfo,
    TriggerMode,
    TriggerPolarity,
)

DEFAULT_CTI_PATH = "/usr/lib/samadhi_cxp.cti"
FRAME_TIMEOUT_MS = 10_000
DISCOVERY_TIMEOUT_MS = 2_000

# GenTL constants
_DEVICE_ACCESS_CONTROL = 3
_EVENT_NEW_BUFFER = 1
_ACQ_START_FLAGS_DEFAULT = 0
_ACQ_STOP_FLAGS_DEFAULT = 0
_ACQ_QUEUE_ALL_DISCARD = 2
_GENTL_INFINITE = 0xFFFFFFFFFFFFFFFF
_DEVICE_INFO_MODEL = 2
_DEVICE_INFO_SERIAL_NUMBER = 7

# L5514 Pro-100G GenICam big-endian 32-bit registers (from Leo5514_CXP.xml)
_REG_ACQ_START = 0xA000
_REG_WIDTH = 0xA004
_REG_HEIGHT = 0xA008
_REG_OFFSET_X = 0xA00C
_REG_OFFSET_Y = 0xA010
_REG_PIXEL_FORMAT = 0xA018
_REG_ACQ_MODE = 0xA028
_REG_FRAME_RATE = 0xA034
_REG_EXPOSURE_TIME = 0xA038
_REG_MAX_FRAME_RATE = 0xA03C
_REG_ACQ_STOP = 0xA080
_REG_WIDTH_MAX = 0xA078
_REG_HEIGHT_MAX = 0xA07C
_REG_SENSOR_OP_MODE = 0xA148
_REG_DYNAMIC = 0xA144
_REG_ANALOG_GAIN = 0xA170
_REG_BINNING = 0xA184
_REG_TRIGGER_MODE = 0xA200
_REG_TRIGGER_EXP_TYPE = 0xA204
_REG_TRIGGER_EDGE = 0xA208
_REG_TRIGGER_PORT_ENABLE = 0xA21C
_REG_TRIGGER_PORT = 0xA220
_REG_TRIGGER_OUTPUT_SIGNAL = 0xA224
_REG_TRIGGER_OUTPUT_EDGE = 0xA228
_REG_TRIGGER_DIRECTION = 0xA234
_REG_TRIGGER_LEVEL = 0xA238
_REG_TRIGGER_OUTPUT_DELAY = 0xA308
_REG_TRIGGER_OUTPUT_WIDTH = 0xA310
_REG_DEVICE_RESET = 0x021290

_PIXEL_FORMAT_TO_HW: dict[PixelFormat, tuple[int, int]] = {
    "MONO8": (3, 0x0101),  # Speed + Mono8
    "MONO10": (3, 0x0102),  # Speed + Mono10
    "MONO12": (1, 0x0103),  # Standard + Mono12
    "MONO16": (0, 0x0105),  # Dynamic + Mono16
}
_HW_TO_PIXEL_FORMAT: dict[int, PixelFormat] = {hw: fmt for fmt, (_, hw) in _PIXEL_FORMAT_TO_HW.items()}

_BINNING_TO_HW: dict[int, int] = {1: 0, 2: 1, 4: 3}
_HW_TO_BINNING: dict[int, int] = {hw: b for b, hw in _BINNING_TO_HW.items()}
_HW_TO_SENSOR_OP_MODE: dict[int, str] = {
    0: "Dynamic",
    1: "Standard",
    2: "StandardBin2",
    3: "Speed",
    4: "SpeedBin2",
}

_DYNAMIC_MODE_TO_HW: dict[str, int] = {
    "HighGain": 0,
    "LowGain": 1,
    "HDR": 2,
}
_HW_TO_DYNAMIC_MODE: dict[int, str] = {hw: mode for mode, hw in _DYNAMIC_MODE_TO_HW.items()}

_ANALOG_GAIN_TO_HW: dict[str, int] = {
    "Gain0": 0,
    "Gain1": 1,
    "Gain2": 2,
    "Gain3": 3,
    "Gain4": 4,
}
_HW_TO_ANALOG_GAIN: dict[int, str] = {hw: gain for gain, hw in _ANALOG_GAIN_TO_HW.items()}

_ACQ_MODE_CONTINUOUS = 1
_TRIGGER_MODE_FREE_RUNNING = 0
_TRIGGER_MODE_STANDARD = 1
_TRIGGER_EXP_TIMED = 0
_TRIGGER_EDGE_RISING = 0
_TRIGGER_EDGE_FALLING = 1
# ExposureStart (3) emits a fixed-width pulse at the exact start of every exposure, unlike Exposure (4),
# which saturates near 100% duty cycle at high frame rates and intermittently misses exposure #1's rising edge.
_TRIGGER_OUTPUT_SIGNAL_EXPOSURE_START = 3
_TRIGGER_OUTPUT_WIDTH_NS = 100_000  # 100 us: well above 100 kHz DAQ sample clock, well below >2 kHz period


def _load_cti(cti_path: str | Path) -> ctypes.CDLL:
    # Samadhi's .cti links an older libstdc++.so.6 in /opt/samadhi/usr/lib; ensure system
    # libstdc++.so.6 is in the global symbol table first so it does not collide with numpy.
    with suppress(OSError):
        ctypes.CDLL("libstdc++.so.6", mode=ctypes.RTLD_GLOBAL)
    return ctypes.CDLL(str(cti_path))


def _check(name: str, ret: int) -> None:
    if ret != 0:
        raise RuntimeError(f"GenTL {name} failed with error {ret}")


class _GenTLPort:
    """Thin big-endian register helper around a GenTL remote device port."""

    def __init__(self, cti: ctypes.CDLL, port: ctypes.c_void_p) -> None:
        self._cti = cti
        self._port = port
        self._lock = threading.Lock()

    def read_u32(self, addr: int) -> int:
        buf = ctypes.create_string_buffer(4)
        sz = ctypes.c_size_t(4)
        with self._lock:
            _check(
                f"GCReadPort({addr:#x})",
                self._cti.GCReadPort(self._port, ctypes.c_uint64(addr), buf, ctypes.byref(sz)),
            )
        return int(struct.unpack(">I", buf.raw)[0])

    def write_u32(self, addr: int, value: int) -> None:
        buf = ctypes.create_string_buffer(struct.pack(">I", value), 4)
        sz = ctypes.c_size_t(4)
        with self._lock:
            _check(
                f"GCWritePort({addr:#x})",
                self._cti.GCWritePort(self._port, ctypes.c_uint64(addr), buf, ctypes.byref(sz)),
            )

    def write_u64(self, addr: int, value: int) -> None:
        buf = ctypes.create_string_buffer(struct.pack(">Q", value), 8)
        sz = ctypes.c_size_t(8)
        with self._lock:
            _check(
                f"GCWritePort({addr:#x})",
                self._cti.GCWritePort(self._port, ctypes.c_uint64(addr), buf, ctypes.byref(sz)),
            )

    def read_f32(self, addr: int) -> float:
        buf = ctypes.create_string_buffer(4)
        sz = ctypes.c_size_t(4)
        with self._lock:
            _check(
                f"GCReadPort({addr:#x})",
                self._cti.GCReadPort(self._port, ctypes.c_uint64(addr), buf, ctypes.byref(sz)),
            )
        return float(struct.unpack(">f", buf.raw)[0])

    def write_f32(self, addr: int, value: float) -> None:
        buf = ctypes.create_string_buffer(struct.pack(">f", value), 4)
        sz = ctypes.c_size_t(4)
        with self._lock:
            _check(
                f"GCWritePort({addr:#x})",
                self._cti.GCWritePort(self._port, ctypes.c_uint64(addr), buf, ctypes.byref(sz)),
            )


class TucsenGenTLCamera(Camera):
    """Tucsen Libra 5514 Pro-100G driven directly through the Samadhi GenTL producer."""

    def __init__(
        self,
        uid: str,
        index: int = 0,
        serial_number: str | None = None,
        cti_path: str = DEFAULT_CTI_PATH,
        pixel_size_um: Vec2D | tuple[float, float] | list[float] | str = (5.5, 5.5),
        buffer_count: int = 16,
        free_run: bool = False,
    ) -> None:
        super().__init__(uid=uid)
        self._pixel_size_um = pixel_size_um if isinstance(pixel_size_um, Vec2D) else Vec2D.parse(pixel_size_um)
        self._buffer_count = max(2, buffer_count)
        self._free_run = free_run

        self._cti = _load_cti(cti_path)
        self._tl = ctypes.c_void_p()
        self._iface = ctypes.c_void_p()
        self._dev = ctypes.c_void_p()
        self._ds: ctypes.c_void_p | None = None
        self._ev: ctypes.c_void_p | None = None
        self._buffers: list[np.ndarray] = []
        self._buf_handles: list[ctypes.c_void_p] = []
        self._frames_grabbed = -1  # -1 while not acquiring
        self._rate_window_start: float | None = None
        self._rate_window_frames = 0
        self._fps = 0.0
        self._frame_size_mb = 0.0
        self._trigger_mode = _TRIGGER_MODE_FREE_RUNNING
        self._trigger_edge = _TRIGGER_EDGE_RISING

        _check("GCInitLib", self._cti.GCInitLib())
        try:
            self._open_device(index=index, serial_number=serial_number)
            self._reg.write_u32(_REG_BINNING, _BINNING_TO_HW[1])
            self._binning = 1
            self._apply_pixel_format("MONO16")
            self._pixel_format: PixelFormat = "MONO16"
            self._sensor_op_mode = self._reg.read_u32(_REG_SENSOR_OP_MODE)
            self._dynamic_mode = _HW_TO_DYNAMIC_MODE.get(self._reg.read_u32(_REG_DYNAMIC), "HDR")
            self._analog_gain = _HW_TO_ANALOG_GAIN.get(self._reg.read_u32(_REG_ANALOG_GAIN), "Gain0")
            self._max_frame_rate_hz = self._reg.read_f32(_REG_MAX_FRAME_RATE)
            self._sensor_size = IVec2D(
                y=self._reg.read_u32(_REG_HEIGHT_MAX),
                x=self._reg.read_u32(_REG_WIDTH_MAX),
            )
            self._roi = SensorROI(
                x=self._reg.read_u32(_REG_OFFSET_X),
                y=self._reg.read_u32(_REG_OFFSET_Y),
                w=self._reg.read_u32(_REG_WIDTH),
                h=self._reg.read_u32(_REG_HEIGHT),
            )
        except Exception:
            self._cleanup_handles()
            raise
        self.log.info(
            f"Opened Tucsen GenTL camera ({self._cti_serial}): sensor {self._sensor_size.x}x{self._sensor_size.y}"
        )

    def _apply_pixel_format(self, pixel_format: str) -> None:
        fmt = pixel_format.upper()
        if fmt not in _PIXEL_FORMAT_TO_HW:
            raise ValueError(f"Unsupported pixel format {pixel_format!r}; expected one of {list(_PIXEL_FORMAT_TO_HW)}")
        op_mode, hw_fmt = _PIXEL_FORMAT_TO_HW[fmt]  # type: ignore[index]
        self._reg.write_u32(_REG_SENSOR_OP_MODE, op_mode)
        self._reg.write_u32(_REG_PIXEL_FORMAT, hw_fmt)
        actual_op = self._reg.read_u32(_REG_SENSOR_OP_MODE)
        if actual_op != op_mode:
            # Some firmware versions clear SensorOperationMode on PixelFormat write; re-assert it after.
            self._reg.write_u32(_REG_SENSOR_OP_MODE, op_mode)
            self._reg.write_u32(_REG_PIXEL_FORMAT, hw_fmt)
            actual_op = self._reg.read_u32(_REG_SENSOR_OP_MODE)
        actual_fmt = self._reg.read_u32(_REG_PIXEL_FORMAT)
        max_fps = self._reg.read_f32(_REG_MAX_FRAME_RATE)
        self._sensor_op_mode = actual_op
        self._max_frame_rate_hz = max_fps
        self.log.info(
            "Applied pixel_format=%s (reg=%#x), sensor_op_mode=%s (want=%s), max_frame_rate=%.2f Hz",
            fmt,
            actual_fmt,
            _HW_TO_SENSOR_OP_MODE.get(actual_op, actual_op),
            _HW_TO_SENSOR_OP_MODE.get(op_mode, op_mode),
            max_fps,
        )

    def _open_device(self, *, index: int, serial_number: str | None) -> None:
        cti = self._cti
        _check("TLOpen", cti.TLOpen(ctypes.byref(self._tl)))
        changed = ctypes.c_uint8()
        _check(
            "TLUpdateInterfaceList",
            cti.TLUpdateInterfaceList(self._tl, ctypes.byref(changed), ctypes.c_uint64(DISCOVERY_TIMEOUT_MS)),
        )
        num_if = ctypes.c_uint32()
        _check("TLGetNumInterfaces", cti.TLGetNumInterfaces(self._tl, ctypes.byref(num_if)))

        candidates: list[tuple[ctypes.c_void_p, bytes, str, str]] = []
        for i in range(num_if.value):
            if_id = ctypes.create_string_buffer(256)
            if_sz = ctypes.c_size_t(256)
            _check("TLGetInterfaceID", cti.TLGetInterfaceID(self._tl, ctypes.c_uint32(i), if_id, ctypes.byref(if_sz)))
            iface = ctypes.c_void_p()
            _check("TLOpenInterface", cti.TLOpenInterface(self._tl, if_id, ctypes.byref(iface)))
            d_changed = ctypes.c_uint8()
            _check(
                "IFUpdateDeviceList",
                cti.IFUpdateDeviceList(iface, ctypes.byref(d_changed), ctypes.c_uint64(DISCOVERY_TIMEOUT_MS)),
            )
            num_dev = ctypes.c_uint32()
            _check("IFGetNumDevices", cti.IFGetNumDevices(iface, ctypes.byref(num_dev)))
            for j in range(num_dev.value):
                dev_id = ctypes.create_string_buffer(256)
                dev_sz = ctypes.c_size_t(256)
                _check("IFGetDeviceID", cti.IFGetDeviceID(iface, ctypes.c_uint32(j), dev_id, ctypes.byref(dev_sz)))
                ser = self._query_device_info_str(iface, dev_id, _DEVICE_INFO_SERIAL_NUMBER)
                model = self._query_device_info_str(iface, dev_id, _DEVICE_INFO_MODEL)
                candidates.append((iface, dev_id.value, ser, model))
            if not candidates or candidates[-1][0] is not iface:
                cti.IFClose(iface)

        if not candidates:
            raise RuntimeError("No Tucsen GenTL cameras found")

        if serial_number is not None:
            match = next((c for c in candidates if c[2] == serial_number), None)
            if match is None:
                found = [c[2] for c in candidates]
                for iface, _, _, _ in candidates:
                    with suppress(Exception):
                        cti.IFClose(iface)
                raise RuntimeError(f"Tucsen GenTL camera serial {serial_number!r} not found (found {found})")
            chosen_iface, chosen_dev_id, self._cti_serial, self._cti_model = match
        else:
            if index >= len(candidates):
                for iface, _, _, _ in candidates:
                    with suppress(Exception):
                        cti.IFClose(iface)
                raise RuntimeError(f"Tucsen GenTL camera index {index} not found ({len(candidates)} connected)")
            chosen_iface, chosen_dev_id, self._cti_serial, self._cti_model = candidates[index]

        for iface, _, _, _ in candidates:
            if iface is not chosen_iface:
                with suppress(Exception):
                    cti.IFClose(iface)

        self._iface = chosen_iface
        _check(
            "IFOpenDevice",
            cti.IFOpenDevice(
                self._iface,
                ctypes.create_string_buffer(chosen_dev_id),
                ctypes.c_int32(_DEVICE_ACCESS_CONTROL),
                ctypes.byref(self._dev),
            ),
        )
        port = ctypes.c_void_p()
        _check("DevGetPort", cti.DevGetPort(self._dev, ctypes.byref(port)))
        self._reg = _GenTLPort(cti, port)

    def _query_device_info_str(self, iface: ctypes.c_void_p, dev_id: ctypes.Array[ctypes.c_char], info_cmd: int) -> str:
        buf = ctypes.create_string_buffer(256)
        sz = ctypes.c_size_t(256)
        dtype = ctypes.c_int32()
        ret = self._cti.IFGetDeviceInfo(
            iface, dev_id, ctypes.c_int32(info_cmd), ctypes.byref(dtype), buf, ctypes.byref(sz)
        )
        return buf.value.decode(errors="replace").strip() if ret == 0 else ""

    @property
    def serial(self) -> str | None:
        return self._cti_serial or None

    @property
    def model(self) -> str | None:
        return self._cti_model or None

    @property
    def sensor_readout(self) -> SensorReadout:
        mode = _HW_TO_SENSOR_OP_MODE.get(self._sensor_op_mode)
        return SensorReadout(sensor_mode=mode)

    @property
    def sensor_size_px(self) -> IVec2D:
        return self._sensor_size

    @property
    def pixel_size_um(self) -> Vec2D:
        return self._pixel_size_um

    @enumerated(options=["MONO8", "MONO10", "MONO12", "MONO16"])
    def pixel_format(self) -> PixelFormat:
        if self._ds is not None:
            return self._pixel_format
        hw_fmt = self._reg.read_u32(_REG_PIXEL_FORMAT)
        self._pixel_format = _HW_TO_PIXEL_FORMAT.get(hw_fmt, "MONO16")
        return self._pixel_format

    @pixel_format.setter
    def pixel_format(self, pixel_format: str) -> None:
        if self._ds is not None:
            raise RuntimeError("Stop preview/acquisition before changing pixel format")
        fmt = pixel_format.upper()
        if fmt not in _PIXEL_FORMAT_TO_HW:
            raise ValueError(f"Unsupported pixel format {pixel_format!r}; expected one of {list(_PIXEL_FORMAT_TO_HW)}")
        self._apply_pixel_format(fmt)  # type: ignore[arg-type]
        self._pixel_format = fmt  # type: ignore[assignment]

    @numeric_int(options=[1, 2, 4])
    def binning(self) -> int:
        if self._ds is not None:
            return self._binning
        hw_bin = self._reg.read_u32(_REG_BINNING)
        self._binning = _HW_TO_BINNING.get(hw_bin, 1)
        return self._binning

    @binning.setter
    def binning(self, binning: int) -> None:
        if self._ds is not None:
            raise RuntimeError("Stop preview/acquisition before changing binning")
        if binning not in _BINNING_TO_HW:
            raise ValueError(f"Unsupported binning {binning}; expected one of {list(_BINNING_TO_HW)}")
        self._reg.write_u32(_REG_BINNING, _BINNING_TO_HW[binning])
        self._binning = binning

    @numeric(minimum=0.002, maximum=10_000.0, step=0.001)
    def exposure_time_ms(self) -> float:
        return self._reg.read_u32(_REG_EXPOSURE_TIME) / 1000.0

    @exposure_time_ms.setter
    def exposure_time_ms(self, exposure_time_ms: float) -> None:
        self._reg.write_u32(_REG_EXPOSURE_TIME, max(1, round(exposure_time_ms * 1000.0)))

    @numeric()
    @describe(label="Frame Rate", units="Hz", desc="Camera frame rate in free-running mode.")
    def frame_rate_hz(self) -> float:
        return self._reg.read_f32(_REG_FRAME_RATE)

    @frame_rate_hz.setter
    def frame_rate_hz(self, value: float) -> None:
        self._reg.write_f32(_REG_FRAME_RATE, float(value))

    @property
    @describe(label="Max Frame Rate", units="Hz", desc="Firmware-reported max frame rate for current mode/ROI.")
    def max_frame_rate_hz(self) -> float:
        if self._ds is not None:
            return self._max_frame_rate_hz
        self._max_frame_rate_hz = self._reg.read_f32(_REG_MAX_FRAME_RATE)
        return self._max_frame_rate_hz

    @property
    @describe(label="Acquisition Rate Limit", units="Hz", stream=True)
    def acquisition_rate_limit_hz(self) -> float:
        """Firmware-reported max frame rate for the current mode/ROI/exposure."""
        return self.max_frame_rate_hz

    @property
    @describe(label="Sensor Op Mode", desc="Current SensorOperationMode reported by the camera.")
    def sensor_operation_mode(self) -> str:
        if self._ds is not None:
            return _HW_TO_SENSOR_OP_MODE.get(self._sensor_op_mode, f"Unknown({self._sensor_op_mode})")
        self._sensor_op_mode = self._reg.read_u32(_REG_SENSOR_OP_MODE)
        return _HW_TO_SENSOR_OP_MODE.get(self._sensor_op_mode, f"Unknown({self._sensor_op_mode})")

    @enumerated(options=["HighGain", "LowGain", "HDR"])
    @describe(
        label="Dynamic Gain Mode",
        desc="Sensor Dynamic mode (well-capacity / dual-gain selection). Active in MONO16 (Dynamic) mode only.",
    )
    def dynamic_mode(self) -> str:
        if self._ds is not None:
            return self._dynamic_mode
        hw = self._reg.read_u32(_REG_DYNAMIC)
        self._dynamic_mode = _HW_TO_DYNAMIC_MODE.get(hw, "HDR")
        return self._dynamic_mode

    @dynamic_mode.setter
    def dynamic_mode(self, mode: str) -> None:
        if self._ds is not None:
            raise RuntimeError("Stop preview/acquisition before changing dynamic_mode")
        if mode not in _DYNAMIC_MODE_TO_HW:
            raise ValueError(f"Unsupported dynamic_mode {mode!r}; expected one of {list(_DYNAMIC_MODE_TO_HW)}")
        if self._reg.read_u32(_REG_SENSOR_OP_MODE) != 0:
            raise RuntimeError("dynamic_mode requires MONO16 (Dynamic sensor operation mode)")
        self._reg.write_u32(_REG_DYNAMIC, _DYNAMIC_MODE_TO_HW[mode])
        self._dynamic_mode = mode

    @enumerated(options=["Gain0", "Gain1", "Gain2", "Gain3", "Gain4"])
    @describe(
        label="Analog Gain",
        desc="Sensor analog gain preset. Active in MONO12 (Standard) and MONO10/MONO8 (Speed) modes only.",
    )
    def analog_gain(self) -> str:
        if self._ds is not None:
            return self._analog_gain
        hw = self._reg.read_u32(_REG_ANALOG_GAIN)
        self._analog_gain = _HW_TO_ANALOG_GAIN.get(hw, "Gain0")
        return self._analog_gain

    @analog_gain.setter
    def analog_gain(self, gain: str) -> None:
        if self._ds is not None:
            raise RuntimeError("Stop preview/acquisition before changing analog_gain")
        if gain not in _ANALOG_GAIN_TO_HW:
            raise ValueError(f"Unsupported analog_gain {gain!r}; expected one of {list(_ANALOG_GAIN_TO_HW)}")
        if self._reg.read_u32(_REG_SENSOR_OP_MODE) == 0:
            raise RuntimeError("analog_gain is locked in MONO16 (Dynamic) mode; use dynamic_mode instead")
        self._reg.write_u32(_REG_ANALOG_GAIN, _ANALOG_GAIN_TO_HW[gain])
        self._analog_gain = gain

    def _get_roi(self) -> SensorROI:
        if self._ds is not None:
            return self._roi
        self._roi = SensorROI(
            x=self._reg.read_u32(_REG_OFFSET_X),
            y=self._reg.read_u32(_REG_OFFSET_Y),
            w=self._reg.read_u32(_REG_WIDTH),
            h=self._reg.read_u32(_REG_HEIGHT),
        )
        return self._roi

    def _set_roi(self, roi: SensorROI) -> None:
        if self._ds is not None:
            raise RuntimeError("Stop preview/acquisition before changing ROI")
        # Zero offsets before resizing so neither intermediate state exceeds WidthMax/HeightMax.
        self._reg.write_u32(_REG_OFFSET_X, 0)
        self._reg.write_u32(_REG_OFFSET_Y, 0)
        self._reg.write_u32(_REG_WIDTH, roi.w)
        self._reg.write_u32(_REG_HEIGHT, roi.h)
        self._reg.write_u32(_REG_OFFSET_X, roi.x)
        self._reg.write_u32(_REG_OFFSET_Y, roi.y)
        self._roi = roi

    @property
    def roi_grid(self) -> ROIGrid:
        size = self._sensor_size
        # From Leo5514_CXP.xml: Width min 256 / inc 32, Height min 32 / inc 32,
        # OffsetX inc 32, OffsetY inc 16 (step 32 satisfies both).
        return ROIGrid(
            h=IntRange(min=min(256, size.x), max=size.x, step=32 if size.x >= 32 else 1),
            v=IntRange(min=min(32, size.y), max=size.y, step=32 if size.y >= 32 else 1),
        )

    @property
    def stream_info(self) -> StreamInfo | None:
        if self._frames_grabbed < 0:
            return None
        fps = self._fps
        return StreamInfo(
            frame_index=self._frames_grabbed,
            input_buffer_size=len(self._buffers),
            output_buffer_size=0,
            dropped_frames=0,
            frame_rate_fps=fps,
            data_rate_mbs=fps * self._frame_size_mb,
        )

    def _configure_trigger_mode(self, mode: TriggerMode) -> None:
        if self._free_run:
            self._trigger_mode = _TRIGGER_MODE_FREE_RUNNING
            return
        self._trigger_mode = _TRIGGER_MODE_STANDARD if mode == TriggerMode.ON else _TRIGGER_MODE_FREE_RUNNING

    def _configure_trigger_polarity(self, polarity: TriggerPolarity) -> None:
        self._trigger_edge = _TRIGGER_EDGE_RISING if polarity == TriggerPolarity.RISING_EDGE else _TRIGGER_EDGE_FALLING

    def _allocate_buffer(self) -> None:
        """No-op: buffers are announced on the GenTL data stream in _start."""

    def _start(self, frame_count: int | None = None) -> None:
        if self._ds is not None:
            self.stop()
        cti = self._cti
        # Set binning BEFORE pixel_format/SensorOperationMode so it cannot reset Speed mode back to Dynamic.
        self._reg.write_u32(_REG_BINNING, _BINNING_TO_HW[self.binning])
        self._apply_pixel_format(self.pixel_format)
        if self._sensor_op_mode == 0:
            self._reg.write_u32(_REG_DYNAMIC, _DYNAMIC_MODE_TO_HW[self._dynamic_mode])
        else:
            self._reg.write_u32(_REG_ANALOG_GAIN, _ANALOG_GAIN_TO_HW[self._analog_gain])
        self._reg.write_u32(_REG_ACQ_MODE, _ACQ_MODE_CONTINUOUS)
        self._reg.write_u32(_REG_TRIGGER_MODE, self._trigger_mode)
        self._reg.write_u32(_REG_TRIGGER_EXP_TYPE, _TRIGGER_EXP_TIMED)
        self._reg.write_u32(_REG_TRIGGER_EDGE, self._trigger_edge)
        # Ensure Port2 (TRIG.OUT1 / cable 9) emits a crisp 100 us TTL rising-edge ExposureStart pulse per frame.
        self._reg.write_u32(_REG_TRIGGER_PORT, 1)
        self._reg.write_u32(_REG_TRIGGER_DIRECTION, 1)
        self._reg.write_u32(_REG_TRIGGER_LEVEL, 0)
        self._reg.write_u32(_REG_TRIGGER_OUTPUT_EDGE, 0)
        self._reg.write_u32(_REG_TRIGGER_OUTPUT_SIGNAL, _TRIGGER_OUTPUT_SIGNAL_EXPOSURE_START)
        self._reg.write_u64(_REG_TRIGGER_OUTPUT_DELAY, 0)
        self._reg.write_u64(_REG_TRIGGER_OUTPUT_WIDTH, _TRIGGER_OUTPUT_WIDTH_NS)
        self._reg.write_u32(_REG_TRIGGER_PORT_ENABLE, 1)
        pre_op = self._reg.read_u32(_REG_SENSOR_OP_MODE)
        pre_fps = self._reg.read_f32(_REG_FRAME_RATE)
        pre_max = self._reg.read_f32(_REG_MAX_FRAME_RATE)
        self._sensor_op_mode = pre_op
        self._max_frame_rate_hz = pre_max
        self.log.info(
            "Starting stream: op_mode=%s, frame_rate=%.2f Hz, max_frame_rate=%.2f Hz, roi=%s, fmt=%s",
            _HW_TO_SENSOR_OP_MODE.get(pre_op, pre_op),
            pre_fps,
            pre_max,
            self._roi,
            self._pixel_format,
        )

        ds_id = ctypes.create_string_buffer(256)
        ds_sz = ctypes.c_size_t(256)
        _check("DevGetDataStreamID", cti.DevGetDataStreamID(self._dev, ctypes.c_uint32(0), ds_id, ctypes.byref(ds_sz)))
        ds = ctypes.c_void_p()
        _check("DevOpenDataStream", cti.DevOpenDataStream(self._dev, ds_id, ctypes.byref(ds)))
        self._ds = ds

        ev = ctypes.c_void_p()
        _check("GCRegisterEvent", cti.GCRegisterEvent(ds, ctypes.c_int32(_EVENT_NEW_BUFFER), ctypes.byref(ev)))
        self._ev = ev

        frame_size = self.frame_size_px
        buf_bytes = frame_size.x * frame_size.y * self.pixel_type.itemsize
        self._buffers = [np.empty(buf_bytes, dtype=np.uint8) for _ in range(self._buffer_count)]
        self._buf_handles = []
        for idx, arr in enumerate(self._buffers):
            bh = ctypes.c_void_p()
            _check(
                "DSAnnounceBuffer",
                cti.DSAnnounceBuffer(
                    ds,
                    ctypes.c_void_p(arr.ctypes.data),
                    ctypes.c_size_t(buf_bytes),
                    ctypes.c_void_p(idx),
                    ctypes.byref(bh),
                ),
            )
            _check("DSQueueBuffer", cti.DSQueueBuffer(ds, bh))
            self._buf_handles.append(bh)

        num_to_acq = _GENTL_INFINITE if frame_count is None else frame_count
        _check(
            "DSStartAcquisition",
            cti.DSStartAcquisition(ds, ctypes.c_int32(_ACQ_START_FLAGS_DEFAULT), ctypes.c_uint64(num_to_acq)),
        )
        self._reg.write_u32(_REG_ACQ_START, 1)
        self._frames_grabbed = 0
        self._rate_window_start = None
        self._rate_window_frames = 0
        self._fps = 0.0
        self._frame_size_mb = buf_bytes / 1_000_000

    def _grab_frame(self, out: np.ndarray) -> None:
        ev = self._ev
        ds = self._ds
        if ev is None or ds is None:
            raise RuntimeError("Tucsen GenTL camera not started")

        ev_data = (ctypes.c_uint64 * 2)()
        ev_sz = ctypes.c_size_t(ctypes.sizeof(ev_data))
        _check(
            "EventGetData",
            self._cti.EventGetData(ev, ctypes.byref(ev_data), ctypes.byref(ev_sz), ctypes.c_uint64(FRAME_TIMEOUT_MS)),
        )
        buf_handle = ctypes.c_void_p(ev_data[0])
        idx = int(ev_data[1])
        src = self._buffers[idx]
        if src.nbytes != out.nbytes:
            _check("DSQueueBuffer", self._cti.DSQueueBuffer(ds, buf_handle))
            raise RuntimeError(
                f"Tucsen GenTL frame is {src.nbytes} B; expected {out.nbytes} B for {out.shape} {out.dtype}"
            )
        ctypes.memmove(out.ctypes.data, src.ctypes.data, out.nbytes)
        _check("DSQueueBuffer", self._cti.DSQueueBuffer(ds, buf_handle))
        now = time.perf_counter()
        if self._rate_window_start is None:
            self._rate_window_start = now
            self._rate_window_frames = 0
        else:
            self._rate_window_frames += 1
            elapsed = now - self._rate_window_start
            if elapsed >= 0.5:
                self._fps = self._rate_window_frames / elapsed
                self._rate_window_start = now
                self._rate_window_frames = 0
        self._frames_grabbed += 1

    def stop(self) -> None:
        ds = self._ds
        if ds is None:
            return
        cti = self._cti
        with suppress(RuntimeError):
            self._reg.write_u32(_REG_ACQ_STOP, 1)
        with suppress(Exception):
            cti.DSStopAcquisition(ds, ctypes.c_int32(_ACQ_STOP_FLAGS_DEFAULT))
        with suppress(Exception):
            cti.DSFlushQueue(ds, ctypes.c_int32(_ACQ_QUEUE_ALL_DISCARD))
        for bh in self._buf_handles:
            with suppress(Exception):
                cti.DSRevokeBuffer(ds, bh, None, None)
        if self._ev is not None:
            with suppress(Exception):
                cti.GCUnregisterEvent(ds, ctypes.c_int32(_EVENT_NEW_BUFFER))
        with suppress(Exception):
            cti.DSClose(ds)
        self._ds = None
        self._ev = None
        self._buffers.clear()
        self._buf_handles.clear()
        self._frames_grabbed = -1
        self._rate_window_start = None
        self._rate_window_frames = 0
        self._fps = 0.0
        self._frame_size_mb = 0.0

    def _cleanup_handles(self) -> None:
        cti = self._cti
        if self._dev.value:
            with suppress(Exception):
                cti.DevClose(self._dev)
            self._dev = ctypes.c_void_p()
        if self._iface.value:
            with suppress(Exception):
                cti.IFClose(self._iface)
            self._iface = ctypes.c_void_p()
        if self._tl.value:
            with suppress(Exception):
                cti.TLClose(self._tl)
            self._tl = ctypes.c_void_p()
        with suppress(Exception):
            cti.GCCloseLib()

    @describe(label="Reset Device", desc="Issue a GenICam DeviceReset to return the camera to power-up state.")
    def reset_device(self) -> None:
        """Send a soft reset to the camera (requires rediscovery/reopen afterward)."""
        self.stop()
        self._reg.write_u32(_REG_DEVICE_RESET, 0)
        self.log.info("Issued GenICam DeviceReset; reopen the instrument once the camera rediscovers")

    def close(self) -> None:
        self.stop()
        self._cleanup_handles()


__all__ = ["TucsenGenTLCamera"]
