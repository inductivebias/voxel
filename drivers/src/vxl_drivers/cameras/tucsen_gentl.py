"""Tucsen sCMOS camera driver over GenTL (Samadhi CXP), written for the Libra 5514 Pro-100G.

Talks directly to the Samadhi GenTL producer (``/usr/lib/samadhi_cxp.cti``) via ``ctypes`` so no
``libTUCam.so.1`` or ``TUCam.py`` is required on Linux.
"""

import ctypes
import struct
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
_DEVICE_INFO_SERIAL_NUMBER = 7

# L5514 Pro-100G GenICam big-endian 32-bit registers (from Leo5514_CXP.xml)
_REG_ACQ_START = 0xA000
_REG_WIDTH = 0xA004
_REG_HEIGHT = 0xA008
_REG_PIXEL_FORMAT = 0xA018
_REG_ACQ_MODE = 0xA028
_REG_FRAME_RATE = 0xA034
_REG_EXPOSURE_TIME = 0xA038
_REG_ACQ_STOP = 0xA080
_REG_WIDTH_MAX = 0xA078
_REG_HEIGHT_MAX = 0xA07C
_REG_SENSOR_OP_MODE = 0xA148
_REG_BINNING = 0xA184
_REG_TRIGGER_MODE = 0xA200
_REG_TRIGGER_EXP_TYPE = 0xA204
_REG_TRIGGER_EDGE = 0xA208

_PIXEL_FORMAT_TO_HW: dict[PixelFormat, tuple[int, int]] = {
    "MONO8": (3, 0x0101),  # Speed + Mono8
    "MONO10": (3, 0x0102),  # Speed + Mono10
    "MONO12": (1, 0x0103),  # Standard + Mono12
    "MONO16": (0, 0x0105),  # Dynamic + Mono16
}
_HW_TO_PIXEL_FORMAT: dict[int, PixelFormat] = {hw: fmt for fmt, (_, hw) in _PIXEL_FORMAT_TO_HW.items()}

_BINNING_TO_HW: dict[int, int] = {1: 0, 2: 1, 4: 3}
_HW_TO_BINNING: dict[int, int] = {hw: b for b, hw in _BINNING_TO_HW.items()}

_ACQ_MODE_CONTINUOUS = 1
_TRIGGER_MODE_FREE_RUNNING = 0
_TRIGGER_MODE_STANDARD = 1
_TRIGGER_EXP_TIMED = 0
_TRIGGER_EDGE_RISING = 0
_TRIGGER_EDGE_FALLING = 1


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

    def read_u32(self, addr: int) -> int:
        buf = ctypes.create_string_buffer(4)
        sz = ctypes.c_size_t(4)
        _check(f"GCReadPort({addr:#x})", self._cti.GCReadPort(self._port, ctypes.c_uint64(addr), buf, ctypes.byref(sz)))
        return int(struct.unpack(">I", buf.raw)[0])

    def write_u32(self, addr: int, value: int) -> None:
        buf = ctypes.create_string_buffer(struct.pack(">I", value), 4)
        sz = ctypes.c_size_t(4)
        _check(
            f"GCWritePort({addr:#x})",
            self._cti.GCWritePort(self._port, ctypes.c_uint64(addr), buf, ctypes.byref(sz)),
        )

    def read_f32(self, addr: int) -> float:
        buf = ctypes.create_string_buffer(4)
        sz = ctypes.c_size_t(4)
        _check(f"GCReadPort({addr:#x})", self._cti.GCReadPort(self._port, ctypes.c_uint64(addr), buf, ctypes.byref(sz)))
        return float(struct.unpack(">f", buf.raw)[0])

    def write_f32(self, addr: int, value: float) -> None:
        buf = ctypes.create_string_buffer(struct.pack(">f", value), 4)
        sz = ctypes.c_size_t(4)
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
        buffer_count: int = 4,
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
        self._trigger_mode = _TRIGGER_MODE_FREE_RUNNING
        self._trigger_edge = _TRIGGER_EDGE_RISING

        _check("GCInitLib", self._cti.GCInitLib())
        try:
            self._open_device(index=index, serial_number=serial_number)
        except Exception:
            self._cleanup_handles()
            raise

        self._reg.write_u32(_REG_BINNING, _BINNING_TO_HW[1])
        self._apply_pixel_format("MONO16")
        self._sensor_size = IVec2D(
            y=self._reg.read_u32(_REG_HEIGHT_MAX),
            x=self._reg.read_u32(_REG_WIDTH_MAX),
        )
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

        candidates: list[tuple[ctypes.c_void_p, bytes, str]] = []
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
                ser_buf = ctypes.create_string_buffer(256)
                ser_sz = ctypes.c_size_t(256)
                dtype = ctypes.c_int32()
                ret = cti.IFGetDeviceInfo(
                    iface,
                    dev_id,
                    ctypes.c_int32(_DEVICE_INFO_SERIAL_NUMBER),
                    ctypes.byref(dtype),
                    ser_buf,
                    ctypes.byref(ser_sz),
                )
                ser = ser_buf.value.decode(errors="replace") if ret == 0 else ""
                candidates.append((iface, dev_id.value, ser))
            if not candidates or candidates[-1][0] is not iface:
                cti.IFClose(iface)

        if not candidates:
            raise RuntimeError("No Tucsen GenTL cameras found")

        if serial_number is not None:
            match = next((c for c in candidates if c[2] == serial_number), None)
            if match is None:
                found = [c[2] for c in candidates]
                for iface, _, _ in candidates:
                    with suppress(Exception):
                        cti.IFClose(iface)
                raise RuntimeError(f"Tucsen GenTL camera serial {serial_number!r} not found (found {found})")
            chosen_iface, chosen_dev_id, self._cti_serial = match
        else:
            if index >= len(candidates):
                for iface, _, _ in candidates:
                    with suppress(Exception):
                        cti.IFClose(iface)
                raise RuntimeError(f"Tucsen GenTL camera index {index} not found ({len(candidates)} connected)")
            chosen_iface, chosen_dev_id, self._cti_serial = candidates[index]

        for iface, _, _ in candidates:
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

    @property
    def sensor_size_px(self) -> IVec2D:
        return self._sensor_size

    @property
    def pixel_size_um(self) -> Vec2D:
        return self._pixel_size_um

    @enumerated(options=["MONO8", "MONO10", "MONO12", "MONO16"])
    def pixel_format(self) -> PixelFormat:
        hw_fmt = self._reg.read_u32(_REG_PIXEL_FORMAT)
        return _HW_TO_PIXEL_FORMAT.get(hw_fmt, "MONO16")

    @pixel_format.setter
    def pixel_format(self, pixel_format: str) -> None:
        fmt = pixel_format.upper()
        if fmt not in _PIXEL_FORMAT_TO_HW:
            raise ValueError(f"Unsupported pixel format {pixel_format!r}; expected one of {list(_PIXEL_FORMAT_TO_HW)}")
        self._apply_pixel_format(fmt)  # type: ignore[arg-type]

    @numeric_int(options=[1, 2, 4])
    def binning(self) -> int:
        hw_bin = self._reg.read_u32(_REG_BINNING)
        return _HW_TO_BINNING.get(hw_bin, 1)

    @binning.setter
    def binning(self, binning: int) -> None:
        if binning not in _BINNING_TO_HW:
            raise ValueError(f"Unsupported binning {binning}; expected one of {list(_BINNING_TO_HW)}")
        self._reg.write_u32(_REG_BINNING, _BINNING_TO_HW[binning])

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

    def _get_roi(self) -> SensorROI:
        return SensorROI(w=self._sensor_size.x, h=self._sensor_size.y)

    def _set_roi(self, roi: SensorROI) -> None:
        del roi  # roi_grid pins the ROI to the full sensor

    @property
    def roi_grid(self) -> ROIGrid:
        size = self._sensor_size
        return ROIGrid(h=IntRange(min=size.x, max=size.x), v=IntRange(min=size.y, max=size.y))

    @property
    def stream_info(self) -> StreamInfo | None:
        if self._frames_grabbed < 0:
            return None
        return StreamInfo(
            frame_index=self._frames_grabbed,
            input_buffer_size=len(self._buffers),
            output_buffer_size=0,
            dropped_frames=0,
            frame_rate_fps=0.0,
            data_rate_mbs=0.0,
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
        self._apply_pixel_format(self.pixel_format)
        self._reg.write_u32(_REG_BINNING, _BINNING_TO_HW[self.binning])
        self._reg.write_u32(_REG_ACQ_MODE, _ACQ_MODE_CONTINUOUS)
        self._reg.write_u32(_REG_TRIGGER_MODE, self._trigger_mode)
        self._reg.write_u32(_REG_TRIGGER_EXP_TYPE, _TRIGGER_EXP_TIMED)
        self._reg.write_u32(_REG_TRIGGER_EDGE, self._trigger_edge)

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

    def close(self) -> None:
        self.stop()
        self._cleanup_handles()


__all__ = ["TucsenGenTLCamera"]
