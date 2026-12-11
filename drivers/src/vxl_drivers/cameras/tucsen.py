"""Tucsen sCMOS camera driver on the TUCam SDK, written for the Libra 5514.

Needs Tucsen's ctypes wrapper ``TUCam.py``, which ships with the TUCam SDK and is not on PyPI. Put its
directory on ``PYTHONPATH``; it loads ``libTUCam.so.1`` on Linux and ``./lib/x64/TUCam.dll`` (relative to the
working directory) on Windows. It is imported only when the camera is built, so Voxel runs without it.

Scope: full-sensor frames, no binning, 16-bit output, exposure set in software and each frame started by an
external TTL edge (TUCam "standard" trigger mode), matching how Voxel's DAQ triggers its other cameras.
"""

import ctypes
from importlib import import_module
from typing import Any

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

FRAME_TIMEOUT_MS = 10_000


class TucsenCamera(Camera):
    """Tucsen camera (Libra 5514) driven through TUCam's classic capture API."""

    def __init__(
        self,
        uid: str,
        index: int = 0,
        pixel_size_um: Vec2D | tuple[float, float] | list[float] | str = (5.5, 5.5),
    ) -> None:
        super().__init__(uid=uid)
        self._sdk: Any = import_module("TUCam")
        self._pixel_size_um = pixel_size_um if isinstance(pixel_size_um, Vec2D) else Vec2D.parse(pixel_size_um)
        self._frame: Any = None
        self._frames_grabbed = -1  # -1 while not acquiring

        sdk = self._sdk
        self._init = sdk.TUCAM_INIT(0, b"./")
        # Newer SDKs take an enumeration timeout (ms); older ones ignore the extra cdecl argument.
        sdk.TUCAM_Api_Init(ctypes.pointer(self._init), 5000)
        if index >= self._init.uiCamCount:
            sdk.TUCAM_Api_Uninit()
            raise RuntimeError(f"Tucsen camera index {index} not found ({self._init.uiCamCount} connected)")
        opened = sdk.TUCAM_OPEN(index, 0)
        sdk.TUCAM_Dev_Open(ctypes.pointer(opened))
        if not opened.hIdxTUCam:
            sdk.TUCAM_Api_Uninit()
            raise RuntimeError(f"Failed to open Tucsen camera {index}")
        self._handle = opened.hIdxTUCam

        info = sdk.TUCAM_IDINFO
        self._sensor_size = IVec2D(y=self._info(info.TUIDI_CURRENT_HEIGHT), x=self._info(info.TUIDI_CURRENT_WIDTH))
        # Keep the camera's own trigger delay; exposure comes from exposure_time_ms, one frame per edge.
        self._trigger = sdk.TUCAM_TRIGGER_ATTR()
        self._call("Cap_GetTrigger", ctypes.pointer(self._trigger))
        self._trigger.nExpMode = sdk.TUCAM_TRIGGER_EXP.TUCTE_EXPTM.value
        self._trigger.nBufFrames = 1
        self.log.info(f"Opened Tucsen camera {index}: sensor {self._sensor_size.x}x{self._sensor_size.y}")

    def _call(self, name: str, *args: Any) -> None:
        ret = getattr(self._sdk, f"TUCAM_{name}")(self._handle, *args)
        if getattr(ret, "value", ret) != self._sdk.TUCAMRET.TUCAMRET_SUCCESS.value:
            raise RuntimeError(f"TUCAM_{name} failed: {ret}")

    def _info(self, info_id: Any) -> int:
        value = self._sdk.TUCAM_VALUE_INFO(info_id.value, 0, None, 0)
        self._call("Dev_GetInfo", ctypes.pointer(value))
        return int(value.nValue)

    @property
    def sensor_size_px(self) -> IVec2D:
        return self._sensor_size

    @property
    def pixel_size_um(self) -> Vec2D:
        return self._pixel_size_um

    @enumerated(options=["MONO16"])
    def pixel_format(self) -> PixelFormat:
        return "MONO16"

    @pixel_format.setter
    def pixel_format(self, pixel_format: str) -> None:
        if pixel_format != "MONO16":
            raise ValueError("Tucsen driver only supports MONO16")

    @numeric_int(options=[1])
    def binning(self) -> int:
        return 1

    @binning.setter
    def binning(self, binning: int) -> None:
        if binning != 1:
            raise ValueError("Tucsen driver does not support binning")

    @numeric(minimum=0.002, maximum=10_000.0, step=0.001)
    def exposure_time_ms(self) -> float:
        value = ctypes.c_double()
        self._call("Prop_GetValue", self._sdk.TUCAM_IDPROP.TUIDP_EXPOSURETM.value, ctypes.pointer(value), 0)
        return value.value

    @exposure_time_ms.setter
    def exposure_time_ms(self, exposure_time_ms: float) -> None:
        self._call("Prop_SetValue", self._sdk.TUCAM_IDPROP.TUIDP_EXPOSURETM.value, ctypes.c_double(exposure_time_ms), 0)

    @numeric()
    @describe(label="Frame Rate", units="Hz", desc="Upper bound from exposure; the DAQ trigger sets the actual rate.")
    def frame_rate_hz(self) -> float:
        return 1000.0 / self.exposure_time_ms

    @frame_rate_hz.setter
    def frame_rate_hz(self, value: float) -> None:
        self.log.warning(f"Ignoring frame rate {value} Hz: the external trigger sets the Tucsen frame rate")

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
            input_buffer_size=0,
            output_buffer_size=0,
            dropped_frames=0,
            frame_rate_fps=0.0,
            data_rate_mbs=0.0,
        )

    def _configure_trigger_mode(self, mode: TriggerMode) -> None:
        modes = self._sdk.TUCAM_CAPTURE_MODES
        self._trigger.nTgrMode = (
            modes.TUCCM_TRIGGER_STANDARD if mode == TriggerMode.ON else modes.TUCCM_SEQUENCE
        ).value

    def _configure_trigger_polarity(self, polarity: TriggerPolarity) -> None:
        edges = self._sdk.TUCAM_TRIGGER_EDGE
        rising = polarity == TriggerPolarity.RISING_EDGE
        self._trigger.nEdgeMode = (edges.TUCTD_RISING if rising else edges.TUCTD_FAILING).value

    def _allocate_buffer(self) -> None:
        """No-op: _start allocates after setting the trigger, in the order of Tucsen's trigger sample."""

    def _start(self, frame_count: int | None = None) -> None:
        del frame_count  # frames are paced by the external trigger
        sdk = self._sdk
        self._call("Cap_SetTrigger", self._trigger)
        self._frame = sdk.TUCAM_FRAME()
        self._frame.pBuffer = 0
        self._frame.ucFormatGet = sdk.TUFRM_FORMATS.TUFRM_FMT_USUAl.value
        self._frame.uiRsdSize = 1
        self._call("Buf_Alloc", ctypes.pointer(self._frame))
        self._call("Cap_Start", self._trigger.nTgrMode)
        self._frames_grabbed = 0

    def _grab_frame(self, out: np.ndarray) -> None:
        frame = self._frame  # local: stop() on another thread aborts the wait and clears self._frame
        if frame is None:
            raise RuntimeError("Tucsen camera not started")
        self._call("Buf_WaitForFrame", ctypes.pointer(frame), FRAME_TIMEOUT_MS)
        if frame.uiImgSize != out.nbytes:
            raise RuntimeError(
                f"Tucsen frame is {frame.uiImgSize} B ({frame.usWidth}x{frame.usHeight}, {frame.ucElemBytes} B/px); "
                f"expected {out.nbytes} B for {out.shape} {out.dtype}"
            )
        ctypes.memmove(out.ctypes.data, frame.pBuffer + frame.usHeader, out.nbytes)
        self._frames_grabbed += 1

    def stop(self) -> None:
        if self._frame is None:
            return
        self._call("Buf_AbortWait")
        self._call("Cap_Stop")
        self._call("Buf_Release")
        self._frame = None
        self._frames_grabbed = -1

    def close(self) -> None:
        self.stop()
        self._call("Dev_Close")
        self._sdk.TUCAM_Api_Uninit()


__all__ = ["TucsenCamera"]
