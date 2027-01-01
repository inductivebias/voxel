"""In-flight Straight-to-GPU resampling pipeline running inside the camera subprocess."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numba import cuda
from ome_zarr_writer import OMEZarrWriter, UVec3D, Vec3D, WriterConfig
from ome_zarr_writer.array.base import ArrayWriter
from ome_zarr_writer.resample import (
    Projection,
    _OverviewAccumulator,
    _reverse_pass_positions,
    _write_overview_outputs,
    row_delays,
)
from ome_zarr_writer.resample_gpu import StreamingCudaResampler
from ome_zarr_writer.storage import Local
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from ome_zarr_writer.preprocess import PreprocessConfig

log = logging.getLogger(__name__)


class StopGrabbingError(Exception):
    """Raised by ``acquire_buffer`` when ``stop_accepting_frames`` ends a full-pool wait cleanly."""


class PictureMeta(BaseModel, frozen=True):
    """Serializable 2D projection metadata returned from the camera subprocess for ``tform_track.json``."""

    target: str
    dropped_axis: Literal["x", "y", "z"]
    pixel_to_um: list[list[float]]
    averaged_um: tuple[float, float, float]
    resampled_to_um: float | None = None

    @classmethod
    def from_projection(cls, proj: Projection | None) -> PictureMeta | None:
        if proj is None:
            return None
        return cls(
            target=str(proj.target),
            dropped_axis=proj.dropped_axis,
            pixel_to_um=proj.pixel_to_um.tolist(),
            averaged_um=proj.averaged_um,
            resampled_to_um=proj.resampled_to_um,
        )

    def to_projection(self) -> Projection:
        return Projection(
            target=Path(self.target),
            dropped_axis=self.dropped_axis,
            pixel_to_um=np.asarray(self.pixel_to_um, dtype=np.float64),
            averaged_um=self.averaged_um,
            resampled_to_um=self.resampled_to_um,
        )


class LiveResamplePlan(BaseModel, frozen=True):
    """Pre-computed C1 output geometry & timing spec passed to ``CameraHandle.open_stack``."""

    matrix: list[list[float]]
    keystone_coeffs: list[float] | None = None
    c1_shape: tuple[int, int, int]
    c1_voxel_size: tuple[float, float, float]
    c1_origin: tuple[float, float, float] | None = None
    c1_shear_xz: float = 0.0
    c1_shear_yz: float = 0.0
    first_plane: int
    n_planes: int
    first_boundary: float
    plane_spacing: float
    direction: Literal[1, -1] = 1
    planned_speed: float
    exposure_s: float
    delta_s: float = 0.0
    line_time_s: float = 0.0
    readout_order: Literal["top_down", "bottom_up", "center_out"] = "top_down"
    cval: float = 0.0
    save_2d_image: bool = True
    overview_pixel_um: float = 1.0
    overview_drop_axis: Literal["x", "y", "z"] = "y"
    image_2d_target: str | None = None
    overview_target: str | None = None
    reverse_pass: bool = False
    source_z_um: float = 0.0
    output_frame: Literal["stage", "camera"] = "stage"
    camera_frame_matrix: list[list[float]] | None = None
    stage_frame_matrix: list[list[float]] | None = None
    geometry_source: str = "calibrated"
    calibration_id: str | None = None
    calibration_sha256: str | None = None
    keystone_applied: bool = False
    stage_axes: tuple[str, str, str] | None = None
    row_timing_source: str = "nominal"
    raw_voxel_yx: tuple[float, float] = (1.0, 1.0)


class LiveResampleResult(BaseModel, frozen=True):
    """Summary returned by ``CameraHandle.finish_live_resample`` once the GPU worker drains."""

    planes_written: int
    frames_used: int
    frames_skipped: list[int]
    open_slots: int
    open_planes: int
    image_2d_target: str | None = None
    overview_target: str | None = None
    image_2d_meta: PictureMeta | None = None
    overview_meta: PictureMeta | None = None
    source_shape_zyx: tuple[int, int, int]
    source_voxel_zyx: tuple[float, float, float]
    acquisition_record_dict: dict[str, Any] | None = None


class LiveResamplePipeline:
    """Dedicated CUDA worker thread bridging camera raw-frame capture to the C1 ``OMEZarrWriter``.

    All CUDA allocations, H2D uploads, fused preprocess + splat launches, and device releases stay on
    the single worker thread so the CUDA context never crosses threads.
    """

    def __init__(
        self,
        *,
        plan: LiveResamplePlan,
        raw_shape: tuple[int, int],
        preprocess: PreprocessConfig,
        writer: OMEZarrWriter,
        writer_config: WriterConfig,
        ram_budget_bytes: int,
        on_plane: Callable[[Any, int], None] | None = None,
        preview_max_hz: float = 20.0,
    ) -> None:
        self._plan = plan
        self._raw_shape = raw_shape
        self._preprocess = preprocess
        self._writer = writer
        self._writer_config = writer_config
        self._dtype = writer_config.dtype.dtype
        self._on_plane = on_plane
        self._preview_min_interval_s = 1.0 / preview_max_hz if preview_max_hz > 0 else 0.0
        self._last_preview_t = float("-inf")
        self._last_preview_idx = -1

        binned_h = max(1, raw_shape[0] // preprocess.bin_y)
        self._row_delay_s = row_delays(binned_h, plan.line_time_s, plan.readout_order)
        self._max_row_delay = float(np.max(self._row_delay_s)) if self._row_delay_s.size else 0.0

        frame_nbytes = max(1, raw_shape[0] * raw_shape[1] * self._dtype.itemsize)
        # Keep raw-frame queue comfortably bounded within 25% of this camera's RAM budget (min 64, max 8192 frames).
        self._max_bufs = min(8192, max(64, int(ram_budget_bytes * 0.25 // frame_nbytes)))
        self._max_pinned = min(32, self._max_bufs)
        self._allocated_bufs = 0
        self._free_bufs: deque[np.ndarray] = deque()
        self._pending_frames: deque[tuple[np.ndarray, int, int]] = deque()  # (buf, stack_idx, frame_number)

        self._cond = threading.Condition()
        self._exposure_s: list[float] = []
        self._pending_enc: list[tuple[np.ndarray, np.ndarray]] = []
        self._eof_frames = False
        self._stop_accepting = False
        self._eof_timing = False
        self._abort = False
        self._error: BaseException | None = None
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None

        self._planes_written = 0
        self._frames_used = 0
        self._frames_skipped: list[int] = []
        self._open_slots = 0
        self._open_planes = 0
        self._image_2d_written: str | None = None
        self._overview_written: str | None = None
        self._image_2d_meta: PictureMeta | None = None
        self._overview_written_meta: PictureMeta | None = None

        self._thread = threading.Thread(target=self._run, name="direct-gpu-resample", daemon=True)
        self._thread.start()
        self._ready_event.wait()
        if self._init_error is not None:
            self._thread.join(timeout=5.0)
            raise self._init_error

    @property
    def error(self) -> BaseException | None:
        return self._error

    def acquire_buffer(self) -> np.ndarray:
        """Obtain a raw-frame buffer for ``grab_frame(out=...)``, applying backpressure if the pool is full."""
        with self._cond:
            while True:
                if self._error is not None:
                    raise RuntimeError(f"Direct GPU resample worker failed: {self._error}") from self._error
                if self._abort:
                    raise RuntimeError("Direct GPU resample pipeline aborted")
                if self._stop_accepting:
                    raise StopGrabbingError
                if self._free_bufs:
                    return self._free_bufs.popleft()
                if self._allocated_bufs < self._max_bufs:
                    self._allocated_bufs += 1
                    return np.empty(self._raw_shape, dtype=self._dtype)
                self._cond.wait(timeout=0.05)

    def stop_accepting_frames(self) -> None:
        """Unblock any full-pool wait in ``acquire_buffer`` without discarding already-queued frames."""
        with self._cond:
            self._stop_accepting = True
            self._cond.notify_all()

    def release_unused_buffer(self, buf: np.ndarray) -> None:
        """Return a buffer that was acquired before a cancelled/failed grab."""
        with self._cond:
            self._free_bufs.append(buf)
            self._cond.notify_all()

    def submit_frame(self, buf: np.ndarray, stack_index: int, frame_number: int) -> None:
        """Enqueue one grabbed raw frame for GPU preprocessing and resampling."""
        with self._cond:
            if self._error is not None:
                self._free_bufs.append(buf)
                raise RuntimeError(f"Direct GPU resample worker failed: {self._error}") from self._error
            if self._abort:
                self._free_bufs.append(buf)
                return
            self._pending_frames.append((buf, stack_index, frame_number))
            self._cond.notify_all()

    def mark_frames_done(self) -> None:
        """Signal that the camera grab loop has stopped producing frames."""
        with self._cond:
            self._eof_frames = True
            self._cond.notify_all()

    def push_timing(
        self,
        exposure_s: list[float],
        encoder_t_s: list[float],
        encoder_um: list[float],
    ) -> None:
        """Append incremental DAQ timing drained while the stage is moving."""
        with self._cond:
            if self._abort:
                return
            if exposure_s:
                self._exposure_s.extend(exposure_s)
            if encoder_t_s:
                self._pending_enc.append(
                    (np.asarray(encoder_t_s, dtype=np.float64), np.asarray(encoder_um, dtype=np.float64))
                )
            self._cond.notify_all()

    def finish(
        self,
        exposure_s: list[float],
        encoder_t_s: list[float],
        encoder_um: list[float],
        *,
        frames_delivered: int,
        acquisition_record_dict: dict[str, Any] | None = None,
    ) -> LiveResampleResult:
        """Deliver final authoritative DAQ timing, wait for the GPU worker to drain C1, and return stats."""
        with self._cond:
            if len(exposure_s) > len(self._exposure_s):
                self._exposure_s.extend(exposure_s[len(self._exposure_s) :])
            if encoder_t_s:
                self._pending_enc.append(
                    (np.asarray(encoder_t_s, dtype=np.float64), np.asarray(encoder_um, dtype=np.float64))
                )
            self._eof_frames = True
            self._eof_timing = True
            self._cond.notify_all()
        self._thread.join()
        if self._error is not None:
            raise RuntimeError(f"Direct GPU resample failed: {self._error}") from self._error
        binned_h = max(1, self._raw_shape[0] // self._preprocess.bin_y)
        binned_w = max(1, self._raw_shape[1] // self._preprocess.bin_x)
        raw_vy, raw_vx = self._plan.raw_voxel_yx
        return LiveResampleResult(
            planes_written=self._planes_written,
            frames_used=self._frames_used,
            frames_skipped=list(self._frames_skipped),
            open_slots=self._open_slots,
            open_planes=self._open_planes,
            image_2d_target=self._image_2d_written,
            overview_target=self._overview_written,
            image_2d_meta=self._image_2d_meta,
            overview_meta=self._overview_written_meta,
            source_shape_zyx=(frames_delivered, binned_h, binned_w),
            source_voxel_zyx=(
                self._plan.plane_spacing,
                raw_vy * self._preprocess.bin_y,
                raw_vx * self._preprocess.bin_x,
            ),
            acquisition_record_dict=acquisition_record_dict,
        )

    def abort(self) -> None:
        """Cancel the worker thread promptly and release all GPU memory."""
        with self._cond:
            self._abort = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=10.0)

    def _emit_plane(self, plane: np.ndarray, overview: _OverviewAccumulator | None) -> None:
        with self._writer.new_frame() as slot:
            slot[...] = plane
        if overview is not None:
            overview.add(plane)
        plane_idx = self._planes_written
        self._planes_written += 1
        if self._on_plane is not None:
            now = time.monotonic()
            if (now - self._last_preview_t) >= self._preview_min_interval_s:
                self._last_preview_t = now
                self._last_preview_idx = plane_idx
                self._on_plane(self._writer.latest_frame(), plane_idx)

    def _flush_final_preview(self) -> None:
        if (
            self._on_plane is not None
            and self._planes_written > 0
            and self._last_preview_idx != self._planes_written - 1
        ):
            self._last_preview_idx = self._planes_written - 1
            self._on_plane(self._writer.latest_frame(), self._last_preview_idx)

    def _write_2d_outputs(self, overview: _OverviewAccumulator) -> None:
        plan = self._plan
        voxel = UVec3D(z=plan.c1_voxel_size[0], y=plan.c1_voxel_size[1], x=plan.c1_voxel_size[2])
        origin = (
            Vec3D(z=plan.c1_origin[0], y=plan.c1_origin[1], x=plan.c1_origin[2])
            if plan.c1_origin is not None
            else Vec3D(z=0.0, y=0.0, x=0.0)
        )
        positions = (
            _reverse_pass_positions(
                self._writer_config,
                source_z=plan.source_z_um,
                n_planes=plan.n_planes,
                plane_spacing=plan.plane_spacing,
            )
            if plan.reverse_pass
            else None
        )
        image_2d, overview_2d = _write_overview_outputs(
            overview,
            voxel=voxel,
            origin=origin,
            config=self._writer_config,
            positions=positions,
            backend=ArrayWriter.Backend.TS,
            image_2d_storage=Local(target=Path(plan.image_2d_target)) if plan.image_2d_target else None,
            overview_storage=Local(target=Path(plan.overview_target)) if plan.overview_target else None,
            overview_pixel_um=plan.overview_pixel_um,
        )
        self._image_2d_written = None if image_2d is None else str(image_2d.target)
        self._overview_written = None if overview_2d is None else str(overview_2d.target)
        self._image_2d_meta = PictureMeta.from_projection(image_2d)
        self._overview_written_meta = PictureMeta.from_projection(overview_2d)

    def _preallocate_pinned_buffers(self) -> None:
        for _ in range(self._max_pinned):
            try:
                pinned = cuda.pinned_array(self._raw_shape, dtype=self._dtype.type)  # type: ignore[arg-type]
            except Exception:
                break
            self._free_bufs.append(pinned)
            self._allocated_bufs += 1

    def _run(self) -> None:  # noqa: C901
        plan = self._plan
        resampler: StreamingCudaResampler | None = None
        try:
            ks = None if plan.keystone_coeffs is None else np.asarray(plan.keystone_coeffs, dtype=np.float64)
            resampler = StreamingCudaResampler(
                self._raw_shape,
                np.asarray(plan.matrix, dtype=np.float64),
                plan.c1_shape,
                first_plane=plan.first_plane,
                n_planes=plan.n_planes,
                first_boundary=plan.first_boundary,
                plane_spacing=plan.plane_spacing,
                direction=plan.direction,
                planned_speed=plan.planned_speed,
                exposure_s=plan.exposure_s,
                preprocess=self._preprocess,
                row_delay_s=self._row_delay_s,
                delta_s=plan.delta_s,
                dtype=self._dtype,
                cval=plan.cval,
                keystone=ks,
            )
            self._open_slots = resampler.n_slots
            self._open_planes = resampler.open_planes
            self._preallocate_pinned_buffers()
        except BaseException as exc:
            self._init_error = exc
            self._error = exc
            self._ready_event.set()
            return
        self._ready_event.set()

        overview = (
            _OverviewAccumulator(plan.overview_drop_axis, plan.c1_shape)
            if plan.save_2d_image and (plan.image_2d_target or plan.overview_target)
            else None
        )
        try:
            while True:
                enc_chunks: list[tuple[np.ndarray, np.ndarray]] = []
                work_item: tuple[np.ndarray, int, int, float | None] | None = None
                with self._cond:
                    if self._abort:
                        return
                    if self._pending_enc:
                        enc_chunks, self._pending_enc = self._pending_enc, []
                for enc_t, enc_um in enc_chunks:
                    resampler.append_encoder_trace(enc_t, enc_um)

                with self._cond:
                    if self._abort:
                        return
                    if self._pending_enc:
                        continue
                    if self._pending_frames:
                        buf, stack_idx, frame_num = self._pending_frames[0]
                        exp_idx = frame_num - 1
                        if 0 <= exp_idx < len(self._exposure_s):
                            t_start = self._exposure_s[exp_idx]
                            need_t = t_start + plan.exposure_s + plan.delta_s + self._max_row_delay
                            if resampler.latest_encoder_time_s >= need_t or self._eof_timing:
                                self._pending_frames.popleft()
                                work_item = (buf, stack_idx, frame_num, t_start)
                        elif self._eof_timing:
                            self._pending_frames.popleft()
                            work_item = (buf, stack_idx, frame_num, None)
                    elif self._eof_frames and self._eof_timing:
                        break
                    if work_item is None:
                        self._cond.wait(timeout=0.05)
                        continue

                buf, stack_idx, _frame_num, t_start = work_item
                try:
                    if t_start is None:
                        self._frames_skipped.append(stack_idx)
                    else:
                        t_end = t_start + plan.exposure_s
                        for plane in resampler.splat_raw_frame(buf, t_start, t_end):
                            self._emit_plane(plane, overview)
                finally:
                    with self._cond:
                        self._free_bufs.append(buf)
                        self._cond.notify_all()

            for plane in resampler.close_all():
                if self._abort:
                    return
                self._emit_plane(plane, overview)
            self._flush_final_preview()
            self._frames_used = resampler.frames_used

            if overview is not None and not self._abort:
                self._write_2d_outputs(overview)
        except BaseException as exc:
            log.exception("Direct GPU resample worker failed")
            with self._cond:
                self._error = exc
                self._cond.notify_all()
        finally:
            if resampler is not None:
                resampler.release_device_buffers()
            with self._cond:
                self._free_bufs.clear()
                self._pending_frames.clear()
                self._cond.notify_all()
