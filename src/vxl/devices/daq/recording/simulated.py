"""Simulated position recorder that synthesizes the ideal pass for each arm request."""

import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np

from .base import PassAssociator, PositionRecorder, RecordedPass, RecorderArm
from .free_run import FreeRunArm, FreeRunRecording, FreeRunTracker

_RATE_HZ = 10_000.0
# Stationary samples before the motion start, and samples recorded after the pass.
_LEAD_SAMPLES = 100
_TAIL_SAMPLES = 100
_BLOCK_SAMPLES = 10_000
# Free-run cameras start exposing this many samples after arm, before the motion start.
_FREE_RUN_FIRST_EXPOSURE = 10
# Samples each simulated stage TTL pulse stays high (the DI task needs at least two).
_TTL_HIGH_SAMPLES = 2


class SimulatedPositionRecorder(PositionRecorder):
    """In-memory recorder whose pass is synthesized at ``finish`` and validated like hardware.

    The encoder rests at ``origin`` until the motion sample, then moves at ``speed``,
    quantized to one X4 count (``edge_spacing / 4``). Exposure ``k`` of every marker lands
    on the first sample at or past ``first_exposure[0] + edge_spacing / 2 + k * spacing``,
    so the first-exposure window must be at least half an edge wide to validate.
    ``missing_frames`` maps a marker to 0-based frames whose exposure never arrives.

    A free-run pass moves the same way from ``origin`` until one plane past the last
    boundary. Each marker in ``frame_period_s`` exposes every that many seconds from sample
    10; a ``ttl_line`` among ``clock_lines`` pulses ``ttl_delay_s`` after the encoder reaches
    each plane boundary, as an encoder divider would.
    """

    def __init__(
        self,
        uid: str,
        *,
        markers: Mapping[str, str],
        encoder_a: str = "pfi1",
        filter_us: float = 0.0,
        missing_frames: Mapping[str, Collection[int]] | None = None,
        clock_lines: Sequence[str] = (),
        frame_period_s: Mapping[str, float] | None = None,
        ttl_delay_s: float = 0.0,
    ) -> None:
        super().__init__(uid=uid, markers=markers, encoder_a=encoder_a, filter_s=filter_us * 1e-6)
        self._missing = {name: frozenset(frames) for name, frames in (missing_frames or {}).items()}
        if unknown := sorted(set(self._missing) - set(self._markers)):
            raise ValueError(f"{uid}: missing_frames names unknown markers {unknown}")
        self._periods = dict(frame_period_s or {})
        if unknown := sorted(set(self._periods) - set(self._markers)):
            raise ValueError(f"{uid}: frame_period_s names unknown markers {unknown}")
        if any(not (math.isfinite(period) and period > 0) for period in self._periods.values()):
            raise ValueError(f"{uid}: frame periods must be finite and positive")
        if not (math.isfinite(ttl_delay_s) and ttl_delay_s >= 0):
            raise ValueError(f"{uid}: ttl_delay_s must be finite and non-negative")
        self._lines = tuple(clock_lines)
        self._ttl_delay_s = ttl_delay_s
        self._request: RecorderArm | FreeRunArm | None = None
        self._associator: PassAssociator | FreeRunTracker | None = None
        self._moving = False

    @property
    def sample_rate_hz(self) -> float:
        return _RATE_HZ

    @property
    def is_recording(self) -> bool:
        return self._request is not None

    def arm_free_run(self, request: FreeRunArm) -> None:
        if self._request is not None:
            raise RuntimeError(f"{self.uid}: a pass is already recording; finish or abort it first")
        if unperiodic := sorted(set(request.max_frames) - set(self._periods)):
            raise ValueError(f"{self.uid}: no simulated frame period for markers {unperiodic}")
        self._associator = FreeRunTracker(
            request,
            list(self._markers),
            rate_hz=_RATE_HZ,
            filter_s=self.filter_s if request.filter_s is None else request.filter_s,
            filter_clock_s=0.0,
            lines=self._lines,
        )
        self._request = request
        self._moving = False

    def finish_free_run(self, timeout_s: float) -> FreeRunRecording:
        del timeout_s  # the pass is synthesized instantly
        request, tracker, moving = self._request, self._associator, self._moving
        if not isinstance(request, FreeRunArm) or not isinstance(tracker, FreeRunTracker):
            raise RuntimeError(f"{self.uid}: finish_free_run requires an armed free-run pass")
        self.abort()

        step = request.edge_spacing / 4
        last = request.boundaries[-1] + request.direction * request.plane_spacing
        travel_s = abs(last - request.origin) / request.speed
        total = _LEAD_SAMPLES + _TAIL_SAMPLES + (max(math.ceil(travel_s * _RATE_HZ), 0) if moving else 0)
        index = np.arange(total)
        travel = np.maximum(index - _LEAD_SAMPLES, 0) / _RATE_HZ * request.speed if moving else np.zeros(total)
        positions = request.origin + request.direction * np.floor(travel / step + 1e-9) * step
        exposures = {
            name: _FREE_RUN_FIRST_EXPOSURE
            + np.floor(np.arange(math.ceil(total / (self._periods[name] * _RATE_HZ))) * self._periods[name] * _RATE_HZ)
            for name in request.max_frames
        }
        counts = {
            name: np.searchsorted(exposures[name], index, side="right") if name in exposures else np.zeros(total)
            for name in self._markers
        }
        signed = np.maximum.accumulate(request.direction * positions)
        crossings = np.searchsorted(signed, request.direction * request.boundaries, side="left")
        rises = crossings[crossings < total] + round(self._ttl_delay_s * _RATE_HZ)
        ttl = np.zeros(total, dtype=np.uint8)
        for offset in range(_TTL_HIGH_SAMPLES):
            ttl[np.minimum(rises + offset, total - 1)] = 1
        lines = {line: ttl if line == request.ttl_line else np.zeros(total, dtype=np.uint8) for line in self._lines}
        tracker.mark_motion(_LEAD_SAMPLES)
        for start in range(0, total, _BLOCK_SAMPLES):
            block = slice(start, min(start + _BLOCK_SAMPLES, total))
            tracker.add_block(
                positions[block],
                {name: count[block] for name, count in counts.items()},
                {line: level[block] for line, level in lines.items()},
            )
        return tracker.result(
            {
                "sample_rate_hz": _RATE_HZ,
                "filter_s": self.filter_s if request.filter_s is None else request.filter_s,
                "filter_clock_s": 0.0,
                "encoder_a": self.encoder_a,
                "markers": self.markers,
                "clock_lines": list(self._lines),
            }
        )

    def arm(self, request: RecorderArm) -> None:
        if self._request is not None:
            raise RuntimeError(f"{self.uid}: a pass is already recording; finish or abort it first")
        self._associator = PassAssociator(
            request,
            list(self._markers),
            rate_hz=_RATE_HZ,
            filter_s=self.filter_s if request.filter_s is None else request.filter_s,
            filter_clock_s=0.0,
        )
        self._request = request
        self._moving = False

    def mark_motion(self) -> None:
        if self._associator is None:
            raise RuntimeError(f"{self.uid}: mark_motion requires an armed pass")
        if isinstance(self._associator, PassAssociator):
            self._associator.mark_motion(_LEAD_SAMPLES)
        # A free-run tracker is marked when its pass is synthesized.
        self._moving = True

    def finish(self, timeout_s: float) -> RecordedPass:
        del timeout_s  # the pass is synthesized instantly
        request, associator, moving = self._request, self._associator, self._moving
        if not isinstance(request, RecorderArm) or not isinstance(associator, PassAssociator):
            raise RuntimeError(f"{self.uid}: finish requires an armed pass; a free-run pass ends with finish_free_run")
        self.abort()

        step = request.edge_spacing / 4
        first = request.first_exposure[0] + request.edge_spacing / 2
        targets = {
            name: np.array(
                [first + k * request.spacing for k in range(request.frames) if k not in self._missing.get(name, ())]
            )
            for name in self._markers
        }
        travel_s = (first + (request.frames - 1) * request.spacing + step - request.origin) / request.speed
        total = _LEAD_SAMPLES + _TAIL_SAMPLES + (max(math.ceil(travel_s * _RATE_HZ), 0) if moving else 0)
        for start in range(0, total, _BLOCK_SAMPLES):
            index = np.arange(start, min(start + _BLOCK_SAMPLES, total))
            travel = np.maximum(index - _LEAD_SAMPLES, 0) / _RATE_HZ * request.speed if moving else np.zeros(len(index))
            positions = request.origin + np.floor(travel / step) * step
            counts = {name: np.searchsorted(marks, positions, side="right") for name, marks in targets.items()}
            associator.add_block(positions, counts)
        recorded = associator.result(
            {
                "sample_rate_hz": _RATE_HZ,
                "filter_s": self.filter_s if request.filter_s is None else request.filter_s,
                "filter_clock_s": 0.0,
                "encoder_a": self.encoder_a,
                "markers": self.markers,
            },
            validate=False,
        )
        if recorded.errors:
            raise ValueError("Recorded pass is invalid: " + "; ".join(recorded.violations))
        return recorded

    def abort(self) -> None:
        self._request = None
        self._associator = None
        self._moving = False


__all__ = ["SimulatedPositionRecorder"]
