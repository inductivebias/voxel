"""Free-run recording: every exposure, the encoder trace and the stage TTLs on one sample clock.

In a free-run pass the cameras expose on their own timers while the stage moves, so nothing
here expects a number of exposures or a spacing between them. :class:`FreeRunTracker` keeps,
on the recorder's sample clock (t = 0 at the first sample):

- the time of every Expose Out rising edge per camera (marker),
- the encoder trace, stored at the samples where the count changes,
- the rising edges of an optional digital input carrying the stage TTL, and
- virtual TTLs: the first sample at which the encoder reaches each plane boundary.

:func:`match_frames` then places each frame a camera delivered on its Expose Out edge by the
camera's own frame number, recording frames that never arrived and leaving frames it cannot
place untimed (NaN) instead of guessing.

Nothing in this module touches hardware; NI and simulated recorders feed it sample blocks.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, Field, model_validator

# A free-running camera's Expose Out interval is steady; an interval this far from a whole
# number of periods cannot be explained by missing or spurious edges.
_PERIOD_TOLERANCE = 0.25
# DI TTLs kept beyond the planned boundaries, so a divider that runs on past the window
# is reported rather than silently cut.
_TTL_SLACK = 16
_WHOLE_COUNTS_TOLERANCE = 1e-9


class FreeRunArm(BaseModel, frozen=True, allow_inf_nan=False):
    """One free-run pass, in the stage axis's units.

    Attributes:
        origin: Encoder position at arm time, from the stage's own feedback.
        edge_spacing: Travel per encoder A rising edge; one X4 count is a quarter of it.
        speed: Planned scan speed, for the input filter check.
        plane_spacing: Travel between plane boundaries; a whole number of X4 counts.
        first_boundary: Position of plane boundary 0.
        n_planes: Planes inside the window; boundaries 0..n_planes give n_planes + 1 TTLs.
        direction: +1 when the scan moves toward increasing positions, -1 otherwise.
        ttl_line: Recorder digital input carrying the stage TTL; None records virtual TTLs only.
        max_frames: Per marker, the most exposures retained (the S1 writer's frame bound).
            Its keys are the markers this pass uses.
        expose_out_s: Per marker, the nominal Expose Out high time, giving each frame's end.
        max_trace_entries: Most encoder trace entries kept before the trace is cut.
    """

    filter_s: float | None = Field(default=None, ge=0)
    origin: float
    edge_spacing: float = Field(gt=0)
    speed: float = Field(gt=0)
    plane_spacing: float = Field(gt=0)
    first_boundary: float
    n_planes: int = Field(ge=1)
    direction: Literal[1, -1] = 1
    ttl_line: str | None = None
    max_frames: dict[str, int] = Field(min_length=1)
    expose_out_s: dict[str, float]
    max_trace_entries: int = Field(ge=2)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        counts = self.plane_spacing / (self.edge_spacing / 4)
        if abs(counts - round(counts)) > _WHOLE_COUNTS_TOLERANCE * counts or round(counts) < 1:
            raise ValueError(
                f"plane_spacing {self.plane_spacing:g} is not a whole number of X4 counts ({self.edge_spacing / 4:g})"
            )
        if set(self.expose_out_s) != set(self.max_frames):
            raise ValueError("expose_out_s and max_frames must name the same markers")
        if any(frames < 1 for frames in self.max_frames.values()):
            raise ValueError("max_frames must be positive")
        if any(not width >= 0 for width in self.expose_out_s.values()):
            raise ValueError("expose_out_s must be non-negative")
        return self

    @property
    def boundaries(self) -> np.ndarray:
        """Plane boundary positions 0..n_planes."""
        return self.first_boundary + self.direction * self.plane_spacing * np.arange(self.n_planes + 1)


class FreeRunRecording(BaseModel, frozen=True):
    """What a free-run pass recorded, in seconds on the recorder clock (t = 0 at its first sample).

    ``encoder_t_s``/``encoder_position`` hold the first sample, every sample at which the count
    changed, and the last sample; the position holds between entries. ``edge_counts`` counts
    every rising edge even past the retained ``exposure_s``.
    """

    rate_hz: float
    samples: int
    motion_sample: int
    exposure_s: dict[str, list[float]]
    edge_counts: dict[str, int]
    ttl_s: list[float] | None
    virtual_ttl_s: list[float]
    encoder_t_s: list[float]
    encoder_position: list[float]
    readback: dict[str, Any]
    violations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return [message for message in self.violations if message not in self.warnings]


class FreeRunLiveDelta(BaseModel, frozen=True):
    """Incremental free-run timing delta drained while a pass is still moving."""

    trace_t_s: list[float] = Field(default_factory=list)
    trace_um: list[float] = Field(default_factory=list)
    exposure_s: dict[str, list[float]] = Field(default_factory=dict)
    trace_next: int = 0
    exposure_next: dict[str, int] = Field(default_factory=dict)
    latest_sample_s: float = 0.0


@dataclass
class _Growing:
    """Append-only float64 or int64 storage in chunks, keeping at most ``limit`` values."""

    limit: int
    dtype: type = np.float64
    chunks: list[np.ndarray] = field(default_factory=list)
    size: int = 0
    dropped: int = 0

    def extend(self, values: np.ndarray) -> None:
        room = self.limit - self.size
        if room < len(values):
            self.dropped += len(values) - max(room, 0)
            values = values[: max(room, 0)]
        if len(values):
            self.chunks.append(np.asarray(values, dtype=self.dtype))
            self.size += len(values)

    def array(self) -> np.ndarray:
        return np.concatenate(self.chunks) if self.chunks else np.empty(0, dtype=self.dtype)

    def slice_from(self, start: int) -> np.ndarray:
        """Return entries from ``start`` through ``size`` without concatenating earlier chunks."""
        if start >= self.size:
            return np.empty(0, dtype=self.dtype)
        idx = max(0, int(start))
        # Walk backwards from the newest chunk so incremental tail reads are O(new chunks).
        pos = self.size
        tail: list[np.ndarray] = []
        for chunk in reversed(self.chunks):
            chunk_start = pos - len(chunk)
            if chunk_start <= idx:
                tail.append(chunk[idx - chunk_start :])
                break
            tail.append(chunk)
            pos = chunk_start
        tail.reverse()
        return tail[0] if len(tail) == 1 else np.concatenate(tail)


@dataclass
class _Marker:
    limit: int
    first_count: int | None = None
    last_count: int = 0
    edges: int = 0
    multi_edge_samples: int = 0
    backward_samples: int = 0
    samples: _Growing = field(init=False)

    def __post_init__(self) -> None:
        self.samples = _Growing(self.limit, np.int64)


class FreeRunTracker:
    """Accumulates one free-run pass from consecutive sample blocks.

    Memory is bounded by the request: each marker keeps at most ``max_frames + 1`` edge
    samples, the DI TTL list ``n_planes + 1 + 16``, the virtual TTLs ``n_planes + 1`` and the
    encoder trace ``max_trace_entries`` change points. Anything beyond is counted and
    reported, never kept. Not thread-safe.

    Raises:
        ValueError: If the input filter is not shorter than the time between encoder A/B
            transitions at ``speed``, a ``ttl_line`` is not among ``lines``, or a marker in
            the request is not a recorder marker.
    """

    def __init__(
        self,
        request: FreeRunArm,
        markers: Sequence[str],
        *,
        rate_hz: float,
        filter_s: float,
        filter_clock_s: float,
        lines: Sequence[str] = (),
    ) -> None:
        phase_s = request.edge_spacing / (4 * request.speed)
        if filter_s + filter_clock_s >= phase_s:
            raise ValueError(
                f"Input filter {filter_s:g} s plus its {filter_clock_s:g} s clock is not shorter than the "
                f"{phase_s:g} s between encoder A/B transitions at speed {request.speed:g}"
            )
        if unknown := sorted(set(request.max_frames) - set(markers)):
            raise ValueError(f"free-run markers {unknown} are not recorder markers")
        if request.ttl_line is not None and request.ttl_line not in lines:
            raise ValueError(f"TTL line '{request.ttl_line}' is not one of the recorded lines {list(lines)}")
        self._request = request
        self._rate_hz = rate_hz
        self._markers = {name: _Marker(limit + 1) for name, limit in request.max_frames.items()}
        self._samples = 0
        self._motion: int | None = None
        self._nonfinite = 0
        # Encoder trace, as change points.
        self._trace_samples = _Growing(request.max_trace_entries, np.int64)
        self._trace_positions = _Growing(request.max_trace_entries)
        self._last_position: float | None = None
        # Virtual TTLs: the running peak of the signed position against the signed boundaries.
        self._signed_boundaries = request.direction * request.boundaries
        self._peak = -math.inf
        self._worst_reversal = 0.0
        self._virtual = _Growing(request.n_planes + 1, np.int64)
        # DI TTL rising edges.
        self._ttl = _Growing(request.n_planes + 1 + _TTL_SLACK, np.int64) if request.ttl_line else None
        self._ttl_level: int | None = None

    @property
    def samples(self) -> int:
        return self._samples

    def read_live_delta(self, trace_from: int = 0, exposure_from: Mapping[str, int] | None = None) -> FreeRunLiveDelta:
        """Return incremental encoder trace and per-marker exposure timestamps accumulated since the given cursors."""
        rate = self._rate_hz
        exp_from = exposure_from or {}
        t_samples = self._trace_samples.slice_from(trace_from)
        t_pos = self._trace_positions.slice_from(trace_from)
        exp_delta: dict[str, list[float]] = {}
        exp_next: dict[str, int] = {}
        for name, marker in self._markers.items():
            cursor = int(exp_from.get(name, 0))
            exp_delta[name] = (marker.samples.slice_from(cursor) / rate).tolist()
            exp_next[name] = marker.samples.size
        latest_s = (self._samples - 1) / rate if self._samples > 0 else 0.0
        return FreeRunLiveDelta(
            trace_t_s=(t_samples / rate).tolist(),
            trace_um=t_pos.tolist(),
            exposure_s=exp_delta,
            trace_next=self._trace_samples.size,
            exposure_next=exp_next,
            latest_sample_s=latest_s,
        )

    def mark_motion(self, sample: int) -> None:
        """Mark ``sample`` as the motion start; it must not precede samples already added."""
        if self._motion is not None:
            raise RuntimeError(f"Motion start is already marked at sample {self._motion}")
        if sample < self._samples:
            raise RuntimeError(f"Motion sample {sample} precedes the {self._samples} samples already tracked")
        self._motion = sample

    def add_block(
        self,
        positions: np.ndarray,
        counts: Mapping[str, np.ndarray],
        lines: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        """Add the next consecutive samples: encoder positions, marker edge counts, and DI line levels."""
        positions = np.asarray(positions, dtype=np.float64)
        n = len(positions)
        if n == 0:
            return
        start = self._samples
        finite = np.isfinite(positions)
        self._nonfinite += n - int(np.count_nonzero(finite))
        self._add_trace(positions, start)
        self._add_virtual(positions, finite, start)
        for name, marker in self._markers.items():
            block = np.asarray(counts[name], dtype=np.int64)
            if len(block) != n:
                raise ValueError(f"Marker '{name}' block has {len(block)} samples; positions have {n}")
            if marker.first_count is None:
                marker.first_count = int(block[0])
                previous = marker.first_count
            else:
                previous = marker.last_count
            steps = np.diff(block, prepend=previous)
            marker.backward_samples += int(np.count_nonzero(steps < 0))
            marker.multi_edge_samples += int(np.count_nonzero(steps > 1))
            rising = np.flatnonzero(steps > 0)
            # A sample that counted k edges contributes k exposures at the same time; matching
            # later treats their zero interval as an anomaly.
            marker.samples.extend(np.repeat(start + rising, steps[rising]))
            marker.edges += int(steps[rising].sum())
            marker.last_count = int(block[-1])
        if self._ttl is not None and self._request.ttl_line is not None:
            if lines is None or self._request.ttl_line not in lines:
                raise ValueError(f"TTL line '{self._request.ttl_line}' is missing from the block")
            raw_line = np.asarray(lines[self._request.ttl_line])
            if len(raw_line) != n:
                raise ValueError(f"TTL line block has {len(raw_line)} samples; positions have {n}")
            level = (raw_line != 0).astype(np.int8)
            previous_level = level[0] if self._ttl_level is None else self._ttl_level
            rises = np.flatnonzero(np.diff(level, prepend=previous_level) > 0)
            self._ttl.extend(start + rises)
            self._ttl_level = int(level[-1])
        self._samples += n

    def _add_trace(self, positions: np.ndarray, start: int) -> None:
        previous = positions[0] if self._last_position is None else self._last_position
        changed = np.flatnonzero(np.diff(positions, prepend=previous) != 0)
        if self._last_position is None:
            changed = np.concatenate(([0], changed[changed > 0]))
        self._trace_samples.extend(start + changed)
        self._trace_positions.extend(positions[changed])
        self._last_position = float(positions[-1])

    def _add_virtual(self, positions: np.ndarray, finite: np.ndarray, start: int) -> None:
        signed = np.where(finite, self._request.direction * positions, -math.inf)
        peak = np.maximum.accumulate(np.maximum(signed, self._peak))
        reversal = float(np.max(np.where(finite, peak - signed, 0.0)))
        self._worst_reversal = max(self._worst_reversal, reversal)
        pending = self._signed_boundaries[self._virtual.size :]
        crossed = np.searchsorted(peak, pending, side="left")
        self._virtual.extend(start + crossed[crossed < len(peak)])
        self._peak = float(peak[-1])

    def result(self, readback: dict[str, Any]) -> FreeRunRecording:
        """Return the pass with every violation and warning found; never raises on an invalid pass."""
        request, rate = self._request, self._rate_hz
        violations: list[str] = []
        warnings: list[str] = []
        if self._samples < 2:
            violations.append(f"recorded {self._samples} samples; at least two are needed")
        if self._motion is None:
            violations.append("the motion start was never marked")
        elif self._motion >= self._samples:
            violations.append(f"motion sample {self._motion} is outside the {self._samples} recorded samples")
        if self._nonfinite:
            violations.append(f"{self._nonfinite} encoder samples are not finite")
        self._marker_findings(violations, warnings)
        if (crossed := self._virtual.size) != request.n_planes + 1:
            violations.append(
                f"the encoder crossed {crossed} of the {request.n_planes + 1} plane boundaries, so the stage "
                "did not travel the whole window"
            )
        if self._worst_reversal > 0:
            warnings.append(f"the encoder reversed by {self._worst_reversal:g} during the pass")
        if self._trace_samples.dropped:
            violations.append(
                f"the encoder trace exceeded {request.max_trace_entries} entries; "
                f"{self._trace_samples.dropped} later changes were not kept"
            )
        virtual = self._virtual.array() / rate
        ttl, ttl_check = self._ttl_findings(virtual, violations, warnings)
        trace_samples = self._trace_samples.array()
        trace_positions = self._trace_positions.array()
        if self._last_position is not None and len(trace_samples) and trace_samples[-1] != self._samples - 1:
            trace_samples = np.append(trace_samples, self._samples - 1)
            trace_positions = np.append(trace_positions, self._last_position)
        violations.extend(warning for warning in warnings if warning not in violations)
        return FreeRunRecording(
            rate_hz=rate,
            samples=self._samples,
            motion_sample=self._motion if self._motion is not None else 0,
            exposure_s={name: (marker.samples.array() / rate).tolist() for name, marker in self._markers.items()},
            edge_counts={name: marker.edges for name, marker in self._markers.items()},
            ttl_s=None if ttl is None else ttl.tolist(),
            virtual_ttl_s=virtual.tolist(),
            encoder_t_s=(trace_samples / rate).tolist(),
            encoder_position=trace_positions.tolist(),
            readback={
                **readback,
                "ttl_line": request.ttl_line,
                "ttl_vs_virtual": ttl_check,
                "worst_reversal": self._worst_reversal,
                "trace_entries": len(trace_samples),
            },
            violations=violations,
            warnings=warnings,
        )

    def _marker_findings(self, violations: list[str], warnings: list[str]) -> None:
        for name, marker in self._markers.items():
            if marker.first_count:
                violations.append(
                    f"{name}: count was {marker.first_count} at the first sample, so an exposure preceded "
                    "recording and frame numbers cannot be placed"
                )
            if marker.backward_samples:
                violations.append(f"{name}: the edge count fell at {marker.backward_samples} samples")
            if marker.multi_edge_samples:
                warnings.append(f"{name}: {marker.multi_edge_samples} samples counted more than one edge")
            if marker.edges == 0:
                violations.append(f"{name}: recorded no exposures")
            if marker.samples.dropped:
                warnings.append(
                    f"{name}: {marker.edges} exposures exceed the {marker.samples.limit - 1}-frame bound; "
                    f"the last {marker.samples.dropped} are counted but not kept"
                )

    def _ttl_findings(
        self, virtual: np.ndarray, violations: list[str], warnings: list[str]
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Return the DI TTL times and how they compare with the virtual TTLs."""
        if self._ttl is None:
            return None, {}
        ttl = self._ttl.array() / self._rate_hz
        if self._ttl.dropped:
            violations.append(f"the TTL line pulsed {self._ttl.dropped} times beyond the kept TTLs")
        if len(ttl) != len(virtual):
            warnings.append(f"the TTL line pulsed {len(ttl)} times; the encoder crossed {len(virtual)} boundaries")
        if not (n := min(len(ttl), len(virtual))):
            return ttl, {}
        delay = ttl[:n] - virtual[:n]
        return ttl, {
            "compared": n,
            "delay_median_s": float(np.median(delay)),
            "delay_min_s": float(delay.min()),
            "delay_max_s": float(delay.max()),
        }


@dataclass(frozen=True)
class FrameTimes:
    """Each delivered frame's Expose Out window, by S1 frame index.

    Attributes:
        frame_start_s: Expose Out rise per delivered frame; NaN where the frame cannot be placed.
        frame_end_s: Frame start plus the nominal Expose Out time; NaN with the start.
        frame_number: The camera's frame number per delivered frame (1 for its first exposure).
        dropped_frame_number: Frame numbers the camera exposed before its last delivered frame
            but never delivered.
        dropped_s: Expose Out rise of each dropped frame; NaN where it cannot be placed.
        undelivered_after_last: Exposures recorded after the last delivered frame, such as the
            frames in flight when capture stopped. Not drops.
        notes: How edges were reconciled and why frames are untimed.
    """

    frame_start_s: np.ndarray
    frame_end_s: np.ndarray
    frame_number: np.ndarray
    dropped_frame_number: np.ndarray
    dropped_s: np.ndarray
    undelivered_after_last: int
    notes: list[str]

    @property
    def untimed(self) -> int:
        return int(np.count_nonzero(np.isnan(self.frame_start_s)))


def reconcile_edges(rise_s: ArrayLike) -> tuple[np.ndarray, int | None, list[str]]:
    """Index Expose Out edges by exposure, using the camera's steady frame period.

    A free-running camera exposes at a fixed interval, so an interval near k periods means
    k - 1 edges were missed (their exposures get NaN), and a short interval under
    ``1 - _PERIOD_TOLERANCE`` periods is a spurious edge when removing it restores a
    whole-period interval. A short interval whose following edge matches either the same
    short period or the steady period (e.g. a faster camera startup burst before settling
    to steady state) is kept as a real exposure.

    Returns:
        Edge time per exposure (NaN where missing), the first exposure index from which
        edges cannot be placed (None when every edge is placed), and notes describing each
        correction.
    """
    rise_s = np.asarray(rise_s, dtype=np.float64)
    intervals = np.diff(rise_s)
    positive = intervals[intervals > 0]
    if len(positive) < 2:
        return rise_s.copy(), None, []
    period = float(np.median(positive))
    notes: list[str] = []
    placed = [float(rise_s[0])]
    last = float(rise_s[0])
    seen_steady = False
    in_startup_burst = False
    rate_transition_noted = False
    i = 1
    while i < len(rise_s):
        dt = float(rise_s[i] - last)
        ratio = dt / period
        if ratio < 1.0 - _PERIOD_TOLERANCE:
            matches_short = False
            matches_steady = False
            next_dt = 0.0
            if not seen_steady and i + 1 < len(rise_s) and dt > 0.0:
                next_dt = float(rise_s[i + 1] - rise_s[i])
                next_ratio = next_dt / period
                matches_short = abs(next_dt / dt - 1.0) <= _PERIOD_TOLERANCE
                matches_steady = abs(next_ratio - round(next_ratio)) <= _PERIOD_TOLERANCE and round(next_ratio) >= 1
                if matches_short or (in_startup_burst and matches_steady):
                    in_startup_burst = True
                    if not rate_transition_noted:
                        notes.append(
                            f"accepted faster camera startup interval from {rise_s[i]:.6f} s "
                            f"(dt={dt * 1e3:.3f} ms, next_dt={next_dt * 1e3:.3f} ms, "
                            f"steady={period * 1e3:.3f} ms, ratio={ratio:.2f})"
                        )
                        rate_transition_noted = True
                    placed.append(float(rise_s[i]))
                    last = float(rise_s[i])
                    i += 1
                    continue
            following = (rise_s[i + 1] - last) / period if i + 1 < len(rise_s) else None
            if following is None or (abs(following - round(following)) <= _PERIOD_TOLERANCE and round(following) >= 1):
                notes.append(f"ignored a spurious edge at {rise_s[i]:.6f} s")
                i += 1
                continue
            if not seen_steady and i + 1 < len(rise_s) and dt > 0.0 and matches_steady:
                if not rate_transition_noted:
                    notes.append(
                        f"accepted faster camera startup interval from {rise_s[i]:.6f} s "
                        f"(dt={dt * 1e3:.3f} ms, next_dt={next_dt * 1e3:.3f} ms, "
                        f"steady={period * 1e3:.3f} ms, ratio={ratio:.2f})"
                    )
                    rate_transition_noted = True
                placed.append(float(rise_s[i]))
                last = float(rise_s[i])
                i += 1
                continue
            next_dt_str = f"{(rise_s[i + 1] - rise_s[i]) * 1e3:.3f} ms" if i + 1 < len(rise_s) else "n/a"
            notes.append(
                f"cannot place edges from {rise_s[i]:.6f} s: interval {ratio:.2f} periods "
                f"(dt={dt * 1e3:.3f} ms, next_dt={next_dt_str}, steady={period * 1e3:.3f} ms)"
            )
            return np.asarray(placed), len(placed), notes
        whole = round(ratio)
        if abs(ratio - whole) > _PERIOD_TOLERANCE:
            notes.append(f"cannot place edges from {rise_s[i]:.6f} s: interval {ratio:.2f} periods")
            return np.asarray(placed), len(placed), notes
        if whole > 1:
            notes.append(f"{whole - 1} edges missing before {rise_s[i]:.6f} s")
            placed.extend([math.nan] * (whole - 1))
        placed.append(float(rise_s[i]))
        last = float(rise_s[i])
        seen_steady = True
        i += 1
    return np.asarray(placed), None, notes


def match_frames(rise_s: ArrayLike, frame_numbers: ArrayLike, *, expose_out_s: float) -> FrameTimes:
    """Place each delivered frame on its Expose Out edge by the camera's frame number.

    Frame number n (1 for the first exposure after the camera started) is the n-th exposure the
    camera made, so its edge is the n-th reconciled edge. Frames past the last edge, or past a
    point where edges cannot be placed, stay untimed.

    Raises:
        ValueError: If frame numbers are not positive and strictly increasing.
    """
    numbers = np.asarray(frame_numbers, dtype=np.int64)
    if len(numbers) and (numbers[0] < 1 or np.any(np.diff(numbers) <= 0)):
        raise ValueError("frame numbers must be positive and strictly increasing")
    edges, lost_from, notes = reconcile_edges(np.asarray(rise_s, dtype=np.float64))
    limit = len(edges) if lost_from is None else lost_from

    def times(frame_numbers: np.ndarray) -> np.ndarray:
        index = frame_numbers - 1
        out = np.full(len(index), math.nan)
        known = index < limit
        out[known] = edges[index[known]]
        return out

    start = times(numbers)
    if (beyond := int(np.count_nonzero(numbers - 1 >= len(edges)))) and lost_from is None:
        notes.append(f"{beyond} delivered frames have no recorded exposure")
    last = int(numbers[-1]) if len(numbers) else 0
    dropped = np.setdiff1d(np.arange(1, last + 1, dtype=np.int64), numbers, assume_unique=True)
    return FrameTimes(
        frame_start_s=start,
        frame_end_s=start + expose_out_s,
        frame_number=numbers,
        dropped_frame_number=dropped,
        dropped_s=times(dropped),
        undelivered_after_last=max(len(edges) - last, 0) if lost_from is None else 0,
        notes=notes,
    )


__all__ = ["FrameTimes", "FreeRunArm", "FreeRunRecording", "FreeRunTracker", "match_frames", "reconcile_edges"]
