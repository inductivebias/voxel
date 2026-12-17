"""Plan one constant-speed, encoder-paced pass of the scan axis for a volume.

The pass starts ``lead_in`` encoder edges before the volume's first plane so the axis reaches full speed
before the first cycle, and ends past the last plane by the stopping distance plus one cycle. The signal
generator starts a cycle every ``z_step / edge_spacing`` edges, so the planes are a whole number of encoder
edges apart and nothing about the spacing is rounded.
"""

import logging
import math
from dataclasses import dataclass

from pydantic import ValidationError

from vxl.devices.signals.generator.base import Cycle, EdgeDivision, EdgePacing

logger = logging.getLogger(__name__)

# Travel after the last cycle ends before the axis may start decelerating.
_LEAD_OUT_S = 0.01
# Edges past the last cycle's trigger: two for its high ticks and one for the unknown starting phase.
_TRAILING_EDGES = 3
_MIN_TIMEOUT_S = 10.0
_WHOLE_EDGES_TOLERANCE = 1e-9
# EdgeDivision's smallest divider: two high ticks and at least two low ticks per cycle.
_MIN_DIVIDER = 4


@dataclass(frozen=True)
class ContinuousScanParams:
    """Scan-axis timing and margin parameters for continuous encoder-paced planning."""

    rearm_margin_s: float = 0.0
    speed_tolerance: float = 0.05
    lead_in_edges: int = 2


@dataclass(frozen=True)
class ContinuousAxisInfo:
    """Physical capabilities of a continuous scan axis."""

    edge_spacing: float
    max_speed: float
    acceleration: float
    ramptime_ms: float = 0.0
    window_available: bool = False


@dataclass(frozen=True)
class ContinuousPass:
    """Where one pass starts and ends, how fast it moves, and how the generator divides the encoder."""

    start: float
    end: float
    speed: float
    division: EdgeDivision
    first_exposure: tuple[float, float]
    """Bounds of the first exposure's position: after ``initial_delay`` edges from an unknown phase."""
    timeout_s: float
    window: tuple[float, float] | None = None


_VALID_FILTER_STEPS = (0.0, 0.1e-6, 0.5e-6, 1e-6, 2.56e-6, 5.12e-6, 20.48e-6, 100e-6, 200e-6)
_LOGGED_FILTER_ADJUSTMENTS: set[tuple[float, float]] = set()


def _shortened_filter_s(configured: float, limit: float) -> float:
    """Keep the configured width as a ceiling; ``limit`` reserves 75% of the fastest
    quadrature phase for filter-clock quantization and transition margin.

    NI-DAQmx encoder digital filter supports 20 ns..5.12 us and 20 us..5.12 ms
    (hardware gap between 5.12 us and 20 us), so values in that gap are snapped down to 5.12 us.
    """
    in_ni_gap = 5.12e-6 < configured < 20e-6
    if configured <= limit and not in_ni_gap:
        return configured
    ceiling = min(configured, limit)
    filter_s = max(v for v in _VALID_FILTER_STEPS if v <= ceiling)
    if filter_s != configured:
        key = (configured, filter_s)
        if key not in _LOGGED_FILTER_ADJUSTMENTS:
            _LOGGED_FILTER_ADJUSTMENTS.add(key)
            logger.warning(
                "Adjusted the %g us encoder filter to %g us for this scan speed", configured * 1e6, filter_s * 1e6
            )
        else:
            logger.debug(
                "Adjusted the %g us encoder filter to %g us for this scan speed", configured * 1e6, filter_s * 1e6
            )
    return filter_s


def plan_continuous_pass(
    *,
    z_start: float,
    z_step: float,
    frames: int,
    cycle: Cycle,
    scan: ContinuousScanParams,
    info: ContinuousAxisInfo,
    pacing: EdgePacing,
    limits: tuple[float, float],
    runway_s: float | None = None,
    camera_rate_hz: float | None = None,
    rest_time_s: float = 0.0,
) -> tuple[ContinuousPass | None, list[str]]:
    """Plan the pass that images ``frames`` planes ``z_step`` apart from ``z_start``.

    Returns:
        The pass, or None with every reason it cannot run (all are reported, not just the first).
    """
    cycle_s = cycle.duration
    period = cycle_s + rest_time_s
    if camera_rate_hz is not None:
        if not math.isfinite(camera_rate_hz) or camera_rate_hz <= 0:
            return None, ["camera rate must be finite and positive"]
        period = max(
            1 / camera_rate_hz,
            (cycle_s + scan.rearm_margin_s + 1 / float(cycle.sample_rate)) * (1 + scan.speed_tolerance),
        )
    speed = z_step / period
    edge = info.edge_spacing
    fastest = speed * (1 + scan.speed_tolerance)
    violations: list[str] = []

    ratio = z_step / edge
    divider = round(ratio)
    if abs(ratio - divider) > _WHOLE_EDGES_TOLERANCE * ratio or divider < _MIN_DIVIDER:
        nearest = sorted({max(_MIN_DIVIDER, n) * edge for n in (math.floor(ratio), math.ceil(ratio))})
        violations.append(
            f"z_step {z_step:g} is not a whole number of at least {_MIN_DIVIDER} encoder edges ({edge:g} each); "
            f"use {' or '.join(f'{step:g}' for step in nearest)}"
        )
    if fastest > info.max_speed:
        violations.append(
            f"z_step {z_step:g} per {period:g} s is {speed:g}/s, beyond the scan axis's {info.max_speed:g}/s "
            f"with the {scan.speed_tolerance:.0%} speed tolerance"
        )
    if cycle_s + scan.rearm_margin_s >= z_step / fastest:
        violations.append(
            f"the {cycle_s:g} s cycle and {scan.rearm_margin_s:g} s re-arm margin do not fit between planes "
            f"{z_step / fastest:g} s apart at {scan.speed_tolerance:.0%} above the planned speed"
        )
    filter_s = _shortened_filter_s(pacing.filter_s, edge / (16 * fastest))
    if pacing.filter_s and not filter_s:
        violations.append(
            f"the {pacing.filter_s * 1e6:g} us encoder filter cannot be shortened enough for the "
            f"{edge / (4 * fastest) * 1e6:g} us encoder transitions at this speed"
        )

    window, window_errors = _window_plan(pacing, info, z_start, frames * z_step)
    violations.extend(window_errors)

    ramptime_s = max(0.0, info.ramptime_ms) / 1000.0
    ramp = speed**2 / (2 * info.acceleration) + 0.5 * speed * ramptime_s
    initial_delay = max(scan.lead_in_edges, math.ceil(ramp / edge) + 2)
    start = z_start - (initial_delay - 1) * edge
    window_end = z_start + frames * z_step
    last_cycle_end = (
        z_start
        + ((2 if window else 1) + (frames - 1) * divider + _TRAILING_EDGES) * edge
        + speed * (cycle_s + _LEAD_OUT_S)
    )
    end = max(last_cycle_end, window_end + speed * _LEAD_OUT_S) + ramp
    if runway_s is not None:
        runway = speed * runway_s
        edges = runway / edge
        if camera_rate_hz is not None:
            edges = math.ceil(edges)
            runway = edges * edge
        if not math.isclose(edges, round(edges), rel_tol=1e-9, abs_tol=1e-9):
            violations.append("runway distance must be a whole number of encoder edges")
        requested_start = z_start - runway
        requested_end = window_end + runway
        if requested_start > start or requested_end < end:
            violations.append("runway is too short for acceleration, final exposure, and deceleration")
        initial_delay = max(2, round(edges) + 1)
        start, end = requested_start, requested_end
    # The gate excludes runway edges; two is the minimum supported NI delay.
    initial_delay = 2 if window is not None else initial_delay
    lower, upper = limits
    if start < lower or end > upper:
        violations.append(
            f"the pass from {start:g} to {end:g}, including lead-in and stopping distance, "
            f"leaves the scan axis range [{lower:g}, {upper:g}]"
        )
    try:
        division = EdgeDivision(
            cycles=frames,
            divider=max(divider, _MIN_DIVIDER),
            initial_delay=initial_delay,
            filter_s=filter_s if filter_s != pacing.filter_s else None,
        )
    except ValidationError:
        violations.append(f"{frames} planes of {divider} edges exceed the generator's 32-bit counters")
        division = None

    if violations or division is None:
        return None, violations
    return (
        ContinuousPass(
            start=start,
            end=end,
            speed=speed,
            division=division,
            window=window,
            first_exposure=(
                (z_start if window else start) + (initial_delay - 1) * edge,
                (z_start if window else start) + initial_delay * edge + speed * cycle_s,
            ),
            timeout_s=_MIN_TIMEOUT_S + 2 * (end - start) / speed,
        ),
        [],
    )


def _window_plan(
    pacing: EdgePacing, info: ContinuousAxisInfo, start: float, length: float
) -> tuple[tuple[float, float] | None, list[str]]:
    enabled = pacing.window_source is not None
    if enabled != info.window_available:
        return None, ["Stage window output and DAQ window input must be configured together"]
    return ((start, start + length) if enabled else None), []


__all__ = [
    "ContinuousAxisInfo",
    "ContinuousPass",
    "ContinuousScanParams",
    "plan_continuous_pass",
]
