"""Plan one constant-speed, encoder-paced pass of the scan axis for a volume.

The pass starts ``lead_in`` encoder edges before the volume's first plane so the axis reaches full speed
before the first cycle, and ends past the last plane by the stopping distance plus one cycle. The signal
generator starts a cycle every ``z_step / edge_spacing`` edges, so the planes are a whole number of encoder
edges apart and nothing about the spacing is rounded.

A triggered pass (:func:`plan_continuous_pass`) starts one camera frame per cycle. A free-run pass
(:func:`plan_free_run_pass`) lets the cameras run on their own timers; each cycle is a stage TTL that marks
a plane boundary, and the speed comes from the operator's dwell time per plane.
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from vxl.devices.axes.continuous import ContinuousScanInfo
from vxl.devices.daq.clocked import EdgeDivision, EdgePacing, Signals
from vxl.hal.topology import ContinuousScan

logger = logging.getLogger(__name__)

# Travel after the last cycle ends before the axis may start decelerating.
_LEAD_OUT_S = 0.01
# Edges past the last cycle's trigger: two for its high ticks and one for the unknown starting phase.
_TRAILING_EDGES = 3
_MIN_TIMEOUT_S = 10.0
_WHOLE_EDGES_TOLERANCE = 1e-9
# EdgeDivision's smallest divider: two high ticks and at least two low ticks per cycle.
_MIN_DIVIDER = 4
# The divider holds its output high for two encoder edges; the DI task must see it on two samples.
_TTL_HIGH_EDGES = 2
_TTL_MIN_SAMPLES = 2
# A plane should draw on at least this many raw frames.
_MIN_FRAMES_PER_PLANE = 2


@dataclass(frozen=True)
class FreeRunPlan:
    """What a free-run pass needs beyond its extent and speed.

    Attributes:
        plane_spacing: Travel between stage TTLs, in the unit of ``ContinuousPass.speed``'s numerator; a whole
            number of encoder edges.
        dwell_time_s: Planned time to cross one plane: ``plane_spacing / speed``.
        n_planes: TTL intervals inside the scan window.
        max_frames: Per camera id, the most frames the camera can deliver before the pass times out; the S1
            writer's bound.
        ttl_division: The encoder division that emits the stage TTLs: one every ``divider`` edges,
            ``n_planes + 1`` in all so every plane is bounded on both sides.
        warnings: Findings that do not stop the pass, such as too few raw frames per plane.
    """

    plane_spacing: float
    dwell_time_s: float
    n_planes: int
    max_frames: dict[str, int]
    ttl_division: EdgeDivision
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContinuousPass:
    """Where one pass starts and ends, how fast it moves, and how the generator divides the encoder."""

    start: float
    end: float
    speed: float
    division: EdgeDivision
    first_exposure: tuple[float, float]
    """Bounds of the first cycle's position (a free-run pass's first TTL): after ``initial_delay`` edges from
    an unknown phase."""
    timeout_s: float
    window: tuple[float, float] | None = None
    free_run: FreeRunPlan | None = None
    """Set for a free-run pass, whose ``division`` is ``free_run.ttl_division``."""


def _shortened_filter_s(configured: float, limit: float) -> float:
    """Keep the configured width as a ceiling; ``limit`` reserves 75% of the fastest
    quadrature phase for filter-clock quantization and transition margin."""
    if configured <= limit:
        return configured
    # NI-DAQmx encoder digital filter supports 20 ns..5.12 us and 20 us..5.12 ms (gap between 5.12 and 20 us).
    filter_s = max(v for v in (0.0, 0.1e-6, 0.5e-6, 1e-6, 2.56e-6, 5.12e-6, 20.48e-6, 100e-6, 200e-6) if v <= limit)
    if filter_s:
        logger.warning(
            "Shortened the %g us encoder filter to %g us for this scan speed", configured * 1e6, filter_s * 1e6
        )
    return filter_s


def _whole_edges(step: float, edge: float, name: str) -> tuple[int, list[str]]:
    """The divider that spaces cycles ``step`` apart, refusing a step that is not whole encoder edges."""
    ratio = step / edge
    divider = round(ratio)
    if abs(ratio - divider) > _WHOLE_EDGES_TOLERANCE * ratio or divider < _MIN_DIVIDER:
        nearest = sorted({max(_MIN_DIVIDER, n) * edge for n in (math.floor(ratio), math.ceil(ratio))})
        return divider, [
            (
                f"{name} {step:g} is not a whole number of at least {_MIN_DIVIDER} encoder edges ({edge:g} each); "
                f"use {' or '.join(f'{nearest_step:g}' for nearest_step in nearest)}"
            )
        ]
    return divider, []


def _encoder_filter(pacing: EdgePacing, edge: float, fastest: float) -> tuple[float, list[str]]:
    filter_s = _shortened_filter_s(pacing.filter_s, edge / (16 * fastest))
    if pacing.filter_s and not filter_s:
        return filter_s, [
            (
                f"the {pacing.filter_s * 1e6:g} us encoder filter cannot be shortened enough for the "
                f"{edge / (4 * fastest) * 1e6:g} us encoder transitions at this speed"
            )
        ]
    return filter_s, []


def _ramp(speed: float, info: ContinuousScanInfo) -> float:
    """Travel to reach ``speed`` from rest (and to stop from it)."""
    ramptime_s = max(0.0, info.ramptime_ms) / 1000.0
    return speed**2 / (2 * info.acceleration) + 0.5 * speed * ramptime_s


def _apply_runway(
    runway_s: float,
    *,
    speed: float,
    edge: float,
    round_up: bool,
    z_start: float,
    window_end: float,
    start: float,
    end: float,
) -> tuple[float, float, int, list[str]]:
    """Replace the minimal extent ``start``..``end`` with ``runway_s`` of cruising travel on each side.

    Returns:
        The pass start and end, the edges before the first cycle, and any violations.
    """
    violations: list[str] = []
    runway = speed * runway_s
    edges = runway / edge
    if round_up:
        edges = math.ceil(edges)
        runway = edges * edge
    if not math.isclose(edges, round(edges), rel_tol=1e-9, abs_tol=1e-9):
        violations.append("runway distance must be a whole number of encoder edges")
    requested_start = z_start - runway
    requested_end = window_end + runway
    if requested_start > start or requested_end < end:
        violations.append("runway is too short for acceleration, final exposure, and deceleration")
    return requested_start, requested_end, max(2, round(edges) + 1), violations


def _range_violations(start: float, end: float, limits: tuple[float, float]) -> list[str]:
    lower, upper = limits
    if start < lower or end > upper:
        return [
            (
                f"the pass from {start:g} to {end:g}, including lead-in and stopping distance, "
                f"leaves the scan axis range [{lower:g}, {upper:g}]"
            )
        ]
    return []


def _division(
    *, cycles: int, divider: int, initial_delay: int, filter_s: float, pacing: EdgePacing, noun: str
) -> tuple[EdgeDivision | None, list[str]]:
    try:
        division = EdgeDivision(
            cycles=cycles,
            divider=max(divider, _MIN_DIVIDER),
            initial_delay=initial_delay,
            filter_s=filter_s if filter_s != pacing.filter_s else None,
        )
    except ValidationError:
        return None, [f"{cycles} {noun} of {divider} edges exceed the generator's 32-bit counters"]
    return division, []


def plan_continuous_pass(
    *,
    z_start: float,
    z_step: float,
    frames: int,
    signals: Signals,
    scan: ContinuousScan,
    info: ContinuousScanInfo,
    pacing: EdgePacing,
    limits: tuple[float, float],
    runway_s: float | None = None,
    camera_rate_hz: float | None = None,
) -> tuple[ContinuousPass | None, list[str]]:
    """Plan the triggered pass that images ``frames`` planes ``z_step`` apart from ``z_start``.

    Returns:
        The pass, or None with every reason it cannot run (all are reported, not just the first).
    """
    period = float(signals.duration) + float(signals.rest_time)
    cycle = float(signals.duration)
    if camera_rate_hz is not None:
        if not math.isfinite(camera_rate_hz) or camera_rate_hz <= 0:
            return None, ["camera rate must be finite and positive"]
        period = max(
            1 / camera_rate_hz,
            (cycle + scan.rearm_margin_s + 1 / float(signals.sample_rate)) * (1 + scan.speed_tolerance),
        )
    speed = z_step / period
    edge = info.edge_spacing
    fastest = speed * (1 + scan.speed_tolerance)

    divider, violations = _whole_edges(z_step, edge, "z_step")
    if fastest > info.max_speed:
        violations.append(
            f"z_step {z_step:g} per {period:g} s is {speed:g}/s, beyond the scan axis's {info.max_speed:g}/s "
            f"with the {scan.speed_tolerance:.0%} speed tolerance"
        )
    if cycle + scan.rearm_margin_s >= z_step / fastest:
        violations.append(
            f"the {cycle:g} s cycle and {scan.rearm_margin_s:g} s re-arm margin do not fit between planes "
            f"{z_step / fastest:g} s apart at {scan.speed_tolerance:.0%} above the planned speed"
        )
    filter_s, filter_errors = _encoder_filter(pacing, edge, fastest)
    violations.extend(filter_errors)

    window, window_errors = _window_plan(pacing, info, z_start, frames * z_step)
    violations.extend(window_errors)

    ramp = _ramp(speed, info)
    initial_delay = max(scan.lead_in_edges, math.ceil(ramp / edge) + 2)
    start = z_start - (initial_delay - 1) * edge
    window_end = z_start + frames * z_step
    last_cycle_end = (
        z_start
        + ((2 if window else 1) + (frames - 1) * divider + _TRAILING_EDGES) * edge
        + speed * (cycle + _LEAD_OUT_S)
    )
    end = max(last_cycle_end, window_end + speed * _LEAD_OUT_S) + ramp
    if runway_s is not None:
        start, end, initial_delay, runway_errors = _apply_runway(
            runway_s,
            speed=speed,
            edge=edge,
            round_up=camera_rate_hz is not None,
            z_start=z_start,
            window_end=window_end,
            start=start,
            end=end,
        )
        violations.extend(runway_errors)
    # The gate excludes runway edges; two is the minimum supported NI delay.
    initial_delay = 2 if window is not None else initial_delay
    violations.extend(_range_violations(start, end, limits))
    division, division_errors = _division(
        cycles=frames, divider=divider, initial_delay=initial_delay, filter_s=filter_s, pacing=pacing, noun="planes"
    )
    violations.extend(division_errors)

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
                (z_start if window else start) + initial_delay * edge + speed * cycle,
            ),
            timeout_s=_MIN_TIMEOUT_S + 2 * (end - start) / speed,
        ),
        [],
    )


def plan_free_run_pass(
    *,
    start: float,
    spacing: float,
    planes: int,
    dwell_time_s: float,
    frame_rates_hz: Mapping[str, float],
    ttl_sample_rate_hz: float,
    scan: ContinuousScan,
    info: ContinuousScanInfo,
    pacing: EdgePacing,
    limits: tuple[float, float],
    runway_s: float | None = None,
    direction: Literal[1, -1] = 1,
    allow_short_runway: bool = False,
) -> tuple[ContinuousPass | None, list[str]]:
    """Plan a free-run pass whose stage TTLs bound ``planes`` planes ``spacing`` apart from ``start``.

    The stage crosses one plane every ``dwell_time_s``, so its speed is ``spacing / dwell_time_s``. The cameras
    run on their own timers, so nothing here checks that a camera is ready for each TTL: uneven TTL timing
    makes uneven planes, not lost frames.

    Args:
        start: Position of the first plane boundary (the scan window's start).
        spacing: Plane spacing; must be a whole number of at least four encoder edges.
        planes: Planes in the scan window.
        dwell_time_s: Planned time to cross one plane.
        frame_rates_hz: Per camera id, its acquisition rate limit at the applied settings: the fastest it can
            free-run, which sets its frame period and its frame bound.
        ttl_sample_rate_hz: Sample rate of the DI task that records the stage TTL; limits speed only when
            ``scan.ttl_line`` names a DI line.
        scan: The continuous-scan configuration (speed tolerance, lead-in).
        info: What the scan axis exports (edge spacing, acceleration, top speed).
        pacing: The generator's edge source and filter.
        limits: The scan axis's travel range.
        runway_s: Cruising time before the first and after the last plane; None plans the shortest extent.

    Returns:
        The pass, or None with every reason it cannot run (all are reported, not just the first). Non-fatal
        findings are in the pass's ``free_run.warnings``.
    """
    if not math.isfinite(dwell_time_s) or dwell_time_s <= 0:
        return None, ["dwell time must be finite and positive"]
    if not frame_rates_hz:
        return None, ["a free-run pass needs at least one camera"]
    if bad := sorted(cid for cid, rate in frame_rates_hz.items() if not math.isfinite(rate) or rate <= 0):
        return None, [f"camera '{cid}' frame rate must be finite and positive" for cid in bad]
    if not math.isfinite(ttl_sample_rate_hz) or ttl_sample_rate_hz <= 0:
        return None, ["TTL sample rate must be finite and positive"]

    speed = spacing / dwell_time_s
    edge = info.edge_spacing
    fastest = speed * (1 + scan.speed_tolerance)

    divider, violations = _whole_edges(spacing, edge, "plane spacing")
    if fastest > info.max_speed:
        violations.append(
            f"a {dwell_time_s * 1e3:g} ms dwell over {spacing:g} needs {speed:g}/s, beyond the scan axis's "
            f"{info.max_speed:g}/s with the {scan.speed_tolerance:.0%} speed tolerance; "
            f"use a dwell of at least {spacing * (1 + scan.speed_tolerance) / info.max_speed * 1e3:g} ms"
        )
    # The TTL is high for two edges; at the fastest speed a DI line recording it must still see two samples.
    # Encoder-derived TTLs alone (no `ttl_line`) have no such limit.
    if scan.ttl_line is not None and fastest * _TTL_MIN_SAMPLES > _TTL_HIGH_EDGES * edge * ttl_sample_rate_hz:
        violations.append(
            f"at {fastest:g}/s the stage TTL is high for {_TTL_HIGH_EDGES * edge / fastest * 1e6:g} us, under "
            f"{_TTL_MIN_SAMPLES} samples of the {ttl_sample_rate_hz:g} Hz DI clock; lengthen the dwell time"
        )
    filter_s, filter_errors = _encoder_filter(pacing, edge, fastest)
    violations.extend(filter_errors)

    window_length = planes * spacing
    low = start - window_length if direction == -1 else start
    window, window_errors = _window_plan(pacing, info, low, window_length)
    if window is not None and direction == -1:
        window = (window[1], window[0])
    violations.extend(window_errors)

    # A frame that starts just before the last TTL must finish before the stage may decelerate.
    longest_frame_s = max(1 / rate for rate in frame_rates_hz.values())
    ramp = _ramp(speed, info)
    initial_delay = max(scan.lead_in_edges, math.ceil(ramp / edge) + 2)
    pass_start_0 = -(initial_delay - 1) * edge
    window_end_0 = window_length
    last_ttl_end_0 = (
        ((2 if window else 1) + planes * divider + _TRAILING_EDGES) * edge
        + speed * (longest_frame_s + _LEAD_OUT_S)
    )
    pass_end_0 = max(last_ttl_end_0, window_end_0 + speed * _LEAD_OUT_S) + ramp
    runway_warnings: list[str] = []
    if runway_s is not None:
        pass_start_0, pass_end_0, initial_delay, runway_errors = _apply_runway(
            runway_s,
            speed=speed,
            edge=edge,
            round_up=True,
            z_start=0.0,
            window_end=window_end_0,
            start=pass_start_0,
            end=pass_end_0,
        )
        for err in runway_errors:
            if allow_short_runway and "runway is too short" in err:
                runway_warnings.append("runway is shorter than ramp distance; stage speed will not be consistent")
            else:
                violations.append(err)
    initial_delay = 2 if window is not None else initial_delay
    before = -pass_start_0
    after = pass_end_0 - window_length
    if direction == 1:
        pass_start = start - before
        pass_end = start + window_length + after
        first_ttl = (start if window else pass_start) + (initial_delay - 1) * edge
        first_exposure = (first_ttl, first_ttl + edge)
    else:
        pass_start = start + before
        pass_end = start - window_length - after
        first_ttl = (start if window else pass_start) - (initial_delay - 1) * edge
        first_exposure = (first_ttl - edge, first_ttl)
    violations.extend(_range_violations(min(pass_start, pass_end), max(pass_start, pass_end), limits))
    division, division_errors = _division(
        cycles=planes + 1,
        divider=divider,
        initial_delay=initial_delay,
        filter_s=filter_s,
        pacing=pacing,
        noun="stage TTLs",
    )
    violations.extend(division_errors)

    if violations or division is None:
        return None, violations
    timeout_s = _MIN_TIMEOUT_S + 2 * abs(pass_end - pass_start) / speed
    return (
        ContinuousPass(
            start=pass_start,
            end=pass_end,
            speed=speed,
            division=division,
            window=window,
            first_exposure=first_exposure,
            timeout_s=timeout_s,
            free_run=FreeRunPlan(
                plane_spacing=spacing,
                dwell_time_s=dwell_time_s,
                n_planes=planes,
                max_frames={cid: math.ceil(rate * timeout_s) for cid, rate in frame_rates_hz.items()},
                ttl_division=division,
                warnings=(*runway_warnings, *_frame_warnings(dwell_time_s, frame_rates_hz, scan.speed_tolerance)),
            ),
        ),
        [],
    )


def _frame_warnings(dwell_time_s: float, frame_rates_hz: Mapping[str, float], speed_tolerance: float) -> list[str]:
    """Warn per camera when a plane draws on fewer than two raw frames.

    A frame interval at or above the shortest plane period (the dwell time at the fastest tolerated speed) gets
    the stronger warning, since planes may then fall between frame starts.
    """
    shortest_plane_s = dwell_time_s / (1 + speed_tolerance)
    warnings: list[str] = []
    for camera_id, rate in sorted(frame_rates_hz.items()):
        frame_s = 1 / rate
        if frame_s >= shortest_plane_s:
            warnings.append(
                f"camera '{camera_id}' frame interval {frame_s * 1e3:g} ms is not below the "
                f"{shortest_plane_s * 1e3:g} ms shortest plane period; some planes may start no frame"
            )
        elif dwell_time_s * rate < _MIN_FRAMES_PER_PLANE:
            warnings.append(
                f"camera '{camera_id}' gives {dwell_time_s * rate:.2g} raw frames per plane, under "
                f"{_MIN_FRAMES_PER_PLANE}; each frame spreads across planes"
            )
    return warnings


__all__ = ["ContinuousPass", "FreeRunPlan", "plan_continuous_pass", "plan_free_run_pass"]


def _window_plan(
    pacing: EdgePacing, info: ContinuousScanInfo, start: float, length: float
) -> tuple[tuple[float, float] | None, list[str]]:
    enabled = pacing.window_source is not None
    if enabled != info.window_available:
        return None, ["Stage window output and DAQ window input must be configured together"]
    return ((start, start + length) if enabled else None), []
