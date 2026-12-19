"""Synthetic free-run passes with ground truth.

A free-run pass is what a continuous scan writes when the cameras run on their own timers and the
stage's encoder-derived TTLs define the output planes: one S1 OME-Zarr per camera (z = delivered
frame index), ``scan.json`` with a ``free_run`` block, and ``scan_events.npz`` holding every event
time on the DAQ clock. This module builds such a pass from a forward model of the acquisition, so a
resampler can be checked against a known sample.

Geometry. Stage coordinates are sample-fixed micrometres ``(u, v, w)``: ``u`` along the scan axis
in the encoder's units and sign, ``v`` along sensor rows' direction, and ``w`` perpendicular to
both. The light sheet makes ``sheet_angle_deg`` (theta) with the scan axis and is tilted along
sensor columns, as Voxel's ``shear_xz`` assumes. With the encoder at ``p``, sensor pixel
``(Y, X)`` images::

    u = p + X * pixel_size_um * cos(theta)
    v = Y * pixel_size_um
    w = X * pixel_size_um * sin(theta)

so column 0 is the reference: a point at stage-frame ``u`` lies in column 0's view when the encoder
reads ``u``. At theta = 90 degrees the camera frame and the stage frame coincide.

Timing. Row ``Y`` of a frame whose Expose Out rises at ``T`` collects light over
``[T + delta + line_time * r(Y), ... + exposure]``, where ``r`` is :func:`row_readout_index`.
Each exposure is integrated over sub-steps of that interval against the stage's analytic motion
(nominal speed with sinusoidal ripple and raised-cosine stalls/surges). Recorded event times are
quantized to the DAQ clock; the forward model uses the true times.

Sample. Isotropic Gaussian beads in stage coordinates; the sheet is infinitely thin and each pixel
samples one point, so all optical blur is folded into the bead width. S1 counts are
``baseline + gain * mean intensity over the exposure`` (Poisson on the signal term when ``noise``).

Ground truth, per camera, in intensity units on the TTL plane grid (plane ``k`` centred at the
midpoint of the true stage positions at ``ttl_s[k]`` and ``ttl_s[k + 1]``):

- ``camera_plane_centre`` / ``camera_plane_mean``: what pixel ``(Y, X)`` sees with the stage at the
  plane centre / averaged uniformly over the plane's travel (camera frame).
- ``stage_plane_centre`` / ``stage_plane_mean``: the sample at ``u`` = plane centre / averaged over
  the plane, on the grid ``v = Y * pixel_size_um``, ``w = X * pixel_size_um * sin(theta)`` (stage
  frame). :func:`bead_intensity` evaluates the sample on any other grid.
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ome_zarr_writer import ScaleLevel, UIVec3D, UVec3D, WriterConfig
from ome_zarr_writer.array.ts import TSArrayWriter

type ReadoutOrder = Literal["top_down", "bottom_up", "center_out"]
type TtlSource = Literal["di", "virtual"]
type CameraSync = Literal["independent", "camera_1_leads"]
type OutputFrame = Literal["stage", "camera"]

EVENTS_FILE = "scan_events.npz"
GROUND_TRUTH_DIR = "ground_truth"

_READOUT_ORDERS = ("top_down", "bottom_up", "center_out")
# Beads are cut off beyond this many sigmas: exp(-18) ~ 2e-8 of the peak, far below one count.
_BEAD_REACH_SIGMA = 6.0
# Absorbs float error when a true time or position lands exactly on a clock tick or encoder edge.
_GRID_TOLERANCE = 1e-6
_TRUTH_PLANE_CHUNK = 16


@dataclass(frozen=True)
class Ripple:
    """Sinusoidal speed ripple: speed factor ``1 + amplitude * sin(2 pi f t + phase)``, random phase."""

    amplitude: float
    frequency_hz: float


@dataclass(frozen=True)
class SpeedEvent:
    """A raised-cosine change of speed: the factor reaches ``factor`` midway through the event.

    ``factor`` 0 is a full stall, between 0 and 1 a slowdown, above 1 a surge.
    """

    start_s: float
    duration_s: float
    factor: float


@dataclass(frozen=True)
class StageSpec:
    """Stage motion and the TTL plane grid along the scan axis.

    The stage reaches ``window_start_um`` (the first TTL) after ``lead_s`` at nominal speed, and
    recording stops ``tail_s`` after the last of ``n_planes + 1`` TTLs.
    """

    plane_spacing_um: float
    dwell_time_s: float
    n_planes: int
    encoder_edge_um: float
    window_start_um: float
    scan_direction: Literal[1, -1] = 1
    lead_s: float = 0.005
    tail_s: float = 0.005
    ripple: tuple[Ripple, ...] = ()
    events: tuple[SpeedEvent, ...] = ()

    @property
    def speed_um_s(self) -> float:
        return self.plane_spacing_um / self.dwell_time_s


@dataclass(frozen=True)
class CameraSpec:
    """One free-running rolling-shutter camera.

    Frame numbers start at ``first_frame_number`` and count every exposure. Dropped frames are
    exposed but never delivered; untimed frames are delivered without Expose Out times. Under
    ``camera_1_leads`` sync, a follower's ``start_s`` and ``frame_period_s`` are ignored: it exposes
    ``sync_lag_s`` after each leader exposure, with ``frame_jitter_s`` as the lag's jitter.
    """

    camera_id: str
    channel: str
    rows: int
    cols: int
    exposure_s: float
    frame_period_s: float
    start_s: float = 0.0
    frame_jitter_s: float = 0.0
    delta_s: float = 0.0
    line_time_s: float = 0.0
    readout_order: ReadoutOrder = "top_down"
    first_frame_number: int = 1
    dropped_frame_numbers: tuple[int, ...] = ()
    untimed_frame_numbers: tuple[int, ...] = ()
    drop_probability: float = 0.0
    gain: float = 1000.0
    baseline: float = 100.0


@dataclass(frozen=True)
class SampleSpec:
    """A sparse bead volume filling the swept region; widths and amplitudes drawn uniformly."""

    n_beads: int
    sigma_um: tuple[float, float]
    amplitude: tuple[float, float] = (0.5, 1.0)
    min_separation_sigma: float = 4.0


@dataclass(frozen=True)
class FreeRunSimSpec:
    """Everything a simulated free-run pass depends on except the seed."""

    stage: StageSpec
    cameras: tuple[CameraSpec, ...]
    sample: SampleSpec
    pixel_size_um: float
    sheet_angle_deg: float
    clock_hz: float = 100_000.0
    ttl_source: TtlSource = "virtual"
    di_ttl_delay_s: float = 0.0
    sync: CameraSync = "independent"
    sync_lag_s: float = 0.0
    output_frame: OutputFrame = "stage"
    substeps: int = 8
    max_substep_travel_sigma: float = 0.1
    noise: bool = False


@dataclass(frozen=True)
class Beads:
    """Bead centres ``(u, v, w)`` in stage micrometres, with widths and peak amplitudes."""

    centre_um: np.ndarray
    sigma_um: np.ndarray
    amplitude: np.ndarray


@dataclass(frozen=True)
class CameraTruth:
    camera_plane_centre: np.ndarray
    camera_plane_mean: np.ndarray
    stage_plane_centre: np.ndarray
    stage_plane_mean: np.ndarray
    stage_v_um: np.ndarray
    stage_w_um: np.ndarray
    true_frame_start_s: np.ndarray
    true_dropped_frame_start_s: np.ndarray
    gain: float
    baseline: float


@dataclass(frozen=True)
class GroundTruth:
    """The simulated sample and plane grid; see the module docstring for frame definitions."""

    beads: Beads
    bead_crossing_um: np.ndarray
    plane_boundary_um: np.ndarray
    plane_centre_um: np.ndarray
    nominal_boundary_um: np.ndarray
    boundary_crossing_s: np.ndarray
    cameras: dict[str, CameraTruth]
    pixel_size_um: float
    sheet_angle_deg: float
    seed: int
    spec: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulatedPass:
    """A pass in memory: the ``scan.json`` record, the events, S1 frames per camera, and truth."""

    scan: dict[str, Any]
    events: dict[str, np.ndarray]
    s1: dict[str, np.ndarray]
    truth: GroundTruth
    spec: FreeRunSimSpec


def row_readout_index(rows: int, order: ReadoutOrder) -> np.ndarray:
    """Line-time multiples after the first row at which each sensor row starts exposing.

    ``center_out`` reads the two halves outward from the middle together, so rows ``c - 1 - j``
    and ``c + j`` share index ``j`` (``c = rows // 2``; an odd sensor's middle row is index 0).
    """
    y = np.arange(rows)
    match order:
        case "top_down":
            return y
        case "bottom_up":
            return rows - 1 - y
        case "center_out":
            return np.floor(np.abs(y - (rows - 1) / 2)).astype(np.int64)
        case _:
            raise ValueError(f"unknown readout order {order!r}")


def bead_intensity(beads: Beads, u_um: np.ndarray, v_um: np.ndarray, w_um: np.ndarray) -> np.ndarray:
    """The sample's intensity at stage coordinates; the arguments broadcast against each other."""
    u, v, w = np.broadcast_arrays(np.asarray(u_um, float), np.asarray(v_um, float), np.asarray(w_um, float))
    out = np.zeros(u.shape)
    for (bu, bv, bw), sigma, amp in zip(beads.centre_um, beads.sigma_um, beads.amplitude, strict=True):
        out += amp * np.exp(-((u - bu) ** 2 + (v - bv) ** 2 + (w - bw) ** 2) / (2.0 * sigma**2))
    return out


def _render(beads: Beads, base_u: np.ndarray, col_u: np.ndarray, row_v: np.ndarray, col_w: np.ndarray) -> np.ndarray:
    """Intensity at ``u = base_u[a, y] + col_u[x]``, ``v = row_v[y]``, ``w = col_w[x]``, shape (A, Y, X).

    ``base_u`` may have a single column when ``u`` does not depend on the row. ``row_v`` and
    ``col_w`` must be increasing. Each bead touches only the rows, columns and leading entries
    within its reach, which keeps large frames cheap.
    """
    out = np.zeros((base_u.shape[0], row_v.size, col_w.size))
    a_lo = base_u.min(axis=1) + col_u.min()
    a_hi = base_u.max(axis=1) + col_u.max()
    base_lo, base_hi = float(base_u.min()), float(base_u.max())
    per_row = base_u.shape[1] > 1
    u_by_column = col_u[-1] > col_u[0]
    reach_all = _BEAD_REACH_SIGMA * beads.sigma_um
    centre = beads.centre_um.reshape(-1, 3)
    near = (
        (np.abs(centre[:, 1] - np.clip(centre[:, 1], row_v[0], row_v[-1])) < reach_all)
        & (np.abs(centre[:, 2] - np.clip(centre[:, 2], col_w[0], col_w[-1])) < reach_all)
        & (centre[:, 0] > a_lo.min() - reach_all)
        & (centre[:, 0] < a_hi.max() + reach_all)
    )
    for i in np.flatnonzero(near):
        (bu, bv, bw), sigma, amp, reach = centre[i], beads.sigma_um[i], beads.amplitude[i], reach_all[i]
        a_idx = np.flatnonzero((a_lo - reach < bu) & (bu < a_hi + reach))
        y0, y1 = np.searchsorted(row_v, [bv - reach, bv + reach])
        x0, x1 = np.searchsorted(col_w, [bw - reach, bw + reach])
        if u_by_column:
            # A tilted sheet shows the bead only in columns whose u can come within reach of it.
            ux0, ux1 = np.searchsorted(col_u, [bu - reach - base_hi, bu + reach - base_lo])
            x0, x1 = max(x0, ux0), min(x1, ux1)
        if a_idx.size == 0 or y0 >= y1 or x0 >= x1:
            continue
        u = base_u[a_idx, y0:y1] if per_row else base_u[a_idx]
        du = u[:, :, None] + col_u[None, None, x0:x1] - bu
        dw = (col_w[x0:x1] - bw)[None, None, :]
        # The row term separates from the exponential, so it is evaluated once per row.
        g_v = np.exp(-((row_v[y0:y1] - bv) ** 2) / (2.0 * sigma**2))[None, :, None]
        out[a_idx, y0:y1, x0:x1] += amp * np.exp(-(du**2 + dw**2) / (2.0 * sigma**2)) * g_v
    return out


@dataclass(frozen=True)
class _StageMotion:
    """Analytic stage position ``start + direction * speed * travel(t)`` (travel in nominal seconds)."""

    start_um: float
    direction: int
    speed_um_s: float
    ripple: tuple[Ripple, ...]
    phases: np.ndarray
    events: tuple[SpeedEvent, ...]

    def travel_s(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        travel = t.copy()
        for r, phase in zip(self.ripple, self.phases, strict=True):
            omega = 2.0 * math.pi * r.frequency_hz
            travel += r.amplitude / omega * (math.cos(phase) - np.cos(omega * t + phase))
        for e in self.events:
            x = np.clip(t - e.start_s, 0.0, e.duration_s)
            travel += (
                (e.factor - 1.0) * 0.5 * (x - e.duration_s / (2.0 * math.pi) * np.sin(2.0 * math.pi * x / e.duration_s))
            )
        return travel

    def speed_factor(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        factor = np.ones_like(t)
        for r, phase in zip(self.ripple, self.phases, strict=True):
            factor += r.amplitude * np.sin(2.0 * math.pi * r.frequency_hz * t + phase)
        for e in self.events:
            x = np.clip(t - e.start_s, 0.0, e.duration_s)
            factor += (e.factor - 1.0) * 0.5 * (1.0 - np.cos(2.0 * math.pi * x / e.duration_s))
        return factor

    def position_um(self, t: np.ndarray) -> np.ndarray:
        return self.start_um + self.direction * self.speed_um_s * self.travel_s(t)

    def time_at_travel(self, travel: np.ndarray) -> np.ndarray:
        """Invert ``travel_s`` by bisection; valid while the stage never reverses."""
        target = np.asarray(travel, float)
        lo = np.zeros_like(target)
        hi = np.maximum(2.0 * target, 1e-3)
        for _ in range(64):
            short = self.travel_s(hi) < target
            if not short.any():
                break
            hi = np.where(short, 2.0 * hi, hi)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            below = self.travel_s(mid) < target
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return hi


def _check_spec(spec: FreeRunSimSpec) -> None:
    stage = spec.stage
    edges_per_plane = stage.plane_spacing_um / stage.encoder_edge_um
    start_edges = stage.window_start_um / stage.encoder_edge_um
    checks = [
        (stage.n_planes >= 1, "n_planes must be at least 1"),
        (stage.plane_spacing_um > 0 and stage.dwell_time_s > 0, "plane spacing and dwell time must be positive"),
        (stage.encoder_edge_um > 0, "encoder_edge_um must be positive"),
        (abs(edges_per_plane - round(edges_per_plane)) < 1e-9, "plane spacing must be a whole number of edges"),
        (abs(start_edges - round(start_edges)) < 1e-9, "window_start_um must lie on an encoder edge"),
        (stage.scan_direction in {1, -1}, "scan_direction must be 1 or -1"),
        (stage.lead_s >= 0 and stage.tail_s >= 0, "lead_s and tail_s must not be negative"),
        (all(e.duration_s > 0 and e.factor >= 0 for e in stage.events), "events need duration > 0, factor >= 0"),
        (0.0 < spec.sheet_angle_deg <= 90.0, "sheet_angle_deg must be in (0, 90]"),
        (spec.pixel_size_um > 0 and spec.clock_hz > 0, "pixel size and clock rate must be positive"),
        (spec.substeps >= 1 and spec.max_substep_travel_sigma > 0, "substep settings must be positive"),
        (len(spec.cameras) >= 1, "at least one camera is required"),
        (len({c.camera_id for c in spec.cameras}) == len(spec.cameras), "camera ids must be unique"),
        (len({c.channel for c in spec.cameras}) == len(spec.cameras), "channels must be unique"),
        (spec.sample.n_beads >= 0 and 0 < spec.sample.sigma_um[0] <= spec.sample.sigma_um[1], "bad bead widths"),
    ]
    for ok, message in checks:
        if not ok:
            raise ValueError(message)
    for cam in spec.cameras:
        _check_camera(cam)
    leader = spec.cameras[0]
    if spec.sync == "camera_1_leads" and any(c.exposure_s > leader.frame_period_s for c in spec.cameras[1:]):
        raise ValueError("a follower's exposure must fit inside the leader's frame period")


def _check_camera(cam: CameraSpec) -> None:
    overlap = set(cam.dropped_frame_numbers) & set(cam.untimed_frame_numbers)
    checks = [
        (cam.rows >= 1 and cam.cols >= 1, "frame shape must be positive"),
        (cam.exposure_s > 0, "exposure must be positive"),
        (cam.frame_period_s >= cam.exposure_s, "frame period must be at least the exposure"),
        (cam.start_s >= 0 and cam.line_time_s >= 0 and cam.frame_jitter_s >= 0, "negative camera timing"),
        (cam.readout_order in _READOUT_ORDERS, f"readout order must be one of {_READOUT_ORDERS}"),
        (0.0 <= cam.drop_probability < 1.0, "drop_probability must be in [0, 1)"),
        (not overlap, f"frames {sorted(overlap)} cannot be both dropped and untimed"),
    ]
    for ok, message in checks:
        if not ok:
            raise ValueError(f"camera {cam.camera_id}: {message}")


def _quantize_up(t: np.ndarray, clock_hz: float) -> np.ndarray:
    """The first DAQ sample at or after each time."""
    return np.ceil(np.asarray(t) * clock_hz - _GRID_TOLERANCE) / clock_hz


def _substep_count(spec: FreeRunSimSpec, travel_um: float) -> int:
    finest = spec.max_substep_travel_sigma * spec.sample.sigma_um[0]
    return max(spec.substeps, math.ceil(abs(travel_um) / finest))


@dataclass(frozen=True)
class _StageRecord:
    motion: _StageMotion
    nominal_boundary_um: np.ndarray
    crossing_s: np.ndarray
    end_s: float
    events: dict[str, np.ndarray]


def _simulate_stage(spec: FreeRunSimSpec, rng: np.random.Generator) -> _StageRecord:
    stage = spec.stage
    direction = stage.scan_direction
    motion = _StageMotion(
        start_um=stage.window_start_um - direction * stage.speed_um_s * stage.lead_s,
        direction=direction,
        speed_um_s=stage.speed_um_s,
        ripple=stage.ripple,
        phases=rng.uniform(0.0, 2.0 * math.pi, size=len(stage.ripple)),
        events=stage.events,
    )
    k = np.arange(stage.n_planes + 1)
    nominal = stage.window_start_um + direction * k * stage.plane_spacing_um
    crossing = motion.time_at_travel(stage.lead_s + k * stage.dwell_time_s)
    end_s = float(crossing[-1] + stage.tail_s)

    sample_t = np.arange(math.floor(end_s * spec.clock_hz + _GRID_TOLERANCE) + 1) / spec.clock_hz
    dense_t = np.concatenate(
        [sample_t, (sample_t[:-1] + sample_t[1:]) / 2, [e.start_s + e.duration_s / 2 for e in stage.events]]
    )
    if motion.speed_factor(dense_t).min() < 0:
        raise ValueError("ripple and speed events make the stage reverse; reduce amplitudes or raise stall factors")

    counts = np.floor(motion.position_um(sample_t) / stage.encoder_edge_um + _GRID_TOLERANCE).astype(np.int64)
    boundary_counts = np.rint(nominal / stage.encoder_edge_um).astype(np.int64)
    # An encoder reports the last edge passed: going up, b is passed once the count reaches b;
    # going down, once it falls below b.
    if direction == 1:
        ttl_index = np.searchsorted(counts, boundary_counts, side="left")
    else:
        ttl_index = np.searchsorted(-counts, -boundary_counts, side="right")
    if ttl_index[-1] >= sample_t.size:
        raise ValueError("the encoder never reaches the last plane boundary inside the recording")
    virtual_ttl = sample_t[ttl_index]
    ttl = _quantize_up(crossing + spec.di_ttl_delay_s, spec.clock_hz) if spec.ttl_source == "di" else virtual_ttl
    # Store the trace as change points, as a recorder does: the first and last samples and every count change.
    keep = np.flatnonzero(np.r_[True, np.diff(counts) != 0])
    keep = np.union1d(keep, [counts.size - 1])
    events = {
        "ttl_s": ttl.astype(np.float64),
        "virtual_ttl_s": virtual_ttl.astype(np.float64),
        "encoder_t_s": sample_t[keep],
        "encoder_um": counts[keep] * stage.encoder_edge_um,
    }
    return _StageRecord(motion, nominal, crossing, end_s, events)


@dataclass(frozen=True)
class _CameraFrames:
    """Every exposure the camera made inside the recording, delivered or not."""

    true_start_s: np.ndarray
    frame_number: np.ndarray
    delivered: np.ndarray
    timed: np.ndarray


def _last_light_s(cam: CameraSpec) -> float:
    """Time from Expose Out rise to the end of the last row's light."""
    return cam.delta_s + cam.line_time_s * int(row_readout_index(cam.rows, cam.readout_order).max()) + cam.exposure_s


def _free_running_starts(cam: CameraSpec, end_s: float, rng: np.random.Generator) -> np.ndarray:
    # Jitter can shorten an interval down to the exposure, so draw enough for that worst case.
    n = math.ceil((end_s - cam.start_s) / cam.exposure_s) + 2
    intervals = cam.frame_period_s + cam.frame_jitter_s * rng.standard_normal(n)
    intervals = np.maximum(intervals, cam.exposure_s)
    return cam.start_s + np.concatenate([[0.0], np.cumsum(intervals)])


def _frames(cam: CameraSpec, starts: np.ndarray, end_s: float, rng: np.random.Generator) -> _CameraFrames:
    starts = starts[(starts >= 0) & (starts + _last_light_s(cam) <= end_s + 1e-12)]
    numbers = cam.first_frame_number + np.arange(starts.size)
    delivered = ~np.isin(numbers, cam.dropped_frame_numbers) & (rng.random(starts.size) >= cam.drop_probability)
    timed = ~np.isin(numbers, cam.untimed_frame_numbers)
    return _CameraFrames(starts, numbers, delivered, timed | ~delivered)


def _camera_frames(spec: FreeRunSimSpec, end_s: float, rngs: Sequence[np.random.Generator]) -> dict[str, _CameraFrames]:
    frames: dict[str, _CameraFrames] = {}
    leader = spec.cameras[0]
    leader_starts = _free_running_starts(leader, end_s, rngs[0])
    for cam, rng in zip(spec.cameras, rngs, strict=True):
        if cam is leader or spec.sync == "independent":
            starts = leader_starts if cam is leader else _free_running_starts(cam, end_s, rng)
        else:
            starts = leader_starts + spec.sync_lag_s + cam.frame_jitter_s * rng.standard_normal(leader_starts.size)
        frames[cam.camera_id] = _frames(cam, starts, end_s, rng)
    return frames


def _camera_events(cam: CameraSpec, frames: _CameraFrames, clock_hz: float) -> dict[str, np.ndarray]:
    delivered = frames.delivered
    start = _quantize_up(frames.true_start_s[delivered], clock_hz)
    end = _quantize_up(frames.true_start_s[delivered] + cam.exposure_s, clock_hz)
    untimed = ~frames.timed[delivered]
    start[untimed] = np.nan
    end[untimed] = np.nan
    prefix = cam.camera_id
    return {
        f"{prefix}/frame_start_s": start.astype(np.float64),
        f"{prefix}/frame_end_s": end.astype(np.float64),
        f"{prefix}/frame_number": frames.frame_number[delivered].astype(np.int64),
        f"{prefix}/dropped_frame_number": frames.frame_number[~delivered].astype(np.int64),
    }


@dataclass(frozen=True)
class _Optics:
    row_v: np.ndarray
    col_u: np.ndarray
    col_w: np.ndarray


def _optics(spec: FreeRunSimSpec, cam: CameraSpec) -> _Optics:
    theta = math.radians(spec.sheet_angle_deg)
    cols = np.arange(cam.cols) * spec.pixel_size_um
    return _Optics(
        row_v=np.arange(cam.rows) * spec.pixel_size_um,
        col_u=cols * math.cos(theta),
        col_w=cols * math.sin(theta),
    )


def _expose(
    spec: FreeRunSimSpec,
    cam: CameraSpec,
    motion: _StageMotion,
    beads: Beads,
    true_starts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Integrate each frame's rows over their light intervals; returns uint16 counts (frames, Y, X)."""
    optics = _optics(spec, cam)
    row_delay = cam.delta_s + cam.line_time_s * row_readout_index(cam.rows, cam.readout_order)
    if cam.line_time_s == 0:
        row_delay = row_delay[:1]  # every row shares one light interval
    out = np.empty((true_starts.size, cam.rows, cam.cols), dtype=np.uint16)
    for i, start in enumerate(true_starts):
        row_start = start + row_delay
        travel = motion.position_um(row_start + cam.exposure_s) - motion.position_um(row_start)
        n = _substep_count(spec, float(np.abs(travel).max()))
        t = row_start[None, :] + (np.arange(n)[:, None] + 0.5) * (cam.exposure_s / n)
        mean = _render(beads, motion.position_um(t), optics.col_u, optics.row_v, optics.col_w).mean(axis=0)
        signal = cam.gain * mean
        if spec.noise:
            signal = rng.poisson(signal).astype(np.float64)
        out[i] = np.clip(np.rint(cam.baseline + signal), 0, np.iinfo(np.uint16).max)
    return out


def _sample_beads(spec: FreeRunSimSpec, boundary_um: np.ndarray, rng: np.random.Generator) -> tuple[Beads, np.ndarray]:
    """Place beads where the sheet sweeps between the first and last TTL; also return each crossing."""
    sample = spec.sample
    theta = math.radians(spec.sheet_angle_deg)
    v_extent = (max(c.rows for c in spec.cameras) - 1) * spec.pixel_size_um
    w_extent = (max(c.cols for c in spec.cameras) - 1) * spec.pixel_size_um * math.sin(theta)
    lo, hi = float(boundary_um.min()), float(boundary_um.max())
    sigma = rng.uniform(*sample.sigma_um, size=sample.n_beads)
    amplitude = rng.uniform(*sample.amplitude, size=sample.n_beads)
    centres: list[np.ndarray] = []
    crossings: list[float] = []
    for i in range(sample.n_beads):
        for _ in range(1000):
            crossing = rng.uniform(lo, hi)
            v, w = rng.uniform(0.0, v_extent), rng.uniform(0.0, w_extent)
            candidate = np.array([crossing + w / math.tan(theta), v, w])
            spacing = sample.min_separation_sigma * np.maximum(sigma[i], sigma[: len(centres)])
            if not centres or (np.linalg.norm(np.asarray(centres) - candidate, axis=1) >= spacing).all():
                centres.append(candidate)
                crossings.append(crossing)
                break
        else:
            raise ValueError("cannot place beads at the requested separation; lower n_beads or min_separation_sigma")
    centre_um = np.asarray(centres).reshape(-1, 3)
    return Beads(centre_um, sigma, amplitude), np.asarray(crossings)


def _render_planes(
    spec: FreeRunSimSpec, beads: Beads, boundary_um: np.ndarray, optics: _Optics, col_u: np.ndarray, *, mean: bool
) -> np.ndarray:
    """Truth per plane, float32 (planes, Y, X): at the plane centre, or averaged over its travel."""
    width = np.diff(boundary_um)
    n = _substep_count(spec, float(np.abs(width).max())) if mean else 1
    fractions = (np.arange(n) + 0.5) / n if mean else np.array([0.5])
    positions = boundary_um[:-1, None] + width[:, None] * fractions[None, :]
    out = np.empty((width.size, optics.row_v.size, optics.col_w.size), dtype=np.float32)
    for k0 in range(0, width.size, _TRUTH_PLANE_CHUNK):
        chunk = positions[k0 : k0 + _TRUTH_PLANE_CHUNK].reshape(-1)
        rendered = _render(beads, chunk[:, None], col_u, optics.row_v, optics.col_w)
        out[k0 : k0 + _TRUTH_PLANE_CHUNK] = rendered.reshape(-1, n, *rendered.shape[1:]).mean(axis=1)
    return out


def _camera_truth(
    spec: FreeRunSimSpec, cam: CameraSpec, beads: Beads, boundary_um: np.ndarray, frames: _CameraFrames
) -> CameraTruth:
    optics = _optics(spec, cam)
    flat = np.zeros_like(optics.col_u)
    return CameraTruth(
        camera_plane_centre=_render_planes(spec, beads, boundary_um, optics, optics.col_u, mean=False),
        camera_plane_mean=_render_planes(spec, beads, boundary_um, optics, optics.col_u, mean=True),
        stage_plane_centre=_render_planes(spec, beads, boundary_um, optics, flat, mean=False),
        stage_plane_mean=_render_planes(spec, beads, boundary_um, optics, flat, mean=True),
        stage_v_um=optics.row_v,
        stage_w_um=optics.col_w,
        true_frame_start_s=frames.true_start_s[frames.delivered],
        true_dropped_frame_start_s=frames.true_start_s[~frames.delivered],
        gain=cam.gain,
        baseline=cam.baseline,
    )


def _scan_record(spec: FreeRunSimSpec, frames: Mapping[str, _CameraFrames]) -> dict[str, Any]:
    stage = spec.stage
    cameras: dict[str, Any] = {}
    for cam in spec.cameras:
        f = frames[cam.camera_id]
        cameras[cam.camera_id] = {
            "channel": cam.channel,
            "frames_delivered": int(f.delivered.sum()),
            "frames_dropped": int((~f.delivered).sum()),
            "frames_untimed": int((~f.timed).sum()),
            "exposure_time_ms": cam.exposure_s * 1e3,
            "calibration": {
                "delta_s": cam.delta_s,
                "line_time_s": cam.line_time_s,
                "readout_order": cam.readout_order,
                "source": "measured",
            },
        }
    return {
        "mode": "free_run",
        "free_run": {
            "events_file": EVENTS_FILE,
            "time_base": "daq",
            "plane_spacing_um": stage.plane_spacing_um,
            "dwell_time_ms": stage.dwell_time_s * 1e3,
            "stage_speed_um_s": stage.speed_um_s,
            "scan_axis": "z",
            "scan_direction": stage.scan_direction,
            "ttl_source": spec.ttl_source,
            "sync": spec.sync,
            "output_frame": spec.output_frame,
            "cameras": cameras,
        },
    }


def simulate_free_run_pass(spec: FreeRunSimSpec, *, seed: int) -> SimulatedPass:
    """Simulate a free-run pass in memory.

    Raises:
        ValueError: if the spec is inconsistent (for example a plane spacing that is not a whole
            number of encoder edges, or ripple that would make the stage reverse).
    """
    _check_spec(spec)
    # Independent streams per concern, so changing one camera or the sample leaves the others alone.
    stage_seq, sample_seq, *camera_seqs = np.random.SeedSequence(seed).spawn(2 + 2 * len(spec.cameras))
    stage = _simulate_stage(spec, np.random.default_rng(stage_seq))
    frames = _camera_frames(spec, stage.end_s, [np.random.default_rng(s) for s in camera_seqs[0::2]])
    true_boundary = stage.motion.position_um(stage.events["ttl_s"])
    beads, crossings = _sample_beads(spec, true_boundary, np.random.default_rng(sample_seq))

    events = dict(stage.events)
    s1: dict[str, np.ndarray] = {}
    cameras: dict[str, CameraTruth] = {}
    for cam, noise_seq in zip(spec.cameras, camera_seqs[1::2], strict=True):
        f = frames[cam.camera_id]
        events.update(_camera_events(cam, f, spec.clock_hz))
        starts = f.true_start_s[f.delivered]
        s1[cam.camera_id] = _expose(spec, cam, stage.motion, beads, starts, np.random.default_rng(noise_seq))
        cameras[cam.camera_id] = _camera_truth(spec, cam, beads, true_boundary, f)

    truth = GroundTruth(
        beads=beads,
        bead_crossing_um=crossings,
        plane_boundary_um=true_boundary,
        plane_centre_um=(true_boundary[:-1] + true_boundary[1:]) / 2,
        nominal_boundary_um=stage.nominal_boundary_um,
        boundary_crossing_s=stage.crossing_s,
        cameras=cameras,
        pixel_size_um=spec.pixel_size_um,
        sheet_angle_deg=spec.sheet_angle_deg,
        seed=seed,
        spec=asdict(spec),
    )
    return SimulatedPass(scan=_scan_record(spec, frames), events=events, s1=s1, truth=truth, spec=spec)


def _write_s1(
    target: Path, frames: np.ndarray, *, channel: str, voxel_z_um: float, pixel_um: float, shear_xz: float
) -> None:
    """Write one S1 dataset with the writer's metadata layout (L0 only), without its worker pool."""
    config = WriterConfig(
        volume_shape=UIVec3D(z=frames.shape[0], y=frames.shape[1], x=frames.shape[2]),
        voxel_size=UVec3D(z=voxel_z_um, y=pixel_um, x=pixel_um),
        max_level=ScaleLevel.L0,
        shear_xz=shear_xz,
        channel_label=channel,
    )
    config.dataset.write_metadata(target)
    writer = TSArrayWriter()
    writer.open(target / str(ScaleLevel.L0.value))
    try:
        writer.write_slice(0, 0, frames)
    finally:
        writer.close()


def _truth_arrays(truth: GroundTruth) -> dict[str, np.ndarray]:
    arrays = {
        "beads/centre_um": truth.beads.centre_um,
        "beads/sigma_um": truth.beads.sigma_um,
        "beads/amplitude": truth.beads.amplitude,
        "beads/crossing_um": truth.bead_crossing_um,
        "plane_boundary_um": truth.plane_boundary_um,
        "plane_centre_um": truth.plane_centre_um,
        "nominal_boundary_um": truth.nominal_boundary_um,
        "boundary_crossing_s": truth.boundary_crossing_s,
    }
    for camera_id, cam in truth.cameras.items():
        for name in (
            "camera_plane_centre",
            "camera_plane_mean",
            "stage_plane_centre",
            "stage_plane_mean",
            "stage_v_um",
            "stage_w_um",
            "true_frame_start_s",
            "true_dropped_frame_start_s",
        ):
            arrays[f"{camera_id}/{name}"] = getattr(cam, name)
    return arrays


def write_free_run_pass(sim: SimulatedPass, out_dir: Path) -> Path:
    """Write a simulated pass to ``out_dir``: S1 datasets, ``scan.json``, events and ``ground_truth/``.

    Raises:
        FileExistsError: if ``out_dir`` already holds a ``scan.json``.
    """
    out_dir = Path(out_dir)
    if (out_dir / "scan.json").exists():
        raise FileExistsError(f"{out_dir} already holds a pass")
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = sim.spec
    shear_xz = spec.stage.scan_direction * math.cos(math.radians(spec.sheet_angle_deg))
    for cam in spec.cameras:
        _write_s1(
            out_dir / f"{cam.channel}.ome.zarr",
            sim.s1[cam.camera_id],
            channel=cam.channel,
            voxel_z_um=spec.stage.speed_um_s * cam.frame_period_s,
            pixel_um=spec.pixel_size_um,
            shear_xz=shear_xz,
        )
    (out_dir / "scan.json").write_text(json.dumps(sim.scan, indent=2), encoding="utf-8")
    np.savez(out_dir / EVENTS_FILE, **sim.events)  # pyright: ignore[reportArgumentType]

    truth_dir = out_dir / GROUND_TRUTH_DIR
    truth_dir.mkdir()
    np.savez(truth_dir / "truth.npz", **_truth_arrays(sim.truth))  # pyright: ignore[reportArgumentType]
    meta = {
        "seed": sim.truth.seed,
        "pixel_size_um": sim.truth.pixel_size_um,
        "sheet_angle_deg": sim.truth.sheet_angle_deg,
        "cameras": {cid: {"gain": c.gain, "baseline": c.baseline} for cid, c in sim.truth.cameras.items()},
        "spec": sim.truth.spec,
        "definitions": __doc__,
    }
    (truth_dir / "truth.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def generate_free_run_pass(spec: FreeRunSimSpec, out_dir: Path, *, seed: int) -> SimulatedPass:
    """Simulate a free-run pass from ``spec`` and ``seed`` and write it to ``out_dir``."""
    sim = simulate_free_run_pass(spec, seed=seed)
    write_free_run_pass(sim, out_dir)
    return sim


def load_ground_truth(out_dir: Path) -> GroundTruth:
    """Read the ``ground_truth/`` written beside a simulated pass."""
    truth_dir = Path(out_dir) / GROUND_TRUTH_DIR
    meta = json.loads((truth_dir / "truth.json").read_text(encoding="utf-8"))
    with np.load(truth_dir / "truth.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    cameras = {
        cid: CameraTruth(
            **{name: arrays[f"{cid}/{name}"] for name in _CAMERA_ARRAYS},
            gain=float(scalars["gain"]),
            baseline=float(scalars["baseline"]),
        )
        for cid, scalars in meta["cameras"].items()
    }
    return GroundTruth(
        beads=Beads(arrays["beads/centre_um"], arrays["beads/sigma_um"], arrays["beads/amplitude"]),
        bead_crossing_um=arrays["beads/crossing_um"],
        plane_boundary_um=arrays["plane_boundary_um"],
        plane_centre_um=arrays["plane_centre_um"],
        nominal_boundary_um=arrays["nominal_boundary_um"],
        boundary_crossing_s=arrays["boundary_crossing_s"],
        cameras=cameras,
        pixel_size_um=float(meta["pixel_size_um"]),
        sheet_angle_deg=float(meta["sheet_angle_deg"]),
        seed=int(meta["seed"]),
        spec=meta["spec"],
    )


_CAMERA_ARRAYS = (
    "camera_plane_centre",
    "camera_plane_mean",
    "stage_plane_centre",
    "stage_plane_mean",
    "stage_v_um",
    "stage_w_um",
    "true_frame_start_s",
    "true_dropped_frame_start_s",
)


def small_free_run_spec() -> FreeRunSimSpec:
    """A seconds-fast two-camera pass that still has ripple, a stall, a surge, drops and an untimed frame."""
    stage = StageSpec(
        plane_spacing_um=2.0,
        dwell_time_s=0.003,
        n_planes=24,
        encoder_edge_um=0.025,
        window_start_um=1000.0,
        lead_s=0.004,
        tail_s=0.004,
        ripple=(Ripple(amplitude=0.03, frequency_hz=230.0),),
        events=(
            SpeedEvent(start_s=0.020, duration_s=0.002, factor=0.05),
            SpeedEvent(start_s=0.045, duration_s=0.003, factor=4.0),
        ),
    )
    cameras = (
        CameraSpec(
            camera_id="camera_1",
            channel="ch_a",
            rows=24,
            cols=32,
            exposure_s=0.0009,
            frame_period_s=0.001,
            start_s=0.0003,
            frame_jitter_s=0.00002,
            line_time_s=0.000004,
            dropped_frame_numbers=(20,),
            untimed_frame_numbers=(35,),
        ),
        CameraSpec(
            camera_id="camera_2",
            channel="ch_b",
            rows=24,
            cols=32,
            exposure_s=0.0008,
            frame_period_s=0.0011,
            start_s=0.0006,
            frame_jitter_s=0.00002,
            delta_s=0.00001,
            line_time_s=0.000004,
            readout_order="center_out",
        ),
    )
    return FreeRunSimSpec(
        stage=stage,
        cameras=cameras,
        sample=SampleSpec(n_beads=12, sigma_um=(1.5, 2.0)),
        pixel_size_um=0.5,
        sheet_angle_deg=45.0,
    )


def realistic_free_run_spec() -> FreeRunSimSpec:
    """A design-point pass: 1.1 um planes every 3 ms, 1 ms frames, ripple, stalls, surges and drops.

    Large enough to exercise streaming and timing statistics, small enough for a slow test
    (two 128 x 256 cameras, 400 planes).
    """
    small = small_free_run_spec()
    stage = replace(
        small.stage,
        plane_spacing_um=1.1,
        dwell_time_s=0.003,
        n_planes=400,
        window_start_um=34000.0,
        lead_s=0.01,
        tail_s=0.01,
        ripple=(Ripple(0.03, 37.0), Ripple(0.02, 410.0)),
        events=(
            SpeedEvent(start_s=0.2, duration_s=0.0025, factor=0.08),
            SpeedEvent(start_s=0.5, duration_s=0.003, factor=5.0),
            SpeedEvent(start_s=0.8, duration_s=0.0015, factor=0.2),
            SpeedEvent(start_s=1.0, duration_s=0.002, factor=3.0),
        ),
    )
    camera_1, camera_2 = small.cameras
    cameras = (
        replace(camera_1, rows=128, cols=256, dropped_frame_numbers=(100, 101, 700), untimed_frame_numbers=(400,)),
        replace(camera_2, rows=128, cols=256, readout_order="center_out", drop_probability=0.001),
    )
    return replace(
        small,
        stage=stage,
        cameras=cameras,
        sample=SampleSpec(n_beads=150, sigma_um=(0.8, 1.2)),
        pixel_size_um=0.4,
        sheet_angle_deg=45.0,
        noise=True,
    )
