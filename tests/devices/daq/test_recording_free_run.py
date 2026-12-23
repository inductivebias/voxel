"""Free-run tracking, frame matching, and the simulated recorder's free-run pass."""

import math

import numpy as np
import pytest

from vxl.devices.daq.recording import (
    FreeRunArm,
    FreeRunTracker,
    SimulatedPositionRecorder,
    match_frames,
    reconcile_edges,
)

# The ladder a stored rig recording replays to: 80 um planes from 20 um encoder edges (5 um X4
# counts) at 1000 um/s, 50 planes, on a 100 kHz sample clock.
RATE_HZ = 100_000.0
EDGE = 20.0
SPEED = 1000.0
SPACING = 80.0
PLANES = 50
ORIGIN = 1000.0
FIRST_BOUNDARY = 1100.0
MOTION = 500


def _arm(**overrides: object) -> FreeRunArm:
    values: dict[str, object] = {
        "origin": ORIGIN,
        "edge_spacing": EDGE,
        "speed": SPEED,
        "plane_spacing": SPACING,
        "first_boundary": FIRST_BOUNDARY,
        "n_planes": PLANES,
        "max_frames": {"camera_1": 10_000},
        "expose_out_s": {"camera_1": 0.001},
        "max_trace_entries": 100_000,
    }
    return FreeRunArm.model_validate(values | overrides)


def _trace(speed_ripple: float = 0.0, *, stall: tuple[int, int] | None = None) -> np.ndarray:
    """Quantized encoder positions: at rest until MOTION, then moving at SPEED with optional ripple and a stall."""
    travel_s = (FIRST_BOUNDARY + PLANES * SPACING + SPACING - ORIGIN) / SPEED
    samples = MOTION + math.ceil(travel_s * RATE_HZ * 1.2) + 100
    t = np.maximum(np.arange(samples) - MOTION, 0) / RATE_HZ
    velocity = SPEED * (1 + speed_ripple * np.sin(2 * np.pi * 7 * t))
    velocity[: MOTION + 1] = 0
    if stall is not None:
        velocity[stall[0] : stall[1]] = 0
    travel = np.cumsum(velocity) / RATE_HZ
    step = EDGE / 4
    return ORIGIN + np.floor(travel / step + 1e-9) * step


def _track(
    positions: np.ndarray,
    exposures: np.ndarray | None = None,
    *,
    request: FreeRunArm | None = None,
    block: int = 2000,
    lines: dict[str, np.ndarray] | None = None,
) -> FreeRunTracker:
    request = request or _arm()
    exposures = np.array([MOTION]) if exposures is None else exposures
    counts = np.searchsorted(exposures, np.arange(len(positions)), side="right")
    tracker = FreeRunTracker(
        request, ["camera_1"], rate_hz=RATE_HZ, filter_s=0, filter_clock_s=0, lines=list(lines or {})
    )
    tracker.mark_motion(MOTION)
    for start in range(0, len(positions), block):
        part = slice(start, start + block)
        tracker.add_block(
            positions[part],
            {"camera_1": counts[part]},
            {name: level[part] for name, level in (lines or {}).items()},
        )
    return tracker


def _position_at(recording_t: list[float], recording_position: list[float], t: np.ndarray) -> np.ndarray:
    """The trace holds each position until its next entry."""
    index = np.searchsorted(np.asarray(recording_t), t, side="right") - 1
    return np.asarray(recording_position)[index]


@pytest.mark.parametrize(("ripple", "stall"), [(0.0, None), (0.3, None), (0.0, (20_000, 23_000))])
def test_free_run_tracker_virtual_ttls_land_on_the_80_um_ladder(ripple, stall):
    positions = _trace(ripple, stall=stall)

    recording = _track(positions).result({})

    ladder = FIRST_BOUNDARY + SPACING * np.arange(PLANES + 1)
    samples = np.rint(np.asarray(recording.virtual_ttl_s) * RATE_HZ).astype(int)
    assert recording.errors == []
    assert len(samples) == PLANES + 1
    assert positions[samples].tolist() == ladder.tolist(), "each virtual TTL is at its exact boundary"
    assert np.all(positions[samples - 1] < ladder), "and at the first sample that reaches it"
    trace_positions = _position_at(recording.encoder_t_s, recording.encoder_position, samples / RATE_HZ)
    assert trace_positions.tolist() == ladder.tolist(), "the stored trace reproduces the ladder"
    assert len(recording.encoder_t_s) < len(positions) / 10, "the trace keeps change points, not every sample"
    if ripple == 0.0 and stall is None:
        assert np.diff(recording.virtual_ttl_s) == pytest.approx(SPACING / SPEED, abs=1 / RATE_HZ)


def test_free_run_tracker_reads_di_ttls_and_compares_them_with_virtual_ttls():
    positions = _trace()
    virtual = _track(positions).result({}).virtual_ttl_s
    level = np.zeros(len(positions), dtype=np.uint8)
    delay = 3
    for sample in np.rint(np.asarray(virtual) * RATE_HZ).astype(int):
        level[sample + delay : sample + delay + 2] = 1

    recording = _track(positions, request=_arm(ttl_line="port0/line0"), lines={"port0/line0": level}).result({})

    assert recording.ttl_s == pytest.approx(np.asarray(virtual) + delay / RATE_HZ)
    assert recording.readback["ttl_vs_virtual"]["delay_median_s"] == pytest.approx(delay / RATE_HZ)
    assert recording.readback["ttl_vs_virtual"]["compared"] == PLANES + 1


def test_free_run_tracker_handles_uint8_line7_bitmask_without_int8_overflow():
    positions = _trace()
    virtual = _track(positions).result({}).virtual_ttl_s
    level = np.zeros(len(positions), dtype=np.uint8)
    delay = 2
    for sample in np.rint(np.asarray(virtual) * RATE_HZ).astype(int):
        level[sample + delay : sample + delay + 2] = 0x80  # port0/line7 bitmask overflows signed int8 to -128

    recording = _track(positions, request=_arm(ttl_line="port0/line7"), lines={"port0/line7": level}).result({})

    assert recording.ttl_s == pytest.approx(np.asarray(virtual) + delay / RATE_HZ)
    assert recording.readback["ttl_vs_virtual"]["compared"] == PLANES + 1


def test_free_run_tracker_keeps_every_exposure_and_bounds_memory():
    positions = _trace()
    exposures = np.arange(10, len(positions), 100)
    request = _arm(max_frames={"camera_1": 20}, max_trace_entries=50)

    recording = _track(positions, exposures, request=request, block=777).result({})

    assert recording.edge_counts == {"camera_1": len(exposures)}
    assert recording.exposure_s["camera_1"] == pytest.approx(exposures[:21] / RATE_HZ), "max_frames + 1 kept"
    assert len(recording.encoder_t_s) <= 51
    assert any("trace exceeded 50 entries" in error for error in recording.errors)
    assert any("exceed the 20-frame bound" in warning for warning in recording.warnings)


def test_free_run_tracker_short_pass_is_reported_not_raised():
    positions = _trace()[: MOTION + 30_000]

    recording = _track(positions, np.array([10, 20])).result({})

    assert any("crossed" in error and "plane boundaries" in error for error in recording.errors)


def test_free_run_tracker_exposure_before_recording_is_an_error():
    positions = _trace()
    counts = np.ones(len(positions), dtype=int)
    tracker = FreeRunTracker(_arm(), ["camera_1"], rate_hz=RATE_HZ, filter_s=0, filter_clock_s=0)
    tracker.mark_motion(MOTION)
    tracker.add_block(positions, {"camera_1": counts})

    assert any("preceded recording" in error for error in tracker.result({}).errors)


@pytest.mark.parametrize("seed", range(10))
def test_free_run_tracker_any_block_split_gives_the_same_recording(seed):
    splits = np.random.default_rng(seed).integers(1, 5000, size=8)
    positions = _trace()[: MOTION + 300_000]
    exposures = np.arange(7, len(positions), 333)
    whole = _track(positions, exposures, block=len(positions)).result({})
    cuts = np.cumsum(splits)
    cuts = cuts[cuts < len(positions)]
    tracker = FreeRunTracker(_arm(), ["camera_1"], rate_hz=RATE_HZ, filter_s=0, filter_clock_s=0)
    tracker.mark_motion(MOTION)
    counts = np.searchsorted(exposures, np.arange(len(positions)), side="right")
    for part_positions, part_counts in zip(np.split(positions, cuts), np.split(counts, cuts), strict=True):
        tracker.add_block(part_positions, {"camera_1": part_counts})

    assert tracker.result({}) == whole


def test_free_run_arm_rejects_spacing_that_is_not_whole_counts():
    with pytest.raises(ValueError, match="whole number of X4 counts"):
        _arm(plane_spacing=81.0)


def test_match_frames_records_drops_and_frames_after_the_last_delivery():
    rises = 0.01 + 0.002 * np.arange(12)
    delivered = [1, 2, 3, 5, 6, 8, 9, 10]

    times = match_frames(rises, delivered, expose_out_s=0.001)

    assert times.frame_start_s.tolist() == pytest.approx(rises[np.asarray(delivered) - 1])
    assert times.frame_end_s.tolist() == pytest.approx(rises[np.asarray(delivered) - 1] + 0.001)
    assert times.dropped_frame_number.tolist() == [4, 7]
    assert times.dropped_s.tolist() == pytest.approx(rises[[3, 6]])
    assert times.undelivered_after_last == 2, "frames 11-12 were in flight at stop, not dropped"
    assert times.untimed == 0


def test_match_frames_places_frames_across_missing_and_spurious_edges():
    true = 0.01 + 0.002 * np.arange(10)
    recorded = np.sort(np.append(np.delete(true, 4), true[6] + 0.0003))

    times = match_frames(recorded, list(range(1, 11)), expose_out_s=0.0)

    expected = true.copy()
    expected[4] = math.nan
    assert times.frame_start_s.tolist() == pytest.approx(expected.tolist(), nan_ok=True)
    assert times.untimed == 1
    assert any("missing" in note for note in times.notes)
    assert any("spurious" in note for note in times.notes)


def test_match_frames_leaves_frames_untimed_where_edges_cannot_be_placed():
    rises = np.concatenate([0.002 * np.arange(5), 0.0087 + 0.002 * np.arange(5)])

    times = match_frames(rises, list(range(1, 11)), expose_out_s=0.0)

    assert np.isfinite(times.frame_start_s[:5]).all()
    assert np.isnan(times.frame_start_s[5:]).all()
    assert times.untimed == 5


def test_match_frames_frames_beyond_the_recorded_edges_are_untimed():
    times = match_frames(0.002 * np.arange(3), [1, 2, 3, 4], expose_out_s=0.0)

    assert times.untimed == 1
    assert any("no recorded exposure" in note for note in times.notes)


def test_match_frames_rejects_unordered_frame_numbers():
    with pytest.raises(ValueError, match="strictly increasing"):
        match_frames([0.0, 0.1], [2, 1], expose_out_s=0.0)


@pytest.mark.parametrize("seed", range(20))
def test_reconcile_edges_restores_every_recorded_exposure_index(seed):
    rng = np.random.default_rng(seed)
    period = float(10 ** rng.uniform(-4, -1))
    missing = set(rng.choice(np.arange(1, 49), size=rng.integers(0, 10), replace=False).tolist())
    true = period * (np.arange(50) + 0.05 * rng.uniform(-1, 1, 50))
    recorded = np.delete(true, sorted(missing))

    edges, lost_from, _ = reconcile_edges(recorded)

    assert lost_from is None
    kept = np.setdiff1d(np.arange(50), sorted(missing))
    assert edges[kept].tolist() == pytest.approx(true[kept].tolist())
    assert np.isnan(edges[sorted(missing)]).all()


def test_reconcile_edges_ignores_spurious_edge_between_half_and_three_quarter_period():
    period = 0.002
    true = period * np.arange(10)
    recorded = np.insert(true, 3, true[2] + 0.68 * period)

    edges, lost_from, notes = reconcile_edges(recorded)

    assert lost_from is None
    assert edges.tolist() == pytest.approx(true.tolist())
    assert any("spurious edge" in note for note in notes)


def test_reconcile_edges_recovers_from_fast_startup_burst_to_steady_period():
    fast_dt = 0.00126
    steady_dt = 0.00185
    fast_dts = [fast_dt] * 67
    steady_dts = [steady_dt] * 200
    recorded = 2.34115 + np.concatenate([[0.0], np.cumsum(fast_dts + steady_dts)])

    edges, lost_from, notes = reconcile_edges(recorded)

    assert lost_from is None
    assert edges.tolist() == pytest.approx(recorded.tolist())
    assert any(
        "faster camera startup interval" in note and "dt=1.260 ms" in note and "steady=1.850 ms" in note
        for note in notes
    )


def test_reconcile_edges_preserves_half_period_startup_burst():
    period = 0.002
    burst = [0.0, 0.001, 0.002, 0.003]
    steady = [0.003 + period * k for k in range(1, 10)]
    recorded = np.asarray(burst + steady)

    edges, lost_from, notes = reconcile_edges(recorded)

    assert lost_from is None
    assert edges.tolist() == pytest.approx(recorded.tolist())
    assert any("faster camera startup interval" in note for note in notes)


def test_reconcile_edges_rejects_spurious_glitch_at_first_interval():
    recorded = np.asarray([0.0, 0.1, 2.0, 4.0, 6.0, 8.0])

    edges, lost_from, notes = reconcile_edges(recorded)

    assert lost_from is None
    assert edges.tolist() == pytest.approx([0.0, 2.0, 4.0, 6.0, 8.0])
    assert any("spurious edge" in note for note in notes)


def test_simulated_recorder_free_run_pass_records_exposures_ttls_and_trace():
    recorder = SimulatedPositionRecorder(
        "recorder",
        markers={"camera_1": "pfi4", "camera_2": "pfi0"},
        clock_lines=["port0/line0"],
        frame_period_s={"camera_1": 0.005, "camera_2": 0.007},
        ttl_delay_s=0.0003,
    )
    request = _arm(
        ttl_line="port0/line0",
        n_planes=4,
        max_frames={"camera_1": 1000, "camera_2": 1000},
        expose_out_s={"camera_1": 0.001, "camera_2": 0.001},
    )

    recorder.arm_free_run(request)
    with pytest.raises(RuntimeError, match="already recording"):
        recorder.arm_free_run(request)
    recorder.mark_motion()
    recording = recorder.finish_free_run(1.0)

    assert recording.errors == []
    assert not recorder.is_recording
    assert len(recording.virtual_ttl_s) == 5
    assert recording.ttl_s == pytest.approx(np.asarray(recording.virtual_ttl_s) + 0.0003)
    for name, period in (("camera_1", 0.005), ("camera_2", 0.007)):
        intervals = np.diff(recording.exposure_s[name])
        assert intervals == pytest.approx(period, abs=1 / recording.rate_hz)
    position = _position_at(recording.encoder_t_s, recording.encoder_position, np.asarray(recording.virtual_ttl_s))
    assert position.tolist() == (FIRST_BOUNDARY + SPACING * np.arange(5)).tolist()
    with pytest.raises(RuntimeError, match="free-run pass"):
        recorder.finish_free_run(1.0)
