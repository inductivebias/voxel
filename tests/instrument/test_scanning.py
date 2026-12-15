import pytest

from vxl.devices.axes.continuous import ContinuousScanInfo
from vxl.devices.daq.clocked import EdgeDivision, EdgePacing, Signals
from vxl.hal import ContinuousScan
from vxl.instrument.scanning import ContinuousPass, plan_continuous_pass

SCAN = ContinuousScan(generator="daq", recorder="recorder")
# A 20 um encoder edge and 20 mm/s^2, so 1 mm/s needs a 25 um ramp.
INFO = ContinuousScanInfo(edge_spacing=20.0, acceleration=20_000.0, max_speed=4_500_000.0)
PACING = EdgePacing(source="pfi1", filter_s=20.48e-6)


def make_signals(duration: str = "65 ms", rest_time: str = "15 ms") -> Signals:
    return Signals.model_validate(
        {"sample_rate": "100 kHz", "duration": duration, "rest_time": rest_time, "waveforms": {}}
    )


def plan(
    *,
    z_step: float = 80.0,
    signals: Signals | None = None,
    info: ContinuousScanInfo = INFO,
    pacing: EdgePacing = PACING,
    limits: tuple[float, float] = (0.0, 210_000.0),
) -> tuple[ContinuousPass | None, list[str]]:
    return plan_continuous_pass(
        z_start=26_060.0,
        z_step=z_step,
        frames=50,
        signals=signals or make_signals(),
        scan=SCAN,
        info=info,
        pacing=pacing,
        limits=limits,
    )


def test_plan_continuous_pass_matches_the_validated_standalone_scan() -> None:
    # The standalone encoder-paced scan validated 50 frames 80 um apart at 1 mm/s from 26000 to 30160 um.
    planned, violations = plan()

    assert violations == []
    assert planned is not None
    assert planned.speed == pytest.approx(1000.0)
    assert planned.division == EdgeDivision(cycles=50, divider=4, initial_delay=4)
    assert planned.start == pytest.approx(26_000.0), "three edges of lead-in put the first plane at z_start"
    assert planned.end == pytest.approx(30_160.0)
    assert planned.first_exposure == pytest.approx((26_060.0, 26_145.0))
    assert planned.timeout_s == pytest.approx(18.32)


def test_plan_continuous_pass_lengthens_the_lead_in_to_cover_the_acceleration_ramp() -> None:
    slow_ramp = INFO.model_copy(update={"acceleration": 1_000.0})  # 500 um to reach 1 mm/s

    planned, violations = plan(info=slow_ramp)

    assert violations == []
    assert planned is not None
    assert planned.division.initial_delay == 27
    assert planned.start == pytest.approx(26_060.0 - 26 * 20.0)


@pytest.mark.parametrize(
    ("z_step", "advice"),
    [(70.0, "use 80"), (90.0, "use 80 or 100"), (60.0, "use 80")],
    ids=["between-4-and-5-edges", "between-whole-edges", "below-4-edges"],
)
def test_plan_continuous_pass_refuses_spacing_that_is_not_whole_edges(z_step: float, advice: str) -> None:
    rest = f"{z_step - 65:g} ms" if z_step > 65 else "15 ms"
    planned, violations = plan(z_step=z_step, signals=make_signals(rest_time=rest))

    assert planned is None
    assert any("not a whole number" in violation and advice in violation for violation in violations), violations


def test_plan_continuous_pass_reports_every_violation_together() -> None:
    planned, violations = plan(
        z_step=70.0,
        signals=make_signals(duration="76 ms", rest_time="4 ms"),
        info=INFO.model_copy(update={"max_speed": 500.0}),
        pacing=PACING.model_copy(update={"filter_s": 10e-3}),
        limits=(26_000.0, 27_000.0),
    )

    assert planned is None
    reasons = ["not a whole number", "beyond the scan axis", "do not fit between planes", "leaves"]
    for reason in reasons:
        assert any(reason in violation for violation in violations), f"missing {reason!r} in {violations}"


def test_plan_continuous_pass_refuses_a_cycle_that_cannot_rearm_at_the_speed_tolerance() -> None:
    # 80 um per 80 ms is 12.5 frames/s, but 5 % fast leaves 76.2 ms between triggers.
    fits, _ = plan(signals=make_signals(duration="75 ms", rest_time="5 ms"))
    planned, violations = plan(signals=make_signals(duration="76 ms", rest_time="4 ms"))

    assert fits is not None
    assert planned is None
    assert any("do not fit between planes" in violation for violation in violations)


def test_mobi_line_window_and_one_second_runways() -> None:
    planned, violations = plan_continuous_pass(
        z_start=34000,
        z_step=0.5,
        frames=12000,
        signals=make_signals(duration="10 ms", rest_time="2.5 ms"),
        scan=SCAN,
        info=INFO.model_copy(update={"edge_spacing": 0.1}),
        pacing=PACING,
        limits=(0, 100000),
        runway_s=1,
    )
    assert not violations
    assert planned is not None
    assert planned.start == 33960
    assert planned.end == 40040
    assert planned.speed == 40
    assert planned.division == EdgeDivision(cycles=12000, divider=5, initial_delay=401)
    assert planned.first_exposure == pytest.approx((34000, 34000.5))


@pytest.mark.parametrize("runway_s", [0.001, 1.001])
def test_line_scan_rejects_short_or_fractional_encoder_runway(runway_s: float) -> None:
    planned, violations = plan_continuous_pass(
        z_start=34000,
        z_step=0.5,
        frames=12000,
        signals=make_signals(duration="10 ms", rest_time="2.5 ms"),
        scan=SCAN,
        info=INFO.model_copy(update={"edge_spacing": 0.1}),
        pacing=PACING,
        limits=(0, 100000),
        runway_s=runway_s,
    )
    assert planned is None
    assert any("runway" in violation for violation in violations)
    assert not any("32-bit counters" in violation for violation in violations)


@pytest.mark.parametrize("rate", [7.13, 9.77])
def test_camera_timing_sets_speed_and_rounds_runway_to_encoder_edges(rate: float) -> None:
    planned, violations = plan_continuous_pass(
        z_start=26060,
        z_step=80,
        frames=50,
        signals=make_signals(),
        scan=SCAN,
        info=INFO,
        pacing=PACING,
        limits=(0, 210000),
        runway_s=1,
        camera_rate_hz=rate,
    )
    assert violations == []
    assert planned is not None
    assert planned.speed == pytest.approx(80 * rate)
    assert (26060 - planned.start) / INFO.edge_spacing == pytest.approx(
        round((26060 - planned.start) / INFO.edge_spacing)
    )


def test_auto_rate_respects_daq_rearm_budget() -> None:
    planned, violations = plan_continuous_pass(
        z_start=26060,
        z_step=80,
        frames=50,
        signals=make_signals(),
        scan=SCAN,
        info=INFO,
        pacing=PACING,
        limits=(0, 210000),
        runway_s=1,
        camera_rate_hz=1000,
    )
    assert violations == []
    assert planned is not None
    assert planned.speed / 80 < 1 / (0.065 + SCAN.rearm_margin_s)


def test_window_uses_window_entry_instead_of_runway_for_first_exposure():
    planned, errors = plan(
        info=INFO.model_copy(update={"window_available": True}),
        pacing=PACING.model_copy(update={"window_source": "pfi6"}),
    )
    assert not errors
    assert planned is not None
    assert planned.window is not None
    assert planned.window == (26060, 30060)
    assert planned.division.initial_delay == 2
    assert planned.first_exposure[0] == 26080
    assert planned.end == pytest.approx(30180.0)
    assert planned.start < planned.window[0] < planned.window[1] < planned.end


@pytest.mark.parametrize(("stage", "daq"), [(True, False), (False, True)])
def test_window_requires_both_sides(stage, daq):
    planned, errors = plan(
        info=INFO.model_copy(update={"window_available": stage}),
        pacing=PACING.model_copy(update={"window_source": "pfi6" if daq else None}),
    )
    assert planned is None
    assert any("configured together" in error for error in errors)


def test_plan_continuous_pass_accounts_for_s_curve_ramptime_and_clears_window_before_decelerating() -> None:
    # With short trigger pulses (3.5 ms) and large step spacing, the hardware window
    # [z_start, z_start + frames * z_step] extends past the last trigger pulse; deceleration (end - ramp)
    # must still begin strictly after window[1].
    s_curve_info = INFO.model_copy(update={"acceleration": 10_000.0, "ramptime_ms": 50.0, "window_available": True})
    window_pacing = PACING.model_copy(update={"window_source": "pfi6"})
    planned, errors = plan_continuous_pass(
        z_start=26_060.0,
        z_step=80.0,
        frames=50,
        signals=make_signals(duration="3.5 ms", rest_time="76.5 ms"),
        scan=SCAN,
        info=s_curve_info,
        pacing=window_pacing,
        limits=(0.0, 210_000.0),
    )
    assert not errors
    assert planned is not None
    assert planned.window is not None
    assert planned.window == (26_060.0, 30_060.0)
    # At 1000 um/s, 10000 um/s^2, and 50 ms ramptime: ramp = 1000^2 / 20000 + 0.5 * 1000 * 0.05 = 50 + 25 = 75 um.
    ramp = 75.0
    decel_start = planned.end - ramp
    assert decel_start > planned.window[1]


def test_fast_scan_automatically_shortens_filter(caplog: pytest.LogCaptureFixture):
    planned, errors = plan_continuous_pass(
        z_start=6000,
        z_step=2.4,
        frames=833,
        signals=make_signals("0.1 ms", "2 ms"),
        scan=SCAN,
        info=INFO.model_copy(update={"edge_spacing": 0.1}),
        pacing=PACING.model_copy(update={"filter_s": 200e-6}),
        limits=(0, 200000),
        camera_rate_hz=450,
    )
    assert not errors
    assert planned is not None
    assert planned.division.filter_s is not None
    assert planned.division.filter_s == pytest.approx(5.12e-6)
    assert "Shortened the 200 us encoder filter to 5.12 us" in caplog.text


def test_filter_shortens_past_ni_daqmx_gap():
    """Limits between 5.12 us and 20 us must step down to 5.12 us, skipping unsupported 10.24 us."""
    planned, errors = plan_continuous_pass(
        z_start=6000,
        z_step=1.1,
        frames=100,
        signals=make_signals("0.1 ms", "2 ms"),
        scan=SCAN,
        info=INFO.model_copy(update={"edge_spacing": 0.1}),
        pacing=PACING.model_copy(update={"filter_s": 100e-6}),
        limits=(0, 200000),
        camera_rate_hz=300,
    )
    assert not errors
    assert planned is not None
    assert planned.division.filter_s == pytest.approx(5.12e-6)


def test_filter_that_cannot_be_shortened_enough_is_a_violation():
    _, errors = plan_continuous_pass(
        z_start=6000,
        z_step=2.4,
        frames=833,
        signals=make_signals("0.1 ms", "2 ms"),
        scan=SCAN,
        info=INFO.model_copy(update={"edge_spacing": 0.0001}),
        pacing=PACING.model_copy(update={"filter_s": 200e-6}),
        limits=(0, 200000),
        camera_rate_hz=450,
    )
    assert any("encoder filter cannot be shortened" in error for error in errors)
