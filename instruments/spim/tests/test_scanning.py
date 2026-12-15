import pytest
from vxl_spim.scanning import (
    ContinuousAxisInfo,
    ContinuousScanParams,
    _shortened_filter_s,
    plan_continuous_pass,
)
from vxlib.units import Frequency

from vxl.devices.signals.generator.base import Cycle, EdgePacing, OwnClock


def _cycle(duration_s: float = 0.005) -> Cycle:
    rate = Frequency("10 kHz")
    n = round(float(rate) * duration_s)
    return Cycle(sample_rate=rate, volts={"ao0": [0.0] * n}, start=OwnClock(count=1))


def test_shortened_filter_skips_ni_digital_filter_gap() -> None:
    # NI digital filter has a hardware gap between 5.12 us and 20 us (10.24 us is invalid).
    assert _shortened_filter_s(20.48e-6, 10.24e-6) == pytest.approx(5.12e-6)
    assert _shortened_filter_s(5.12e-6, 5.12e-6) == pytest.approx(5.12e-6)
    assert _shortened_filter_s(20.48e-6, 25e-6) == pytest.approx(20.48e-6)


def test_shortened_filter_rejects_configured_value_in_ni_gap() -> None:
    # Even when configured <= limit, a value inside the (5.12 us, 20 us) NI gap must be snapped down.
    assert _shortened_filter_s(10.24e-6, 20e-6) == pytest.approx(5.12e-6)


def test_plan_continuous_pass_happy_path_and_whole_edge_check() -> None:
    passed, errors = plan_continuous_pass(
        z_start=0.0,
        z_step=1.0,
        frames=10,
        cycle=_cycle(0.005),
        scan=ContinuousScanParams(rearm_margin_s=0.001, speed_tolerance=0.05, lead_in_edges=2),
        info=ContinuousAxisInfo(edge_spacing=0.1, max_speed=1000.0, acceleration=5000.0, window_available=True),
        pacing=EdgePacing(source="pfi1", filter_s=1e-6, window_source="pfi2"),
        limits=(-100.0, 100.0),
        rest_time_s=0.002,
    )
    assert errors == []
    assert passed is not None
    assert passed.division.cycles == 10
    assert passed.division.divider == 10
    assert passed.window == (0.0, 10.0)

    bad, bad_errors = plan_continuous_pass(
        z_start=0.0,
        z_step=1.05,
        frames=10,
        cycle=_cycle(0.005),
        scan=ContinuousScanParams(rearm_margin_s=0.001, speed_tolerance=0.05, lead_in_edges=2),
        info=ContinuousAxisInfo(edge_spacing=0.1, max_speed=1000.0, acceleration=5000.0, window_available=False),
        pacing=EdgePacing(source="pfi1", filter_s=0.0, window_source=None),
        limits=(-100.0, 100.0),
    )
    assert bad is None
    assert any("whole number" in e for e in bad_errors)
