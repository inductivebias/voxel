"""Tests for stage velocity jogging (StageJog and SimulatedLinearAxis.jog)."""

import asyncio
from typing import cast

import pytest

from vxl.devices.axes.continuous.linear import LinearAxisHandle
from vxl.devices.axes.continuous.simulated import SimulatedLinearAxis
from vxl.instrument.jog import MAX_JOG_SPEED_UM_S, StageJog
from vxl.optics import SpecimenAxis


class _FakeAxis:
    def __init__(self, *, fail_jog: bool = False) -> None:
        self.jog_calls: list[float] = []
        self.halts = 0
        self._fail_jog = fail_jog

    async def jog(self, vel: float) -> None:
        if self._fail_jog:
            raise RuntimeError("axis error")
        self.jog_calls.append(vel)

    async def halt(self) -> None:
        self.halts += 1


def _handles(axes: dict[SpecimenAxis, _FakeAxis]) -> dict[SpecimenAxis, LinearAxisHandle]:
    return cast("dict[SpecimenAxis, LinearAxisHandle]", axes)


async def test_scaling_deadband_and_zero_stop() -> None:
    axes: dict[SpecimenAxis, _FakeAxis] = {"x": _FakeAxis(), "y": _FakeAxis(), "z": _FakeAxis()}
    jog = StageJog(lambda: _handles(axes), watchdog_s=0.5)

    try:
        # Clamped to [-1, 1] -> max_speed_um_s
        await jog.command((2.0, 0.5, 0.0))
        assert axes["x"].jog_calls == [pytest.approx(MAX_JOG_SPEED_UM_S)]
        assert axes["y"].jog_calls == [pytest.approx(0.5 * MAX_JOG_SPEED_UM_S)]
        assert axes["z"].jog_calls == []

        # Tiny delta (<2%) is ignored by deadband
        await jog.command((1.0, 0.505, 0.0))
        assert len(axes["x"].jog_calls) == 1
        assert len(axes["y"].jog_calls) == 1

        # Larger delta (>=2%) re-commands
        await jog.command((1.0, 0.6, 0.0))
        assert len(axes["x"].jog_calls) == 1
        assert axes["y"].jog_calls[-1] == pytest.approx(0.6 * MAX_JOG_SPEED_UM_S)

        # Zero vector halts all axes
        await jog.command((0.0, 0.0, 0.0))
        assert all(ax.halts == 1 for ax in axes.values())
    finally:
        await jog.stop()


async def test_watchdog_halts_after_silence() -> None:
    axes: dict[SpecimenAxis, _FakeAxis] = {"x": _FakeAxis(), "y": _FakeAxis(), "z": _FakeAxis()}
    jog = StageJog(lambda: _handles(axes), watchdog_s=0.05)

    try:
        await jog.command((0.5, 0.0, 0.0))
        assert axes["x"].halts == 0
        await asyncio.sleep(0.12)
        assert all(ax.halts == 1 for ax in axes.values())
    finally:
        await jog.stop()


async def test_busy_and_axis_error_halt_other_axes() -> None:
    busy = False
    axes: dict[SpecimenAxis, _FakeAxis] = {
        "x": _FakeAxis(),
        "y": _FakeAxis(fail_jog=True),
        "z": _FakeAxis(),
    }
    jog = StageJog(lambda: _handles(axes), is_busy=lambda: busy, watchdog_s=0.5)

    try:
        # Error on y halts all axes
        await jog.command((0.5, 0.5, 0.0))
        assert all(ax.halts == 1 for ax in axes.values())

        # Busy stops active jog
        axes["y"]._fail_jog = False
        await jog.command((0.5, 0.0, 0.0))
        busy = True
        await jog.command((0.5, 0.0, 0.0))
        assert all(ax.halts == 2 for ax in axes.values())
    finally:
        await jog.stop()


def test_simulated_linear_axis_jog() -> None:
    axis = SimulatedLinearAxis("x_axis", lower=-100.0, upper=100.0)
    assert axis.jog_available is True

    axis.jog(500.0)
    assert axis.is_moving
    axis.jog(0.0)
    assert not axis.is_moving
    assert -100.0 <= axis.position <= 100.0
