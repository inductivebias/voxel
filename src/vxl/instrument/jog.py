"""Velocity jogging for the specimen stage with a hard speed cap, deadband, and watchdog."""

import asyncio
import logging
import math
from collections.abc import Callable, Mapping

from vxl.devices.axes.continuous.linear import LinearAxisHandle
from vxl.optics import SpecimenAxis

logger = logging.getLogger(__name__)

JOG_AXES: tuple[SpecimenAxis, ...] = ("x", "y", "z")
MAX_JOG_SPEED_UM_S = 2000.0
JOG_WATCHDOG_S = 0.3
_RECOMMAND_FRACTION = 0.02  # skip re-sending when Δv is under 2% of cap


class StageJog:
    """Translates normalized ``[-1, 1]`` joystick velocity vectors into axis ``jog`` commands.

    All linear stage axes operate in micrometers, so normalized inputs map directly to ``µm/s``
    capped by ``max_speed_um_s``. Enforces a hard speed cap, skips redundant re-commands within a
    2% deadband, and halts every axis if no update arrives within ``watchdog_s`` or if the
    instrument becomes busy.
    """

    def __init__(
        self,
        axes: Callable[[], Mapping[SpecimenAxis, LinearAxisHandle]],
        is_busy: Callable[[], bool] | None = None,
        *,
        max_speed_um_s: float = MAX_JOG_SPEED_UM_S,
        watchdog_s: float = JOG_WATCHDOG_S,
    ) -> None:
        self._axes = axes
        self._is_busy = is_busy
        self._max_speed_um_s = max_speed_um_s
        self._watchdog_s = watchdog_s
        self._last: dict[SpecimenAxis, float] = {}
        self._watchdog: asyncio.TimerHandle | None = None
        self._lock = asyncio.Lock()

    async def stop(self) -> None:
        """Cancel the watchdog and halt all jogged axes."""
        async with self._lock:
            await self._stop()

    async def command(self, velocity: tuple[float, float, float]) -> None:
        """Apply a normalized ``(vx, vy, vz)`` velocity vector in ``[-1, 1]``."""
        if len(velocity) != len(JOG_AXES) or not all(math.isfinite(v) for v in velocity):
            raise ValueError(f"velocity must be 3 finite floats, got {velocity}")

        async with self._lock:
            if self._is_busy is not None and self._is_busy():
                await self._stop()
                return

            clamped = tuple(max(-1.0, min(1.0, float(v))) for v in velocity)
            if all(abs(v) < 1e-6 for v in clamped):
                await self._stop()
                return

            axes = self._axes()
            self._reset_watchdog()

            targets: dict[SpecimenAxis, float] = {}
            for name, v in zip(JOG_AXES, clamped, strict=True):
                if name not in axes:
                    continue
                um_s = 0.0 if abs(v) < 1e-6 else v * self._max_speed_um_s
                if self._needs_command(name, um_s):
                    targets[name] = um_s

            if not targets:
                return

            ordered = list(targets.items())
            results = await asyncio.gather(
                *(axes[name].jog(vel) for name, vel in ordered),
                return_exceptions=True,
            )
            failed = False
            for (name, vel), res in zip(ordered, results, strict=True):
                if isinstance(res, Exception):
                    failed = True
                    self._last.pop(name, None)
                    logger.warning("jog %s failed: %s", name, res)
                else:
                    self._last[name] = vel
            if failed:
                await asyncio.gather(*(ax.halt() for ax in axes.values()), return_exceptions=True)
                self._last.clear()

    def _needs_command(self, name: SpecimenAxis, um_s: float) -> bool:
        prev = self._last.get(name)
        if prev is None:
            return um_s != 0.0
        if um_s == 0.0:
            return prev != 0.0
        return abs(um_s - prev) >= self._max_speed_um_s * _RECOMMAND_FRACTION

    def _reset_watchdog(self) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
        loop = asyncio.get_running_loop()
        self._watchdog = loop.call_later(self._watchdog_s, lambda: asyncio.create_task(self._expire()))

    async def _expire(self) -> None:
        async with self._lock:
            self._watchdog = None
            await self._stop()

    async def _stop(self) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
            self._watchdog = None
        if not self._last:
            return
        self._last.clear()
        await asyncio.gather(*(ax.halt() for ax in self._axes().values()), return_exceptions=True)


__all__ = ["JOG_AXES", "JOG_WATCHDOG_S", "MAX_JOG_SPEED_UM_S", "StageJog"]
