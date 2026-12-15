"""A signal generator: a device that plays 1 cycle of volts on its pins again and again, timed by its own sample
clock. Each cycle starts on the generator's own clock, or on a rising edge at 1 of its input pins."""

import logging
import math
from abc import abstractmethod
from collections.abc import Mapping
from contextlib import suppress
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import BaseModel, Field, PositiveInt, model_validator
from rigup.device import Device, DeviceController
from rigup.interface import StreamTier, action, fact, failsafe, query, stream
from vxlib.schema import FrozenModel
from vxlib.units import Frequency
from vxlib.vector import Span

from vxl.devices.base import DeviceType, Pin

type GeneratorState = Literal["empty", "loaded", "running"]
"""``empty``: no cycle. ``loaded``: a cycle is armed and waits for a start. ``running``: it plays."""


class GenerationCountDiscrepancy(BaseModel, frozen=True):
    """Unconfirmed one-cycle shortfall; the caller must reconcile independent recordings."""

    generated: int = Field(ge=0)
    expected: int = Field(gt=0)
    samples_per_cycle: int = Field(gt=0)

    @property
    def message(self) -> str:
        return f"AO generated {self.generated} samples per channel, expected {self.expected}"


class EdgeDivision(BaseModel, frozen=True):
    """One edge-paced run: play ``cycles`` cycles, each after ``divider`` rising edges on the edge source,
    the first after ``initial_delay`` edges."""

    filter_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    cycles: int = Field(ge=1, le=2**32 - 1)
    divider: int = Field(ge=4, le=2**32 - 1)
    initial_delay: int = Field(ge=2, le=2**32 - 1)


class EdgePacing(BaseModel, frozen=True):
    """A generator's ability to pace cycles by external edges."""

    window_source: str | None = None
    source: str
    filter_s: float


class OwnClock(FrozenModel):
    """Each cycle starts right after the one before, on the generator's own clock: ``count`` cycles, or until stopped
    when ``count`` is ``None``."""

    type: Literal["clock"] = "clock"
    count: PositiveInt | None = None


class InputEdges(FrozenModel):
    """Each rising edge at ``pin``, an input of the generator, starts 1 cycle, until stopped. The sender of the edges
    counts them."""

    type: Literal["edges"] = "edges"
    pin: str = Field(min_length=1)


class SampleEnvelope(FrozenModel):
    """Samples ``start`` up to ``start + step * len(low)`` of a longer run, in groups of ``step``: the lowest and the
    highest value of each group. With ``step`` 1, ``low`` and ``high`` are the samples themselves."""

    start: int = Field(ge=0)
    step: int = Field(ge=1)
    low: list[float]
    high: list[float]

    @classmethod
    def of(cls, samples: np.ndarray, first: int, stop: int, points: int) -> Self:
        """Samples ``first`` to ``stop`` in at most ``points`` groups, or 1 by 1 when they fit. The last group may be
        shorter."""
        count = max(0, stop - first)
        step = max(1, math.ceil(count / max(1, points)))
        groups = math.ceil(count / step)
        part = np.asarray(samples[first:stop], dtype=float)
        if groups == 0:
            return cls(start=first, step=step, low=[], high=[])
        grouped = np.pad(part, (0, groups * step - count), mode="edge").reshape(groups, step)
        return cls(start=first, step=step, low=grouped.min(axis=1).tolist(), high=grouped.max(axis=1).tolist())


class Cycle(FrozenModel):
    """1 cycle for a generator to play again and again: the volts on each of its pins at each sample,
    ``sample_rate`` samples each second, and how each cycle starts. Every pin has the same number of samples."""

    sample_rate: Frequency
    volts: dict[str, list[Annotated[float, Field(allow_inf_nan=False)]]] = Field(min_length=1)
    start: OwnClock | InputEdges = Field(discriminator="type")

    @model_validator(mode="after")
    def _same_length(self) -> Self:
        lengths = {len(samples) for samples in self.volts.values()}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError(f"every pin needs the same number of samples, at least 1 (got {sorted(lengths)})")
        return self

    @property
    def samples(self) -> int:
        """The number of samples in 1 cycle."""
        return len(next(iter(self.volts.values())))

    @property
    def duration(self) -> float:
        """The time 1 cycle takes, in s."""
        return self.samples / float(self.sample_rate)

    def view(self, points: int) -> "CycleView":
        """This cycle as a reader sees it: each pin's volts in at most ``points`` groups."""
        return CycleView(
            sample_rate=self.sample_rate,
            samples=self.samples,
            start=self.start,
            volts={pin: SampleEnvelope.of(np.asarray(v), 0, len(v), points) for pin, v in self.volts.items()},
        )


class CycleView(FrozenModel):
    """A cycle for reading: its sample rate, its length, how it starts, and each pin's volts as an envelope."""

    sample_rate: Frequency
    samples: int
    start: OwnClock | InputEdges = Field(discriminator="type")
    volts: dict[str, SampleEnvelope]


class GeneratorController(DeviceController["Generator"], streaming={"fast": 0.1}):
    """The rules around a generator: 1 cycle at a time, and a new cycle rebuilds it. A generator that ran before a
    new cycle plays the new one until it is stopped."""

    VIEW_POINTS = 1000

    def __init__(self, device: "Generator", *, streaming: Mapping[StreamTier, float] | None = None) -> None:
        super().__init__(device, streaming=streaming)
        self._state: GeneratorState = "empty"
        self._loaded: Cycle | None = None
        self._loaded_view: CycleView | None = None
        self._log = logging.getLogger(f"{device.id}.GeneratorController")

    @property
    @stream(desc="empty, loaded or running")
    def state(self) -> GeneratorState:
        return self._state

    @property
    @stream(label="Loaded cycle", desc="The cycle that the generator plays, each pin's volts as an envelope")
    def loaded(self) -> CycleView | None:
        return self._loaded_view

    @query(desc="The whole cycle that the generator plays, every sample")
    def cycle(self) -> Cycle | None:
        return self._loaded

    @action(desc="Arm a cycle to play")
    async def load(self, cycle: Cycle) -> None:
        if cycle == self._loaded:
            return
        pins = await self._run(lambda: self.device.pins)
        if unknown := sorted(set(cycle.volts) - {pin.name for pin in pins if pin.sends}):
            raise ValueError(f"{self.device.id} has no output pins {unknown}")
        if isinstance(cycle.start, InputEdges) and cycle.start.pin not in {pin.name for pin in pins if pin.receives}:
            raise ValueError(f"{self.device.id} has no input pin '{cycle.start.pin}'")
        running = self._state == "running"
        try:
            if running:
                await self._run(self.device.stop)
            await self._run(self.device.release)
            await self._run(self.device.arm, cycle)
            self._loaded, self._loaded_view, self._state = cycle, cycle.view(self.VIEW_POINTS), "loaded"
            if running:
                await self._run(self.device.start)
                self._state = "running"
        except Exception:
            with suppress(Exception):
                await self._run(self.device.release)
            self._loaded, self._loaded_view, self._state = None, None, "empty"
            raise

    async def _reset_after_error(self) -> None:
        """Best-effort release so the next ``load()`` rebuilds from a known-clean slate."""
        with suppress(Exception):
            await self._run(self.device.release)
        self._loaded, self._loaded_view, self._state = None, None, "empty"

    @action(desc="Play the loaded cycle, as it says how it starts")
    async def start(self) -> None:
        if self._state == "empty":
            raise RuntimeError(f"{self.device.id} has no cycle to start: load one first")
        if self._state == "running":
            return
        try:
            await self._run(self.device.start)
        except Exception as error:
            if not isinstance(error, (NotImplementedError, RuntimeError, ValueError)):
                await self._reset_after_error()
            raise
        self._state = "running"

    @action(label="Start Edge-Paced Output", desc="Play a finite run of cycles paced by external edges")
    async def start_paced(self, division: EdgeDivision) -> dict[str, float | int | str]:
        if self._state != "loaded":
            raise RuntimeError(f"{self.device.id} start_paced requires loaded state, got {self._state}")
        try:
            readback = await self._run(self.device.start_paced, division)
        except Exception as error:
            if not isinstance(error, (NotImplementedError, RuntimeError, ValueError)):
                await self._reset_after_error()
            raise
        self._state = "running"
        return readback

    @failsafe(desc="Stop playing; the cycle stays loaded")
    async def stop(self) -> None:
        if self._state != "running":
            return
        try:
            await self._run(self.device.stop)
        except Exception as error:
            if not isinstance(error, (NotImplementedError, RuntimeError, ValueError)):
                await self._reset_after_error()
            raise
        self._state = "loaded"

    @action(label="Wait until done", desc="Wait until a counted run ends")
    async def wait_until_done(
        self, timeout_s: float, *, reconcile_count: bool = False
    ) -> GenerationCountDiscrepancy | None:
        if self._state != "running":
            raise RuntimeError(f"{self.device.id} is not running")
        discrepancy = await self._run(lambda: self.device.wait_until_done(timeout_s, reconcile_count=reconcile_count))
        await self.stop()
        return discrepancy


class Generator(Device, kind=DeviceType.GENERATOR, controller=GeneratorController):
    """The device side of a signal generator. A driver arms a cycle (reserves the pins it uses and checks it can play
    it), plays it, stops it, and releases what it reserved."""

    @property
    @fact(desc="The pins a cycle can play on, and the pins whose edges can start it")
    @abstractmethod
    def pins(self) -> list[Pin]: ...

    @property
    @fact(label="Voltage range", units="V", desc="The lowest and highest volts a pin can put out")
    @abstractmethod
    def voltage_range(self) -> Span: ...

    @property
    @fact(desc="External edge source that can pace cycles; None if unsupported")
    def edge_pacing(self) -> EdgePacing | None:
        return None

    @abstractmethod
    def arm(self, cycle: Cycle) -> None:
        """Reserve what ``cycle`` needs, and check that it can be played. Raise when it cannot."""

    @abstractmethod
    def start(self) -> None:
        """Play the armed cycle as its start says: on the generator's own clock, its count of cycles or until
        :meth:`stop`; or once for each edge at its input pin, until :meth:`stop`."""

    def start_paced(self, division: EdgeDivision) -> dict[str, float | int | str]:
        """Play ``division.cycles`` cycles paced by dividing edges from :attr:`edge_pacing`."""
        del division
        raise NotImplementedError(f"{self.id} does not support edge-paced generation")

    @abstractmethod
    def stop(self) -> None:
        """Stop playing. Each pin keeps its last value. The cycle stays armed."""

    @abstractmethod
    def release(self) -> None:
        """Give back everything that :meth:`arm` reserved, stopping first. Safe when nothing is armed."""

    @abstractmethod
    def wait_until_done(
        self, timeout_s: float, *, reconcile_count: bool = False
    ) -> GenerationCountDiscrepancy | None:
        """Wait until a run on the generator's own clock with a count (or edge-paced run) ends. Raise when the run
        is not counted."""

    def dispose(self) -> None:
        self.release()


__all__ = [
    "Cycle",
    "CycleView",
    "EdgeDivision",
    "EdgePacing",
    "GenerationCountDiscrepancy",
    "Generator",
    "GeneratorController",
    "GeneratorState",
    "InputEdges",
    "OwnClock",
    "SampleEnvelope",
]
