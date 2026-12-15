import logging
from abc import abstractmethod
from collections.abc import Mapping
from typing import ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field, TypeAdapter
from rigup.device.handle import Adapter, DeviceProperty
from vxlib.quantity import QuantityRange, VoltageRange

from rigup import Device, DeviceController, DeviceHandle, describe
from vxl.devices.base import DeviceType

from .waveform import Signals

GeneratorState = Literal["fresh", "ready", "running"]
_PORTS_ADAPTER = TypeAdapter(dict[str, str])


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
    source: str  # terminal that supplies the edges, as configured (e.g. "pfi1")
    filter_s: float  # requested minimum pulse width of the source's digital filter; 0 = unfiltered


class SignalGeneratorController(DeviceController["SignalGenerator"]):
    def __init__(self, device: "SignalGenerator", stream_interval: float = 0.1) -> None:
        super().__init__(device, stream_interval=stream_interval)
        self._state: GeneratorState = "fresh"
        self._loaded: Signals | None = None
        self._log = logging.getLogger(f"{device.uid}.SignalGeneratorController")

    @property
    @describe(label="State", desc="Signal generator state", stream=True)
    def state(self) -> GeneratorState:
        return self._state

    @property
    @describe(label="Loaded Signals", desc="Currently loaded signal configuration", stream=True)
    def loaded(self) -> Signals | None:
        """Last-applied ``Signals`` — authoritative view of what's on hardware.

        Updated inside ``load()`` on every successful transition (hot-swap or rebuild),
        cleared on teardown / error recovery. Drivers do not track this themselves.
        """
        return self._loaded

    @describe(label="Load Signals", desc="Apply a signal configuration to the output hardware")
    async def load(self, signals: Signals) -> None:
        """Bring the signal generator to the given configuration.

        May hot-swap (driver.write only) or fully rebuild (stop/teardown/setup/write/restart)
        depending on what changed. On any driver exception, caches clear and state drops
        to ``fresh``; the next ``load`` forces a clean rebuild.
        """

        arrays: dict[str, np.ndarray] = await self._run_sync(self.device.resolve_signals, signals)

        old = self._loaded
        if old is not None and old == signals:
            return

        was_running = self._state == "running"

        try:
            if await self._run_sync(self.device.can_hotswap, old, signals):
                self._log.debug("load: hot-swap path")
                await self._run_sync(self.device.write, arrays)
            else:
                self._log.debug("load: rebuild path (was_running=%s)", was_running)
                if was_running:
                    await self._run_sync(self.device.stop)
                if self._state != "fresh":
                    await self._run_sync(self.device.teardown)
                await self._run_sync(self.device.setup, signals)
                await self._run_sync(self.device.write, arrays)
                if was_running:
                    await self._run_sync(self.device.start)
                    self._state = "running"
                else:
                    self._state = "ready"
            self._loaded = signals
        except Exception:
            await self._reset_after_error()
            raise

    async def _reset_after_error(self) -> None:
        """Best-effort teardown so the next ``load()`` rebuilds from a known-clean slate."""
        try:
            await self._run_sync(self.device.teardown)
        except Exception:
            self._log.warning("teardown during error recovery failed", exc_info=True)
        self._state = "fresh"
        self._loaded = None

    @describe(label="Start Output", desc="Begin signal generation")
    async def start(self, repeat: int | None = None) -> None:
        if self._state == "fresh":
            raise RuntimeError("Cannot start: no signals loaded (call load() first)")
        if self._state == "running":
            return
        try:
            await self._run_sync(self.device.start, repeat)
        except Exception as error:
            if not isinstance(error, (NotImplementedError, RuntimeError, ValueError)):
                await self._reset_after_error()
            raise
        self._state = "running"

    @describe(label="Start Edge-Paced Output", desc="Play a finite run of cycles paced by external edges")
    async def start_paced(self, division: EdgeDivision) -> dict[str, float | int | str]:
        if self._state != "ready":
            raise RuntimeError(f"start_paced requires ready state, got {self._state}")
        try:
            readback = await self._run_sync(self.device.start_paced, division)
        except Exception as error:
            if not isinstance(error, (NotImplementedError, RuntimeError, ValueError)):
                await self._reset_after_error()
            raise
        self._state = "running"
        return readback

    @describe(label="Stop Output", desc="Halt signal generation; outputs settle to rest voltages")
    async def stop(self) -> None:
        if self._state != "running":
            return
        try:
            await self._run_sync(self.device.stop)
        except Exception as error:
            if not isinstance(error, (NotImplementedError, RuntimeError, ValueError)):
                await self._reset_after_error()
            raise
        self._state = "ready"

    @describe(label="Wait Until Done", desc="Block until the current finite generation completes")
    async def wait_until_done(
        self, timeout_s: float, *, reconcile_count: bool = False
    ) -> GenerationCountDiscrepancy | None:
        if self._state != "running":
            raise RuntimeError(f"wait_until_done requires running state, got {self._state}")
        return await self._run_sync(self.device.wait_until_done, timeout_s, reconcile_count=reconcile_count)


class SignalGenerator(Device):
    """Hardware-clocked analog waveform generator.

    Timing and trigger configuration are driver-specific. The vendor-neutral
    surface accepts per-port voltage waveforms sharing one sample rate and cycle.
    """

    __DEVICE_TYPE__: ClassVar[str] = DeviceType.SIGNAL_GENERATOR
    __CONTROLLER_TYPE__: ClassVar[type] = SignalGeneratorController

    def __init__(self, uid: str, *, ports: Mapping[str, str]) -> None:
        super().__init__(uid=uid)
        self._ports: dict[str, str] = dict(ports)

    @property
    @describe(label="Ports", desc="Logical name -> physical analog output terminal")
    def ports(self) -> dict[str, str]:
        return dict(self._ports)

    @property
    @abstractmethod
    @describe(label="AO Voltage Range", units="V", desc="Hardware AO voltage range")
    def voltage_range(self) -> VoltageRange: ...

    @property
    @describe(label="Edge Pacing", desc="External edge source that can pace cycles; None if unsupported")
    def edge_pacing(self) -> EdgePacing | None:
        return None

    @abstractmethod
    def setup(self, signals: Signals) -> None:
        """Reserve hardware resources and configure output from ``signals``.

        Drivers consume the signal timing fields to program the hardware and apply
        their concrete timing-source configuration. The controller tracks the
        currently-loaded signals itself (via the streamed ``loaded`` property on
        ``SignalGeneratorController``); drivers do not need to remember them.
        """

    @abstractmethod
    def write(self, port_arrays: Mapping[str, np.ndarray]) -> None:
        """Write per-port sample arrays to the AO buffer.

        Arrays are keyed by logical port name (matches ``self._ports``). Each array has
        length equal to ``num_samples = sample_rate * duration``.
        """

    @abstractmethod
    def teardown(self) -> None:
        """Release all hardware resources. After this, the next ``setup`` rebuilds."""

    def close(self) -> None:
        """Framework shutdown hook: stop configured output and release its resources."""
        self.teardown()

    @abstractmethod
    def start(self, repeat: int | None = None) -> None:
        """Begin output. ``repeat=None`` runs until ``stop``; ``repeat=N`` stops after N cycles."""

    def start_paced(self, division: EdgeDivision) -> dict[str, float | int | str]:
        """Begin a finite run of ``division.cycles`` cycles paced by the ``edge_pacing`` source.

        ``wait_until_done`` waits for the run; ``stop`` ends it and restores periodic
        ``start`` behavior.

        Returns:
            Hardware readbacks of the pacing configuration, keyed by name.

        Raises:
            NotImplementedError: The generator cannot pace cycles by external edges.
        """
        del division
        raise NotImplementedError(f"{self.uid}: edge-paced output is not supported")

    @abstractmethod
    def stop(self) -> None:
        """Halt output at a cycle boundary.

        No new cycle starts, and the cycle in progress plays to its end so every line
        finishes on its rest sample. Hardware that holds the last generated sample after
        stop (e.g. NI-DAQmx) then stays at rest; other drivers may need an explicit
        final write. If no ``write`` has happened yet, this is effectively a no-op
        beyond halting any running task.

        Raises:
            RuntimeError: The cycle in progress did not end in time. Output is halted
                anyway, so the lines may not be at rest.
        """

    @abstractmethod
    def can_hotswap(self, old: Signals | None, new: Signals) -> bool:
        """True when ``driver.write(resolved(new))`` alone can transition from
        ``old`` to ``new``.

        Pure diff — both configs are explicit args, no hidden driver state. ``old=None``
        means "no prior config loaded"; always return False so the controller takes the
        full stop → teardown → setup → write → restart path. Vendors are free to be
        conservative; callers do not rely on aggressive hot-swap.
        """

    @abstractmethod
    def wait_until_done(self, timeout_s: float, *, reconcile_count: bool = False) -> GenerationCountDiscrepancy | None:
        """Block until the current finite acquisition completes.

        Only valid after ``start(repeat=N)`` or ``start_paced`` — raises ``RuntimeError``
        if no finite acquisition is active (e.g. ``start(repeat=None)`` was used, or the
        task was never started). Raises on timeout via the underlying driver. Drivers
        that count generated samples also raise ``RuntimeError`` when the run did not
        play exactly the requested number of cycles.

        With ``reconcile_count=True``, an edge-paced driver's one-cycle shortfall may
        be returned instead. The caller must verify complete electrical triggers and
        camera capture before treating it as a warning. Other mismatches still raise.
        """

    def resolve_signals(self, signals: Signals) -> dict[str, np.ndarray]:
        port_names = set(self.ports)
        waveform_names = set(signals.waveforms)
        if unknown := waveform_names - port_names:
            raise ValueError(f"Waveform keys not declared as ports on {self.uid}: {sorted(unknown)}")

        return signals.arrays(self.voltage_range)

    def emit(self, signals: Signals, timeout_s: float | None = None) -> None:
        """Play ``signals`` through the hardware exactly once, blocking until done.

        Reserves resources, writes the resolved waveforms, runs a single finite
        cycle, waits for completion, then tears down so the device returns to its
        pre-call state. Composed from the driver primitives; does not touch the
        controller's streaming ``loaded`` / ``state``.

        Args:
            signals: Signal configuration to emit; resolved via ``signals.arrays()``.
            timeout_s: Max seconds to wait for the cycle. When ``None``, derived from
                the signal duration plus a margin.
        """
        if timeout_s is None:
            timeout_s = float(signals.duration) + float(signals.rest_time) + 1.0

        arrays: dict[str, np.ndarray] = self.resolve_signals(signals)

        self.setup(signals)
        try:
            self.write(arrays)
            self.start(repeat=1)
            self.wait_until_done(timeout_s)
            self.stop()
        finally:
            self.teardown()


class SignalGeneratorHandle(DeviceHandle["SignalGenerator"]):
    def __init__(self, adapter: Adapter[SignalGenerator]) -> None:
        super().__init__(adapter)
        self.ports: DeviceProperty[dict[str, str]] = self.props.property("ports", _PORTS_ADAPTER.validate_python)

    async def load(self, signals: Signals) -> None:
        """Bring the signal generator to ``signals``. On success both hardware and the
        streamed ``loaded`` property reflect the new config."""
        await self.call("load", signals)

    async def start(self, repeat: int | None = None) -> None:
        await self.call("start", repeat)

    async def start_paced(self, division: EdgeDivision) -> dict[str, float | int | str]:
        """Start a finite edge-paced run and return the driver's hardware readbacks."""
        return await self.call("start_paced", division)

    async def stop(self) -> None:
        await self.call("stop")

    async def wait_until_done(
        self, timeout_s: float, *, reconcile_count: bool = False
    ) -> GenerationCountDiscrepancy | None:
        value = await self.call("wait_until_done", timeout_s, reconcile_count=reconcile_count)
        return GenerationCountDiscrepancy.model_validate(value) if value is not None else None

    async def get_loaded(self) -> Signals | None:
        val = await self.props.get_value("loaded")
        if val is None:
            return None
        if isinstance(val, Signals):
            return val
        return Signals.model_validate(val)

    async def get_edge_pacing(self) -> EdgePacing | None:
        val = await self.props.get_value("edge_pacing")
        if val is None:
            return None
        if isinstance(val, EdgePacing):
            return val
        return EdgePacing.model_validate(val)

    async def get_state(self) -> GeneratorState:
        return await self.props.get_value("state")

    async def get_ports(self) -> dict[str, str]:
        return await self.ports.get()

    async def get_voltage_range(self) -> VoltageRange:
        val = await self.props.get_value("voltage_range")
        if isinstance(val, QuantityRange):
            return val
        return VoltageRange.model_validate(val)


__all__ = [
    "EdgeDivision",
    "EdgePacing",
    "GeneratorState",
    "SignalGenerator",
    "SignalGeneratorController",
    "SignalGeneratorHandle",
    "Signals",
]
