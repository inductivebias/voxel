"""A signal generator on an NI-DAQmx card."""

import logging
import time
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING

import numpy as np
from nidaqmx.constants import AcquisitionType, Edge, Level, RegenerationMode, TaskMode, TriggerType
from nidaqmx.task import Task
from nidaqmx.task.channels import COChannel
from vxlib.vector import Span

from vxl.devices.base import Pin
from vxl.devices.signals.cards.ni import NiDaqmx

from .base import Cycle, EdgeDivision, EdgePacing, GenerationCountDiscrepancy, Generator, InputEdges, OwnClock

if TYPE_CHECKING:
    from vxl.devices.signals.cards.ni.resources import NiTaskLease

_CYCLE_END_MARGIN_S = 0.1
_CYCLE_END_POLL_S = 0.001
_DIVIDER_HIGH_TICKS = 2


class NiGenerator(Generator):
    """A generator on an NI card: 1 analog output task, clocked at the cycle's sample rate.

    - With :class:`OwnClock`, the task plays the cycle's samples over and over with no gap, for its count of cycles or
      until stopped.
    - With :class:`InputEdges`, each rising edge at the input pin starts 1 cycle, until stopped.
    - With ``edge_source`` configured, :meth:`start_paced` uses a leased NI counter as an edge divider (optionally
      gated by ``window_source``) to pace a finite run of cycles.

    Arming reserves the cycle's pins and input on the card. The task itself is built when the generator starts, so
    its timing and samples are set once, before it runs."""

    def __init__(
        self,
        device_id: str,
        *,
        hub: NiDaqmx,
        edge_source: str | None = None,
        edge_filter_us: float = 0.0,
        window_source: str | None = None,
        allow_high_window_at_start: bool = False,
        bypass_window_start_for_diagnostics: bool = False,
    ) -> None:
        if window_source is not None and edge_source is None:
            raise ValueError("A scan window requires an encoder edge_source")
        if bypass_window_start_for_diagnostics and window_source is None:
            raise ValueError("Window start bypass requires a configured window_source")
        if edge_filter_us < 0:
            raise ValueError(f"edge_filter_us must be non-negative, got {edge_filter_us}")
        super().__init__(device_id=device_id)
        self._hub = hub
        self._edge_source = edge_source
        self._edge_filter_us = edge_filter_us
        self._window_source = window_source
        self._allow_high_window_at_start = allow_high_window_at_start
        self._bypass_window_start_for_diagnostics = bypass_window_start_for_diagnostics
        self._log = logging.getLogger(f"{device_id}.NiGenerator")
        self._armed: Cycle | None = None
        self._lease: NiTaskLease | None = None
        self._task: Task | None = None
        self._co_task: Task | None = None
        self._counted = False
        self._edge_paced = False
        self._finite_repeat: int | None = None
        self._encoder_input: str | None = None
        self._window_input: str | None = None

    @property
    def pins(self) -> list[Pin]:
        outputs = [Pin(name=name, direction="out", kind="analog") for name in self._hub.ao_pins]
        return outputs + [Pin(name=name, direction="in", kind="digital") for name in self._hub.pfi_pins]

    @property
    def voltage_range(self) -> Span:
        voltage = self._hub.voltage_range
        return Span(float(voltage.min), float(voltage.max))

    @property
    def edge_pacing(self) -> EdgePacing | None:
        if self._edge_source is None:
            return None
        return EdgePacing(
            source=self._edge_source,
            filter_s=self._edge_filter_us * 1e-6,
            window_source=self._window_source,
        )

    def arm(self, cycle: Cycle) -> None:
        if self._armed is not None:
            raise RuntimeError(f"{self.id} already has a cycle armed: release it first")
        inputs: list[str] = []
        if isinstance(cycle.start, InputEdges):
            inputs.append(cycle.start.pin)
        if self._edge_source is not None:
            inputs.append(self._edge_source)
            if self._window_source is not None:
                inputs.append(self._window_source)
        lease = self._hub.reserve_ao_task(
            self.id,
            tuple(cycle.volts),
            hardware_timed=True,
            needs_counter=self._edge_source is not None,
            input_pfis=tuple(inputs),
        )
        offset = 1 if isinstance(cycle.start, InputEdges) else 0
        if self._edge_source is not None:
            self._encoder_input = lease.input_pfi_paths[offset]
            self._window_input = (
                lease.input_pfi_paths[offset + 1] if self._window_source is not None else None
            )
            if self._window_input is not None and self._window_input == self._encoder_input:
                lease.release()
                self._encoder_input = None
                self._window_input = None
                raise ValueError("Encoder and window inputs must be distinct terminals")
        self._lease = lease
        self._armed = cycle

    def start(self) -> None:
        cycle, lease = self._armed, self._lease
        if cycle is None or lease is None:
            raise RuntimeError(f"{self.id} has no cycle armed")
        task = Task(f"{self.id}_ao")
        self._task = task
        try:
            for path in lease.ao_paths:
                task.ao_channels.add_ao_voltage_chan(path)
            rate = float(cycle.sample_rate)
            match cycle.start:
                case OwnClock(count=None):
                    task.timing.cfg_samp_clk_timing(
                        rate=rate, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=cycle.samples
                    )
                case OwnClock(count=int(count)):
                    task.timing.cfg_samp_clk_timing(
                        rate=rate, sample_mode=AcquisitionType.FINITE, samps_per_chan=cycle.samples * count
                    )
                case InputEdges():
                    task.timing.cfg_samp_clk_timing(
                        rate=rate, sample_mode=AcquisitionType.FINITE, samps_per_chan=cycle.samples
                    )
                    start_trigger = task.triggers.start_trigger
                    start_trigger.cfg_dig_edge_start_trig(
                        trigger_source=lease.input_pfi_paths[0], trigger_edge=Edge.RISING
                    )
                    start_trigger.retriggerable = True
                    with suppress(Exception):
                        task.channels.all.ao_use_only_on_brd_mem = True
            task.out_stream.regen_mode = RegenerationMode.ALLOW_REGENERATION
            volts = [np.asarray(samples, dtype=np.float64) for samples in cycle.volts.values()]
            task.write(np.vstack(volts) if len(volts) > 1 else volts[0])
            task.start()
        except Exception:
            self._close_task()
            raise
        self._counted = isinstance(cycle.start, OwnClock) and cycle.start.count is not None
        self._edge_paced = False
        self._finite_repeat = cycle.start.count if isinstance(cycle.start, OwnClock) else None

    def start_paced(self, division: EdgeDivision) -> dict[str, float | int | str]:
        """Play ``division.cycles`` AO cycles, each started by dividing the edge source."""
        cycle, lease = self._armed, self._lease
        pacing = self.edge_pacing
        if cycle is None or lease is None:
            raise RuntimeError(f"{self.id} has no cycle armed")
        if pacing is None:
            raise RuntimeError(f"{self.id}: start_paced requires an edge_source")
        if self._edge_paced or self._task is not None:
            raise RuntimeError(f"{self.id}: a run is already active; stop() it first")
        if lease.counter_path is None or lease.counter_name is None:
            raise RuntimeError(f"{self.id}: start_paced requires a leased counter")

        source_path = self._encoder_input
        if source_path is None:
            raise RuntimeError("Encoder input was not resolved during arm")
        window_high = self._window_input is not None and self._hub.read_digital_input(self._window_input)
        if window_high:
            message = f"{self.id}: scan window {self._window_input} is HIGH before motion"
            if not (self._allow_high_window_at_start or self._bypass_window_start_for_diagnostics):
                raise RuntimeError(message + "; the gate must be LOW before arming. No trigger output was started.")
            self._log.warning(
                "%s; diagnostic override enabled%s",
                message,
                "; still waiting for a rising edge" if not self._bypass_window_start_for_diagnostics else "",
            )

        if division.filter_s is not None:
            pacing = pacing.model_copy(update={"filter_s": division.filter_s})

        ao_task = Task(f"{self.id}_ao")
        self._task = ao_task
        try:
            for path in lease.ao_paths:
                ao_task.ao_channels.add_ao_voltage_chan(path)
            ao_task.timing.cfg_samp_clk_timing(
                rate=float(cycle.sample_rate), sample_mode=AcquisitionType.FINITE, samps_per_chan=cycle.samples
            )
            trig_src = f"/{self._hub.device_name}/{lease.counter_name.upper()}InternalOutput"
            start_trigger = ao_task.triggers.start_trigger
            start_trigger.cfg_dig_edge_start_trig(trigger_source=trig_src, trigger_edge=Edge.RISING)
            start_trigger.retriggerable = True
            ao_task.out_stream.regen_mode = RegenerationMode.ALLOW_REGENERATION
            with suppress(Exception):
                ao_task.channels.all.ao_use_only_on_brd_mem = True
            volts = [np.asarray(samples, dtype=np.float64) for samples in cycle.volts.values()]
            ao_task.write(np.vstack(volts) if len(volts) > 1 else volts[0])

            divider, channel = self._create_edge_divider(lease.counter_path, source_path, pacing.filter_s, division)
            readback = self._read_edge_divider(channel, source_path, pacing.filter_s, division, lease.output_pfi_path)
            readback["ao_trigger_source"] = ao_task.triggers.start_trigger.dig_edge_src
            readback["counter"] = lease.counter_path
            readback["physical_counter_output"] = channel.co_pulse_term
            readback["count_mode"] = "finite"
            readback["gate_low_verified_before_start"] = self._window_input is not None and not window_high
            readback["gate_high_before_start"] = window_high
            if pacing.window_source is not None and self._bypass_window_start_for_diagnostics:
                readback["window_source"] = self._window_input or ""
                readback["window_start_bypassed"] = True
                self._log.warning(
                    "Diagnostic window bypass: counting encoder edges immediately; runway frames expected"
                )
            elif pacing.window_source is not None:
                readback["window_start_bypassed"] = False
                readback["window_source"] = self._validate_window_trigger(divider)

            ao_task.start()
            divider.start()
        except Exception:
            self._rollback_start_paced(ao_task)
            raise
        self._counted = True
        self._edge_paced = True
        self._finite_repeat = division.cycles
        return readback

    def _validate_window_trigger(self, divider: Task) -> str:
        div_trig = divider.triggers.start_trigger
        if div_trig.trig_type != TriggerType.DIGITAL_EDGE or div_trig.dig_edge_edge != Edge.RISING:
            raise RuntimeError("DAQ window start trigger did not commit as rising-edge")
        if div_trig.dig_edge_src != self._window_input:
            raise RuntimeError("Scan window terminal readback differs from configured gate")
        return div_trig.dig_edge_src

    def _rollback_start_paced(self, ao_task: Task) -> None:
        """Stop and close AO and counter divider tasks without masking the start_paced error."""
        try:
            ao_task.stop()
        except Exception:
            self._log.warning("failed to stop AO task during start_paced rollback", exc_info=True)
        self._close_counter_task()
        self._close_task()

    def _create_edge_divider(
        self, counter_path: str, source_path: str, filter_s: float, division: EdgeDivision
    ) -> tuple[Task, COChannel]:
        divider = Task(f"{self.id}_divider")
        self._co_task = divider
        channel = divider.co_channels.add_co_pulse_chan_ticks(
            counter_path,
            source_path,
            idle_state=Level.LOW,
            initial_delay=division.initial_delay,
            low_ticks=division.divider - _DIVIDER_HIGH_TICKS,
            high_ticks=_DIVIDER_HIGH_TICKS,
        )
        channel.co_pulse_term = self._lease.output_pfi_path if self._lease and self._lease.output_pfi_path else ""
        channel.co_ctr_timebase_active_edge = Edge.RISING
        channel.co_ctr_timebase_dig_fltr_enable = False
        if filter_s > 0:
            channel.co_ctr_timebase_dig_fltr_min_pulse_width = filter_s
            channel.co_ctr_timebase_dig_fltr_enable = True
        channel.co_ctr_timebase_dig_sync_enable = filter_s == 0
        windowed = self._window_source is not None
        if windowed and not self._bypass_window_start_for_diagnostics:
            if self._window_input is None:
                raise RuntimeError("Window input was not resolved during arm")
            divider.triggers.start_trigger.cfg_dig_edge_start_trig(
                trigger_source=self._window_input,
                trigger_edge=Edge.RISING,
            )
        divider.timing.cfg_implicit_timing(
            sample_mode=AcquisitionType.FINITE,
            samps_per_chan=division.cycles,
        )
        divider.control(TaskMode.TASK_COMMIT)
        return divider, channel

    def _read_edge_divider(
        self,
        channel: COChannel,
        source_path: str,
        filter_s: float,
        division: EdgeDivision,
        output_pfi_path: str | None,
    ) -> dict[str, float | int | str]:
        ticks = (channel.co_pulse_high_ticks, channel.co_pulse_low_ticks, channel.co_pulse_ticks_initial_delay)
        expected_ticks = (_DIVIDER_HIGH_TICKS, division.divider - _DIVIDER_HIGH_TICKS, division.initial_delay)
        for name, actual, expected in (
            ("high/low/initial-delay ticks", ticks, expected_ticks),
            ("timebase source", channel.co_ctr_timebase_src, source_path),
            ("timebase edge", channel.co_ctr_timebase_active_edge, Edge.RISING),
            ("physical counter output", channel.co_pulse_term, output_pfi_path or ""),
            ("filter enable", channel.co_ctr_timebase_dig_fltr_enable, filter_s > 0),
        ):
            if actual != expected:
                raise RuntimeError(f"{self.id}: edge divider {name} read back {actual!r}, expected {expected!r}")
        filtered = filter_s > 0
        return {
            "filter_s": channel.co_ctr_timebase_dig_fltr_min_pulse_width if filtered else 0.0,
            "filter_clock_s": 1.0 / channel.co_ctr_timebase_dig_fltr_timebase_rate if filtered else 0.0,
            "high_ticks": ticks[0],
            "low_ticks": ticks[1],
            "initial_delay_ticks": ticks[2],
            "source": channel.co_ctr_timebase_src,
        }

    def stop(self) -> None:
        counter_error: Exception | None = None
        if self._co_task is not None:
            try:
                self._co_task.stop()
            except Exception as error:
                counter_error = error
        if self._task is not None:
            try:
                self._task.stop()
            finally:
                self._close_counter_task()
                self._close_task()
        else:
            self._close_counter_task()
        if counter_error is not None:
            raise counter_error

    def release(self) -> None:
        self.stop()
        if self._lease is not None:
            self._lease.release()
            self._lease = None
        self._armed = None
        self._encoder_input = None
        self._window_input = None

    def wait_until_done(
        self, timeout_s: float, *, reconcile_count: bool = False
    ) -> GenerationCountDiscrepancy | None:
        if self._task is None or not self._counted:
            raise RuntimeError(f"{self.id} is not playing a counted run")
        if self._edge_paced:
            if self._co_task is None or self._armed is None or self._finite_repeat is None:
                raise RuntimeError(f"{self.id} edge-paced run missing counter task")
            self._co_task.wait_until_done(timeout=timeout_s)
            cycle_samples = self._armed.samples
            expected = self._finite_repeat * cycle_samples
            generated = self._wait_for_generated(self._task, lambda count: count >= expected)
            discrepancy: GenerationCountDiscrepancy | None = None
            if generated != expected:
                shortfall = expected - generated
                max_lag = max(16 * cycle_samples, 128)
                if reconcile_count and 0 < shortfall <= max_lag and shortfall % cycle_samples == 0:
                    discrepancy = GenerationCountDiscrepancy(
                        generated=generated, expected=expected, samples_per_cycle=cycle_samples
                    )
                else:
                    raise RuntimeError(
                        f"{self.id}: AO generated {generated} samples per channel, expected {expected} "
                        f"({self._finite_repeat} cycles of {cycle_samples})"
                    )
            self.stop()
            return discrepancy
        self._task.wait_until_done(timeout=timeout_s)
        self.stop()
        return None

    def _wait_for_generated(self, ao_task: Task, reached: Callable[[int], bool]) -> int:
        cycle_period_s = self._armed.duration if self._armed is not None else 0.0
        deadline = time.monotonic() + cycle_period_s + _CYCLE_END_MARGIN_S
        count = ao_task.out_stream.total_samp_per_chan_generated
        while not reached(count) and time.monotonic() < deadline:
            time.sleep(_CYCLE_END_POLL_S)
            count = ao_task.out_stream.total_samp_per_chan_generated
        return count

    def _close_counter_task(self) -> None:
        co_task, self._co_task, self._edge_paced = self._co_task, None, False
        if co_task is not None:
            try:
                co_task.close()
            except Exception:
                self._log.warning("could not close the NI counter task", exc_info=True)

    def _close_task(self) -> None:
        task, self._task, self._counted, self._finite_repeat = self._task, None, False, None
        if task is not None:
            try:
                task.close()
            except Exception:
                self._log.warning("could not close the NI task", exc_info=True)


__all__ = ["NiGenerator"]
