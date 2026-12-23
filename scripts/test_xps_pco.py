#!/usr/bin/env python3
"""Bench diagnostic for Newport XPS-D PCO -> NI PCIe-6738 TTL wiring.

Verifies the physical PCO cable and measures exact encoder edge spacing, quadrature sign,
unsigned-vs-signed rising-edge discrepancies, and reversals without running a full Voxel stack.

Modes:
  --probe-only  (default) Stationary check: reads XPS-D identity/status, tests which PCO
                commands the firmware accepts, and optionally reads idle NI PFI digital levels.
  --mode aquadb Requires --allow-motion. Enables XPS-D PCO AquadB mode, moves the stage by
                --move-mm at --speed-mm-s, and simultaneously records unsigned PFI1 rising edges
                and X4 quadrature (PFI1/PFI5) on the NI DAQ.
  --mode pulse  Requires --allow-motion. Enables XPS-D PCO Pulse mode (PositionerPositionCompareSet)
                over the exact same 3 wires, moves the stage, and counts PCO pulses on PFI1 plus
                PCO Enable transitions on PFI5.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import numpy as np
from vxl_drivers.axes.newport_xps import NewportXpsAxis, NewportXpsError, NewportXpsHub

_POLL_S = 0.02
_PCO_SETTLE_S = 0.2
_POST_MOVE_WAIT_S = 0.1
_BLOCK_S = 0.02
_MIN_DIVIDER = 4


@dataclass(frozen=True)
class DaqCapture:
    samples: int
    sample_rate_hz: float
    pfi_a_rising_edges: int
    x4_counts: np.ndarray | None


def _norm_pfi(term: str) -> str:
    return term.strip().lstrip("/").lower()


def _probe_xps_pco(ax: NewportXpsAxis) -> None:
    p = ax.positioner
    print("=== Newport XPS-D Probe (stationary) ===")
    print(f"  host:            {ax.hub.host}:{ax.hub.port}")
    print(f"  firmware:        {ax.firmware_version}")
    print(f"  group:           {ax.group} (positioner: {p})")
    print(f"  group_status:    {ax.group_status} ({ax.group_status_string})")
    print(f"  is_homed:        {ax.is_homed}")
    print(f"  position:        {ax.device_position:.6f} mm ({ax.device_position * 1000.0:.3f} um)")
    try:
        lo, hi = ax.lower_limit, ax.upper_limit
        print(f"  travel_limits:   [{lo:.6f}, {hi:.6f}] mm")
    except NewportXpsError as exc:
        print(f"  travel_limits:   unavailable ({exc})")
    try:
        v, a, jmin, jmax = ax.sgamma_mm()
        print(f"  sgamma:          vel={v:g} mm/s, acc={a:g} mm/s^2, jmin={jmin:g} s, jmax={jmax:g} s")
    except NewportXpsError as exc:
        print(f"  sgamma:          unavailable ({exc})")

    print("\n=== XPS-D PCO Command Support Check ===")
    read_cmds = (
        f"PositionerPositionCompareGet({p},double *,double *,double *,bool *)",
        f"PositionerPositionComparePulseParametersGet({p},double *,double *)",
        f"PositionerPositionCompareAquadBWindowedGet({p},double *,double *,bool *)",
        f"PositionerPositionCompareAquadBPrescalerGet({p},double *)",
        f"PositionerPositionCompareAquadBPrescalerGet({p},int *)",
    )
    for cmd in read_cmds:
        err, payload = ax.hub.command_raw(cmd)
        if err == 0:
            print(f"  [OK]   {cmd} -> {payload!r}")
        else:
            print(f"  [ERR]  {cmd} -> code {err} ({ax.hub.error_string(err)})")

    if ax.is_homed:
        for cmd in (
            f"PositionerPositionCompareAquadBAlwaysEnable({p})",
            f"PositionerPositionCompareDisable({p})",
        ):
            err, payload = ax.hub.command_raw(cmd)
            tag = "OK" if err == 0 else f"ERR {err} ({ax.hub.error_string(err)})"
            print(f"  [{tag}] {cmd}")
    else:
        print("  (Skipping AlwaysEnable/Disable toggle because group is not homed/ready.)")


def _probe_ni_idle(daq: str, pfi_a: str, pfi_b: str, extra_pfi: str | None) -> None:
    from nidaqmx.constants import LineGrouping  # noqa: PLC0415
    from nidaqmx.task import Task as NiTask  # noqa: PLC0415

    print(f"\n=== NI-DAQmx Idle PFI Readback ({daq}) ===")
    # On NI PCIe-6738, PFI0..PFI7 map to port1/line0..port1/line7 for static DI readback.
    terminals = [("encoder_a / pulse", pfi_a), ("encoder_b / enable", pfi_b)]
    if extra_pfi:
        terminals.append(("window", extra_pfi))
    for label, pfi in terminals:
        name = _norm_pfi(pfi)
        if not name.startswith("pfi") or not name[3:].isdigit():
            print(f"  {label:20s} ({pfi}): skipped static DI readback (expected pfiN)")
            continue
        idx = int(name[3:])
        port, line = (1, idx) if idx < 8 else (2, idx - 8)
        chan = f"{daq}/port{port}/line{line}"
        try:
            with NiTask() as task:
                task.di_channels.add_di_chan(chan, line_grouping=LineGrouping.CHAN_PER_LINE)
                samples = [bool(task.read()) for _ in range(5)]
            levels = ["HIGH" if s else "LOW" for s in samples]
            print(f"  {label:20s} ({pfi} / {chan}): {', '.join(levels)}")
        except Exception as exc:
            print(f"  {label:20s} ({pfi} / {chan}): read failed ({exc})")


class _NiMotionCapture:
    """Simultaneous NI counter edge count + clocked X4 encoder / DI capture during a stage move."""

    def __init__(
        self,
        *,
        daq: str,
        pfi_a: str,
        pfi_b: str,
        clock_line: str,
        sample_rate_hz: float,
        filter_us: float,
        record_x4: bool,
    ) -> None:
        self._daq = daq
        self._pfi_a = _norm_pfi(pfi_a)
        self._pfi_b = _norm_pfi(pfi_b)
        self._clock_line = clock_line.strip().lstrip("/")
        self._rate_hz = sample_rate_hz
        self._filter_s = filter_us * 1e-6
        self._record_x4 = record_x4
        self._buf_samples = max(4000, math.ceil(sample_rate_hz * 2.0))
        self._block_samples = max(100, math.ceil(sample_rate_hz * _BLOCK_S))

        self._tasks: list[Any] = []
        self._rise_task: Any = None
        self._x4_task: Any = None
        self._clock_task: Any = None
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._error: BaseException | None = None
        self._x4_chunks: list[np.ndarray] = []
        self._di_chunks: list[np.ndarray] = []
        self._di_lines: list[str] = []

    def start(self) -> None:
        from nidaqmx.constants import (  # noqa: PLC0415
            AcquisitionType,
            Edge,
            EncoderType,
            LengthUnits,
            LineGrouping,
            TaskMode,
        )
        from nidaqmx.stream_readers import CounterReader, DigitalMultiChannelReader  # noqa: PLC0415
        from nidaqmx.task import Task as NiTask  # noqa: PLC0415

        term_a = f"/{self._daq}/{self._pfi_a}"
        term_b = f"/{self._daq}/{self._pfi_b}"
        clk_src = f"/{self._daq}/di/SampleClock"

        try:
            # 1. Unsigned rising-edge counter on PFI_A (mirrors NiSignalGenerator's divider input).
            rise = NiTask("xps_pco_rise")
            self._tasks.append(rise)
            self._rise_task = rise
            r_chan = rise.ci_channels.add_ci_count_edges_chan(f"{self._daq}/ctr0", edge=Edge.RISING, initial_count=0)
            r_chan.ci_count_edges_term = term_a
            if self._filter_s > 0:
                r_chan.ci_count_edges_dig_fltr_min_pulse_width = self._filter_s
                r_chan.ci_count_edges_dig_fltr_enable = True
                r_chan.ci_count_edges_dig_sync_enable = False
            else:
                r_chan.ci_count_edges_dig_fltr_enable = False
                r_chan.ci_count_edges_dig_sync_enable = True

            # 2. Optional X4 quadrature encoder counter on (PFI_A, PFI_B) paced by DI sample clock.
            x4_reader: Any = None
            if self._record_x4:
                x4 = NiTask("xps_pco_x4")
                self._tasks.append(x4)
                self._x4_task = x4
                # dist_per_pulse=4.0 with X_4 decoding returns signed raw X4 counts directly.
                e_chan = x4.ci_channels.add_ci_lin_encoder_chan(
                    f"{self._daq}/ctr1",
                    decoding_type=EncoderType.X_4,
                    zidx_enable=False,
                    units=LengthUnits.METERS,
                    dist_per_pulse=4.0,
                    initial_pos=0.0,
                )
                e_chan.ci_encoder_a_input_term = term_a
                e_chan.ci_encoder_b_input_term = term_b
                for prefix in ("ci_encoder_a_input_dig_fltr", "ci_encoder_b_input_dig_fltr"):
                    if self._filter_s > 0:
                        setattr(e_chan, prefix + "_min_pulse_width", self._filter_s)
                        setattr(e_chan, prefix + "_enable", True)
                    else:
                        setattr(e_chan, prefix + "_enable", False)
                sync = self._filter_s == 0
                e_chan.ci_encoder_a_input_dig_sync_enable = sync
                e_chan.ci_encoder_b_input_dig_sync_enable = sync
                x4.timing.cfg_samp_clk_timing(
                    self._rate_hz,
                    source=clk_src,
                    active_edge=Edge.RISING,
                    sample_mode=AcquisitionType.CONTINUOUS,
                    samps_per_chan=self._buf_samples,
                )
                x4.in_stream.input_buf_size = self._buf_samples
                x4_reader = CounterReader(x4.in_stream).read_many_sample_double

            # 3. Hardware-timed DI clock task (on port0/line0; also samples PFI_B if pulse mode and supported).
            clk = NiTask("xps_pco_clock")
            self._tasks.append(clk)
            self._clock_task = clk
            self._di_lines = [f"{self._daq}/{self._clock_line}"]
            clk.di_channels.add_di_chan(",".join(self._di_lines), line_grouping=LineGrouping.CHAN_PER_LINE)
            clk.timing.cfg_samp_clk_timing(
                self._rate_hz,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=self._buf_samples,
            )
            clk.in_stream.input_buf_size = self._buf_samples
            di_reader = DigitalMultiChannelReader(clk.in_stream).read_many_sample_port_byte

            for t in self._tasks:
                t.control(TaskMode.TASK_COMMIT)
            for t in self._tasks:
                t.start()

            def drain() -> None:
                try:
                    while not self._stop.is_set():
                        avail = clk.in_stream.avail_samp_per_chan
                        if self._x4_task is not None:
                            avail = min(avail, self._x4_task.in_stream.avail_samp_per_chan)
                        if avail < self._block_samples:
                            self._stop.wait(_BLOCK_S / 2)
                            continue
                        n = int(avail)
                        di_buf = np.empty((len(self._di_lines), n), dtype=np.uint8)
                        di_reader(di_buf, number_of_samples_per_channel=n, timeout=1.0)
                        self._di_chunks.append(di_buf)
                        if x4_reader is not None:
                            x4_buf = np.empty(n, dtype=np.float64)
                            x4_reader(x4_buf, number_of_samples_per_channel=n, timeout=1.0)
                            self._x4_chunks.append(x4_buf)
                except BaseException as exc:
                    self._error = exc

            self._worker = threading.Thread(target=drain, daemon=True, name="ni-pco-drain")
            self._worker.start()
        except Exception:
            self.close()
            raise

    def stop_and_read(self) -> DaqCapture:
        from nidaqmx.stream_readers import CounterReader, DigitalMultiChannelReader  # noqa: PLC0415

        try:
            self._stop.set()
            if self._worker is not None:
                self._worker.join(timeout=2.0)
            if self._clock_task is not None:
                self._clock_task.stop()
            # Drain remaining samples after stopping clock.
            if self._clock_task is not None and self._error is None:
                avail = int(self._clock_task.in_stream.avail_samp_per_chan)
                if self._x4_task is not None:
                    avail = min(avail, int(self._x4_task.in_stream.avail_samp_per_chan))
                if avail > 0:
                    di_buf = np.empty((len(self._di_lines), avail), dtype=np.uint8)
                    DigitalMultiChannelReader(self._clock_task.in_stream).read_many_sample_port_byte(
                        di_buf, number_of_samples_per_channel=avail, timeout=1.0
                    )
                    self._di_chunks.append(di_buf)
                    if self._x4_task is not None:
                        x4_buf = np.empty(avail, dtype=np.float64)
                        CounterReader(self._x4_task.in_stream).read_many_sample_double(
                            x4_buf, number_of_samples_per_channel=avail, timeout=1.0
                        )
                        self._x4_chunks.append(x4_buf)
            rising = int(self._rise_task.read()) if self._rise_task is not None else 0
            if self._error is not None:
                raise RuntimeError(f"NI capture worker failed: {self._error}") from self._error
            x4_all = np.concatenate(self._x4_chunks) if self._x4_chunks else None
            samples = len(x4_all) if x4_all is not None else sum(c.shape[1] for c in self._di_chunks)
            return DaqCapture(
                samples=samples,
                sample_rate_hz=self._rate_hz,
                pfi_a_rising_edges=rising,
                x4_counts=x4_all,
            )
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)
        for task in reversed(self._tasks):
            with suppress(Exception):
                task.stop()
            with suppress(Exception):
                task.close()
        self._tasks.clear()
        self._rise_task = None
        self._x4_task = None
        self._clock_task = None


def _max_reversal_x4(counts: np.ndarray) -> float:
    if counts.size < 2:
        return 0.0
    sign = 1.0 if counts[-1] >= counts[0] else -1.0
    signed = counts * sign
    peak = np.maximum.accumulate(signed)
    return float(np.max(peak - signed))


def _run_motion_test(ax: NewportXpsAxis, args: argparse.Namespace) -> int:
    if not ax.is_homed:
        print(f"error: group {ax.group!r} is not homed/ready (status={ax.group_status})", file=sys.stderr)
        return 1

    start_mm = ax.device_position
    target_mm = start_mm + args.move_mm
    lo, hi = ax.lower_limit, ax.upper_limit
    if not (lo <= target_mm <= hi):
        print(
            f"error: move target {target_mm:.6f} mm is outside travel limits [{lo:.6f}, {hi:.6f}] mm",
            file=sys.stderr,
        )
        return 1

    orig_sgamma = ax.sgamma_mm()
    p = ax.positioner
    capture: _NiMotionCapture | None = None

    print(f"=== Newport XPS-D PCO Motion Test ({args.mode.upper()}) ===")
    print(f"  start:      {start_mm:.6f} mm -> target: {target_mm:.6f} mm (delta={args.move_mm:+.6f} mm)")
    print(f"  speed:      {args.speed_mm_s:g} mm/s ({args.speed_mm_s * 1000.0:g} um/s)")
    print(f"  DAQ:        {args.daq} ({args.pfi_a} / {args.pfi_b}, filter={args.filter_us:g} us)")

    try:
        ax.disable_pco(ignore_inactive=True)
        ax.set_sgamma((args.speed_mm_s, orig_sgamma[1], orig_sgamma[2], orig_sgamma[3]))

        expected_pulses: int | None = None
        if args.mode == "aquadb":
            if args.prescaler is not None:
                print(f"  setting PositionerPositionCompareAquadBPrescalerSet({p},{args.prescaler:.13g})")
                ax.hub.command(f"PositionerPositionCompareAquadBPrescalerSet({p},{args.prescaler:.13g})")
            ax.hub.command(f"PositionerPositionCompareAquadBAlwaysEnable({p})")
        else:
            step_mm = args.target_step_um * 1e-3
            # Keep a small 10% margin inside the move so the stage crosses both window bounds cleanly.
            margin = min(abs(args.move_mm) * 0.1, 0.1)
            win_lo = min(start_mm, target_mm) + margin
            win_hi = max(start_mm, target_mm) - margin
            if win_hi <= win_lo:
                raise ValueError("Move distance is too short for windowed PCO pulse test")
            if args.pulse_width_us is not None:
                ax.hub.command(f"PositionerPositionComparePulseParametersSet({p},{args.pulse_width_us:.13g},0.0)")
            ax.hub.command(f"PositionerPositionCompareSet({p},{win_lo:.13g},{win_hi:.13g},{step_mm:.13g})")
            ax.hub.command(f"PositionerPositionCompareEnable({p})")
            expected_pulses = math.floor((win_hi - win_lo) / step_mm + 1e-9) + 1
            print(
                f"  PCO window: [{win_lo:.6f}, {win_hi:.6f}] mm, "
                f"step={args.target_step_um:g} um (~{expected_pulses} pulses)"
            )

        time.sleep(_PCO_SETTLE_S)

        if args.daq:
            capture = _NiMotionCapture(
                daq=args.daq,
                pfi_a=args.pfi_a,
                pfi_b=args.pfi_b,
                clock_line=args.clock_line,
                sample_rate_hz=args.sample_rate_hz,
                filter_us=args.filter_us,
                record_x4=(args.mode == "aquadb"),
            )
            capture.start()

        t0 = time.monotonic()
        ax.move_abs(target_mm, wait=True, timeout_s=max(10.0, abs(args.move_mm) / args.speed_mm_s * 3.0 + 10.0))
        elapsed_s = time.monotonic() - t0
        time.sleep(_POST_MOVE_WAIT_S)
        end_mm = ax.device_position
        delta_mm = end_mm - start_mm
        delta_um = delta_mm * 1000.0

        daq_res = capture.stop_and_read() if capture is not None else None
        capture = None

        print("\n=== Results ===")
        print(f"  XPS start -> end:  {start_mm:.6f} -> {end_mm:.6f} mm (delta={delta_um:+.3f} um in {elapsed_s:.3f} s)")
        if daq_res is None:
            print("  (No --daq provided; skipped NI-DAQmx counting.)")
            return 0

        print(f"  PFI_A rising edges ({args.pfi_a}): {daq_res.pfi_a_rising_edges}")
        if args.mode == "aquadb" and daq_res.x4_counts is not None and daq_res.x4_counts.size > 0:
            net_x4 = float(daq_res.x4_counts[-1] - daq_res.x4_counts[0])
            net_cycles = abs(net_x4) / 4.0
            worst_rev_x4 = _max_reversal_x4(daq_res.x4_counts)
            print(f"  X4 net counts:     {net_x4:+.1f} ({net_cycles:.2f} full A/B cycles)")
            print(f"  Worst reversal:    {worst_rev_x4:.1f} X4 counts")
            if abs(net_x4) < 4:
                print("\n[FAIL] Virtually no quadrature counts seen on PFI1/PFI5. Check PCO wiring and ground.")
                return 1

            same_sign = (net_x4 > 0) == (delta_mm > 0)
            if not same_sign:
                print("\n[WARN] Quadrature sign is INVERTED relative to XPS motion direction — swap PCO Pin 2 & Pin 3!")

            edge_spacing_um = abs(delta_um) / net_cycles
            extra_edges = daq_res.pfi_a_rising_edges - round(net_cycles)
            worst_rev_um = worst_rev_x4 * (edge_spacing_um / 4.0)
            ratio = args.target_step_um / edge_spacing_um
            divider = round(ratio)
            print(f"  Measured edge_spacing: {edge_spacing_um:.6f} um / Quad-A rising edge")
            print(f"  Worst reversal dist:   {worst_rev_um:.4f} um")
            print(f"  Unsigned extra edges:  {extra_edges:+d} (PFI1 rising - signed A cycles)")
            print(f"  For {args.target_step_um:g} um slices:  ratio={ratio:.4f} -> divider={divider}")

            ok = True
            if abs(extra_edges) > 2:
                print(
                    f"[WARN] {extra_edges:+d} extra unsigned rising edges detected! "
                    "Increase --prescaler (coarser edge_spacing) or inspect signal noise."
                )
                ok = False
            if worst_rev_x4 > 1.0:
                print(
                    f"[WARN] Non-zero quadrature reversal ({worst_rev_um:.4f} um) detected during constant-speed move."
                )
                ok = False
            if divider < _MIN_DIVIDER or not math.isclose(ratio, divider, rel_tol=1e-3):
                print(
                    f"[WARN] z_step ({args.target_step_um:g} um) / edge_spacing ({edge_spacing_um:.6f} um) = "
                    f"{ratio:.4f} is not an integer >= {_MIN_DIVIDER}. Adjust --prescaler."
                )
                ok = False
            if ok and same_sign:
                print(
                    f"\n[PASS] Clean AquadB signal! Set scan_edge_spacing: {edge_spacing_um:.6g} "
                    "(in um) on NewportXpsAxis."
                )
        elif args.mode == "pulse" and expected_pulses is not None:
            diff = daq_res.pfi_a_rising_edges - expected_pulses
            print(f"  Expected pulses:   {expected_pulses} (delta={diff:+d})")
            if abs(diff) <= 1:
                print("\n[PASS] PCO pulse count matches expected window!")
            else:
                print("\n[WARN] PCO pulse count differs from expected; check pulse width and filter_us.")
        return 0
    finally:
        if capture is not None:
            capture.close()
        with suppress(Exception):
            ax.disable_pco(ignore_inactive=True)
        with suppress(Exception):
            ax.set_sgamma(orig_sgamma)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", required=True, help="Newport XPS-D IP address or hostname")
    parser.add_argument("--port", type=int, default=5001, help="XPS-D TCP port (default: 5001)")
    parser.add_argument("--group", default="Group1", help="XPS-D group name (default: Group1)")
    parser.add_argument("--positioner", default=None, help="XPS-D positioner name (default: <group>.Pos)")
    parser.add_argument("--daq", default=None, help="NI-DAQmx device name (e.g. Dev1)")
    parser.add_argument("--pfi-a", default="pfi1", help="NI PFI for Quad A / PCO Pulse (default: pfi1 / SCB 38)")
    parser.add_argument("--pfi-b", default="pfi5", help="NI PFI for Quad B / PCO Enable (default: pfi5 / SCB 7)")
    parser.add_argument("--pfi-window", default="pfi6", help="Optional NI PFI for idle probe (default: pfi6 / SCB 8)")
    parser.add_argument("--clock-line", default="port0/line0", help="NI DI clock line (default: port0/line0)")
    parser.add_argument("--sample-rate-hz", type=float, default=100_000.0, help="NI sample rate Hz (default: 100000)")
    parser.add_argument("--filter-us", type=float, default=0.0, help="NI PFI digital filter us (default: 0)")
    parser.add_argument("--probe-only", action="store_true", help="Stationary probe only (no motion)")
    parser.add_argument("--mode", choices=("aquadb", "pulse"), default="aquadb", help="PCO mode to test")
    parser.add_argument("--move-mm", type=float, default=1.0, help="Relative test move in mm (default: 1.0)")
    parser.add_argument("--speed-mm-s", type=float, default=0.04, help="Test scan speed in mm/s (default: 0.04)")
    parser.add_argument("--prescaler", type=float, default=None, help="Optional AquadB prescaler value")
    parser.add_argument("--target-step-um", type=float, default=0.5, help="Target slice spacing in um (default: 0.5)")
    parser.add_argument("--pulse-width-us", type=float, default=None, help="Pulse mode width in us")
    parser.add_argument("--allow-motion", action="store_true", help="Required safety opt-in to move the stage")
    args = parser.parse_args(argv)

    hub = NewportXpsHub("xps_diag", host=args.host, port=args.port)
    ax: NewportXpsAxis | None = None
    try:
        ax = NewportXpsAxis("xps_diag_ax", hub=hub, group=args.group, positioner=args.positioner, units="mm")
        if args.probe_only or not args.allow_motion:
            _probe_xps_pco(ax)
            if args.daq:
                _probe_ni_idle(args.daq, args.pfi_a, args.pfi_b, args.pfi_window)
            if not args.probe_only and not args.allow_motion:
                print("\n(Motion test skipped: pass --allow-motion to execute the move.)")
            return 0
        return _run_motion_test(ax, args)
    finally:
        if ax is not None:
            with suppress(Exception):
                ax.close()
        with suppress(Exception):
            hub.close()


if __name__ == "__main__":
    raise SystemExit(main())
