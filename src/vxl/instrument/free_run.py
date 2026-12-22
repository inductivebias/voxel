"""What a free-run pass plays on the DAQ and writes beside its S1 datasets.

A free-run pass writes the ``free_run`` block of ``scan.json`` and ``scan_events.npz``
(float64 seconds on the recorder clock, t = 0 at recorder start):

- ``ttl_s``: plane boundary times from the TTL source (the DI line, or the virtual TTLs).
- ``virtual_ttl_s``: encoder-derived boundary times, always written as a cross-check.
- ``encoder_t_s``, ``encoder_um``: the encoder trace at every change of count.
- ``<camera_id>/frame_start_s``, ``/frame_end_s``, ``/frame_number``: per S1 frame (z index).
- ``<camera_id>/dropped_frame_number``: camera frame numbers that never arrived.

Plane k is the interval [ttl_s[k], ttl_s[k+1]).
"""

import io
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from cloudpathlib import S3Path

from vxl.devices.camera import FrameNumbers
from vxl.devices.daq.clocked import Signals
from vxl.devices.daq.recording import FreeRunRecording, match_frames

EVENTS_FILE = "scan_events.npz"
# Drops listed with their times in scan.json per camera; scan_events.npz keeps every one.
_LISTED_DROPS = 1000


def _constant(level: float) -> dict[str, Any]:
    """A waveform at ``level`` for every sample, including the rest sample that ends each cycle."""
    return {
        "type": "multi_point",
        "voltage": {"min": level - 1.0, "max": level},
        "window": {"min": 0.0, "max": 1.0},
        "points": [[0.0, 1.0], [1.0, 1.0]],
        "rest_voltage": level,
    }


def held_gate_signals(signals: Signals, *, gates: Collection[str], keep: Collection[str] = ()) -> Signals:
    """``signals`` with every ``gates`` port held at its highest level for the whole pass.

    Ports in ``keep`` (a follower camera's trigger) play unchanged; every other port holds its
    rest level. A held port also rests at its high level, so it stays high between cycles and
    through any retrigger the hardware misses.
    """
    arrays = signals.arrays()
    waveforms: dict[str, Any] = {}
    for port, waveform in signals.waveforms.items():
        if port in keep:
            waveforms[port] = waveform.model_dump(mode="json")
        else:
            waveforms[port] = _constant(float(arrays[port].max() if port in gates else arrays[port][-1]))
    return Signals.model_validate({**signals.model_dump(mode="json"), "waveforms": waveforms})


def frozen_sweeps(signals: Signals, *, gates: Collection[str], cameras: Collection[str]) -> list[str]:
    """Ports that sweep in ``signals`` but that a free-run pass would hold at rest, such as galvos or lenses.

    Laser gates are held high and camera triggers are idle by design; any other port that varies over the
    cycle would silently stop moving.
    """
    return sorted(
        port
        for port, array in signals.arrays().items()
        if port not in gates and port not in cameras and float(np.ptp(array)) > 0
    )


def rest_signals(signals: Signals) -> Signals:
    """``signals`` with every port held at its rest level, to return held lines to rest."""
    arrays = signals.arrays()
    waveforms = {port: _constant(float(arrays[port][-1])) for port in signals.waveforms}
    return Signals.model_validate({**signals.model_dump(mode="json"), "waveforms": waveforms})


@dataclass(frozen=True)
class FreeRunPassInfo:
    """The planned and configured facts of one free-run pass that ``scan.json`` records."""

    plane_spacing_um: float
    dwell_time_ms: float
    stage_speed_um_s: float
    scan_axis: str
    scan_direction: Literal[1, -1]
    ttl_source: Literal["di", "virtual"]
    sync: Literal["independent", "camera_1_leads"]
    output_frame: Literal["stage", "camera"]


@dataclass(frozen=True)
class FreeRunOutputs:
    """The ``free_run`` block, the event arrays, a recorder summary, and what to report."""

    block: dict[str, Any]
    events: dict[str, np.ndarray]
    summary: dict[str, Any]
    warnings: list[str]
    errors: list[str]


def _ttl_source(
    info: FreeRunPassInfo, recording: FreeRunRecording, warnings: list[str], errors: list[str]
) -> tuple[Literal["di", "virtual"], Sequence[float] | np.ndarray]:
    """Which TTL times define the planes, and those times.

    DI TTLs are used only when there is one per encoder-derived boundary. A missing or extra pulse would shift
    every later plane, and an unplugged line would leave no planes at all, so a count mismatch falls back to the
    encoder-derived TTLs and says so; the DI times stay in the events as ``di_ttl_s``.
    """
    if info.ttl_source != "di":
        return "virtual", recording.virtual_ttl_s
    if recording.ttl_s is None:
        errors.append("the TTL source is a DI line, but the recorder returned no DI TTLs")
        return "virtual", recording.virtual_ttl_s
    if len(recording.ttl_s) != len(recording.virtual_ttl_s):
        warnings.append(
            f"the DI line recorded {len(recording.ttl_s)} stage TTLs for {len(recording.virtual_ttl_s)} encoder "
            "boundaries; planes use the encoder-derived TTLs instead"
        )
        return "virtual", recording.virtual_ttl_s
    return "di", recording.ttl_s


def free_run_outputs(
    recording: FreeRunRecording,
    frame_numbers: Mapping[str, FrameNumbers],
    *,
    info: FreeRunPassInfo,
    channels: Mapping[str, str],
    exposure_s: Mapping[str, float],
    calibration: Mapping[str, Mapping[str, Any]],
) -> FreeRunOutputs:
    """Place every delivered frame on its exposure and assemble what the pass writes.

    Args:
        recording: The recorder's free-run pass.
        frame_numbers: Per camera id, the camera's number for each S1 frame.
        info: Planned and configured pass facts.
        channels: Per camera id, the channel whose S1 dataset holds its frames.
        exposure_s: Per camera id, the nominal Expose Out time added to each frame start.
        calibration: Per camera id, the row-timing calibration the resampler should apply, with the source
            of each timing value.
    """
    warnings = list(recording.warnings)
    errors = list(recording.errors)
    ttl_source, ttl = _ttl_source(info, recording, warnings, errors)
    events: dict[str, np.ndarray] = {
        "ttl_s": np.asarray(ttl, dtype=np.float64),
        "virtual_ttl_s": np.asarray(recording.virtual_ttl_s, dtype=np.float64),
        "encoder_t_s": np.asarray(recording.encoder_t_s, dtype=np.float64),
        "encoder_um": np.asarray(recording.encoder_position, dtype=np.float64),
    }
    if recording.ttl_s is not None:
        events["di_ttl_s"] = np.asarray(recording.ttl_s, dtype=np.float64)
    cameras: dict[str, Any] = {}
    per_camera: dict[str, Any] = {}
    for camera_id, channel in channels.items():
        numbers = frame_numbers[camera_id]
        times = match_frames(
            recording.exposure_s.get(camera_id, []), numbers.numbers, expose_out_s=exposure_s[camera_id]
        )
        events[f"{camera_id}/frame_start_s"] = times.frame_start_s
        events[f"{camera_id}/frame_end_s"] = times.frame_end_s
        events[f"{camera_id}/frame_number"] = times.frame_number
        events[f"{camera_id}/dropped_frame_number"] = times.dropped_frame_number
        cameras[camera_id] = {
            "channel": channel,
            "frames_delivered": len(times.frame_number),
            "frames_dropped": len(times.dropped_frame_number),
            "frames_untimed": times.untimed,
            "exposure_time_ms": exposure_s[camera_id] * 1000,
            "calibration": dict(calibration[camera_id]),
        }
        per_camera[camera_id] = {
            "frame_number_source": numbers.source,
            "exposures_recorded": recording.edge_counts.get(camera_id, 0),
            "undelivered_after_last": times.undelivered_after_last,
            "notes": times.notes,
            "drops": [
                {"frame_number": int(number), "time_s": None if np.isnan(time) else float(time)}
                for number, time in zip(
                    times.dropped_frame_number[:_LISTED_DROPS], times.dropped_s[:_LISTED_DROPS], strict=True
                )
            ],
        }
        if numbers.source != "camera":
            warnings.append(f"{camera_id}: the camera does not number its frames, so drops cannot be detected")
        if len(times.dropped_frame_number):
            listed = ", ".join(str(int(number)) for number in times.dropped_frame_number[:10])
            more = "" if len(times.dropped_frame_number) <= 10 else ", ..."
            warnings.append(
                f"{camera_id}: {len(times.dropped_frame_number)} frames dropped (frame numbers {listed}{more})"
            )
        if times.untimed:
            warnings.append(f"{camera_id}: {times.untimed} frames cannot be placed on an exposure and are untimed")
    block = {
        "events_file": EVENTS_FILE,
        "time_base": "daq",
        "plane_spacing_um": info.plane_spacing_um,
        "dwell_time_ms": info.dwell_time_ms,
        "stage_speed_um_s": info.stage_speed_um_s,
        "scan_axis": info.scan_axis,
        "scan_direction": info.scan_direction,
        "ttl_source": ttl_source,
        "di_ttl_count": None if recording.ttl_s is None else len(recording.ttl_s),
        "sync": info.sync,
        "output_frame": info.output_frame,
        "cameras": cameras,
    }
    summary = {
        "rate_hz": recording.rate_hz,
        "samples": recording.samples,
        "motion_sample": recording.motion_sample,
        "ttl_count": len(ttl),
        "virtual_ttl_count": len(recording.virtual_ttl_s),
        "cameras": per_camera,
        "readback": recording.readback,
        "violations": recording.violations,
        "warnings": recording.warnings,
    }
    return FreeRunOutputs(block=block, events=events, summary=summary, warnings=warnings, errors=errors)


def write_events(target: Path | S3Path, events: Mapping[str, np.ndarray]) -> None:
    """Write ``events`` as an uncompressed ``numpy.savez`` archive at ``target``."""
    buffer = io.BytesIO()
    # Keys name the arrays; numpy's stubs would also match them against savez's own keywords.
    savez = cast("Callable[..., None]", np.savez)
    savez(buffer, **events)
    if isinstance(target, Path):
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(buffer.getvalue())


__all__ = [
    "EVENTS_FILE",
    "FreeRunOutputs",
    "FreeRunPassInfo",
    "free_run_outputs",
    "held_gate_signals",
    "rest_signals",
    "write_events",
]
