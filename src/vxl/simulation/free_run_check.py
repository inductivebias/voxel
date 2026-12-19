"""Check a free-run pass directory against the on-disk contract.

A pass holds ``scan.json`` (``mode: free_run`` and a ``free_run`` block), the events file it names
(``scan_events.npz``) and one S1 OME-Zarr per camera channel. :func:`validate_free_run_pass` reports
every problem it finds rather than stopping at the first, so one run describes a broken pass.
"""

import json
import math
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from ome_zarr_writer.dataset import OmeZarrDataset

_ENUMS: dict[str, tuple[Any, ...]] = {
    "time_base": ("daq",),
    "scan_axis": ("x", "y", "z"),
    "scan_direction": (1, -1),
    "ttl_source": ("di", "virtual"),
    "sync": ("independent", "camera_1_leads"),
    "output_frame": ("stage", "camera"),
}
_POSITIVE = ("plane_spacing_um", "dwell_time_ms", "stage_speed_um_s")
_CAMERA_COUNTS = ("frames_delivered", "frames_dropped", "frames_untimed")
_READOUT_ORDERS = ("top_down", "bottom_up", "center_out")
_CALIBRATION_SOURCES = ("nominal", "measured")
# Steps against scan_direction up to this fraction of a plane are dither or stop overshoot, not a reversal.
_REVERSAL_TOLERANCE = 0.25
_STAGE_KEYS = ("ttl_s", "virtual_ttl_s", "encoder_t_s", "encoder_um")
# Optional: the DI line's own TTL times, kept when the planes fall back to the encoder-derived TTLs.
_OPTIONAL_STAGE_KEYS = ("di_ttl_s",)
_CAMERA_KEYS = ("frame_start_s", "frame_end_s", "frame_number", "dropped_frame_number")
# Speed is spacing / dwell; the executed speed may differ by the stage's native-step rounding.
_SPEED_TOLERANCE = 0.01
# Encoder travel between consecutive TTLs may differ from the spacing by sampling and DI delay.
_TTL_SPACING_TOLERANCE = 0.25
# Consecutive timed frames must sit this close to (frame-number difference x median period).
_FRAME_ALIGNMENT_TOLERANCE = 0.5


def validate_free_run_pass(path: Path) -> list[str]:
    """Problems with the free-run pass in ``path``; an empty list means it matches the contract."""
    path = Path(path)
    problems: list[str] = []
    free_run = _read_free_run(path, problems)
    if free_run is None:
        return problems
    cameras = _check_free_run_block(free_run, problems)
    events = _read_events(path / str(free_run.get("events_file", "")), problems)
    if events is None:
        return problems
    _check_stage_events(events, free_run, problems)
    known_prefixes = set(cameras)
    for key in events:
        prefix, _, name = key.rpartition("/")
        if prefix and prefix not in known_prefixes:
            problems.append(f"events: {key!r} belongs to camera {prefix!r}, which scan.json does not list")
        elif not prefix and name not in (*_STAGE_KEYS, *_OPTIONAL_STAGE_KEYS):
            problems.append(f"events: unexpected key {key!r}")
    channels: dict[str, str] = {}
    for camera_id, camera in cameras.items():
        _check_camera_events(camera_id, camera, events, problems)
        channel = camera.get("channel")
        if isinstance(channel, str):
            if channel in channels:
                problems.append(f"cameras {channels[channel]!r} and {camera_id!r} share channel {channel!r}")
            channels[channel] = camera_id
            _check_s1(path, camera_id, channel, camera.get("frames_delivered"), problems)
    return problems


def _read_free_run(path: Path, problems: list[str]) -> Mapping[str, Any] | None:
    scan_path = path / "scan.json"
    try:
        scan = json.loads(scan_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        problems.append(f"scan.json: missing from {path}")
        return None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        problems.append(f"scan.json: not valid JSON ({error})")
        return None
    if not isinstance(scan, dict):
        problems.append("scan.json: top level must be an object")
        return None
    if scan.get("mode") != "free_run":
        problems.append(f"scan.json: mode is {scan.get('mode')!r}, expected 'free_run'")
    free_run = scan.get("free_run")
    if not isinstance(free_run, dict):
        problems.append("scan.json: missing the free_run block")
        return None
    return free_run


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _check_free_run_block(free_run: Mapping[str, Any], problems: list[str]) -> dict[str, Mapping[str, Any]]:
    if not isinstance(free_run.get("events_file"), str):
        problems.append("free_run.events_file: missing or not a string")
    for key, allowed in _ENUMS.items():
        if key not in free_run:
            problems.append(f"free_run.{key}: missing")
        elif free_run[key] not in allowed:
            problems.append(f"free_run.{key}: {free_run[key]!r} is not one of {allowed}")
    for key in _POSITIVE:
        if not _is_number(free_run.get(key)) or free_run[key] <= 0:
            problems.append(f"free_run.{key}: missing or not a positive number")
    if all(_is_number(free_run.get(k)) and free_run[k] > 0 for k in _POSITIVE):
        expected = free_run["plane_spacing_um"] / (free_run["dwell_time_ms"] * 1e-3)
        if abs(free_run["stage_speed_um_s"] - expected) > _SPEED_TOLERANCE * expected:
            problems.append(
                f"free_run.stage_speed_um_s: {free_run['stage_speed_um_s']} differs from "
                f"spacing / dwell = {expected:.6g}"
            )
    cameras = free_run.get("cameras")
    if not isinstance(cameras, dict) or not cameras:
        problems.append("free_run.cameras: missing or empty")
        return {}
    valid: dict[str, Mapping[str, Any]] = {}
    for camera_id, camera in cameras.items():
        if not isinstance(camera, dict):
            problems.append(f"free_run.cameras.{camera_id}: not an object")
            continue
        _check_camera_block(f"free_run.cameras.{camera_id}", camera, problems)
        valid[camera_id] = camera
    return valid


def _check_camera_block(where: str, camera: Mapping[str, Any], problems: list[str]) -> None:
    if not isinstance(camera.get("channel"), str) or not camera["channel"]:
        problems.append(f"{where}.channel: missing or not a string")
    for key in _CAMERA_COUNTS:
        value = camera.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            problems.append(f"{where}.{key}: missing or not a non-negative integer")
    if not _is_number(camera.get("exposure_time_ms")) or camera["exposure_time_ms"] <= 0:
        problems.append(f"{where}.exposure_time_ms: missing or not a positive number")
    calibration = camera.get("calibration")
    if not isinstance(calibration, dict):
        problems.append(f"{where}.calibration: missing")
        return
    if not _is_number(calibration.get("delta_s")):
        problems.append(f"{where}.calibration.delta_s: missing or not a number")
    if not _is_number(calibration.get("line_time_s")) or calibration["line_time_s"] < 0:
        problems.append(f"{where}.calibration.line_time_s: missing or negative")
    if calibration.get("readout_order") not in _READOUT_ORDERS:
        problems.append(
            f"{where}.calibration.readout_order: {calibration.get('readout_order')!r} is not one of {_READOUT_ORDERS}"
        )
    if calibration.get("source") not in _CALIBRATION_SOURCES:
        problems.append(
            f"{where}.calibration.source: {calibration.get('source')!r} is not one of {_CALIBRATION_SOURCES}"
        )


def _read_events(path: Path, problems: list[str]) -> dict[str, np.ndarray] | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    except FileNotFoundError:
        problems.append(f"events: {path.name or 'events file'} is missing")
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        problems.append(f"events: cannot read {path.name} ({error})")
    return None


def _vector(
    events: Mapping[str, np.ndarray], key: str, problems: list[str], *, integer: bool = False
) -> np.ndarray | None:
    """The 1-D array at ``key``, or None (with a problem) if it is missing or the wrong kind."""
    if key not in events:
        problems.append(f"events: {key!r} is missing")
        return None
    array = events[key]
    if array.ndim != 1:
        problems.append(f"events: {key!r} has shape {array.shape}, expected 1-D")
        return None
    if integer:
        if np.issubdtype(array.dtype, np.integer):
            return array.astype(np.int64)
        if np.issubdtype(array.dtype, np.floating) and np.isfinite(array).all() and (array == np.round(array)).all():
            return array.astype(np.int64)
        problems.append(f"events: {key!r} must hold whole frame numbers")
        return None
    if not np.issubdtype(array.dtype, np.floating):
        problems.append(f"events: {key!r} has dtype {array.dtype}, expected float64 seconds or micrometres")
        return None
    return array.astype(np.float64)


def _strictly_increasing(name: str, values: np.ndarray, problems: list[str]) -> bool:
    if not np.isfinite(values).all():
        problems.append(f"events: {name!r} has non-finite values")
        return False
    if values.size > 1 and (np.diff(values) <= 0).any():
        problems.append(
            f"events: {name!r} is not strictly increasing (first at index {int(np.argmax(np.diff(values) <= 0))})"
        )
        return False
    return True


def _check_stage_events(events: Mapping[str, np.ndarray], free_run: Mapping[str, Any], problems: list[str]) -> None:
    ttl = _vector(events, "ttl_s", problems)
    virtual = _vector(events, "virtual_ttl_s", problems)
    enc_t = _vector(events, "encoder_t_s", problems)
    enc_um = _vector(events, "encoder_um", problems)
    ttl_ok = ttl is not None and _strictly_increasing("ttl_s", ttl, problems)
    if ttl is not None and ttl.size < 2:
        problems.append(f"events: 'ttl_s' has {ttl.size} TTLs; a pass needs at least 2 to bound one plane")
        ttl_ok = False
    if virtual is not None:
        _strictly_increasing("virtual_ttl_s", virtual, problems)
        if ttl is not None and free_run.get("ttl_source") == "virtual" and not np.array_equal(ttl, virtual):
            problems.append("events: ttl_source is 'virtual' but 'ttl_s' differs from 'virtual_ttl_s'")
    if enc_t is None or enc_um is None:
        return
    if enc_t.shape != enc_um.shape:
        problems.append(f"events: encoder_t_s {enc_t.shape} and encoder_um {enc_um.shape} differ in length")
        return
    if not _strictly_increasing("encoder_t_s", enc_t, problems) or enc_t.size == 0:
        return
    if not np.isfinite(enc_um).all():
        problems.append("events: 'encoder_um' has non-finite values")
        return
    direction = free_run.get("scan_direction")
    spacing = free_run.get("plane_spacing_um")
    if direction in {1, -1} and enc_um.size > 1 and isinstance(spacing, int | float) and _is_number(spacing):
        # Dither at rest and overshoot at the stop step back by a few counts; only a real reversal is a problem.
        along = direction * enc_um
        reversal = float(np.max(np.maximum.accumulate(along) - along))
        if reversal > _REVERSAL_TOLERANCE * spacing:
            problems.append(
                f"events: 'encoder_um' moves {reversal:g} um against scan_direction, more than "
                f"{_REVERSAL_TOLERANCE:g} of a plane (the stage reversed)"
            )
    if not ttl_ok or ttl is None:
        return
    if ttl[0] < enc_t[0] or ttl[-1] > enc_t[-1]:
        problems.append("events: the encoder trace does not cover the TTL range")
        return
    if isinstance(spacing, int | float) and _is_number(spacing) and direction in {1, -1}:
        travel = direction * np.diff(np.interp(ttl, enc_t, enc_um))
        bad = np.abs(travel - spacing) > _TTL_SPACING_TOLERANCE * spacing
        if bad.any():
            first = int(np.argmax(bad))
            problems.append(
                f"events: encoder travel between TTLs {first} and {first + 1} is {travel[first]:.4g} um, "
                f"expected the plane spacing {spacing} um ({int(bad.sum())} intervals off)"
            )


def _check_camera_events(
    camera_id: str, camera: Mapping[str, Any], events: Mapping[str, np.ndarray], problems: list[str]
) -> None:
    start = _vector(events, f"{camera_id}/frame_start_s", problems)
    end = _vector(events, f"{camera_id}/frame_end_s", problems)
    number = _vector(events, f"{camera_id}/frame_number", problems, integer=True)
    dropped = _vector(events, f"{camera_id}/dropped_frame_number", problems, integer=True)
    delivered = camera.get("frames_delivered")
    for name, array, expected in (
        ("frame_start_s", start, delivered),
        ("frame_end_s", end, delivered),
        ("frame_number", number, delivered),
        ("dropped_frame_number", dropped, camera.get("frames_dropped")),
    ):
        if array is not None and isinstance(expected, int) and array.size != expected:
            problems.append(f"events: '{camera_id}/{name}' has {array.size} entries, scan.json counts {expected}")
            return
    if start is None or end is None or number is None or dropped is None:
        return
    _check_frame_numbers(camera_id, number, dropped, problems)
    _check_frame_times(camera_id, camera, start, end, number, problems)


def _check_frame_numbers(camera_id: str, number: np.ndarray, dropped: np.ndarray, problems: list[str]) -> None:
    where = f"events: '{camera_id}'"
    if number.size > 1 and (np.diff(number) <= 0).any():
        problems.append(f"{where} frame numbers are not strictly increasing")
        return
    if dropped.size > 1 and (np.diff(dropped) <= 0).any():
        problems.append(f"{where} dropped frame numbers are not strictly increasing")
        return
    if (both := np.intersect1d(number, dropped)).size:
        problems.append(f"{where} frames {both[:5].tolist()} are listed both delivered and dropped")
        return
    every = np.union1d(number, dropped)
    if every.size and every[-1] - every[0] + 1 != every.size:
        missing = np.setdiff1d(np.arange(every[0], every[-1] + 1), every)
        problems.append(f"{where} frame numbers {missing[:5].tolist()} are neither delivered nor dropped")


def _check_frame_times(
    camera_id: str,
    camera: Mapping[str, Any],
    start: np.ndarray,
    end: np.ndarray,
    number: np.ndarray,
    problems: list[str],
) -> None:
    where = f"events: '{camera_id}'"
    untimed = np.isnan(start)
    if not np.array_equal(untimed, np.isnan(end)):
        problems.append(f"{where} frames have a start time without an end time or the reverse")
        return
    if np.isinf(start).any() or np.isinf(end).any():
        problems.append(f"{where} frame times include infinities")
        return
    if (expected := camera.get("frames_untimed")) is not None and int(untimed.sum()) != expected:
        problems.append(f"{where} has {int(untimed.sum())} untimed (NaN) frames, scan.json counts {expected}")
    timed_start, timed_end, timed_number = start[~untimed], end[~untimed], number[~untimed]
    if (timed_start < 0).any():
        problems.append(f"{where} frame starts precede the recorder start (t < 0)")
    if (timed_end < timed_start).any():
        problems.append(f"{where} frames end before they start")
    if timed_start.size > 1 and (np.diff(timed_start) <= 0).any():
        problems.append(f"{where} timed frame starts are not strictly increasing")
        return
    if timed_start.size < 3:
        return
    # Each step in time must match its step in frame number; a frame tied to the wrong Expose Out
    # edge shows up as a time step one period too long or too short for its number step.
    per_frame = np.diff(timed_start) / np.diff(timed_number)
    period = float(np.median(per_frame))
    off = np.abs(np.diff(timed_start) - np.diff(timed_number) * period) > _FRAME_ALIGNMENT_TOLERANCE * period
    if off.any():
        first = int(np.argmax(off))
        problems.append(
            f"{where} frame {int(timed_number[first + 1])} is {np.diff(timed_start)[first] * 1e3:.4g} ms after frame "
            f"{int(timed_number[first])}, inconsistent with the {period * 1e3:.4g} ms period"
        )


def _check_s1(path: Path, camera_id: str, channel: str, delivered: object, problems: list[str]) -> None:
    target = path / f"{channel}.ome.zarr"
    if not (target / "zarr.json").is_file():
        problems.append(f"S1: {target.name} for camera {camera_id!r} is missing")
        return
    try:
        depth = OmeZarrDataset.read_metadata(target).volume_shape.z
    except Exception as error:
        problems.append(f"S1: cannot read {target.name} metadata ({error})")
        return
    # A live writer is sized to the planned frame bound, so the dataset may be deeper than the
    # delivered count, never shallower.
    if isinstance(delivered, int) and depth < delivered:
        problems.append(f"S1: {target.name} holds {depth} frames, fewer than the {delivered} delivered")
