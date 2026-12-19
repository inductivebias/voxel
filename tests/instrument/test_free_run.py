"""Free-run DAQ signals and the files a free-run pass writes."""

from pathlib import Path

import numpy as np
import pytest

from vxl.devices.camera import FrameNumbers
from vxl.devices.daq.clocked import Signals
from vxl.devices.daq.recording import FreeRunRecording
from vxl.instrument.free_run import (
    FreeRunPassInfo,
    free_run_outputs,
    frozen_sweeps,
    held_gate_signals,
    rest_signals,
    write_events,
)

SIGNALS = Signals.model_validate(
    {
        "sample_rate": "10 kHz",
        "duration": "10 ms",
        "rest_time": "5 ms",
        "waveforms": {
            "camera_1": {"type": "pulse", "voltage": {"min": 0, "max": 5}, "window": {"min": 0, "max": 0.5}},
            "camera_2": {"type": "pulse", "voltage": {"min": 0, "max": 5}, "window": {"min": 0.1, "max": 0.6}},
            "laser_488": {"type": "pulse", "voltage": {"min": 0, "max": 4}, "window": {"min": 0.2, "max": 0.8}},
        },
    }
)
INFO = FreeRunPassInfo(
    plane_spacing_um=2.0,
    dwell_time_ms=3.0,
    stage_speed_um_s=666.7,
    scan_axis="x",
    scan_direction=1,
    ttl_source="di",
    sync="independent",
    output_frame="stage",
)
CALIBRATION = {"delta_s": 0.0, "line_time_s": 1e-5, "readout_order": "top_down", "source": "nominal"}


def test_held_gate_signals_hold_gates_high_keep_followers_and_rest_the_rest():
    held = held_gate_signals(SIGNALS, gates={"laser_488"}, keep={"camera_2"})

    arrays = held.arrays()
    assert np.all(arrays["laser_488"] == 4.0), "the gate is high on every sample, including the rest sample"
    assert np.all(arrays["camera_1"] == 0.0), "a free-running camera's trigger stays at rest"
    assert np.array_equal(arrays["camera_2"], SIGNALS.arrays()["camera_2"]), "a follower keeps its trigger"
    timing = (held.sample_rate, held.duration, held.rest_time)
    assert timing == (SIGNALS.sample_rate, SIGNALS.duration, SIGNALS.rest_time)


def test_frozen_sweeps_names_ports_that_would_stop_moving():
    galvo = {"type": "sine", "voltage": {"min": -1, "max": 1}, "window": {"min": 0, "max": 1}, "cycles": 2}
    still = {"type": "pulse", "voltage": {"min": 0, "max": 2}, "window": {"min": 0, "max": 1}, "rest_voltage": 2}
    signals = Signals.model_validate(
        {
            **SIGNALS.model_dump(mode="json"),
            "waveforms": {**SIGNALS.model_dump(mode="json")["waveforms"], "galvo": galvo, "lens": still},
        }
    )

    assert frozen_sweeps(signals, gates={"laser_488"}, cameras={"camera_1", "camera_2"}) == ["galvo"]
    assert frozen_sweeps(SIGNALS, gates={"laser_488"}, cameras={"camera_1", "camera_2"}) == []


def test_rest_signals_hold_every_line_at_its_rest_level():
    arrays = rest_signals(held_gate_signals(SIGNALS, gates={"laser_488"})).arrays()

    assert arrays["laser_488"].tolist() == pytest.approx([4.0] * len(arrays["laser_488"])), (
        "the held gate's rest is its high level, so resting the held signals would keep it high"
    )
    assert all(np.all(array == 0.0) for array in rest_signals(SIGNALS).arrays().values())


def _recording(**overrides: object) -> FreeRunRecording:
    values: dict[str, object] = {
        "rate_hz": 1000.0,
        "samples": 100,
        "motion_sample": 10,
        "exposure_s": {"camera_1": [0.010, 0.012, 0.014, 0.016, 0.018, 0.020]},
        "edge_counts": {"camera_1": 6},
        "ttl_s": [0.011, 0.015, 0.019],
        "virtual_ttl_s": [0.010, 0.014, 0.018],
        "encoder_t_s": [0.0, 0.011, 0.012],
        "encoder_position": [100.0, 100.5, 101.0],
        "readback": {"sample_rate_hz": 1000.0},
    }
    return FreeRunRecording.model_validate(values | overrides)


def _outputs(recording: FreeRunRecording, numbers: list[int], *, info: FreeRunPassInfo = INFO, source: str = "camera"):
    return free_run_outputs(
        recording,
        {"camera_1": FrameNumbers(numbers=numbers, source=source)},  # pyright: ignore[reportArgumentType]
        info=info,
        channels={"camera_1": "gfp"},
        exposure_s={"camera_1": 0.001},
        calibration={"camera_1": CALIBRATION},
    )


def test_free_run_outputs_follow_the_contract():
    outputs = _outputs(_recording(), [1, 2, 4, 5])

    assert outputs.block == {
        "events_file": "scan_events.npz",
        "time_base": "daq",
        "plane_spacing_um": 2.0,
        "dwell_time_ms": 3.0,
        "stage_speed_um_s": 666.7,
        "scan_axis": "x",
        "scan_direction": 1,
        "ttl_source": "di",
        "di_ttl_count": 3,
        "sync": "independent",
        "output_frame": "stage",
        "cameras": {
            "camera_1": {
                "channel": "gfp",
                "frames_delivered": 4,
                "frames_dropped": 1,
                "frames_untimed": 0,
                "exposure_time_ms": 1.0,
                "calibration": CALIBRATION,
            }
        },
    }
    events = outputs.events
    assert set(events) == {
        "ttl_s",
        "virtual_ttl_s",
        "di_ttl_s",
        "encoder_t_s",
        "encoder_um",
        "camera_1/frame_start_s",
        "camera_1/frame_end_s",
        "camera_1/frame_number",
        "camera_1/dropped_frame_number",
    }
    assert events["ttl_s"].tolist() == [0.011, 0.015, 0.019], "a DI TTL source writes the DI TTLs"
    assert events["virtual_ttl_s"].tolist() == [0.010, 0.014, 0.018]
    assert events["camera_1/frame_start_s"].tolist() == pytest.approx([0.010, 0.012, 0.016, 0.018])
    assert events["camera_1/frame_end_s"].tolist() == pytest.approx([0.011, 0.013, 0.017, 0.019])
    assert events["camera_1/frame_number"].tolist() == [1, 2, 4, 5]
    assert events["camera_1/dropped_frame_number"].tolist() == [3]
    assert all(array.dtype == np.float64 for key, array in events.items() if key.endswith("_s"))
    assert outputs.summary["cameras"]["camera_1"]["drops"] == [{"frame_number": 3, "time_s": pytest.approx(0.014)}]
    assert outputs.summary["cameras"]["camera_1"]["undelivered_after_last"] == 1
    assert outputs.errors == []
    assert any("1 frames dropped (frame numbers 3)" in warning for warning in outputs.warnings)


def test_free_run_outputs_virtual_source_writes_virtual_ttls_and_reports_unnumbered_frames():
    info = FreeRunPassInfo(**{**INFO.__dict__, "ttl_source": "virtual"})

    outputs = _outputs(_recording(ttl_s=None), [1, 2, 3], info=info, source="delivery")

    assert outputs.events["ttl_s"].tolist() == [0.010, 0.014, 0.018]
    assert any("drops cannot be detected" in warning for warning in outputs.warnings)


def test_free_run_outputs_carry_recorder_errors_and_missing_di_ttls():
    recording = _recording(ttl_s=None, violations=["the encoder crossed 2 of the 3 plane boundaries"])

    outputs = _outputs(recording, [1, 2])

    assert "the encoder crossed 2 of the 3 plane boundaries" in outputs.errors
    assert any("returned no DI TTLs" in error for error in outputs.errors)


@pytest.mark.parametrize("di_ttl_s", [[], [0.011, 0.013, 0.015, 0.019]], ids=["unplugged", "glitch"])
def test_free_run_outputs_di_count_mismatch_falls_back_to_virtual_ttls(di_ttl_s: list[float]):
    outputs = _outputs(_recording(ttl_s=di_ttl_s), [1, 2, 4, 5])

    assert outputs.events["ttl_s"].tolist() == [0.010, 0.014, 0.018], "planes use the encoder-derived TTLs"
    assert outputs.events["di_ttl_s"].tolist() == di_ttl_s, "the DI times are kept as evidence"
    assert outputs.block["ttl_source"] == "virtual"
    assert outputs.block["di_ttl_count"] == len(di_ttl_s)
    assert any("planes use the encoder-derived TTLs" in warning for warning in outputs.warnings)
    assert not outputs.errors


def test_free_run_outputs_matching_di_count_uses_di_ttls():
    outputs = _outputs(_recording(), [1, 2, 4, 5])

    assert outputs.events["ttl_s"].tolist() == [0.011, 0.015, 0.019]
    assert outputs.block["ttl_source"] == "di"


def test_write_events_round_trips_slash_keys(tmp_path: Path):
    events = _outputs(_recording(), [1, 2, 4, 5]).events

    write_events(tmp_path / "volume" / "scan_events.npz", events)

    with np.load(tmp_path / "volume" / "scan_events.npz") as loaded:
        assert set(loaded.files) == set(events)
        for key, array in events.items():
            assert np.array_equal(loaded[key], array), key
