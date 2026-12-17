import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vxl.simulation import generate_free_run_pass, small_free_run_spec, validate_free_run_pass

type Mutation = Callable[[Path], None]


@pytest.fixture(scope="module")
def generated_pass(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("free_run") / "pass"
    generate_free_run_pass(small_free_run_spec(), path, seed=31)
    return path


def _edit_scan(edit: Callable[[dict[str, Any]], None]) -> Mutation:
    def mutate(path: Path) -> None:
        scan = json.loads((path / "scan.json").read_text())
        edit(scan)
        (path / "scan.json").write_text(json.dumps(scan))

    return mutate


def _edit_events(edit: Callable[[dict[str, np.ndarray]], None]) -> Mutation:
    def mutate(path: Path) -> None:
        with np.load(path / "scan_events.npz") as data:
            events = {key: data[key] for key in data.files}
        edit(events)
        np.savez(path / "scan_events.npz", **events)  # pyright: ignore[reportArgumentType]

    return mutate


def _camera(scan: dict[str, Any], camera_id: str = "camera_1") -> dict[str, Any]:
    return scan["free_run"]["cameras"][camera_id]


def _swap_ttls(events: dict[str, np.ndarray]) -> None:
    events["ttl_s"][[3, 4]] = events["ttl_s"][[4, 3]]


def _shift_one_ttl(events: dict[str, np.ndarray]) -> None:
    events["ttl_s"] = events["ttl_s"].copy()
    events["ttl_s"][5] += 1e-5


def _drop_a_ttl(events: dict[str, np.ndarray]) -> None:
    events["ttl_s"] = np.delete(events["ttl_s"], 6)
    events["virtual_ttl_s"] = np.delete(events["virtual_ttl_s"], 6)


def _reverse_encoder(events: dict[str, np.ndarray]) -> None:
    events["encoder_um"][100] -= 1.0


def _start_without_end(events: dict[str, np.ndarray]) -> None:
    events["camera_2/frame_start_s"][4] = np.nan


def _deliver_a_dropped_frame(events: dict[str, np.ndarray]) -> None:
    events["camera_1/dropped_frame_number"] = events["camera_1/frame_number"][[3]]


def _forget_dropped_frames(events: dict[str, np.ndarray]) -> None:
    events["camera_1/dropped_frame_number"] = np.array([], dtype=np.int64)


def _tie_frames_to_the_wrong_edge(events: dict[str, np.ndarray]) -> None:
    period = float(np.median(np.diff(events["camera_2/frame_start_s"])))
    events["camera_2/frame_start_s"][10:] += period
    events["camera_2/frame_end_s"][10:] += period


def _add_unknown_camera(events: dict[str, np.ndarray]) -> None:
    events["camera_9/frame_start_s"] = np.zeros(3)


def _shrink_s1(path: Path) -> None:
    array_meta = path / "ch_a.ome.zarr" / "0" / "zarr.json"
    meta = json.loads(array_meta.read_text())
    meta["shape"][1] -= 5
    array_meta.write_text(json.dumps(meta))


def _forget_dropped_frames_everywhere(path: Path) -> None:
    _edit_events(_forget_dropped_frames)(path)
    _edit_scan(lambda s: _camera(s).update(frames_dropped=0))(path)


def _no_events_file(path: Path) -> None:
    (path / "scan_events.npz").unlink()


def _no_scan_json(path: Path) -> None:
    (path / "scan.json").unlink()


def _no_s1(path: Path) -> None:
    shutil.rmtree(path / "ch_a.ome.zarr")


MALFORMATIONS: dict[str, tuple[Mutation, str]] = {
    "no scan.json": (_no_scan_json, "scan.json: missing"),
    "triggered mode": (_edit_scan(lambda s: s.update(mode="triggered")), "mode is 'triggered'"),
    "missing ttl_source": (_edit_scan(lambda s: s["free_run"].pop("ttl_source")), "free_run.ttl_source: missing"),
    "unknown readout order": (
        _edit_scan(lambda s: _camera(s)["calibration"].update(readout_order="sideways")),
        "readout_order: 'sideways'",
    ),
    "speed not spacing / dwell": (
        _edit_scan(lambda s: s["free_run"].update(stage_speed_um_s=900.0)),
        "stage_speed_um_s: 900.0 differs",
    ),
    "delivered count off": (
        _edit_scan(lambda s: _camera(s).update(frames_delivered=_camera(s)["frames_delivered"] + 1)),
        "scan.json counts",
    ),
    "untimed count off": (_edit_scan(lambda s: _camera(s).update(frames_untimed=0)), "untimed (NaN) frames"),
    "shared channel": (_edit_scan(lambda s: _camera(s, "camera_2").update(channel="ch_a")), "share channel"),
    "no events file": (_no_events_file, "scan_events.npz is missing"),
    "ttls out of order": (_edit_events(_swap_ttls), "'ttl_s' is not strictly increasing"),
    "ttl differs from virtual": (_edit_events(_shift_one_ttl), "differs from 'virtual_ttl_s'"),
    "missing ttl": (_edit_events(_drop_a_ttl), "encoder travel between TTLs 5 and 6"),
    "encoder reversal": (_edit_events(_reverse_encoder), "against scan_direction"),
    "start without end": (_edit_events(_start_without_end), "start time without an end"),
    "frame both delivered and dropped": (_edit_events(_deliver_a_dropped_frame), "both delivered and dropped"),
    "frame number gap": (_forget_dropped_frames_everywhere, "neither delivered nor dropped"),
    "frame tied to wrong edge": (_edit_events(_tie_frames_to_the_wrong_edge), "inconsistent with the"),
    "unknown camera in events": (_edit_events(_add_unknown_camera), "'camera_9', which scan.json does not list"),
    "missing S1": (_no_s1, "S1: ch_a.ome.zarr for camera 'camera_1' is missing"),
    "S1 shallower than delivered": (_shrink_s1, "fewer than the"),
}


def test_validate_free_run_pass_generated_pass_has_no_problems(generated_pass: Path):
    assert validate_free_run_pass(generated_pass) == []


@pytest.mark.parametrize("name", list(MALFORMATIONS))
def test_validate_free_run_pass_malformed_pass_reports_the_problem(name: str, generated_pass: Path, tmp_path: Path):
    mutate, expected = MALFORMATIONS[name]
    path = tmp_path / "pass"
    shutil.copytree(generated_pass, path)
    mutate(path)

    problems = validate_free_run_pass(path)

    assert any(expected in problem for problem in problems), problems


def test_validate_free_run_pass_accepts_stop_overshoot_settling_back(generated_pass: Path, tmp_path: Path):
    path = tmp_path / "pass"
    shutil.copytree(generated_pass, path)

    def settle_back(events: dict[str, np.ndarray]) -> None:
        events["encoder_um"][-1] -= 0.05  # two 25 nm counts after the last TTL

    _edit_events(settle_back)(path)

    assert validate_free_run_pass(path) == []
