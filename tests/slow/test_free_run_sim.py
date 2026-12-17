from pathlib import Path

import numpy as np
import pytest

from vxl.simulation import generate_free_run_pass, load_ground_truth, realistic_free_run_spec, validate_free_run_pass


@pytest.mark.slow
def test_generate_free_run_pass_realistic_scenario_is_valid_and_complete(tmp_path: Path):
    spec = realistic_free_run_spec()
    sim = generate_free_run_pass(spec, tmp_path / "pass", seed=20261217)

    assert validate_free_run_pass(tmp_path / "pass") == []
    events = sim.events
    intervals = np.diff(events["ttl_s"])
    assert events["ttl_s"].size == spec.stage.n_planes + 1
    assert intervals.min() < spec.cameras[0].frame_period_s, "surges must bunch TTLs inside one frame"
    assert intervals.max() > 1.25 * spec.stage.dwell_time_s, "stalls must stretch plane intervals"
    camera_1 = sim.scan["free_run"]["cameras"]["camera_1"]
    assert (camera_1["frames_dropped"], camera_1["frames_untimed"]) == (3, 1)
    assert sim.s1["camera_2"].shape[1:] == (128, 256)

    truth = load_ground_truth(tmp_path / "pass")
    assert truth.cameras["camera_1"].stage_plane_mean.shape == (spec.stage.n_planes, 128, 256)
    assert truth.beads.centre_um.shape == (spec.sample.n_beads, 3)
    assert sim.s1["camera_1"].max() > truth.cameras["camera_1"].baseline + 300, "beads must be visible"
