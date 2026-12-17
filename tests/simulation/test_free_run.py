from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ome_zarr_writer.array.ts import TSArrayReader

from vxl.simulation import (
    CameraSpec,
    FreeRunSimSpec,
    Ripple,
    SampleSpec,
    SpeedEvent,
    StageSpec,
    generate_free_run_pass,
    load_ground_truth,
    row_readout_index,
    simulate_free_run_pass,
    small_free_run_spec,
)


def _aligned_spec(sheet_angle_deg: float) -> FreeRunSimSpec:
    """Constant speed, one exposure filling each plane interval exactly, no row delays."""
    stage = StageSpec(
        plane_spacing_um=2.0,
        dwell_time_s=0.004,
        n_planes=16,
        encoder_edge_um=0.025,
        window_start_um=500.0,
        lead_s=0.002,
        tail_s=0.0,
    )
    camera = CameraSpec(
        camera_id="camera_1", channel="ch_a", rows=16, cols=20, exposure_s=0.004, frame_period_s=0.004, start_s=0.002
    )
    return FreeRunSimSpec(
        stage=stage,
        cameras=(camera,),
        sample=SampleSpec(n_beads=3, sigma_um=(1.5, 2.0), min_separation_sigma=3.0),
        pixel_size_um=0.5,
        sheet_angle_deg=sheet_angle_deg,
    )


def test_row_readout_index_orders_rows_by_start_delay():
    np.testing.assert_array_equal(row_readout_index(4, "top_down"), [0, 1, 2, 3])
    np.testing.assert_array_equal(row_readout_index(4, "bottom_up"), [3, 2, 1, 0])
    np.testing.assert_array_equal(row_readout_index(4, "center_out"), [1, 0, 0, 1])
    np.testing.assert_array_equal(row_readout_index(5, "center_out"), [2, 1, 0, 1, 2])


def test_simulate_free_run_pass_same_seed_reproduces_pass_and_new_seed_changes_it():
    spec = replace(small_free_run_spec(), noise=True)
    first = simulate_free_run_pass(spec, seed=11)
    again = simulate_free_run_pass(spec, seed=11)
    other = simulate_free_run_pass(spec, seed=12)

    assert first.scan == again.scan
    assert first.events.keys() == again.events.keys()
    for key, value in first.events.items():
        np.testing.assert_array_equal(value, again.events[key], err_msg=key)
    for camera_id, frames in first.s1.items():
        np.testing.assert_array_equal(frames, again.s1[camera_id], err_msg=camera_id)
    np.testing.assert_array_equal(first.truth.beads.centre_um, again.truth.beads.centre_um)

    assert not np.array_equal(first.truth.beads.centre_um, other.truth.beads.centre_um)
    assert not np.array_equal(first.events["ttl_s"], other.events["ttl_s"]), "ripple phase comes from the seed"


@pytest.mark.parametrize("sheet_angle_deg", [90.0, 45.0])
def test_simulate_free_run_pass_aligned_constant_speed_frames_equal_plane_mean_truth(sheet_angle_deg: float):
    sim = simulate_free_run_pass(_aligned_spec(sheet_angle_deg), seed=3)
    truth = sim.truth
    camera = truth.cameras["camera_1"]
    s1 = sim.s1["camera_1"]

    np.testing.assert_allclose(sim.events["ttl_s"], truth.boundary_crossing_s, atol=1e-12)
    np.testing.assert_allclose(truth.plane_boundary_um, truth.nominal_boundary_um, atol=1e-9)
    np.testing.assert_allclose(sim.events["camera_1/frame_start_s"], sim.events["ttl_s"][:-1], atol=1e-12)
    assert s1.shape == (16, 16, 20)
    expected = np.rint(camera.baseline + camera.gain * camera.camera_plane_mean.astype(np.float64))
    np.testing.assert_array_equal(s1, expected)
    assert s1.max() > camera.baseline + 0.2 * camera.gain, "the beads must be visible for this to test anything"
    if sheet_angle_deg == 90.0:
        np.testing.assert_array_equal(camera.camera_plane_centre, camera.stage_plane_centre)
        np.testing.assert_array_equal(camera.camera_plane_mean, camera.stage_plane_mean)


@pytest.mark.parametrize("order", ["top_down", "bottom_up", "center_out"])
def test_simulate_free_run_pass_rolling_shutter_row_matches_global_shutter_delayed_by_its_line_time(order: str):
    spec = small_free_run_spec()
    line_time = 20e-6
    row = 5
    rolling = replace(spec.cameras[0], frame_jitter_s=0.0, line_time_s=line_time, readout_order=order)
    delay = line_time * int(row_readout_index(rolling.rows, rolling.readout_order)[row])
    global_shutter = replace(rolling, line_time_s=0.0, delta_s=delay)
    s1 = {}
    for camera in (rolling, global_shutter):
        sim = simulate_free_run_pass(replace(spec, cameras=(camera,), substeps=32), seed=7)
        s1[camera.line_time_s] = sim.s1[camera.camera_id]

    # The rolling camera's last frame may not finish inside the recording; compare frames both have.
    n = min(s1[line_time].shape[0], s1[0.0].shape[0])
    rolling_rows, global_rows = s1[line_time][:n, row], s1[0.0][:n, row]
    assert n > 60
    np.testing.assert_allclose(rolling_rows, global_rows, atol=1)
    assert not np.array_equal(s1[line_time][:n], s1[0.0][:n]), "other rows must see different times"


def test_simulate_free_run_pass_records_drops_and_untimed_frames():
    sim = simulate_free_run_pass(small_free_run_spec(), seed=5)
    events = sim.events
    camera = sim.scan["free_run"]["cameras"]["camera_1"]
    numbers = events["camera_1/frame_number"]

    np.testing.assert_array_equal(events["camera_1/dropped_frame_number"], [20])
    assert 20 not in numbers
    untimed = numbers[np.isnan(events["camera_1/frame_start_s"])]
    np.testing.assert_array_equal(untimed, [35])
    assert np.isnan(events["camera_1/frame_end_s"][numbers == 35]).all()
    assert camera["frames_delivered"] == numbers.size == sim.s1["camera_1"].shape[0]
    assert (camera["frames_dropped"], camera["frames_untimed"]) == (1, 1)
    assert sim.truth.cameras["camera_1"].true_dropped_frame_start_s.size == 1


def test_simulate_free_run_pass_surge_bunches_ttls_inside_one_frame_and_stall_spreads_them():
    spec = small_free_run_spec()
    sim = simulate_free_run_pass(spec, seed=5)
    intervals = np.diff(sim.events["ttl_s"])

    assert intervals.min() < spec.cameras[0].frame_period_s, "a surge must put two TTLs inside one frame"
    assert intervals.max() > 1.2 * spec.stage.dwell_time_s, "a stall must stretch a plane interval"
    assert (np.diff(sim.events["encoder_um"]) >= 0).all()


def test_simulate_free_run_pass_reversing_stage_raises():
    spec = small_free_run_spec()
    stage = replace(spec.stage, ripple=(Ripple(amplitude=1.5, frequency_hz=230.0),), events=())

    with pytest.raises(ValueError, match="reverse"):
        simulate_free_run_pass(replace(spec, stage=stage), seed=1)


def test_simulate_free_run_pass_rejects_spacing_off_encoder_edges():
    spec = small_free_run_spec()

    with pytest.raises(ValueError, match="whole number of edges"):
        simulate_free_run_pass(replace(spec, stage=replace(spec.stage, plane_spacing_um=2.01)), seed=1)


def test_simulate_free_run_pass_di_ttls_lag_virtual_ttls_by_the_delay():
    delay = 130e-6
    spec = replace(small_free_run_spec(), ttl_source="di", di_ttl_delay_s=delay)
    sim = simulate_free_run_pass(spec, seed=5)
    lag = sim.events["ttl_s"] - sim.events["virtual_ttl_s"]
    sample = 1 / spec.clock_hz

    assert sim.scan["free_run"]["ttl_source"] == "di"
    assert (np.abs(lag - delay) <= sample + 1e-12).all()


def test_simulate_free_run_pass_camera_1_leads_triggers_follower_after_each_leader_exposure():
    lag = 50e-6
    spec = small_free_run_spec()
    follower = replace(spec.cameras[1], frame_jitter_s=0.0)
    sim = simulate_free_run_pass(
        replace(spec, cameras=(spec.cameras[0], follower), sync="camera_1_leads", sync_lag_s=lag), seed=5
    )
    truth = sim.truth.cameras
    leader_all = np.sort(
        np.concatenate([truth["camera_1"].true_frame_start_s, truth["camera_1"].true_dropped_frame_start_s])
    )
    follower_all = truth["camera_2"].true_frame_start_s
    n = follower_all.size

    assert sim.scan["free_run"]["sync"] == "camera_1_leads"
    assert n >= leader_all.size - 1
    np.testing.assert_allclose(follower_all - leader_all[:n], lag, atol=1e-12)


def test_ground_truth_bead_peaks_sit_at_bead_centres():
    spec = replace(small_free_run_spec(), sample=SampleSpec(n_beads=1, sigma_um=(1.5, 1.5)))
    sim = simulate_free_run_pass(spec, seed=21)
    truth = sim.truth
    camera = truth.cameras["camera_1"]
    centre_u, centre_v, centre_w = truth.beads.centre_um[0]
    spacing = spec.stage.plane_spacing_um

    k, y, x = np.unravel_index(np.argmax(camera.stage_plane_centre), camera.stage_plane_centre.shape)
    assert abs(truth.plane_centre_um[k] - centre_u) <= spacing / 2 + 0.01
    assert abs(camera.stage_v_um[y] - centre_v) <= spec.pixel_size_um / 2 + 1e-9
    assert abs(camera.stage_w_um[x] - centre_w) <= np.diff(camera.stage_w_um)[0] / 2 + 1e-9

    k, y, x = np.unravel_index(np.argmax(camera.camera_plane_centre), camera.camera_plane_centre.shape)
    assert abs(truth.plane_centre_um[k] - truth.bead_crossing_um[0]) <= spacing + 0.01, "seen when the sheet crosses it"
    assert abs(camera.stage_w_um[x] - centre_w) <= spec.pixel_size_um


def test_generate_free_run_pass_writes_s1_and_ground_truth_that_read_back(tmp_path: Path):
    sim = generate_free_run_pass(small_free_run_spec(), tmp_path / "pass", seed=9)
    loaded = load_ground_truth(tmp_path / "pass")

    for camera in sim.spec.cameras:
        reader = TSArrayReader(tmp_path / "pass" / f"{camera.channel}.ome.zarr" / "0")
        on_disk = reader.read_3d(0, z1=reader.shape[1])
        np.testing.assert_array_equal(on_disk, sim.s1[camera.camera_id])
        for name in ("camera_plane_mean", "stage_plane_centre", "true_frame_start_s"):
            np.testing.assert_array_equal(
                getattr(loaded.cameras[camera.camera_id], name), getattr(sim.truth.cameras[camera.camera_id], name)
            )
    np.testing.assert_array_equal(loaded.beads.centre_um, sim.truth.beads.centre_um)
    np.testing.assert_array_equal(loaded.plane_centre_um, sim.truth.plane_centre_um)
    assert loaded.seed == 9
    with pytest.raises(FileExistsError):
        generate_free_run_pass(small_free_run_spec(), tmp_path / "pass", seed=9)


def test_simulate_free_run_pass_reverse_direction_counts_planes_downward():
    spec = small_free_run_spec()
    spec = replace(spec, stage=replace(spec.stage, scan_direction=-1, events=(SpeedEvent(0.02, 0.002, 0.1),)))
    sim = simulate_free_run_pass(spec, seed=4)
    travel = np.diff(np.interp(sim.events["ttl_s"], sim.events["encoder_t_s"], sim.events["encoder_um"]))

    assert (np.diff(sim.events["encoder_um"]) <= 0).all()
    np.testing.assert_allclose(travel, -spec.stage.plane_spacing_um, atol=2 * spec.stage.encoder_edge_um)
    assert (np.diff(sim.truth.plane_centre_um) < 0).all()


def test_simulate_free_run_pass_exposure_integral_has_converged_at_default_substeps():
    spec = small_free_run_spec()
    coarse = simulate_free_run_pass(spec, seed=13)
    fine = simulate_free_run_pass(replace(spec, substeps=64, max_substep_travel_sigma=0.01), seed=13)

    for camera_id, frames in coarse.s1.items():
        np.testing.assert_allclose(frames, fine.s1[camera_id], atol=1, err_msg=camera_id)
