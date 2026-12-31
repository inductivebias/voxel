import numpy as np
import pytest

import vxl.instrument.stage_camera as sc
from vxl.instrument.stage_camera import (
    STRIP_LABELS,
    CameraVolume,
    TimingModel,
    bin_volumes,
    calibrate_camera,
    calibration_strips,
    describe,
    frame_line,
    nominal_camera_to_stage,
    phase_correlation,
    register_volumes,
    solve,
    solve_camera_offset,
    solve_keystone,
)

SHEET_ANGLE_DEG = 40.0
PIXEL_UM = 0.8
FRAME_PITCH_UM = 1.5


def camera_to_stage() -> np.ndarray:
    """An oblique camera: frames step along +x, rows along -y, columns down the sheet in the x-z plane."""
    angle = np.radians(SHEET_ANGLE_DEG)
    return np.array(
        [
            [FRAME_PITCH_UM, 0.0, PIXEL_UM * np.cos(angle)],
            [0.0, -PIXEL_UM, 0.0],
            [0.0, 0.0, PIXEL_UM * np.sin(angle)],
        ]
    )


class Target:
    """A sample of random blobs, imaged exactly at any stage position."""

    def __init__(self, rng: np.random.Generator, shape: tuple[int, int, int], margin_um: float) -> None:
        self.shape = shape
        corners = np.array([[f, r, c] for f in (0, shape[0]) for r in (0, shape[1]) for c in (0, shape[2])])
        extent = corners @ camera_to_stage().T
        low, high = extent.min(axis=0) - margin_um, extent.max(axis=0) + margin_um
        self.centres = rng.uniform(low, high, size=(300, 3))
        self.widths = rng.uniform(2.0, 5.0, size=300)
        self.heights = rng.uniform(200.0, 1000.0, size=300)

    def volume(self, start_um: np.ndarray, *, binning: tuple[int, int] = (1, 1)) -> np.ndarray:
        """The stored strip whose frame 0 is at ``start_um``; one stored pixel spans ``binning`` sensor pixels."""
        frames, rows, columns = (np.arange(size, dtype=np.float64) for size in self.shape)
        grid = np.stack(np.meshgrid(frames, rows * binning[0], columns * binning[1], indexing="ij"), axis=-1).reshape(
            -1, 3
        )
        points = start_um + grid @ camera_to_stage().T
        out = np.full(len(points), 100.0)
        for centre, width, height in zip(self.centres, self.widths, self.heights, strict=True):
            out += height * np.exp(-np.sum((points - centre) ** 2, axis=1) / (2 * width**2))
        return out.reshape(self.shape).astype(np.float32)


def test_calibration_strips_shift_each_axis_from_the_first_strip_and_repeat_it() -> None:
    strips = calibration_strips(x=1000.0, y=200.0, z=30.0, volume_um=500.0, shift_um=100.0)

    assert tuple(strips) == STRIP_LABELS
    starts = {label: (strip.x_start, strip.y, strip.z) for label, strip in strips.items()}
    assert starts == {
        "origin": (750.0, 200.0, 30.0),
        "y": (750.0, 300.0, 30.0),
        "z": (750.0, 200.0, 130.0),
        "x": (850.0, 200.0, 30.0),
        "origin_repeat": (750.0, 200.0, 30.0),
    }
    assert {strip.x_end - strip.x_start for strip in strips.values()} == {500.0}
    assert {strip.direction for strip in strips.values()} == {1}, "one direction, so backlash is the same in all"


def test_calibration_strips_shift_as_long_as_the_volume_is_refused() -> None:
    with pytest.raises(ValueError, match="smaller than the volume"):
        calibration_strips(x=0.0, y=0.0, z=0.0, volume_um=100.0, shift_um=100.0)


def test_phase_correlation_rolled_block_returns_the_roll_with_its_sign() -> None:
    rng = np.random.default_rng(seed=11)
    block = rng.normal(size=(16, 32, 32))

    found, peak = phase_correlation(block, np.roll(block, (3, -5, 7), axis=(0, 1, 2)))

    assert found == pytest.approx((3, -5, 7), abs=0.05), "content at higher indices in the second block is positive"
    assert peak > 20, "the peak stands well clear of the surface"


def test_register_volumes_refines_the_binned_estimate_on_full_resolution_blocks() -> None:
    rng = np.random.default_rng(seed=5)
    target = Target(rng, (40, 96, 96), margin_um=40.0)
    shift = np.array([6.3, -14.7, 10.2])
    a, b = target.volume(np.zeros(3)), target.volume(-camera_to_stage() @ shift)
    coarse, factors = bin_volumes([a, b], coarse_size=24)

    found = register_volumes(a, b, coarse[0], coarse[1], factors, block_shape=(16, 32, 32))

    assert factors == (2, 4, 4)
    assert found.blocks >= 4
    assert found.shift == pytest.approx(shift, abs=0.05), "smooth blobs, which one correlation reads short"
    assert np.all(found.scatter < 0.1), "the blocks agree with each other"


def test_calibrate_camera_recovers_an_oblique_binned_camera_from_the_planned_strips() -> None:
    rng = np.random.default_rng(seed=7)
    binning = (2, 2)
    target = Target(rng, (48, 72, 72), margin_um=25.0)
    strips = calibration_strips(x=0.0, y=0.0, z=0.0, volume_um=72.0, shift_um=12.0)
    origin = strips["origin"]
    volumes = []
    for label, strip in strips.items():
        position = np.array([strip.x_start - origin.x_start, strip.y, strip.z])
        if label == "origin_repeat":
            position += [0.4, -0.3, 0.2]  # the stage came back somewhere else and reported it
        volumes.append(CameraVolume(label, target.volume(position, binning=binning), position, binning=(1.0, *binning)))

    shown: list[tuple[str, str]] = []

    result = calibrate_camera(
        volumes, coarse_size=24, block_shape=(16, 24, 24), on_pair=lambda a, b, _pictures: shown.append((a, b))
    )

    expected = camera_to_stage()
    solution = result.solution
    assert len(result.pairs) == 10, "every pair of the five strips"
    assert solution.camera_to_stage == pytest.approx(expected, abs=0.01), "um per frame and per sensor pixel"
    assert solution.stage_to_camera @ solution.camera_to_stage == pytest.approx(np.eye(3), abs=1e-9)
    assert np.abs(solution.residual_um).max() < 0.1
    geometry = describe(solution.camera_to_stage)
    assert geometry["frame_pitch_um"] == pytest.approx(FRAME_PITCH_UM, abs=0.01)
    assert geometry["sensor_pixel_um"] == pytest.approx({"row": PIXEL_UM, "column": PIXEL_UM}, abs=0.005)
    assert geometry["sheet_angle_deg"] == pytest.approx(SHEET_ANGLE_DEG, abs=0.3)
    assert geometry["row_column_angle_deg"] == pytest.approx(90.0, abs=0.3)
    assert geometry["follows"] == {
        "frame": {"stage_axis": "x", "sign": 1},
        "sensor_row": {"stage_axis": "y", "sign": -1},
        "sensor_column": {"stage_axis": "x", "sign": 1},
    }
    assert set(result.previews) == set(STRIP_LABELS)
    assert sorted(shown) == sorted((pair["a"], pair["b"]) for pair in result.pairs), "each pair is shown once"
    for axis in range(3):
        pair = result.pictures["origin", "z"]
        before = np.abs(pair.before[axis] - pair.reference[axis]).mean()
        after = np.abs(pair.after[axis] - pair.reference[axis]).mean()
        assert after < 0.6 * before, "moved back by the shift found, the second strip lies on the first"


def test_solve_image_shifts_follow_the_model_exactly() -> None:
    rng = np.random.default_rng(seed=3)
    matrix = camera_to_stage()
    stage_shifts = rng.uniform(-100, 100, size=(6, 3))
    camera_shifts = -stage_shifts @ np.linalg.inv(matrix).T

    solution = solve(stage_shifts, camera_shifts)

    assert solution.camera_to_stage == pytest.approx(matrix)
    assert solution.residual_um == pytest.approx(np.zeros((6, 3)), abs=1e-9)


def test_solve_shifts_in_one_plane_are_refused() -> None:
    stage_shifts = np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [100.0, 100.0, 0.0]])

    with pytest.raises(ValueError, match="do not span"):
        solve(stage_shifts, np.ones((3, 3)))


def test_frame_line_untimed_frames_are_left_out_of_the_fit() -> None:
    positions = 750.0 + 0.5 * np.arange(20)
    positions[[3, 12]] = np.nan

    line = frame_line(np.arange(20), positions)

    assert (line.start_um, line.pitch_um) == pytest.approx((750.0, 0.5))
    assert line.rms_um == pytest.approx(0.0, abs=1e-9)


def test_solve_images_that_did_not_move_with_the_stage_are_refused() -> None:
    stage_shifts = 100.0 * np.eye(3)

    with pytest.raises(ValueError, match="did not shift with the stage"):
        solve(stage_shifts, np.zeros((3, 3)))


def test_nominal_camera_to_stage_reconstructs_tilted_theoretical_matrix() -> None:
    matrix = camera_to_stage()
    exact = nominal_camera_to_stage(
        matrix,
        frame_pitch_um=FRAME_PITCH_UM,
        pixel_row_um=PIXEL_UM,
        pixel_col_um=PIXEL_UM,
        sheet_angle_deg=SHEET_ANGLE_DEG,
        scan_axis="x",
    )
    assert exact is not None
    assert exact == pytest.approx(matrix)

    shifted = nominal_camera_to_stage(
        matrix, frame_pitch_um=1.2, pixel_row_um=0.4, pixel_col_um=0.35, sheet_angle_deg=60.0, scan_axis="x"
    )
    assert shifted is not None
    geometry = describe(shifted, scan_axis="x")
    assert geometry["frame_pitch_um"] == pytest.approx(1.2)
    assert geometry["sensor_pixel_um"] == pytest.approx({"row": 0.4, "column": 0.35})
    assert geometry["sheet_angle_deg"] == pytest.approx(60.0)


def test_calibration_strips_defaults_center_500um_with_independent_axis_offsets() -> None:
    strips = calibration_strips(x=1000.0, y=200.0, z=30.0)

    starts = {label: (strip.x_start, strip.x_end, strip.y, strip.z) for label, strip in strips.items()}
    assert starts == {
        "origin": (750.0, 1250.0, 200.0, 30.0),
        "y": (750.0, 1250.0, 420.0, 30.0),
        "z": (750.0, 1250.0, 200.0, 120.0),
        "x": (850.0, 1350.0, 200.0, 30.0),
        "origin_repeat": (750.0, 1250.0, 200.0, 30.0),
    }


def test_solve_encoder_pinned_fixes_frame_column_and_computes_uncertainties_and_check() -> None:
    rng = np.random.default_rng(seed=21)
    true_matrix = camera_to_stage()
    stage_shifts = rng.uniform(-100.0, 100.0, size=(10, 3))
    # Slightly perturb frame shifts (~+0.5%) + small measurement noise on all axes.
    s2c = np.linalg.inv(true_matrix)
    cam_shifts = -stage_shifts @ s2c.T
    cam_shifts[:, 0] *= 1.005
    cam_shifts += rng.normal(scale=0.05, size=cam_shifts.shape)

    solution = solve(stage_shifts, cam_shifts, encoder_frame_pitch_um=FRAME_PITCH_UM, scan_axis="x")

    assert solution.camera_to_stage[:, 0] == pytest.approx([FRAME_PITCH_UM, 0.0, 0.0], abs=1e-12)
    assert solution.sensor_to_stage == pytest.approx(true_matrix[:, 1:3], abs=0.005)
    assert solution.stage_to_camera @ solution.camera_to_stage == pytest.approx(np.eye(3), abs=1e-9)
    assert solution.camera_to_stage_se is not None
    assert solution.sensor_to_stage_se is not None
    assert np.all(solution.camera_to_stage_se[:, 0] == 0.0)
    assert np.all(solution.sensor_to_stage_se > 0.0)
    assert solution.pixel_size_se_um is not None
    assert all(se > 0.0 for se in solution.pixel_size_se_um)
    assert solution.sheet_angle_se_deg is not None
    assert solution.sheet_angle_se_deg > 0.0
    assert solution.frame_step_check_um is not None
    assert solution.frame_step_diff_pct == pytest.approx(-0.5, abs=0.15)


def test_rolling_shutter_compensation_makes_sensor_to_stage_speed_invariant() -> None:
    """When line_time_s > 0, compensating row readout delay yields identical optics at 50 um/s and 250 um/s."""
    rng = np.random.default_rng(seed=7)
    true_matrix = camera_to_stage()
    line_time_s = 1.5e-4  # 150 us/row so rolling-shutter skew is clearly visible on a compact synthetic volume
    shape = (48, 80, 80)
    target = Target(rng, shape, margin_um=25.0)
    strips = calibration_strips(x=0.0, y=0.0, z=0.0, volume_um=72.0, shift_um=8.0)
    origin = strips["origin"]

    def render_with_rolling_shutter(start_um: np.ndarray, speed_um_s: float) -> np.ndarray:
        frames, rows, cols = (np.arange(size, dtype=np.float64) for size in shape)
        f_g, r_g, c_g = np.meshgrid(frames, rows, cols, indexing="ij")
        grid = np.stack([f_g, r_g, c_g], axis=-1).reshape(-1, 3)
        points = start_um + grid @ true_matrix.T
        # Stage moves along +x during row readout delay r * line_time_s.
        points[:, 0] += speed_um_s * (grid[:, 1] * line_time_s)
        out = np.full(len(points), 100.0)
        for centre, width, height in zip(target.centres, target.widths, target.heights, strict=True):
            out += height * np.exp(-np.sum((points - centre) ** 2, axis=1) / (2 * width**2))
        return out.reshape(shape).astype(np.float32)

    compensated = []
    uncompensated = []
    for speed in (50.0, 250.0):
        vols = [
            CameraVolume(
                label,
                render_with_rolling_shutter(np.array([strip.x_start - origin.x_start, strip.y, strip.z]), speed),
                np.array([strip.x_start - origin.x_start, strip.y, strip.z]),
            )
            for label, strip in strips.items()
        ]
        comp = calibrate_camera(
            vols,
            coarse_size=24,
            block_shape=(16, 24, 24),
            encoder_frame_pitch_um=FRAME_PITCH_UM,
            timing_model=TimingModel(
                line_time_s=line_time_s,
                line_time_source="measured",
                readout_order="top_down",
                stage_speed_um_s=speed,
                rolling_shutter_compensated=True,
            ),
            sensor_shape_yx=(shape[1], shape[2]),
        )
        raw = calibrate_camera(
            vols,
            coarse_size=24,
            block_shape=(16, 24, 24),
            encoder_frame_pitch_um=FRAME_PITCH_UM,
            timing_model=TimingModel(stage_speed_um_s=speed),
            sensor_shape_yx=(shape[1], shape[2]),
        )
        compensated.append(comp.solution.sensor_to_stage)
        uncompensated.append(raw.solution.sensor_to_stage)

    # Uncompensated row-to-x component drifts directly with speed * line_time_s.
    assert abs(uncompensated[1][0, 0] - uncompensated[0][0, 0]) > 0.02
    # Compensated optics matrix matches true optics at both speeds.
    assert compensated[0] == pytest.approx(true_matrix[:, 1:3], abs=0.01)
    assert compensated[1] == pytest.approx(true_matrix[:, 1:3], abs=0.01)


def test_solve_keystone_recovers_quadratic_sensor_displacement_and_grid_error_bound() -> None:
    rng = np.random.default_rng(seed=42)
    sensor_shape = (1600, 4608)
    center_r, center_c = sensor_shape[0] / 2.0, sensor_shape[1] / 2.0
    true_m = np.array([[0.5, 0.07, 0.0], [0.0, 0.0, -0.175], [0.0, 0.165, 0.0]])
    true_s = np.linalg.inv(true_m)
    true_row_k = np.array([12.0, -4.5, 2.0])  # [u^2, u*v, v^2] in px
    true_col_k = np.array([-3.0, 14.0, -6.5])

    def quad(r: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = (r - center_r) / center_r
        v = (c - center_c) / center_c
        basis = np.column_stack([u**2, u * v, v**2])
        return basis @ true_row_k, basis @ true_col_k

    # Generate 96 synthetic block observations across 4 pairs with distinct Y/Z shifts.
    pair_moves = [
        np.array([0.0, 220.0, 0.0]),
        np.array([0.0, 0.0, 90.0]),
        np.array([100.0, 0.0, 0.0]),
        np.array([0.0, -220.0, 90.0]),
    ]
    stage_list, centers_list, shifts_list = [], [], []
    for move in pair_moves:
        ra = rng.uniform(150.0, sensor_shape[0] - 150.0, size=24)
        ca = rng.uniform(300.0, sensor_shape[1] - 300.0, size=24)
        ideal_shift = -true_s @ move
        # Fixed-point iteration for observed shift satisfying (cam_b + d(b)) - (cam_a + d(a)) = ideal_shift.
        dr_a, dc_a = quad(ra, ca)
        rb, cb = ra + ideal_shift[1], ca + ideal_shift[2]
        for _ in range(8):
            dr_b, dc_b = quad(rb, cb)
            rb = ra + ideal_shift[1] - (dr_b - dr_a)
            cb = ca + ideal_shift[2] - (dc_b - dc_a)
        df = np.full_like(ra, ideal_shift[0])
        noise = rng.normal(scale=0.05, size=(24, 3))
        stage_list.append(np.repeat(move[None, :], 24, axis=0))
        centers_list.append(np.column_stack([ra, ca]))
        shifts_list.append(np.column_stack([df, rb - ra, cb - ca]) + noise)

    # Inject one stray outlier corner block to verify MAD trimming protects the fit.
    shifts_all = np.vstack(shifts_list)
    shifts_all[0, 1] += 25.0

    keystone = solve_keystone(
        np.vstack(stage_list),
        np.vstack(centers_list),
        shifts_all,
        sensor_shape_yx=sensor_shape,
        encoder_frame_pitch_um=0.5,
        scan_axis="x",
    )

    assert keystone is not None
    assert keystone.blocks_used == 95
    assert keystone.row_coeffs_px == pytest.approx(true_row_k, abs=0.2)
    assert keystone.col_coeffs_px == pytest.approx(true_col_k, abs=0.2)
    assert keystone.joint_sensor_to_stage == pytest.approx(true_m[:, 1:3], abs=5e-4)
    assert keystone.rms_with_keystone_px[0] < 0.1 * keystone.rms_without_keystone_px[0]
    assert keystone.rms_with_keystone_px[1] < 0.1 * keystone.rms_without_keystone_px[1]
    assert keystone.grid_shape_yx == (17, 17)
    # Verify bilinear interpolation of displacement_grid stays within stated error bound at random points.
    grid = keystone.displacement_grid_yx_px
    sp_r, sp_c = keystone.grid_spacing_yx_px
    test_r = rng.uniform(0.0, sensor_shape[0] - 1.0, size=50)
    test_c = rng.uniform(0.0, sensor_shape[1] - 1.0, size=50)
    exact_dr, exact_dc = quad(test_r, test_c)
    ir = np.minimum(15, (test_r / sp_r).astype(int))
    ic = np.minimum(15, (test_c / sp_c).astype(int))
    fr = test_r / sp_r - ir
    fc = test_c / sp_c - ic
    interp = (
        (1 - fr)[:, None] * (1 - fc)[:, None] * grid[ir, ic]
        + (1 - fr)[:, None] * fc[:, None] * grid[ir, ic + 1]
        + fr[:, None] * (1 - fc)[:, None] * grid[ir + 1, ic]
        + fr[:, None] * fc[:, None] * grid[ir + 1, ic + 1]
    )
    # Fitted coefficients have small estimation noise; compare grid bilinear interp against fitted quadratic.
    u_t = (test_r - center_r) / center_r
    v_t = (test_c - center_c) / center_c
    basis_t = np.column_stack([u_t**2, u_t * v_t, v_t**2])
    fit_dr = basis_t @ keystone.row_coeffs_px
    fit_dc = basis_t @ keystone.col_coeffs_px
    assert float(np.abs(interp[:, 0] - fit_dr).max()) <= keystone.grid_max_interpolation_error_px + 1e-9
    assert float(np.abs(interp[:, 1] - fit_dc).max()) <= keystone.grid_max_interpolation_error_px + 1e-9
    assert np.allclose(np.column_stack([exact_dr, exact_dc]), interp, atol=0.3)


def test_calibrate_camera_recovers_pair_from_false_coarse_peak_via_cycle_closure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single pair hitting a false coarse correlation peak is detected via 2-hop loop closure and re-refined."""
    rng = np.random.default_rng(seed=7)
    target = Target(rng, (48, 80, 80), margin_um=25.0)
    strips = calibration_strips(x=0.0, y=0.0, z=0.0, volume_um=72.0, shift_um=8.0)
    origin = strips["origin"]
    volumes = [
        CameraVolume(
            label,
            target.volume(np.array([strip.x_start - origin.x_start, strip.y, strip.z])),
            np.array([strip.x_start - origin.x_start, strip.y, strip.z]),
        )
        for label, strip in strips.items()
    ]

    real_register = sc.register_volumes
    corrupted = False

    def flaky_register(a, b, coarse_a, coarse_b, factors, *, initial_shift=None, **kwargs):
        nonlocal corrupted
        # Corrupt the first unseeded registration of pair (0, 2) = (origin, z) with a bogus shift.
        if initial_shift is None and not corrupted and a is volumes[0].frames and b is volumes[2].frames:
            corrupted = True
            return sc.Registration(np.array([-15.0, 25.0, 40.0]), np.array([1.0, 1.0, 1.0]), 3, 20.0)
        return real_register(a, b, coarse_a, coarse_b, factors, initial_shift=initial_shift, **kwargs)

    monkeypatch.setattr(sc, "register_volumes", flaky_register)
    result = calibrate_camera(volumes, coarse_size=24, block_shape=(16, 24, 24), encoder_frame_pitch_um=FRAME_PITCH_UM)

    assert corrupted
    oz = next(p for p in result.pairs if (p["a"], p["b"]) == ("origin", "z"))
    assert oz.get("recovered") is True
    assert not oz.get("excluded")
    assert result.solution.camera_to_stage == pytest.approx(camera_to_stage(), abs=0.01)
    assert np.abs(result.solution.residual_um).max() < 0.15


def test_solve_camera_offset_recovers_3d_offset_across_magnification_roll_roi_and_shutter() -> None:
    """Inter-camera offset recovers known 3D stage shift across different pixel sizes, pitch, roll, ROI & shutter."""
    rng = np.random.default_rng(seed=31)
    shape_a = (48, 80, 80)
    sensor_a = (80, 80)
    m_a = camera_to_stage()  # 1.5 um/frame, 0.8 um/px, 40 deg sheet

    # Camera B: larger pixels (1.1 um), finer frame pitch (1.2 um), 2.5 deg in-plane roll, cropped ROI inside 84x84,
    # and rolling-shutter readout delay at 100 um/s.
    shape_b = (60, 56, 56)
    sensor_b = (84, 84)
    roi_offset_b = (14, 12)
    pitch_b = 1.2
    px_b = 1.1
    angle = np.radians(SHEET_ANGLE_DEG)
    roll = np.radians(2.5)
    cos_r, sin_r = np.cos(roll), np.sin(roll)
    row_vec_b = np.array([0.0, -px_b, 0.0])
    col_vec_b = np.array([px_b * np.cos(angle), 0.0, px_b * np.sin(angle)])
    m_b = np.column_stack(
        [
            np.array([pitch_b, 0.0, 0.0]),
            cos_r * row_vec_b + sin_r * col_vec_b,
            -sin_r * row_vec_b + cos_r * col_vec_b,
        ]
    )
    line_time_b = 1.2e-4
    speed_um_s = 100.0
    true_center_offset_um = np.array([4.8, -3.5, 6.2])
    center_a = np.array([0.0, sensor_a[0] / 2.0, sensor_a[1] / 2.0])
    center_b = np.array([0.0, sensor_b[0] / 2.0, sensor_b[1] / 2.0])
    true_origin_offset_um = true_center_offset_um + m_a @ center_a - m_b @ center_b

    target = Target(rng, shape_a, margin_um=30.0)
    strips = calibration_strips(x=0.0, y=0.0, z=0.0, volume_um=72.0, shift_um=8.0)
    origin = strips["origin"]

    def render_cam(
        shape: tuple[int, int, int],
        matrix: np.ndarray,
        start_um: np.ndarray,
        *,
        roi_offset: tuple[int, int] = (0, 0),
        origin_offset_um: np.ndarray | None = None,
        line_time_s: float = 0.0,
    ) -> np.ndarray:
        f_idx = np.arange(shape[0], dtype=np.float64)
        r_idx = np.arange(shape[1], dtype=np.float64) + roi_offset[0]
        c_idx = np.arange(shape[2], dtype=np.float64) + roi_offset[1]
        grid = np.stack(np.meshgrid(f_idx, r_idx, c_idx, indexing="ij"), axis=-1).reshape(-1, 3)
        points = start_um + grid @ matrix.T
        if origin_offset_um is not None:
            points = points + origin_offset_um
        if line_time_s > 0.0:
            points[:, 0] += speed_um_s * (grid[:, 1] * line_time_s)
        out = np.full(len(points), 100.0)
        for centre, width, height in zip(target.centres, target.widths, target.heights, strict=True):
            out += height * np.exp(-np.sum((points - centre) ** 2, axis=1) / (2 * width**2))
        return out.reshape(shape).astype(np.float32)

    vols_a = [
        CameraVolume(
            label,
            render_cam(shape_a, m_a, np.array([strip.x_start - origin.x_start, strip.y, strip.z])),
            np.array([strip.x_start - origin.x_start, strip.y, strip.z]),
        )
        for label, strip in strips.items()
    ]
    vols_b = [
        CameraVolume(
            label,
            render_cam(
                shape_b,
                m_b,
                np.array([strip.x_start - origin.x_start + 0.3, strip.y, strip.z]),
                roi_offset=roi_offset_b,
                origin_offset_um=true_origin_offset_um,
                line_time_s=line_time_b,
            ),
            np.array([strip.x_start - origin.x_start + 0.3, strip.y, strip.z]),
        )
        for label, strip in strips.items()
    ]

    cal_a = calibrate_camera(
        vols_a,
        coarse_size=32,
        block_shape=(16, 24, 24),
        encoder_frame_pitch_um=FRAME_PITCH_UM,
        sensor_shape_yx=sensor_a,
    )
    cal_b = calibrate_camera(
        vols_b,
        coarse_size=28,
        block_shape=(16, 24, 24),
        encoder_frame_pitch_um=pitch_b,
        timing_model=TimingModel(
            line_time_s=line_time_b,
            line_time_source="measured",
            readout_order="top_down",
            stage_speed_um_s=speed_um_s,
            rolling_shutter_compensated=True,
        ),
        sensor_shape_yx=sensor_b,
        sensor_offset_yx=roi_offset_b,
    )

    offset = solve_camera_offset("cam_a", cal_a, "cam_b", cal_b)
    assert offset.reference == "cam_a"
    assert offset.camera == "cam_b"
    assert len(offset.strips) == 5
    assert offset.offset_center_um == pytest.approx(true_center_offset_um, abs=0.25)
    assert offset.offset_origin_um == pytest.approx(true_origin_offset_um, abs=0.35)
    assert float(np.max(offset.offset_scatter_um)) < 0.25
    assert offset.offset_se_um is not None
    assert len(offset.pictures.reference) == 3
    assert len(offset.pictures.before) == 3
    assert len(offset.pictures.after) == 3
