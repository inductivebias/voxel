import numpy as np
import pytest

from vxl.instrument.camera_offset import affine, apply, camera_offset, fit_cameras, sample, sensor_coordinates

from .targets import Target

# The reference camera: frames step along +x, rows along -y, columns down a 40 degree sheet in the x-z plane.
_REFERENCE_TO_STAGE = np.array(
    [[1.5, 0.0, 0.8 * np.cos(np.radians(40))], [0.0, -0.8, 0.0], [0.0, 0.0, 0.8 * np.sin(np.radians(40))]]
)
# The other camera has pixels 1.25 times larger, its columns reversed, a slower frame rate and a small roll.
_ROLL = np.radians(1.5)
_OTHER_TO_STAGE = _REFERENCE_TO_STAGE @ np.array(
    [
        [1.2, 0.0, 0.0],
        [0.0, 1.25 * np.cos(_ROLL), 1.25 * np.sin(_ROLL)],
        [0.0, 1.25 * np.sin(_ROLL), -1.25 * np.cos(_ROLL)],
    ]
)
_REFERENCE_SHAPE, _OTHER_SHAPE = (48, 96, 96), (40, 80, 80)
# The cameras look at nearly the same field: their strips' middles are a few um apart.
_OTHER_OFFSET_UM = (
    _REFERENCE_TO_STAGE @ ((np.array(_REFERENCE_SHAPE) - 1) / 2)
    - _OTHER_TO_STAGE @ ((np.array(_OTHER_SHAPE) - 1) / 2)
    + [3.0, -4.5, 6.0]
)


@pytest.fixture(scope="module")
def strips() -> tuple[np.ndarray, np.ndarray]:
    """One target as each camera stores it, both strips started at the same stage position."""
    rng = np.random.default_rng(seed=23)
    blobs = Target(rng, (-30.0, -110.0, -30.0), (160.0, 30.0, 90.0), blobs=500)
    reference = blobs.volume(_REFERENCE_SHAPE, np.zeros(3), _REFERENCE_TO_STAGE)
    other = blobs.volume(_OTHER_SHAPE, np.zeros(3), _OTHER_TO_STAGE, offset_um=_OTHER_OFFSET_UM)
    return reference, other


def test_sample_between_voxels_interpolates_and_marks_points_outside() -> None:
    volume = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    points = np.array([[0.5, 1.0, 2.5], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, -0.1, 0.0]])

    values, inside = sample(volume, points)

    assert inside.tolist() == [True, True, False, False]
    assert values.tolist() == pytest.approx([0.5 * 12 + 4 + 2.5, 0.0, 0.0, 0.0])


def test_sensor_coordinates_put_a_binned_voxel_at_the_middle_of_its_sensor_pixels() -> None:
    to_sensor = sensor_coordinates((2, 4), (100, 16))

    assert apply(to_sensor, np.array([7.0, 0.0, 0.0])) == pytest.approx([7.0, 100.5, 17.5])
    assert apply(to_sensor, np.array([0.0, 3.0, 1.0])) == pytest.approx([0.0, 106.5, 21.5])


def test_fit_cameras_finds_a_mirrored_larger_pixelled_camera_from_the_pictures_alone(
    strips: tuple[np.ndarray, np.ndarray],
) -> None:
    reference, other = strips

    fit = fit_cameras(
        reference, other, (1.5, 0.8, 0.8), (1.8, 1.0, 1.0), coarse_size=48, block_shape=(12, 24, 24), max_blocks=48
    )

    # A reference voxel q sees stage point R q; the other camera sees it at O^-1 (R q - offset).
    expected = affine(
        np.linalg.inv(_OTHER_TO_STAGE) @ _REFERENCE_TO_STAGE, -np.linalg.inv(_OTHER_TO_STAGE) @ _OTHER_OFFSET_UM
    )
    assert fit.arrangement == "rows, columns reversed"
    assert (fit.fitted, fit.blocks >= 6) == ("affine", True)
    assert fit.to_moving[:3, :3] == pytest.approx(expected[:3, :3], abs=0.01), (
        "the roll and frame rate, not only the nominal sizes"
    )
    centre = (np.array(_REFERENCE_SHAPE) - 1) / 2
    assert apply(fit.to_moving, centre) == pytest.approx(apply(expected, centre), abs=0.15)
    assert fit.to_reference @ fit.to_moving == pytest.approx(np.eye(4), abs=1e-9)
    assert np.all(fit.residual < 0.2)
    assert fit.overlay[0].shape == fit.overlay[1].shape


def test_camera_offset_with_the_reference_matrix_gives_the_offset_in_stage_space(
    strips: tuple[np.ndarray, np.ndarray],
) -> None:
    reference, other = strips
    fit = fit_cameras(
        reference, other, (1.5, 0.8, 0.8), (1.8, 1.0, 1.0), coarse_size=48, block_shape=(12, 24, 24), max_blocks=48
    )
    centre = (np.array(_OTHER_SHAPE) - 1) / 2
    starts = {"reference_start_um": np.zeros(3), "start_um": np.zeros(3)}

    offset, difference = camera_offset(
        fit.to_reference, centre, reference_to_stage=_REFERENCE_TO_STAGE, to_stage=_OTHER_TO_STAGE, **starts
    )
    through_fit, none = camera_offset(fit.to_reference, centre, reference_to_stage=_REFERENCE_TO_STAGE, **starts)

    assert offset == pytest.approx(_OTHER_OFFSET_UM, abs=0.15)
    assert difference == pytest.approx(np.zeros((3, 3)), abs=0.01), "the camera's own matrix agrees with the fit"
    assert none is None
    # Without its own matrix the camera is placed by the fit, exact at the middle of its strip.
    placed = through_fit + (_REFERENCE_TO_STAGE @ fit.to_reference[:3, :3]) @ centre
    assert placed == pytest.approx(_OTHER_OFFSET_UM + _OTHER_TO_STAGE @ centre, abs=0.15)


def test_camera_offset_strips_started_apart_takes_the_start_positions_into_account() -> None:
    to_reference = affine(np.eye(3), (2.0, 0.0, 0.0))

    offset, _ = camera_offset(
        to_reference,
        np.zeros(3),
        reference_start_um=np.array([100.0, 0.0, 0.0]),
        start_um=np.array([101.0, 0.0, 0.0]),
        reference_to_stage=np.diag([1.5, 1.0, 1.0]),
    )

    # The camera's frame 0 is the reference's frame 2, which is 3 um on, but its strip started only 1 um on.
    assert offset == pytest.approx([2.0, 0.0, 0.0])
