import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.evaluation.body_placement.heading import (
    heading_difference_rad,
    physical_heading_rad,
)
from src.tennis_scene.evaluation.body_placement.stages import (
    angular_motion,
    face_signed_heading,
    renderer_rotation,
    torso_direction,
)


def test_principal_rotation_ignores_wrap_and_quaternion_sign() -> None:
    angles = np.array([179, -179, -177])
    upright = Rotation.from_euler("x", 90, degrees=True)
    quaternion = (
        Rotation.from_euler("z", angles[:, None] + 90, degrees=True) * upright
    ).as_quat()
    quaternion[1] *= -1
    matrices = Rotation.from_quat(quaternion).as_matrix()
    motion = angular_motion(matrices, np.ones(3, bool), np.zeros(3, np.int64), 60.0)
    np.testing.assert_allclose(np.rad2deg(motion.step_rad[1:]), [2, 2], atol=1e-10)
    np.testing.assert_allclose(
        np.rad2deg(motion.velocity_rad_s[1:, 2]), [120, 120], atol=1e-10
    )
    np.testing.assert_allclose(motion.acceleration_rad_s2[1], 0.0, atol=1e-10)
    heading = physical_heading_rad(matrices, np.ones(3, bool))
    np.testing.assert_allclose(np.rad2deg(heading), angles, atol=1e-10)
    np.testing.assert_allclose(
        np.rad2deg(heading_difference_rad(heading[1:], heading[:-1])),
        [2, 2],
        atol=1e-10,
    )


def test_motion_in_court_basis_preserves_fast_turn_and_boundaries() -> None:
    source = Rotation.from_euler("x", 70, degrees=True).as_matrix()
    matrices = (
        Rotation.from_euler(
            "z", np.array([0, 10, 30, 150, 170, 178, 178])[:, None], degrees=True
        ).as_matrix()
        @ source
    )
    motion = angular_motion(
        matrices,
        np.array([True, True, True, True, True, False, True]),
        np.array([0, 0, 0, 1, 1, 1, 1]),
        30.0,
    )
    np.testing.assert_allclose(
        np.rad2deg(motion.velocity_rad_s[[1, 2, 4]]),
        [[0, 0, 300], [0, 0, 600], [0, 0, 600]],
        atol=1e-10,
    )
    assert motion.acceleration_rad_s2[1, 2] == pytest.approx(np.deg2rad(9000))
    assert np.isnan(motion.velocity_rad_s[[0, 3, 5, 6]]).all()
    assert np.isnan(motion.acceleration_rad_s2[[0, 2, 3, 4, 5, 6]]).all()


def test_renderer_rotation_decodes_noncommuting_tilt() -> None:
    physical = Rotation.from_euler("zx", [40, -55], degrees=True).as_matrix()
    yaw = np.deg2rad(40)
    z = Rotation.from_euler("z", yaw).as_matrix()
    y_up_to_z_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    encoded = Rotation.from_matrix(physical.T @ z @ y_up_to_z_up).as_rotvec()
    decoded = renderer_rotation(
        np.array([yaw, 0.0]), np.stack([encoded, np.zeros(3)]), np.array([True, False])
    )
    np.testing.assert_allclose(
        decoded[0, :, 2],
        [0, np.sin(np.deg2rad(55)), np.cos(np.deg2rad(55))],
        atol=1e-10,
    )
    assert np.isnan(decoded[1]).all()


def test_face_signed_heading_detects_left_right_conflict_and_abstains() -> None:
    points: NDArray[np.float64] = np.zeros((4, 17, 3), np.float64)
    points[:, [5, 11], 0] = -0.2
    points[:, [6, 12], 0] = 0.2
    points[:, 0, 1] = 0.10
    points[1, [5, 6, 11, 12]] = points[1, [6, 5, 12, 11]]
    points[3, 0, :2] = [0.09, 0.04]
    measured: NDArray[np.bool_] = np.ones((4, 17), bool)
    measured[2, 3] = False
    torso = torso_direction(points, measured)
    heading, valid = face_signed_heading(points, measured, torso)
    np.testing.assert_array_equal(valid, [True, True, False, False])
    np.testing.assert_array_equal(torso.chest_xy[:2], [[0, 1], [0, -1]])
    np.testing.assert_array_equal(heading[:2], [[0, 1], [0, 1]])
    assert np.isnan(heading[2:]).all()
