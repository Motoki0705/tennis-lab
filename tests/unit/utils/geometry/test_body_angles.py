"""Hand-computable body-segment angles and their degenerate-geometry results."""

from __future__ import annotations

import numpy as np
import pytest

from src.utils.geometry.body_angles import (
    inclination_from_vertical_deg,
    joint_flexion_deg,
)


@pytest.mark.parametrize(
    ("upper", "expected"),
    [
        ((0.0, 0.0, 0.5), 0.0),
        ((0.3, 0.0, 0.3), 45.0),
        ((0.0, -0.4, 0.0), 90.0),
        ((0.0, 0.0, -0.5), 180.0),
        ((0.3, 0.4, 0.5 * np.sqrt(3.0)), 30.0),
    ],
)
def test_inclination_is_the_angle_to_up(upper: tuple[float, float, float], expected: float) -> None:
    lower = np.array([1.0, 2.0, 0.9])
    angle = inclination_from_vertical_deg(lower, lower + np.array(upper), min_length_m=0.2)
    np.testing.assert_allclose(angle, expected, atol=1e-9)


def test_short_segment_is_nan_and_the_threshold_length_is_measured() -> None:
    lower = np.zeros((3, 3))
    upper = np.array([[0.0, 0.0, 0.199], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0]])
    angle = inclination_from_vertical_deg(lower, upper, min_length_m=0.2)
    assert np.isnan(angle[0]) and angle[1] == 0.0 and np.isnan(angle[2])


@pytest.mark.parametrize(
    ("distal", "expected"),
    [
        ((0.0, 0.0, -0.4), 0.0),
        ((0.0, 0.4, 0.0), 90.0),
        ((0.0, 0.3, -0.3), 45.0),
        ((0.0, 0.0, 0.25), 180.0),
    ],
)
def test_flexion_is_zero_for_a_straight_limb(distal: tuple[float, float, float], expected: float) -> None:
    joint = np.array([0.5, 0.5, 0.5])
    proximal = joint + np.array([0.0, 0.0, 0.45])
    flexion = joint_flexion_deg(proximal, joint, joint + np.array(distal), min_bone_m=0.1)
    np.testing.assert_allclose(flexion, expected, atol=1e-6)


def test_flexion_needs_both_bones() -> None:
    joint = np.zeros((2, 3))
    proximal = np.array([[0.0, 0.0, 0.05], [0.0, 0.0, 0.4]])
    distal = np.array([[0.0, 0.0, -0.4], [0.0, 0.0, -0.09]])
    assert np.isnan(joint_flexion_deg(proximal, joint, distal, min_bone_m=0.1)).all()


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        inclination_from_vertical_deg(np.zeros(3), np.ones(3), min_length_m=0)
    with pytest.raises(ValueError, match=r"\(\.\.\., 3\)"):
        joint_flexion_deg(np.zeros(2), np.zeros(2), np.zeros(2), min_bone_m=0.1)
