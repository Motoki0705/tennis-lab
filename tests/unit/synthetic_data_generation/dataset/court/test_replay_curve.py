"""Saved nonplanar circles must retain both angular and vertical phase."""

from types import SimpleNamespace

import numpy as np

from src.synthetic_data_generation.dataset.court.contracts import OrbitShape
from src.synthetic_data_generation.dataset.court.scale.strategies import _orbit_curve
from src.synthetic_data_generation.scene_contract import RigidTransform


def test_replay_keeps_orientation_and_two_vertical_cycles():
    spec = SimpleNamespace(
        shape=OrbitShape.CIRCLE,
        radius_x_m=3.0,
        radius_y_m=3.0,
        orientation_radians=np.pi / 2,
        base_height_m=5.0,
        vertical_amplitude_m=2.0,
        vertical_phase_radians=np.pi / 2,
        vertical_cycles=2,
        center_court_instance_id="court-0",
    )
    center = SimpleNamespace(scene_from_center=RigidTransform.from_matrix(np.eye(4)))
    curve = _orbit_curve(spec, center)
    np.testing.assert_allclose(
        curve.at(np.array([0.0, 0.25, 0.5])),
        [[0, 3, 7], [-3, 0, 3], [0, -3, 7]],
        atol=1e-12,
    )
