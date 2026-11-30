import numpy as np

from src.utils.geometry.pair_triangulation import triangulate_point_pairs
from src.utils.geometry.triangulation import PinholeCamera


def test_parallel_and_behind_pairs_are_missing_on_the_same_axis() -> None:
    k = np.array([[100.0, 0.0, 160.0], [0.0, 80.0, 90.0], [0.0, 0.0, 1.0]])
    left = PinholeCamera("left", k, np.eye(3), np.array([1.0, 0.0, 0.0]))
    right = PinholeCamera("right", k, np.eye(3), np.array([-1.0, 0.0, 0.0]))
    xyz, valid = triangulate_point_pairs(
        np.array([[190.0, 74.0], [140.0, 80.0], [130.0, 106.0]]),
        np.array([[150.0, 74.0], [140.0, 80.0], [170.0, 106.0]]),
        left,
        right,
        min_ray_angle_deg=1.0,
    )

    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_allclose(
        xyz, [[0.5, -1.0, 5.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], atol=1e-10
    )
