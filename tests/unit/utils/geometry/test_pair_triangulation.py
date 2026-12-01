import numpy as np

from src.utils.geometry.pair_triangulation import triangulate_point_pairs
from src.utils.geometry.triangulation import PinholeCamera

K = np.array([[100.0, 0.0, 160.0], [0.0, 80.0, 90.0], [0.0, 0.0, 1.0]])
LEFT = PinholeCamera("left", K, np.eye(3), np.array([1.0, 0.0, 0.0]))
RIGHT = PinholeCamera("right", K, np.eye(3), np.array([-1.0, 0.0, 0.0]))


def test_parallel_and_behind_pairs_are_missing_on_the_same_axis() -> None:
    xyz, valid = triangulate_point_pairs(
        np.array([[190.0, 74.0], [140.0, 80.0], [130.0, 106.0]]),
        np.array([[150.0, 74.0], [140.0, 80.0], [170.0, 106.0]]),
        LEFT,
        RIGHT,
        min_ray_angle_deg=1.0,
    )

    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_allclose(
        xyz, [[0.5, -1.0, 5.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], atol=1e-10
    )


def test_rejects_finite_positive_depth_below_one_degree() -> None:
    # The cameras are 2 m apart and the disparities are 2 px and 1.6 px.
    # The rays meet at 100 m and 125 m, with angles of 1.146° and 0.917°.
    left_px = np.array([[161.0, 90.0], [160.8, 90.0]])
    right_px = np.array([[159.0, 90.0], [159.2, 90.0]])
    near_parallel, valid = triangulate_point_pairs(
        left_px,
        right_px,
        LEFT,
        RIGHT,
        min_ray_angle_deg=1.0,
    )
    np.testing.assert_array_equal(valid, [True, False])
    np.testing.assert_allclose(near_parallel, [[0, 0, 100], [0, 0, 0]], atol=1e-9)

    resolved, relaxed = triangulate_point_pairs(
        left_px,
        right_px,
        LEFT,
        RIGHT,
        min_ray_angle_deg=0.5,
    )
    np.testing.assert_array_equal(relaxed, [True, True])
    np.testing.assert_allclose(resolved[1], [0, 0, 125], atol=1e-9)
