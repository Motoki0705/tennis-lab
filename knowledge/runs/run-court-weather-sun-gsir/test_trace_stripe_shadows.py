import numpy as np
from trace_stripe_shadows import boundary_pixels


def test_only_adjacent_known_threshold_crossings_inside_a_single_stripe_are_picked():
    visibility = np.array(
        [
            [0.2, 0.5, np.nan, 0.3],
            [0.1, 0.4, 0.7, 0.1],
            [0.7, 0.9, 0.7, 0.3],
        ]
    )
    across = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=bool)
    down = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=bool)
    detached = np.array([[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
    np.testing.assert_array_equal(
        boundary_pixels(visibility, [across, down, detached]),
        [
            [True, True, False, False],
            [True, False, False, False],
            [True, False, False, False],
        ],
    )
