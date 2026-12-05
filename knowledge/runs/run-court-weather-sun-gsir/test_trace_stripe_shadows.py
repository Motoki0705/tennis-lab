import numpy as np
from summarize_stripe_shadows import capture_stats, counts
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


def test_v2_proportions_use_the_shaded_side_and_capture_counts_deduplicate_ids():
    labels = np.array([0, 1, 1, 3, 4, 5], dtype=np.uint8)
    result = counts(labels)
    assert (result["traced_endpoints"], result["real"], result["false"]) == (6, 3, 2)
    assert result["real_fraction"] == 0.6
    assert result["false_fraction"] == 0.4
    capture = capture_stats(
        np.array([-1, 40, 40, 70, 22, 10]),
        labels,
        np.array([np.nan, 0.2, 0.2, 0.4, 0.0, 0.03]),
    )
    assert capture["tall"]["distinct_gaussians"] == 1
    assert capture["self_shadow"]["zero"] == 1
