"""Censored peaks are not independent measured intersections."""

from functools import partial

import numpy as np

from src.tasks.court_detection.geometry.observations import keypoint_support
from src.utils.geometry.image_size import ResizeMapping


def test_censoring_uses_native_cells_and_preserves_raw_coordinates() -> None:
    raw = np.array([[0., 50.], [10., 50.], [100., 70.], [102., 70.], [200., 190.], [np.nan, 4.]])
    original = raw.copy()
    support = keypoint_support(raw, np.ones(6), image_from_native=ResizeMapping((2., 2.)), native_size_hw=(101, 151),
        min_score=.05, boundary_margin_cells=1, duplicate_distance_cells=1)
    np.testing.assert_array_equal(support.boundary, [True, False, False, False, False, False])
    np.testing.assert_array_equal(support.duplicate, [False, False, True, True, False, False])
    np.testing.assert_array_equal(support.eligible, [False, True, False, False, True, False])
    np.testing.assert_array_equal(raw, original)
    assert support.diagnostics()["duplicate_peak_indices"] == [2, 3]
    assert support.correlation_groups[2] == support.correlation_groups[3]
    # A left-edge observation gives an upper bound on x, not x=0. Its y
    # coordinate remains measured; moving inward violates the bound.
    projected = raw.copy()
    projected[0] = [-40, 53]
    np.testing.assert_array_equal(support.residual(projected, raw)[0], [0, 3])
    projected[0] = [8, 47]
    np.testing.assert_array_equal(support.residual(projected, raw)[0], [8, -3])


def test_source_resize_preserves_peak_eligibility_and_low_scores_do_not_collide() -> None:
    raw = np.array([[5., 10.], [5.1, 10.1], [1., 20.], [15., 10.]])
    scores = np.array([.9, .01, .8, .8])
    support = partial(keypoint_support, native_size_hw=(51, 101), min_score=.05, boundary_margin_cells=1., duplicate_distance_cells=1.)
    first = support(raw, scores, image_from_native=ResizeMapping((2., 2.)))
    second = support(raw * 3, scores, image_from_native=ResizeMapping((6., 6.)))
    np.testing.assert_array_equal(first.eligible, [True, False, False, True])
    np.testing.assert_array_equal(first.eligible, second.eligible)


def test_the_border_is_measured_where_the_model_put_the_peak() -> None:
    # 1920x1080 reaches the model as 512x288, with the first pixel centres aligned.
    native_x = np.array([510.6, 509.4])
    raw = np.column_stack((native_x * 3.75, [100., 200.]))
    support = keypoint_support(raw, np.ones(2), image_from_native=ResizeMapping((3.75, 3.75)), native_size_hw=(288, 512),
        min_score=.05, boundary_margin_cells=1, duplicate_distance_cells=1)
    np.testing.assert_array_equal(support.boundary, [True, False])
    np.testing.assert_array_equal(support.censor_direction, [[1, 0], [0, 0]])
