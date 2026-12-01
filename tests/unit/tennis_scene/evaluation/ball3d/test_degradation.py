from __future__ import annotations

from math import hypot

import numpy as np
import pytest

from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from src.tennis_scene.evaluation.ball3d.degradation import (
    eligible_gap_anchors,
    event_gap,
    event_windows,
    gaussian_error,
    outlier_error,
    retain_annotations,
    span_mask,
    uniform_missing,
    valid_block_starts,
)


@pytest.fixture
def annotation() -> BallSamples:
    xyz = np.array(
        [[1, 2, 5], [-9, 4, 3], [6, 2, 1], [3, 4, 7], [9, 2, 1], [3, 2, 8]],
        dtype=np.float32,
    )
    valid = np.array([True, False, True, True, True, True])
    return BallSamples(xyz, valid, valid)


@pytest.fixture
def annotation_with_estimate(annotation: BallSamples) -> BallSamples:
    available = annotation.available.copy()
    available[1] = True
    return BallSamples(annotation.positions, annotation.observed, available)


def test_detector_mask_recovery_uses_observed_and_valid_reference_only(
    annotation: BallSamples,
) -> None:
    observed = np.array([True, True, False, False, False, True])
    available = np.array([True, True, True, False, False, True])
    source = BallSamples(-annotation.positions, observed, available)
    recovery = span_mask(6, event_windows(6, [3], radius=1))

    masked = retain_annotations(annotation, source.observed)
    restored = retain_annotations(annotation, source.observed | recovery)

    np.testing.assert_array_equal(
        masked.observed, [True, False, False, False, False, True]
    )
    np.testing.assert_array_equal(restored.observed, annotation.observed)
    np.testing.assert_array_equal(restored.available, annotation.available)
    np.testing.assert_array_equal(
        restored.positions[[0, 1, 3, 5]], [[1, 2, 5], [0, 0, 0], [3, 4, 7], [3, 2, 8]]
    )


def test_retention_uses_direct_annotations_when_an_estimate_is_available(
    annotation_with_estimate: BallSamples,
) -> None:
    retained = retain_annotations(annotation_with_estimate, np.ones(6, dtype=bool))

    np.testing.assert_array_equal(
        retained.observed, [True, False, True, True, True, True]
    )
    np.testing.assert_array_equal(retained.available, retained.observed)
    np.testing.assert_array_equal(retained.positions[1], [0, 0, 0])


def test_event_windows_clip_both_edges_and_include_the_endpoints() -> None:
    bounds = event_windows(9, [0, 3, 8], radius=1)
    assert bounds == ((0, 2), (2, 5), (7, 9))
    np.testing.assert_array_equal(
        np.flatnonzero(span_mask(9, bounds)), [0, 1, 2, 3, 4, 7, 8]
    )
    with pytest.raises(ValueError, match="outside the clip"):
        event_windows(9, [9], radius=1)


def test_gap_location_requires_full_observed_sides_and_preserves_the_center() -> None:
    valid = np.array([True, True, True, True, True, False, True, True, True, True])
    np.testing.assert_array_equal(valid_block_starts(valid, 3), [0, 1, 2, 6, 7])
    assert eligible_gap_anchors(valid, [0, 2, 2, 3, 5, 7, 9], 2) == (2,)
    assert eligible_gap_anchors(valid, [2, 7], 6) == ()
    np.testing.assert_array_equal(
        np.flatnonzero(span_mask(10, [event_gap(2, 2, "before")])), [0, 1]
    )
    np.testing.assert_array_equal(
        np.flatnonzero(span_mask(10, [event_gap(2, 2, "after")])), [3, 4]
    )


@pytest.mark.parametrize("seed", [17, 28])
def test_uniform_missing_rounds_half_up_and_removes_seeded_observations(
    annotation_with_estimate: BallSamples, seed: int
) -> None:
    reference = annotation_with_estimate
    expected_rng = np.random.default_rng(np.random.SeedSequence(seed))
    removal_order = expected_rng.permutation([0, 2, 3, 4, 5])

    for fraction, removed in ((0.3, 2), (0.5, 3), (0.6, 3)):
        sample = uniform_missing(reference, fraction, np.random.default_rng(seed))
        keep = np.array([True, False, True, True, True, True])
        keep[removal_order[:removed]] = False
        np.testing.assert_array_equal(sample.observed, keep)
        np.testing.assert_array_equal(sample.available, keep)
        np.testing.assert_array_equal(sample.positions[keep], reference.positions[keep])

    np.testing.assert_array_equal(
        reference.observed, [True, False, True, True, True, True]
    )
    assert reference.available.all()
    with pytest.raises(ValueError, match="Frame fractions"):
        uniform_missing(reference, -0.1, np.random.default_rng(seed))


def test_gaussian_error_preserves_masks_and_scales_the_same_xyz_draws(
    annotation: BallSamples,
) -> None:
    mild = gaussian_error(annotation, 0.25, np.random.default_rng(17))
    severe = gaussian_error(annotation, 0.5, np.random.default_rng(17))
    np.testing.assert_array_equal(severe.observed, annotation.observed)
    np.testing.assert_array_equal(severe.available, annotation.available)
    np.testing.assert_array_equal(severe.positions[1], annotation.positions[1])
    np.testing.assert_allclose(
        mild.positions[0], [1.2753156, 2.0846078, 4.865007], atol=1e-6
    )
    np.testing.assert_allclose(
        mild.positions[2], [5.6849394, 1.5263447, 1.0046595], atol=1e-6
    )
    np.testing.assert_allclose(
        severe.positions - annotation.positions,
        2 * (mild.positions - annotation.positions),
        atol=2e-6,
    )


def test_position_errors_preserve_both_masks_and_leave_estimates_at_their_coordinates(
    annotation_with_estimate: BallSamples,
) -> None:
    reference = annotation_with_estimate
    gaussian = gaussian_error(reference, 0.25, np.random.default_rng(17))
    outliers = outlier_error(reference, 1.0, 10.0, np.random.default_rng(17))

    for perturbed in (gaussian, outliers):
        np.testing.assert_array_equal(perturbed.observed, reference.observed)
        np.testing.assert_array_equal(perturbed.available, reference.available)
        np.testing.assert_array_equal(perturbed.positions[1], [-9, 4, 3])
        assert np.all(
            np.any(perturbed.positions != reference.positions, axis=1)[
                reference.observed
            ]
        )


@pytest.mark.parametrize("seed", [17, 28])
def test_outliers_use_seeded_observations_and_independent_signed_displacements(
    annotation_with_estimate: BallSamples, seed: int
) -> None:
    reference = annotation_with_estimate
    expected_rng = np.random.default_rng(np.random.SeedSequence(seed))
    selected = expected_rng.permutation([0, 2, 3, 4, 5])[:3]
    directions = expected_rng.standard_normal((3, 3))
    expected_offsets = [
        direction * (10.0 / hypot(*direction)) for direction in directions
    ]

    mild = outlier_error(reference, 0.1, 10.0, np.random.default_rng(seed))
    severe = outlier_error(reference, 0.5, 10.0, np.random.default_rng(seed))
    mild_changed = np.flatnonzero(np.any(mild.positions != reference.positions, axis=1))
    severe_changed = np.flatnonzero(
        np.any(severe.positions != reference.positions, axis=1)
    )

    np.testing.assert_array_equal(mild_changed, selected[:1])
    np.testing.assert_array_equal(severe_changed, np.sort(selected))
    np.testing.assert_array_equal(
        mild.positions[mild_changed], severe.positions[mild_changed]
    )
    actual_offsets = (
        severe.positions[selected].astype(np.float64) - reference.positions[selected]
    )
    np.testing.assert_allclose(actual_offsets, expected_offsets, atol=1e-6)
    np.testing.assert_array_equal(severe.available, reference.available)
