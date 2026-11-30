import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from src.tennis_scene.evaluation.ball3d.stages import (
    MissingStage,
    ReferenceSource,
    match_view,
    measure_stages,
    reference_views,
    source_radius_px,
)
from src.utils.geometry.triangulation import PinholeCamera


def test_2d_reference_prefers_annotations_and_keeps_unprojectable_views_missing() -> (
    None
):
    k = np.array([[20.0, 0.0, 5.0], [0.0, 10.0, 8.0], [0.0, 0.0, 1.0]])
    cameras = [
        PinholeCamera("a", k, np.eye(3), np.zeros(3)),
        PinholeCamera("b", k, np.eye(3), np.array([-1.0, 2.0, 0.0])),
    ]
    valid = np.array([True, True, True, False])
    points = np.array([[1, 2, 2], [1, 2, -2], [20, 2, 2], [1, 2, 2]], dtype=np.float32)
    annotations: NDArray[np.float32] = np.zeros((2, 4, 2), np.float32)
    annotations[0, 0] = [9, 19]
    annotations[1, 3] = [0, 0]

    coords, source = reference_views(
        annotations,
        np.array([[True, False, False, False], [False, False, False, True]]),
        BallSamples(points, valid, valid),
        cameras,
        (80, 60),
    )

    direct, projected, missing = (
        ReferenceSource.ANNOTATION_2D,
        ReferenceSource.PROJECTED_3D,
        ReferenceSource.UNAVAILABLE,
    )
    np.testing.assert_array_equal(
        source,
        [[direct, missing, missing, missing], [projected, missing, missing, direct]],
    )
    np.testing.assert_allclose(coords[0, 0], [9, 19])
    np.testing.assert_allclose(coords[1, 0], [5, 28])
    np.testing.assert_allclose(coords[1, 3], [0, 0])
    assert np.isnan(coords[source == missing]).all()


def test_source_radius_uses_diagonal_for_different_aspect_ratio() -> None:
    # The 4:3 source diagonal is 1800 px and the FHD diagonal is about 2202.91 px.
    assert source_radius_px(20.0, (1440, 1080)) == pytest.approx(16.34204)


def test_candidate_acceptance_requires_the_chosen_cell_and_keeps_loess_distinct() -> (
    None
):
    reference = np.tile([10.0, 10.0], (7, 1))
    candidate_px = np.array(
        [
            [[13, 14], [11, 11]],  # the selected peak is exactly 5 px away
            [[11, 11], [40, 20]],  # a different peak is selected
            [[11, 11], [40, 20]],  # LOESS moves outside the radius
            [[10, 10], [30, 20]],  # the only near slot is invalid
            [[11, 11], [40, 20]],  # accepted and remains near
            [[11, 11], [40, 20]],  # upstream accepted mask is false
            [[11, 11], [40, 20]],  # only the coordinate before LOESS is too far
        ],
        dtype=np.float32,
    )
    candidate_valid: NDArray[np.bool_] = np.ones((7, 2), bool)
    candidate_valid[3, 0] = False
    chosen = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [1, 0], [1, 0]], bool)
    before: NDArray[np.float32] = np.full((7, 2), 11, np.float32)
    before[-1] = [16, 10]
    after = np.array(
        [[11, 12], [11, 12], [16, 10], [11, 12], [11, 12], [11, 12], [11, 12]],
        np.float32,
    )

    matches = match_view(
        reference,
        candidate_px,
        candidate_valid,
        chosen,
        before,
        after,
        np.array([1, 1, 1, 1, 1, 0, 1], bool),
        source_radius_px(10.0, (960, 540)),
    )

    np.testing.assert_array_equal(matches.candidate, [1, 1, 1, 0, 1, 1, 1])
    np.testing.assert_array_equal(matches.accepted, [0, 0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(matches.selected_near, [1, 1, 0, 1, 1, 0, 1])


def test_stage_attribution_counts_each_absent_3d_once_and_keeps_large_errors() -> None:
    positions: NDArray[np.float32] = np.zeros((7, 3), np.float32)
    positions[3] = [3, 4, 0]
    # The last frame has two valid 2D references and no reference 3D.
    reference_valid = np.array([1, 1, 1, 1, 1, 1, 0], bool)
    reference = BallSamples(np.zeros_like(positions), reference_valid, reference_valid)
    detector = BallSamples(
        positions,
        np.array([0, 0, 0, 1, 0, 0, 0], bool),
        np.array([0, 0, 1, 1, 0, 0, 0], bool),  # fill is not observed
    )
    valid_2d = np.array([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1, 1]], bool)
    candidate = np.array([[1, 1, 1, 0, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1]], bool)
    accepted = np.array([[0, 1, 1, 0, 0, 1, 1], [0, 0, 1, 0, 0, 1, 1]], bool)

    result = measure_stages(reference, detector, valid_2d, candidate, accepted)

    np.testing.assert_array_equal(result.comparable, [1, 1, 1, 1, 0, 1, 0])
    np.testing.assert_array_equal(result.candidate_pair, [0, 1, 1, 0, 0, 1, 1])
    np.testing.assert_array_equal(result.accepted_pair, [0, 0, 1, 0, 0, 1, 1])
    np.testing.assert_array_equal(
        result.missing_stage,
        [
            MissingStage.CANDIDATE_2D,
            MissingStage.ACCEPTANCE_2D,
            MissingStage.RECONSTRUCTION_3D,
            MissingStage.NONE,
            MissingStage.NONE,
            MissingStage.RECONSTRUCTION_3D,
            MissingStage.NONE,
        ],
    )
    np.testing.assert_allclose(
        result.position_error_m, [np.nan, np.nan, np.nan, 5, np.nan, np.nan, np.nan]
    )
    with pytest.raises(ValueError, match="nested"):
        measure_stages(reference, detector, valid_2d, accepted, candidate)
