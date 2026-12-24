"""Forced top points and the rejected states of the shared prediction format."""

from dataclasses import replace

import numpy as np
import pytest

from src.tasks.ball_detection.evaluation.top_point.predictions import (
    TopPoints,
    top_candidates,
)


def test_top_candidate_is_kept_at_any_score_and_absence_is_explicit():
    xy: np.ndarray = np.arange(16, dtype=np.float32).reshape(4, 2, 2)
    score = np.array([[0.9, 0.95], [0.01, 0.02], [0.0, 0.0], [0.4, 0.4]], np.float32)
    valid = np.array([[True, False], [True, True], [False, False], [True, True]])
    top = top_candidates(xy, score, valid, np.array([0, 1, 2, 3]))
    assert top.valid.tolist() == [True, True, False, True]
    np.testing.assert_array_equal(top.xy[[0, 1, 3]], [[0, 1], [6, 7], [12, 13]])
    assert np.isnan(top.xy[2]).all()
    np.testing.assert_allclose(top.score, [0.9, 0.02, 0, 0.4])
    selected = top_candidates(xy, score, valid, np.array([1, 3]))
    np.testing.assert_array_equal(selected.xy, [[6, 7], [12, 13]])


def points() -> TopPoints:
    return TopPoints(
        np.array([0, 2, 3]), np.array([[-0.5, 0], [1919, 1079], [np.nan, np.nan]], np.float32),
        np.array([1, 0, 0], np.float32), np.array([True, True, False]),
    )


@pytest.mark.parametrize("change", [
    dict(frame=np.array([0, 2, 2])),
    dict(frame=np.array([0, 2, 3], np.int32)),
    dict(xy=np.array([[0, 0], [1919.5, 0], [np.nan, np.nan]], np.float32)),
    dict(xy=np.array([[0, 0], [np.nan, 0], [np.nan, np.nan]], np.float32)),
    dict(xy=np.zeros((3, 2), np.float32)),
    dict(score=np.array([1.1, 0, 0], np.float32)),
    dict(score=np.array([1, 0, 0.1], np.float32)),
    dict(valid=np.ones(3, np.uint8)),
], ids=["repeated-frame", "frame-dtype", "outside", "nan", "position-without-candidate",
        "score-range", "score-without-candidate", "valid-dtype"])
def test_inconsistent_predictions_are_rejected(change):
    assert points().valid.sum() == 2
    with pytest.raises(ValueError):
        replace(points(), **change)
