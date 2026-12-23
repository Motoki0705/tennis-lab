"""Hand-computed aggregation, miss handling and clip-level intervals."""

import numpy as np
import pytest

from src.tasks.ball_detection.evaluation.top_point import scoring
from src.tasks.ball_detection.evaluation.top_point.predictions import TopPoints
from src.tasks.ball_detection.evaluation.top_point.scoring import Scored

INF = float("inf")


def view(errors, *, scores=None, index=None) -> Scored:
    error = np.array(errors, float)
    return Scored(
        np.arange(len(error)) if index is None else np.array(index),
        error,
        np.full(len(error), 0.5) if scores is None else np.array(scores, float),
        np.isfinite(error),
    )


def test_views_and_clips_weigh_equally_regardless_of_their_point_counts():
    row = scoring.summarize({
        ("a", "cam0"): view([64.0]),  # the radius itself counts as found
        ("a", "cam1"): view([64.01, 100, 100]),
        ("b", "cam0"): view([0, 20]),
    })
    assert row["clip_mean"]["within_64px"]["value"] == pytest.approx(0.75)  # (0.5 + 1) / 2
    assert row["clip_mean"]["within_20px"]["value"] == pytest.approx(0.5)
    assert row["pooled"]["within_64px"] == pytest.approx(3 / 6)
    assert (row["points"], row["views"], row["clip_mean"]["within_64px"]["clips"]) == (6, 3, 2)


def test_missing_candidate_is_a_miss_and_never_shortens_the_error_distribution():
    prediction = TopPoints(
        np.arange(4), np.array([[0, 0], [3, 4], [np.nan, np.nan], [0, 9]], np.float32),
        np.array([0.1, 0.2, 0.0, 0.3], np.float32), np.array([True, True, False, True]),
    )
    scored = scoring.score_points(prediction, np.array([1, 2, 3]), np.zeros((3, 2)))
    assert scored.error.tolist() == [5, INF, 9]
    row = scoring.summarize({("a", "cam0"): scored})
    assert row["no_candidate"] == 1
    assert row["pooled"]["within_64px"] == pytest.approx(2 / 3)
    assert row["pooled"]["median_px"] == 9
    assert row["pooled"]["p90_px"] is None  # it falls on the missing candidate
    assert row["clip_mean"]["p90_px"]["value"] is None


def test_interval_resamples_clips_rather_than_points():
    scores = {("a", "cam0"): view([0] * 500), ("b", "cam0"): view([100] * 500)}
    found = scoring.summarize(scores)["clip_mean"]["within_64px"]
    assert (found["value"], found["ci95"]) == (0.5, [0.0, 1.0])  # 1000 points, two clips
    assert scoring.summarize({("a", "cam0"): view([0, 100])})["clip_mean"]["within_64px"]["ci95"] is None


def test_paired_interval_removes_the_variation_shared_by_a_clip():
    a, b = {"x": 0.0, "y": 0.5, "z": 0.9}, {"z": 1.0, "y": 0.6, "x": 0.1}
    difference = scoring.paired(a, b)
    assert difference["value"] == pytest.approx(0.1)
    assert difference["ci95"] == pytest.approx([0.1, 0.1])
    with pytest.raises(ValueError, match="same clips"):
        scoring.paired(a, {"x": 0.1})


def test_pair_slots_follow_the_30_hz_index():
    scores = {("a", "cam0"): view([1, 100, 2], index=[0, 1, 4])}
    masks = scoring.pair_masks(scores)
    assert scoring.summarize(scores, masks["pair/first"])["pooled"]["within_64px"] == 1
    assert scoring.summarize(scores, masks["pair/second"])["pooled"]["within_64px"] == 0


def test_groups_skip_views_without_points_and_keep_unknown_labels():
    scores = {("a", "cam0"): view([1, 100]), ("b", "cam0"): view([1], index=[2])}
    strata = {key: {"court_half": np.array(["near", "far", "unknown"])} for key in scores}
    groups = scoring.label_masks(scores, strata)
    assert sorted(groups) == ["court_half/far", "court_half/near", "court_half/unknown"]
    far = scoring.summarize(scores, groups["court_half/far"])
    assert (far["points"], far["views"], far["clip_mean"]["within_64px"]["value"]) == (1, 1, 0)


def test_wrong_rate_counts_only_accepted_points():
    table = scoring.threshold_table({
        ("a", "cam0"): view([1, 100, 100, 1], scores=[0.9, 0.55, 0.1, 0.1]),
        ("b", "cam0"): view([INF], scores=[0.0]),
    })
    rows = {row["threshold"]: row for row in table}
    # The frame without a candidate is not accepted even at threshold zero.
    assert rows[0.0]["pooled"] == dict(points=5, accepted=4, wrong=2, accepted_rate=0.8, wrong_rate=0.5)
    assert rows[0.5]["pooled"]["wrong_rate"] == pytest.approx(0.5)
    assert rows[0.5]["accepted_rate"]["value"] == pytest.approx(0.25)
    assert rows[0.6]["pooled"]["wrong_rate"] == 0


def test_recovery_is_conditioned_on_the_misses_of_the_first_detector():
    a = {("a", "cam0"): view([1, 100, INF]), ("a", "cam1"): view([1, 1]), ("b", "cam0"): view([65, 65])}
    b = {("a", "cam0"): view([500, 10, 200]), ("a", "cam1"): view([500, 500]), ("b", "cam0"): view([64, 1])}
    rates = scoring.recovery(a, b, None)
    assert rates == {("a", "cam0"): 0.5, ("b", "cam0"): 1.0}  # cam1 of clip a has nothing to recover
    result = scoring._recovery_report(a, b, None)
    assert result["clip_mean"]["value"] == pytest.approx(0.75)
    assert result["pooled"] == pytest.approx(3 / 4)
    assert result["counts"] == dict(both_found=0, only_baseline=3, only_candidate=3, neither=1)
