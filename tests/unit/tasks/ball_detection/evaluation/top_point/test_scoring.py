"""Hand-computed aggregation, miss handling and clip-level intervals."""

from dataclasses import replace

import numpy as np
import pytest

from src.tasks.ball_detection.evaluation.top_point import scoring
from src.tasks.ball_detection.evaluation.top_point.cases import Case
from src.tasks.ball_detection.evaluation.top_point.predictions import (
    PredictionSet,
    TopPoints,
)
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
    result = scoring._recovery_report([a], [b], None)
    assert result["clip_mean"]["value"] == pytest.approx(0.75)
    assert result["pooled"] == pytest.approx(3 / 4)
    assert result["counts"] == dict(both_found=0, only_baseline=3, only_candidate=3, neither=1)


# Two clips, three views. Errors in px; 0 is found and 100 is missed.
VIEWS = {("x", "cam0"): 4, ("x", "cam1"): 2, ("y", "cam0"): 2}
CASES = tuple(
    Case(*key, np.arange(count), np.zeros((count, 2)), "0" * 64, count, 60.0) for key, count in VIEWS.items()
)
FAR = {("x", "cam0"): [1, 2], ("x", "cam1"): [], ("y", "cam0"): [0, 1]}
STRATA = {
    key: {"court_half": np.where(np.isin(np.arange(count), FAR[key]), "far", "near")}
    for key, count in VIEWS.items()
}


def run(name: str, *errors) -> PredictionSet:
    """One seed whose errors are listed per view; its name stands for its checkpoint."""
    points = {
        key: TopPoints(np.arange(len(error)), np.array([[e, 0] for e in error], np.float32),
                       np.full(len(error), 0.5, np.float32), np.ones(len(error), bool))
        for key, error in zip(VIEWS, errors, strict=True)
    }
    manifest = dict(model=name, checkpoint=dict(path=name, sha256=name), settings={}, commit="",
                    uncommitted_source=False, run_id=None)
    return PredictionSet(manifest, name, points)


BASELINE = run("a42", [0, 100, 100, 0], [0, 0], [100, 100]), run("a43", [0, 0, 0, 0], [0, 0], [0, 100])
CANDIDATE = run("b42", [100, 0, 100, 0], [100, 0], [0, 100]), run("b43", [0, 0, 0, 0], [0, 100], [0, 0])
OTHER = run("other", [100, 0, 100, 100], [0, 0], [100, 100])
PRIOR = run("prior", [500, 0, 500, 500], [500, 500], [500, 500])


def compare(baseline=BASELINE, candidate=CANDIDATE):
    return scoring.compare(baseline, candidate, CASES, STRATA, reference=PRIOR, also_missed_by=[OTHER])["groups"]


def test_seeds_are_averaged_inside_each_clip_before_clips_are_resampled():
    row = compare()["overall"]
    # Clip x: seeds (0.5 + 1) / 2 and 1; clip y: 0 and 0.5.
    assert row["baseline"]["within_64px"]["value"] == pytest.approx((0.875 + 0.25) / 2)
    assert row["candidate"]["within_64px"]["value"] == pytest.approx((0.625 + 0.75) / 2)
    difference = row["difference"]["within_64px"]
    assert (difference["value"], difference["clips"]) == (pytest.approx(0.125), 2)
    assert difference["ci95"] == pytest.approx([-0.25, 0.5])  # four seeds do not add clips


def test_recovery_averages_every_seed_pair_and_leaves_out_a_seed_without_misses():
    row = compare()["overall"]
    # Clip x is only missed by a42: (0.5 + 1) / 2. Clip y: (0.5 + 1 + 0 + 1) / 4.
    assert row["recovery"]["clip_mean"]["value"] == pytest.approx((0.75 + 0.625) / 2)
    assert row["recovery"]["without_misses"] == [
        dict(views=["x/cam1"], clips=[]), dict(views=["x/cam0", "x/cam1"], clips=["x"]),
    ]
    assert (row["recovery"]["run_pairs"], row["recovery"]["pooled"]) == (4, pytest.approx(7 / 10))
    assert row["reference_recovery"]["clip_mean"]["value"] == pytest.approx((0.5 + 0) / 2)
    assert row["recovery_minus_reference"]["value"] == pytest.approx((0.25 + 0.625) / 2)
    assert row["recovery_minus_reference"]["ci95"] == pytest.approx([0.25, 0.625])


def test_joint_misses_are_the_points_that_every_detector_missed():
    joint = compare()["overall"]["joint_misses"]
    # With a42: point 2 of x and both of y. With a43: only point 1 of y.
    assert joint["recovery"]["clip_mean"]["value"] == pytest.approx((0.5 + 0.625) / 2)
    assert joint["recovery"]["counts"] == dict(both_found=17, only_baseline=7, only_candidate=5, neither=3)
    assert joint["reference_recovery"]["clip_mean"]["value"] == 0
    assert "joint_misses" not in scoring.compare(BASELINE, CANDIDATE, CASES, STRATA)["groups"]["overall"]


def test_scenes_and_cameras_have_their_own_paired_intervals():
    groups = compare()
    far = groups["court_half/far"]
    assert (far["points"], far["difference"]["within_64px"]["value"]) == (4, pytest.approx((0.25 + 0.5) / 2))
    assert far["difference"]["within_64px"]["ci95"] == pytest.approx([0.25, 0.5])
    camera = groups["camera/cam1"]  # one clip, never missed by the baseline
    assert camera["difference"]["within_64px"] == dict(value=-0.5, ci95=None, clips=1)
    assert camera["recovery"]["clip_mean"] == dict(value=None, ci95=None, clips=0)
    assert camera["recovery"]["pooled"] is None
    assert camera["recovery"]["without_misses"] == [dict(views=["x/cam1"], clips=["x"])] * 2


def test_repeating_the_predictions_of_one_seed_changes_no_clip_average():
    copies = [replace(BASELINE[0], manifest=dict(BASELINE[0].manifest, checkpoint=dict(sha256=n))) for n in "pq"]
    one, two = compare(BASELINE[:1])["overall"], compare(copies)["overall"]
    assert one["difference"] == two["difference"]
    assert one["difference"]["within_64px"]["value"] == pytest.approx((-0.125 + 0.75) / 2)
    assert one["recovery"]["clip_mean"] == two["recovery"]["clip_mean"]
    assert one["recovery"]["clip_mean"]["value"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="its own checkpoint"):
        compare([BASELINE[0], BASELINE[0]])
