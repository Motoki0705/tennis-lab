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


BASELINE = (run("a-s42", [0, 100, 100, 0], [0, 0], [100, 100]), run("a-s43", [0, 0, 0, 0], [0, 0], [0, 100]))
CANDIDATE = (run("b_s42", [100, 0, 100, 0], [100, 0], [0, 100]), run("b_s43", [0, 0, 0, 0], [0, 100], [0, 0]))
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
    # Clip x is only missed by a-s42: (0.5 + 1) / 2. Clip y: (0.5 + 1 + 0 + 1) / 4.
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
    # With a-s42: point 2 of x and both of y. With a-s43: only point 1 of y.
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
    copies = [replace(BASELINE[0], manifest=dict(BASELINE[0].manifest, checkpoint=dict(path=n, sha256=n))) for n in "pq"]
    one, two = compare(BASELINE[:1])["overall"], compare(copies)["overall"]
    assert one["difference"] == two["difference"]
    assert one["difference"]["within_64px"]["value"] == pytest.approx((-0.125 + 0.75) / 2)
    assert one["recovery"]["clip_mean"] == two["recovery"]["clip_mean"]
    assert one["recovery"]["clip_mean"]["value"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="its own checkpoint"):
        compare([BASELINE[0], BASELINE[0]])


def x3d(model: str, weights: str, **detection) -> dict:
    """What the predictions of E001 and E003 record: the scene settings name the weights."""
    detector = {"model_type": "x3d_csn_dpt", "num_frames": 32, "window_stride": 16, "checkpoint": weights,
                "candidates": {"max_candidates": 8, "nms_kernel": 5}, **detection}
    settings = dict(source="scene_pipeline", config="pipeline_x3d_dpt", ball_detection=detector,
                    score_threshold_applied=False)
    return dict(model=model, checkpoint=dict(path=f"/scene/{weights}", sha256=weights), settings=settings)


def vjepa(seed: int, /, **settings) -> dict:
    """What the predictions of E002 record: every run calls its weights decoder.pt."""
    recorded = dict(source="vjepa_decoder", features="m001-vjepa21-g-v1", batch_pairs=64, **settings)
    return dict(model=f"vjepa21g-dpt-s{seed}", settings=recorded,
                checkpoint=dict(path=f"/fit-s{seed}/decoder.pt", sha256=f"decoder-{seed}"))


E001 = x3d("x3d_csn_dpt", "x3d-csn-dpt-T32-common-u10000-scene.pt")
E003 = [x3d(f"x3d_csn_dpt_e003_s{seed}", f"x3d-dpt-e003-s{seed}.pt") for seed in (42, 43)]


def compare_sides(baseline: list[dict], candidate: list[dict]):
    """The same predictions everywhere, so only the manifests can stop the comparison."""
    return compare(*([replace(OTHER, manifest={**OTHER.manifest, **m}) for m in side]
                     for side in (baseline, candidate)))


@pytest.mark.parametrize("side", [
    [E001], E003, [vjepa(42), vjepa(43)],
    [vjepa(42, seed=42, updates=3200), vjepa(43, seed=43, updates=3200)],
], ids=["E001", "E003", "E002", "recorded-seed"])
def test_training_seeds_of_one_detector_are_compared(side):
    for result in (compare_sides(side, [E001]), compare_sides([E001], side)):
        assert result["overall"]["difference"]["within_64px"]["value"] == 0


@pytest.mark.parametrize(("other", "differences"), [
    # Fine-tuning changes nothing in the settings, so only the name tells the two apart.
    (E001, "model: 'x3d_csn_dpt_e003' and 'x3d_csn_dpt'"),
    (x3d("x3d_csn_dpt_e003_s43", "s43.pt", window_stride=8), "settings.ball_detection.window_stride: 16 and 8"),
    (x3d("x3d_csn_dpt_e003_s43", "s43.pt", candidates={"max_candidates": 8}),
     "settings.ball_detection.candidates.nms_kernel: 5 and '<absent>'"),
    # Only a run's own weights may differ; those of a second model are a setting like any other.
    (x3d("x3d_csn_dpt_e003_s43", "s43.pt", teacher={"checkpoint": "other.pt"}),
     "settings.ball_detection.teacher.checkpoint: '<absent>' and 'other.pt'"),
], ids=["before-fine-tuning", "nested-setting", "missing-setting", "another-checkpoint"])
def test_runs_of_different_detectors_are_not_averaged_as_seeds(other, differences):
    for name, sides in (("baseline", ([E003[0], other], [E001])), ("candidate", ([E001], [E003[0], other]))):
        with pytest.raises(ValueError) as error:
            compare_sides(*sides)
        assert str(error.value).startswith(f"{name}: x3d_csn_dpt_e003_s42 and {other['model']} are not")
        assert str(error.value).endswith(f"They differ in {differences}")


def test_every_difference_between_two_kinds_or_training_lengths_is_named():
    # E002 and E003 do not record their updates; the check applies once a producer does.
    with pytest.raises(ValueError, match="They differ in settings.updates: 3200 and 1600$"):
        compare_sides([E001], [vjepa(42, updates=3200), vjepa(43, updates=3200), vjepa(44, updates=1600)])
    with pytest.raises(ValueError) as error:
        compare_sides([vjepa(42), E003[0]], [E001])
    for item in ("model: ", "settings.source: 'vjepa_decoder' and 'scene_pipeline'", "settings.features: "):
        assert item in str(error.value)
