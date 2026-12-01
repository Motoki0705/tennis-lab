from dataclasses import replace

import numpy as np
import pytest

from src.tennis_scene.evaluation.player_pose.detection_bootstrap import (
    BootstrapPolicy,
    classify_interval,
    compare_recall,
)
from src.tennis_scene.evaluation.player_pose.scoring import (
    FrameKey,
    Predictions,
    ReferenceFrame,
    score_players,
)
from src.tennis_scene.evaluation.player_pose.temporal_detection import (
    FrameContext,
    ReferenceState,
    TemporalPolicy,
    evaluate_detections,
    prepare_reference,
)

POLICY = TemporalPolicy(2, (0.296, 1.179), 10, 0.10, 0.10, 0.50, 0.70, 0.50)
BOX = (20, 30, 80, 70)


def key(frame: int, camera: str = "cam1") -> FrameKey:
    return FrameKey("clip", camera, frame)


def ref(*boxes: tuple[int, int, int, int]) -> ReferenceFrame:
    n = len(boxes)
    return ReferenceFrame(
        np.arange(n) + 10,
        np.array(boxes, dtype=float).reshape(-1, 4),
        np.zeros((n, 17, 2)),
        np.zeros((n, 17), dtype=bool),
    )


def pred(*boxes: tuple[int, int, int, int]) -> Predictions:
    return Predictions(
        np.array(boxes, dtype=float).reshape(-1, 4), np.full(len(boxes), 0.875)
    )


def test_match_whole_frame_before_applying_size_strata() -> None:
    tall, short = (20, 15, 60, 105), (20, 25, 60, 95)
    frames = {key(0): ref(tall, short)}
    outputs = {key(0): pred(tall)}
    reference = prepare_reference(frames, {key(0): FrameContext(0, (320, 200))}, POLICY)
    result = evaluate_detections(reference, outputs, min_score=0.5)
    expected = score_players(frames, outputs)["overall"]["detection"][
        "recall_by_min_score"
    ]["0.5"]
    strata = result.report["strata"]
    assert strata["overall"]["recall"] == expected == {"0.50": 0.5, "0.75": 0.5}
    assert strata["small"]["references"] == 1
    assert strata["small"]["matches"] == {"0.50": 0, "0.75": 0}
    assert strata["medium"]["matches"] == {"0.50": 1, "0.75": 1}
    with pytest.raises(ValueError, match="exact fixed image cohort"):
        evaluate_detections(reference, {})


def test_unknown_reference_and_planned_gap_censor_runs_and_ids() -> None:
    indices = (0, 2, 3, 5, 7, 9, 11, 13, 17, 19)
    frames = {key(i): ref() if i == 7 else ref(BOX) for i in indices}
    context = {key(i): FrameContext(i / 10, (320, 200)) for i in indices}
    context[key(7)] = replace(
        context[key(7)], states={10: ReferenceState.INSUFFICIENT_IN_IMAGE}
    )
    matched = {0: 3, 3: 8, 11: 2, 19: 5}
    outputs = {key(i): pred(BOX) if i in matched else pred() for i in indices}
    ids = {
        key(i): np.array([matched[i]] if i in matched else [], dtype=np.int64)
        for i in indices
    }
    cohort = prepare_reference(frames, context, POLICY)
    result = evaluate_detections(cohort, outputs, track_ids=ids).report
    temporal = result["temporal_by_start_or_end_stratum"]["overall"]
    runs = temporal["miss_runs"]
    assert (
        runs["all_runs"],
        runs["completed"],
        runs["left_censored"],
        runs["right_censored"],
    ) == (5, 1, 2, 2)
    assert runs["missed_scoring_samples"]["max"] == 1
    assert runs["seconds_first_miss_to_next_hit"]["p95"] == pytest.approx(0.1)
    recoveries = temporal["reference_state_recovery"]["insufficient_in_image"]
    assert recoveries["opportunities"] == 1
    assert recoveries["seconds_to_hit"]["median"] == pytest.approx(0.2)
    identity = result["identity"]
    assert (identity["matched_observations_with_id"], identity["id_consistency"]) == (
        4,
        0.25,
    )
    assert (identity["switches"], identity["adjacent_matched_transitions_with_id"]) == (
        0,
        0,
    )
    assert (
        identity["fragmentations"],
        identity["recapture_id_changes"],
        identity["between_match_intervals_with_id"],
    ) == (1, 1, 1)


def test_contiguous_crossing_counts_distinct_merged_and_duplicate_boxes() -> None:
    left, right = (10, 20, 30, 60), (20, 20, 40, 60)
    frames = {key(0): ref(left, right), key(2): ref(right, left)}
    context = {k: FrameContext(k.source_frame / 30, (320, 200)) for k in frames}
    reference = prepare_reference(frames, context, POLICY)
    outputs = {key(0): pred((10, 20, 40, 60)), key(2): pred(right, left, right)}
    report = evaluate_detections(reference, outputs).report
    crossing = report["crossing"]
    assert crossing["episodes"] == 1
    assert crossing["pair_samples"] == 2
    assert crossing["independent_box_rate"] == 0.5
    assert (
        crossing["merged_pair_samples"]
        == crossing["merged_candidates_within_pair_samples"]
        == 1
    )
    assert report["duplicates"]["candidates"] == 1
    assert report["duplicates"]["matched_players"] == 3


def test_fast_changes_of_position_and_scale_have_zero_residual_when_followed() -> None:
    frames = {
        key(0): ref(BOX),
        key(2): ref((70, 50, 110, 150)),
        key(3): ref((160, 20, 240, 100)),
    }
    context = {k: FrameContext(k.source_frame / 30, (400, 200)) for k in frames}
    cohort = prepare_reference(frames, context, POLICY)
    outputs = {
        k: Predictions(frame.boxes_xyxy, np.ones(1)) for k, frame in frames.items()
    }
    report = evaluate_detections(cohort, outputs).report
    assert report["strata"]["motion_fast"]["references"] == 2
    assert report["strata"]["motion_unknown"]["references"] == 1
    residuals = report["temporal_by_start_or_end_stratum"]["motion_fast"]["residuals"]
    assert residuals["eligible_pairs"] == residuals["matched_pairs"] == 2
    for field in (
        "center_displacement_error_in_heights",
        "absolute_delta_log_width_ratio",
        "absolute_delta_log_height_ratio",
    ):
        assert residuals[field]["max"] == 0


@pytest.mark.parametrize(
    ("candidate", "baseline", "difference", "interval", "judgement"),
    [
        ([True, True], [False, False], 100.0, [100.0, 100.0], "superior"),
        ([False, False], [True, True], -100.0, [-100.0, -100.0], "inferior"),
        ([False, True], [False, True], 0.0, [0.0, 0.0], "equivalent"),
        ([False, True], [True, False], 0.0, [-100.0, 100.0], "inconclusive"),
    ],
)
def test_bootstrap_resamples_paired_camera_clusters(
    candidate: list[bool],
    baseline: list[bool],
    difference: float,
    interval: list[float],
    judgement: str,
) -> None:
    frames = {key(2, camera): ref(BOX) for camera in ("cam1", "cam2")}
    cohort = prepare_reference(
        frames, dict.fromkeys(frames, FrameContext(0.1, (320, 200))), POLICY
    )
    outcomes = {
        "candidate": np.column_stack((candidate, candidate)),
        "b-base": np.column_stack((baseline, baseline)),
        "a-base": np.column_stack((baseline, baseline)),
    }
    report = compare_recall(
        cohort,
        outcomes,
        ("b-base", "a-base"),
        ("overall",),
        BootstrapPolicy(1000, 2707, 1),
    )
    cut = report["strata"]["overall"]["recall_by_iou"]["0.75"]
    assert report["strata"]["overall"]["clusters"] == 2
    assert cut["baseline"] == "a-base"
    assert cut["conditions"]["candidate"] == {
        "difference_pp": difference,
        "interval_95_pp": interval,
        "judgement": judgement,
    }


def test_sign_decision_precedes_equivalence_margin() -> None:
    assert classify_interval(0.1, 0.9, 1.0) == "superior"
    assert classify_interval(-0.9, -0.1, 1.0) == "inferior"
    assert classify_interval(-0.9, 0.9, 1.0) == "equivalent"
    assert classify_interval(-1.0, 0.0, 1.0) == "inconclusive"
