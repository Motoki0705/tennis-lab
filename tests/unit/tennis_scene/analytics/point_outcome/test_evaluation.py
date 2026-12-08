from __future__ import annotations

from pathlib import Path

import pytest

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.point_outcome.evaluation import (
    Prediction,
    evaluate,
    outcome_statistics,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruth,
    GroundTruthPoint,
)
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome
from src.utils.tennis_scoring import CourtEnd
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture


def test_split_gap_abstention_and_a_b_metrics_have_separate_denominators(
    tmp_path: Path,
) -> None:
    asset = make_ingest_fixture(tmp_path, full_match=True)
    release = read_annotated_match(asset.root, manifest_sha256=asset.manifest_sha256)
    video = read_scores(release, asset.match_directory, asset.resolver())
    predictions = {}
    truth = {}
    splits = ("train", "val")
    for index, scored in enumerate(video.clips):
        clip = scored.annotated_clip
        truth[clip.clip_id] = GroundTruthPoint(
            terminal_cause=(
                "out_long" if index == 1 else "unknown" if index == 4 else "net_error"
            ),
            cause_detail=None,
            winner_side=1,
            deciding_contact_event_id=None,
            terminal_event_id=None,
            terminal_frame=None if index == 4 else 24,
            terminal_time_s=None if index == 4 else 0.8,
            confidence="low" if index == 1 else "high",
            provenance="ai_draft",
            winner_consistency="consistent",
            undetermined_reason="clip_truncated" if index == 4 else None,
        )
        if clip.split not in splits:
            continue
        outcome = (
            PointOutcome(
                terminal_cause="net_error",
                server_side=1,
                winner_side=1,
                terminal_frame=21,
                terminal_time_s=0.7,
            )
            if index == 0
            else PointOutcome(hold_reason="tracking_gap")
        )
        predictions[clip.clip_id] = Prediction(
            clip.clip_id,
            "point",
            scored.match_point_key,
            "rule-v1",
            "annotation_oracle",
            "0" * 64,
            {},
            outcome,
        )

    report = evaluate(
        video,
        {"annotation_oracle": predictions},
        splits,
        GroundTruth("0" * 64, "fixture", truth),
    )
    assert {row["clip_id"] for row in report["rows"]} == predictions.keys()
    combined = report["metrics"]["overall"]
    points = combined["point_outcome"]["annotation_oracle"]
    assert points["point_count"] == 6
    assert points["cause_by_label"]["net_error"]["tp"] == 1
    assert points["cause_by_label"]["net_error"]["fn"] == 3
    assert points["cause_macro_f1"] == 0.2
    assert points["unknown_gt_cause_count"] == 1
    assert points["cause"]["reference_count"] == 5
    assert points["terminal_time"]["reference_count"] == 5
    assert points["terminal_time"]["missing_reference_count"] == 1
    assert points["terminal_time"]["paired_count"] == 1
    assert points["terminal_time"]["absolute_error_frames"]["median"] == 3
    high = combined["point_outcome_high_confidence"]["annotation_oracle"]
    assert high["point_count"] == 5
    assert high["cause_macro_f1"] == 0.4
    assert high["winner_side"]["reference_count"] == 5
    a_scores, b_scores = (
        combined["score_chain"]["A"],
        combined["score_chain"]["B/annotation_oracle"],
    )
    assert a_scores["P0"]["after_score"]["correct"] == 2
    assert a_scores["P2"]["after_score"]["correct"] == 6
    assert b_scores["P2"]["after_score"]["correct"] == 1
    assert b_scores["P2"]["unknown_count"] == 5
    assert not report["chain_match_complete"]["A"]["P2"]


def test_terminal_error_quantiles_use_absolute_offsets_in_each_timebase() -> None:
    points = [
        (
            {
                "winner_side": 1,
                "terminal_cause": "net_error",
                "terminal_frame": 120 + offset,
                "terminal_time_s": (120 + offset) / fps,
                "hold_reason": None,
                "cause_hold_reason": None,
            },
            {
                "winner_side": 1,
                "terminal_gt": {
                    "terminal_cause": "net_error",
                    "terminal_frame": 120,
                    "terminal_time_s": 120 / fps,
                },
            },
        )
        for offset, fps in [(-3, 60), (9, 30), (15, 75)]
    ]
    time = outcome_statistics(points)["terminal_time"]
    assert time["absolute_error_frames"] == pytest.approx(
        {"median": 9, "p90": 13.8, "max": 15}
    )
    assert time["absolute_error_s"] == pytest.approx(
        {"median": 0.2, "p90": 0.28, "max": 0.3}
    )


def test_wrong_emitted_counts_propagate_until_an_anchor(tmp_path: Path) -> None:
    asset = make_ingest_fixture(tmp_path, full_match=True)
    release = read_annotated_match(asset.root, manifest_sha256=asset.manifest_sha256)
    video = read_scores(release, asset.match_directory, asset.resolver())
    predictions = {}
    for index, scored in enumerate(video.clips):
        clip_id = scored.annotated_clip.clip_id
        score = scored.confirmed
        assert score is not None
        # One wrong winner, a subsequent correct one, then a missing winner.
        a_side: CourtEnd = 1 if score.server == "A" else -1
        outcome = (
            PointOutcome(
                terminal_cause="net_error",
                server_side=1,
                winner_side=(-a_side if index == 0 else a_side),
            )
            if index != 2
            else PointOutcome(hold_reason="tracking_gap")
        )
        predictions[clip_id] = Prediction(
            clip_id,
            "point",
            scored.match_point_key,
            "rule-v1",
            "annotation_oracle",
            "0" * 64,
            {},
            outcome,
        )

    result = evaluate(video, {"annotation_oracle": predictions}, ("train", "val", "test"), None)
    policies = result["metrics"]["overall"]["score_chain"]["B/annotation_oracle"]
    assert policies["P0"]["wrong_emitted_after_streak_lengths"] == [2]
    assert policies["P0"]["non_exact_after_streak_lengths"] == [8]
    assert policies["P2"]["non_exact_after_streak_lengths"] == [3]
    assert policies["P2"]["anchor_recovery_rate"] == 1.0
