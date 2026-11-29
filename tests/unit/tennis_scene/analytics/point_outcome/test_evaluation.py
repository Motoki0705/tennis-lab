from __future__ import annotations

from pathlib import Path

from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.point_outcome.evaluation import Prediction, evaluate
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruth,
    GroundTruthPoint,
)
from src.tennis_scene.analytics.point_outcome.rules import CourtSide, PointOutcome
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture


def test_split_gap_abstention_and_a_b_metrics_have_separate_denominators(
    tmp_path: Path,
) -> None:
    asset = make_ingest_fixture(tmp_path, full_match=True)
    release = read_v4(
        asset.root, manifest_sha256=asset.manifest_sha256, verify_scene_exports=False
    )
    video = read_scores(release, asset.projects, asset.resolver())
    predictions = {}
    truth = {}
    splits = ("train", "val")
    for index, scored in enumerate(video.clips):
        clip = scored.v4
        truth[clip.clip_id] = GroundTruthPoint(
            "net_error", None, 1, 24, 0.8, "human_reviewed", "consistent", None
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
            "oracle_v4",
            "0" * 64,
            {},
            outcome,
        )

    report = evaluate(
        video,
        {"oracle_v4": predictions},
        splits,
        GroundTruth("0" * 64, "fixture", truth),
    )
    assert {row["clip_id"] for row in report["rows"]} == predictions.keys()
    combined = report["metrics"]["overall"]
    points = combined["point_outcome"]["oracle_v4"]
    assert points["point_count"] == 5
    assert points["cause_by_label"]["net_error"]["tp"] == 1
    assert points["cause_by_label"]["net_error"]["fn"] == 4
    assert points["terminal_time"]["paired_count"] == 1
    a_scores, b_scores = (
        combined["score_chain"]["A"],
        combined["score_chain"]["B/oracle_v4"],
    )
    assert a_scores["P0"]["after_score"]["correct"] == 2
    assert a_scores["P2"]["after_score"]["correct"] == 5
    assert b_scores["P2"]["after_score"]["correct"] == 1
    assert b_scores["P2"]["unknown_count"] == 4
    assert not report["chain_match_complete"]["A"]["P2"]


def test_wrong_emitted_counts_propagate_until_an_anchor(tmp_path: Path) -> None:
    asset = make_ingest_fixture(tmp_path, full_match=True)
    release = read_v4(asset.root, manifest_sha256=asset.manifest_sha256)
    video = read_scores(release, asset.projects, asset.resolver())
    predictions = {}
    for index, scored in enumerate(video.clips):
        clip_id = scored.v4.clip_id
        score = scored.confirmed
        assert score is not None
        # One wrong winner, a subsequent correct one, then a missing winner.
        a_side: CourtSide = 1 if score.server == "A" else -1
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
            "oracle_v4",
            "0" * 64,
            {},
            outcome,
        )

    result = evaluate(video, {"oracle_v4": predictions}, ("train", "val", "test"), None)
    policies = result["metrics"]["overall"]["score_chain"]["B/oracle_v4"]
    assert policies["P0"]["wrong_emitted_after_streak_lengths"] == [2]
    assert policies["P0"]["non_exact_after_streak_lengths"] == [7]
    assert policies["P2"]["non_exact_after_streak_lengths"] == [3]
    assert policies["P2"]["anchor_recovery_rate"] == 1.0
