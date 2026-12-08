"""Stored Auto point evaluation: rebuilt outcomes, serve matching and components."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo
from src.tennis_scene.analytics.point_outcome.auto_point import stored_outcome
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruth,
)
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.point_outcome.stored import (
    SERVE_MATCH_WINDOW_S,
    PersistedAttempt,
    PersistedClip,
    PersistedPoint,
    PersistedRun,
    evaluate_persisted,
    match_serves,
)
from tests.support.tennis_scene.analytics_ingest import digest, write_json
from tests.support.tennis_scene.analytics_outcome_gt import load_ground_truth


@pytest.mark.parametrize(
    ("reference", "predicted", "pairs"),
    [
        # Each reference serve takes its nearest unused detection.
        ([10, 20], [11, 19, 60], {0: 0, 1: 1}),
        ([10], [15], {0: 0}),
        ([10], [16], {}),
        # A detection between two serves goes to the closer one only.
        ([10, 14], [13], {1: 0}),
    ],
)
def test_serves_pair_one_to_one_nearest_first_within_the_window(
    reference: list[int], predicted: list[int], pairs: dict[int, int]
) -> None:
    assert match_serves(reference, predicted, 5) == pairs


def _prediction(outcome: PointOutcome, **changes: Any) -> dict[str, Any]:
    evidence = asdict(outcome)
    columns = {
        name: evidence.pop(name)
        for name in ("terminal_cause", "winner_side", "terminal_frame", "terminal_time_s")
    }
    return {
        "id": 7,
        "input_mode": "auto_events",
        **columns,
        "evidence_json": {**evidence, "input_events": [], "retry_candidates": []},
        **changes,
    }


def test_stored_outcome_rebuilds_the_rule_outcome_and_rejects_partial_rows() -> None:
    outcome = PointOutcome(
        terminal_cause="double_fault",
        server_side=1,
        winner_side=-1,
        terminal_frame=40,
        terminal_time_s=40 / 30,
        evidence_event_ids=("rule:10:shot", "rule:30:shot"),
        serve_attempts=(
            ServeAttempt(1, 0, "fault", "net", "rule:10:shot", "rule:14:net"),
            ServeAttempt(2, 0, "fault", "long", "rule:30:shot", None, None, 38),
        ),
        confidence="high",
    )
    assert stored_outcome(_prediction(outcome)) == outcome
    row = _prediction(outcome)
    del row["evidence_json"]["hold_reason"]
    for broken in (row, _prediction(outcome, input_mode="annotation_oracle")):
        with pytest.raises(ValueError, match="one automatic rule outcome"):
            stored_outcome(broken)


def _attempt(frame: int, number: int, replay: int, result: Any) -> PersistedAttempt:
    return PersistedAttempt(
        frame, ServeAttempt(number, replay, result, None, f"rule:{frame}:shot", None)
    )


def _point(
    outcome: PointOutcome,
    attempts: tuple[PersistedAttempt, ...] = (),
    *,
    bounds: tuple[int, int] = (0, 35),
    key: str = "point",
    server: str | None = None,
    winner: str | None = None,
    reason: str | None = None,
) -> PersistedPoint:
    return PersistedPoint(
        point_key=key,
        match_point_key=None,
        start_frame=bounds[0],
        end_frame=bounds[1],
        segment={"merged_segments": 1},
        outcome=outcome,
        attempts=attempts,
        server_team=server,
        winner_team=winner,
        server_team_missing_reason=None if server else "court_side_undecided",
        winner_team_missing_reason=reason,
        estimator_version="rule",
        input_sha256="a" * 64,
        provenance={},
    )


@pytest.fixture
def reference(
    tmp_path: Path, gt_inputs: tuple[ScoredVideo, dict[str, Any]]
) -> tuple[ScoredVideo, GroundTruth]:
    video, data = gt_inputs
    file = tmp_path / "synthetic-labels.json"
    write_json(file, data)
    return video, load_ground_truth(file, video, expected_sha256=digest(file))


def _run(
    video: ScoredVideo,
    points: dict[str, tuple[PersistedPoint, ...]],
    boundaries: Any = "oracle_clip",
) -> PersistedRun:
    clips = {
        clip.annotated_clip.clip_id: PersistedClip(
            clip.annotated_clip.clip_id,
            clip.annotated_clip.split,
            clip.annotated_clip.clip.fps,
            clip.annotated_clip.clip.num_frames,
            None,
            points[clip.annotated_clip.clip_id],
        )
        for clip in video.clips
    }
    return PersistedRun(1, "b" * 64, boundaries, {"boundaries": boundaries}, clips)


def test_stored_evaluation_names_the_stage_where_each_fact_went_wrong(
    reference: tuple[ScoredVideo, GroundTruth],
) -> None:
    video, gt = reference
    first, second, third = (clip.annotated_clip.clip_id for clip in video.clips)
    serve_side = next(
        event.court_side
        for event in video.clips[0].annotated_clip.events
        if event.source_event_id == "e001"
    )
    # The GT replays a let at frame 4 and puts the serve at 15 in play.
    attempts = (_attempt(5, 1, 0, "let"), _attempt(16, 1, 1, "in"))
    exact = PointOutcome(
        terminal_cause="net_error",
        server_side=serve_side,  # type: ignore[arg-type]
        winner_side=-1,
        terminal_frame=26,
        terminal_time_s=26 / 30,
        serve_attempts=tuple(item.attempt for item in attempts),
    )
    run = _run(
        video,
        {
            first: (_point(exact, attempts, server="A", winner="A"),),
            # The far side is chosen, so the scoring team inherits the error.
            second: (_point(PointOutcome(winner_side=1), winner="A"),),
            # The side is right, but no S3 pair covers the terminal frame.
            third: (
                _point(
                    PointOutcome(winner_side=-1),
                    server="A",
                    reason="court_pair_unresolved",
                ),
            ),
        },
    )
    report = evaluate_persisted(
        run, video, gt, serve_observations={first: {"e001": ("let", None)}}
    )
    overall = report["components"]["overall"]
    serves = overall["serve_attempts"]
    assert (serves["reference_count"], serves["predicted_count"]) == (2, 2)
    assert (serves["matched"], serves["serve_number"]["correct"]) == (2, 2)
    assert serves["result"]["correct"] == 2
    assert serves["result_by_label"]["let"]["tp"] == 1
    assert serves["result_by_reference_basis"]["selected_visual_observation"]["correct"] == 1
    assert serves["absolute_error_frames"]["max"] == 1.0
    opening = overall["boundaries"]["opening_serve"]
    assert (opening["reference_count"], opening["detected"]) == (1, 1)
    assert overall["boundaries"]["reference_terminal_inside_point"] == {
        "reference_count": 1,
        "inside": 1,
    }
    assert overall["server_side"]["correct"] == 1
    assert overall["teams"]["winner_team"] == {
        "correct": 1,
        "side_wrong": 1,
        "team_unresolved:court_pair_unresolved": 1,
    }
    assert overall["teams"]["server_team"] == {"correct": 2, "side_undecided": 1}
    assert report["components"]["val"]["teams"]["winner_team"] == {"side_wrong": 1}
    # Winners and causes reuse the #2753 scoring on the same predictions.
    winners = report["point_outcome"]["overall"]["winner_side"]
    assert (winners["reference_count"], winners["decided"], winners["correct"]) == (
        3,
        3,
        2,
    )
    errors = {row["clip_id"]: row["outcome_errors"] for row in report["rows"]}
    assert errors[second] == ["wrong_winner_side"]
    assert report["serve_match_window_s"] == SERVE_MATCH_WINDOW_S

    skewed = replace(run.clips[first], fps=25.0)
    with pytest.raises(ValueError, match="timebase or split"):
        evaluate_persisted(
            replace(run, clips={**run.clips, first: skewed}), video, gt
        )


def test_observed_boundaries_score_the_point_holding_the_reference_serve(
    reference: tuple[ScoredVideo, GroundTruth],
) -> None:
    video, gt = reference
    first, second, third = (clip.annotated_clip.clip_id for clip in video.clips)
    let, served = _attempt(5, 1, 0, "let"), _attempt(16, None, None, "in")  # type: ignore[arg-type]
    run = _run(
        video,
        {
            first: (
                _point(PointOutcome(), (let,), bounds=(0, 10), key="segment:0"),
                _point(PointOutcome(), (served,), bounds=(11, 35), key="segment:1"),
            ),
            second: (_point(PointOutcome(), key="segment:0"),),
            third: (),
        },
        "observed",
    )
    report = evaluate_persisted(run, video, gt)
    boundaries = report["components"]["overall"]["boundaries"]
    assert boundaries["points_per_clip"] == {0: 1, 1: 1, 2: 1}
    # The clip without a GT serve or terminal frame has no primary point.
    assert boundaries["clips_without_primary_point"] == 2
    # Attempts of every segment are matched, but only the first segment
    # holds the reference opening serve.
    serves = report["components"]["overall"]["serve_attempts"]
    assert (serves["matched"], serves["serve_number"]["decided"]) == (2, 1)
    assert boundaries["reference_terminal_inside_point"]["inside"] == 0
    assert report["point_outcome"]["overall"]["winner_side"]["decided"] == 0
    assert report["point_outcome"]["overall"]["cause"]["reference_count"] == 1
    assert "score_chain" not in report
