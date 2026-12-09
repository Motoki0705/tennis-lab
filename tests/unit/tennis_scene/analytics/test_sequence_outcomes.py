from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import ScoredClip, read_scores
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    GroundTruthPoint,
    scored_clip_timeline,
)
from src.tennis_scene.analytics.sequence_outcomes import bind_sequence_outcome
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.utils.tennis_scoring import ScoreCount
from tests.support.tennis_scene.analytics_ingest import make_ingest_fixture
from tests.support.tennis_scene.analytics_outcome_gt import (
    outcome_gt_document,
    parse_ground_truth,
)


@pytest.fixture(scope="module")
def reviewed_point(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[ScoredClip, GroundTruthPoint]:
    fixture = make_ingest_fixture(tmp_path_factory.mktemp("reviewed-point"))
    release = read_annotated_match(
        fixture.root, manifest_sha256=fixture.manifest_sha256
    )
    video = read_scores(release, fixture.match_directory, fixture.resolver())
    document = outcome_gt_document(video)
    gt = parse_ground_truth(
        json.dumps(document).encode(),
        "fixture",
        map(scored_clip_timeline, video.clips),
    ).reference
    clip = video.clips[0]
    assert clip.confirmed is not None
    # A different ledger label for the opening side exercises the A/B swap.
    clip = replace(
        clip,
        recorded_score=replace(
            clip.confirmed, before=ScoreCount((3, 1), (2, 1)), server="B", winner="B"
        ),
        score_after=ScoreCount((3, 1), (2, 2)),
    )
    return clip, replace(gt.points[clip.annotated_clip.clip_id], winner_team="B")


def _projection(**confirmed: object) -> Row:
    return {
        "id": 17,
        "point_id": 35,
        "anchor_event_id": 7,
        "facts": {
            field: {"confirmed": confirmed.get(field)}
            for field in (
                "winner_team",
                "server_team",
                "score_before",
                "score_after",
                "winner_side",
                "terminal_cause",
            )
        },
    }


def test_reviewed_sequence_policy_admits_human_reviews_only() -> None:
    with pytest.raises(ValueError, match="human-reviewed"):
        InputPolicy.for_mode(
            REVIEWED_SEQUENCE,
            oracle=False,
            sequence_identity="match_default",
            outcome_gt=OutcomeGtPolicy("a" * 64, ("ai_draft", "human_reviewed"), "high"),
        )


@pytest.mark.parametrize(
    ("case", "point_hold", "cause_hold"),
    [
        ("agrees", None, None),
        ("ambiguous", "sequence_point_ambiguous", None),
        ("no_anchor", "sequence_opening_contact_mismatch", None),
        ("wrong_winner", "sequence_score_conflict", None),
        ("wrong_cause", None, "sequence_terminal_cause_conflict"),
        ("wrong_winner_end", None, "outcome_gt_winner_end_conflict"),
        ("missing_winner_end", None, "outcome_gt_winner_end_unavailable"),
        ("pending_review", None, "human_review_conflict"),
    ],
)
def test_bind_sequence_to_ledger_and_reviewed_cause(
    reviewed_point: tuple[ScoredClip, GroundTruthPoint],
    case: str,
    point_hold: str | None,
    cause_hold: str | None,
) -> None:
    clip, label = reviewed_point
    projections = [_projection()]
    sources = {7: "e001"}
    if case == "ambiguous":
        projections.append(_projection())
    if case == "wrong_winner":
        projections = [_projection(winner_team="B")]
    if case == "wrong_cause":
        projections = [_projection(terminal_cause="out_long")]
    if case == "wrong_winner_end":
        assert next(event.court_side for event in clip.annotated_clip.events if event.source_event_id == "e001") == -1
        # The ledger says the serving side won, so the +Y label conflicts
        # even though the inference left the winner end unknown.
        label = replace(label, winner_side=1)
    if case == "missing_winner_end":
        label = replace(label, winner_side=None)
    if case == "no_anchor":
        sources[7] = "e004"
    binding = bind_sequence_outcome(
        clip,
        label,
        projections,
        sources,
        first_server="B",
        opening_verified=True,
        review_conflict=case == "pending_review",
    )
    assert binding.hold_reason == point_hold
    assert binding.terminal_hold_reason == cause_hold
    assert binding.score == (
        None
        if point_hold
        else {
            "server_team": "A",
            "winner_team": "A",
            "score_before": {"games": [1, 3], "points": [1, 2]},
            "score_after": {"games": [1, 3], "points": [2, 2]},
        }
    )
    if case == "wrong_winner":
        assert binding.conflicting_fields == ("winner_team",)
