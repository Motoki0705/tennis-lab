from __future__ import annotations

from typing import Any

import pytest

from src.tennis_scene.analytics.input_policy import InputPolicy, snapshot_policy
from src.tennis_scene.analytics.point_outcome.auto_score import (
    SCORE_EVIDENCE,
    reconstruct_auto_ledger,
    score_columns,
    score_configuration,
    score_evidence,
)
from src.tennis_scene.analytics.point_outcome.scoring import (
    AnchorPolicy,
    ConfirmedAnchor,
    ScoreInput,
    reconstruct_scores,
)
from src.tennis_scene.human_annotation.project import MatchSettings
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount

pytestmark = pytest.mark.unit


def _settings(
    score: tuple[int, int] = (0, 0), *, boundaries: str = "observed",
) -> dict[str, Any]:
    return {
        "team_a_court_side": 1,
        "initial_score": {"games": [0, 0], "points": list(score)},
        "point_inference": {"boundaries": boundaries},
        SCORE_EVIDENCE: score_configuration(
            {"type": "soft_tennis", "match_games": 9}, "A",
        ),
    }


def _clip(
    clip_id: int, start: float, points: int = 1, *, boundaries: str = "observed",
) -> dict[str, Any]:
    return {
        "id": clip_id,
        "clip_id": f"clip_{clip_id}",
        "global_start_sec": start,
        "global_end_sec": start + 10,
        "metadata_json": {"point_inference": {
            "boundaries": boundaries,
            "points": points,
            "missing_reason": None if points else "no_point_segment_detected",
        }},
    }


def _point(
    point_id: int, clip_id: int, frame: int = 0, *, server: str = "A", side: int = 1,
) -> dict[str, Any]:
    return {
        "id": point_id,
        "clip_id": clip_id,
        "start_frame": frame,
        "point_key": f"segment:{frame}",
        "match_point_key": f"auto:{clip_id}:{frame}",
        "server_team": server,
        "winner_team": server,
        "evidence_json": {
            "server_side": side,
            "winner_side": side,
            "match_point_key_missing_reason": None,
        },
    }


def test_ledger_follows_time_and_validates_a_pair_change_with_the_new_server() -> None:
    # Two points in one clip close A's game. B serves from +Y after the swap.
    before_swap, after_swap = _clip(2, 10.0, points=2), _clip(1, 20.0)
    first, closing, following = _point(99, 2), _point(42, 2, 120), _point(7, 1, server="B")
    for point in (first, closing, following):
        point["evidence_json"].update(
            server_frame=point["start_frame"],
            winner_frame=point["start_frame"],
            server_pair_assignment_id=point["clip_id"],
            winner_pair_assignment_id=point["clip_id"],
        )
    pairs = [
        {
            "id": clip_id, "clip_id": clip_id, "court_side": 1,
            "start_frame": 0, "end_frame": 200, "scoring_team": team,
        }
        for clip_id, team in ((2, "A"), (1, "B"))
    ]
    ledger = reconstruct_auto_ledger(
        _settings((2, 0)), [after_swap, before_swap], [closing, following, first], pairs,
    )
    assert list(ledger.points) == [99, 42, 7]
    first_state, closing_state, following_state = ledger.points.values()
    [first_edge] = first_state.step.transitions
    [closing_edge] = closing_state.step.transitions
    [following_edge] = following_state.step.transitions
    assert first_edge.after == closing_edge.before
    assert score_columns(closing_state) == {
        "score_status": "auto",
        "score_source": "auto_score",
        "score_before_json": {"games": [0, 0], "points": [3, 0]},
        "score_after_json": {"games": [1, 0], "points": [0, 0]},
    }
    assert closing_edge.after == following_edge.before
    assert (following_edge.server, following_edge.before.team_a_court_side) == ("B", -1)
    assert following_edge.after.position.count == ScoreCount(games=(1, 0), points=(0, 1))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"unexpected": True}, "keys must be exactly"),
        ({"version": "jsta-2099.v1"}, "Unknown competition rules version"),
        ({"version": "itf-2026.v1"}, "does not match sport"),
    ],
)
def test_saved_auto_ledger_rejects_incompatible_rules(
    extra: dict[str, Any], message: str
) -> None:
    summary = _settings()
    rules = {**summary[SCORE_EVIDENCE]["rules"], **extra}
    summary[SCORE_EVIDENCE]["rules"] = rules
    with pytest.raises(ValueError, match=message):
        reconstruct_auto_ledger(summary, [_clip(1, 0.0)], [_point(1, 1)])
    with pytest.raises(ValueError, match=message):
        score_configuration(rules, "A")


@pytest.mark.parametrize("policy", ["P1", "P2"])
def test_auto_policy_rejects_confirmed_anchors(policy: AnchorPolicy) -> None:
    auto = InputPolicy.for_mode("auto", event_source="rule")
    record = auto.to_record()
    assert record["score_anchor_policy"] == "P0"
    assert snapshot_policy({"mode": "auto", "input_policy": record}) == auto
    with pytest.raises(ValueError, match="rejects confirmed score anchors"):
        InputPolicy.from_record({**record, "score_anchor_policy": policy})
    # Evaluation policies may opt into confirmed anchors explicitly.
    gt = InputPolicy.for_mode("gt")
    for mode in ("gt", "hybrid"):
        selected = InputPolicy.for_mode(mode, sources=gt.sources, score_anchor_policy=policy)
        assert selected.score_anchor_policy == policy


def test_explicit_initial_score_rejects_a_confirmed_anchor_after_a_hold() -> None:
    match = MatchSettings("A", "B", ScoringRules.soft_tennis(9), "A")
    with pytest.raises(ValueError, match="rejects confirmed anchors"):
        reconstruct_scores(
            match,
            [ScoreInput("unknown"), ScoreInput("retry", anchor=ConfirmedAnchor(ScoreCount(), "A"))],
            "P0",
            initial_score=ScoreCount(),
        )


def test_later_tennis_set_without_earlier_games_holds_the_service_order() -> None:
    match = MatchSettings("A", "B", ScoringRules.tennis(3, False, "tie_break"), "A")
    held, blocked = reconstruct_scores(
        match,
        [ScoreInput("first", winner_team="A"), ScoreInput("second", winner_team="B")],
        "P0",
        initial_score=ScoreCount(sets=(0, 1)),
    ).states
    assert (held.hold_reason, blocked.hold_reason) == (
        "initial_service_order_unknown", "score_chain_interrupted",
    )


def test_candidate_ledger_does_not_filter_using_an_ambiguous_s3_assignment() -> None:
    settings = _settings()
    point = _point(1, 1, server="B")
    point["evidence_json"].update(
        server_frame=0, winner_frame=0, server_pair_assignment_id=1,
        winner_pair_assignment_id=1,
    )
    first = {
        "id": 1, "clip_id": 1, "court_side": 1, "start_frame": 0, "end_frame": 10,
        "scoring_team": "B",
    }
    ledger = reconstruct_auto_ledger(
        settings, [_clip(1, 0)], [point], [first, {**first, "id": 2}],
    )
    evidence = score_evidence(ledger.points[1])
    assert evidence["observations"]["service"] is None
    assert evidence["observations"]["winner"] is None
    assert sorted(edge["winner"] for edge in evidence["transitions"]) == ["A", "B"]


def test_development_ledger_cannot_advance_across_the_first_excluded_clip() -> None:
    settings = {**_settings(), "score_gap_before_clip": "clip_3"}
    clips = [_clip(1, 0), _clip(3, 20), _clip(4, 30)]
    points = [_point(1, 1), _point(3, 3), _point(4, 4)]
    ledger = reconstruct_auto_ledger(settings, clips, points)
    first, gap, after = (score_evidence(ledger.points[n]) for n in (1, 3, 4))
    assert first["transitions"]
    assert (gap["hold_reason"], after["hold_reason"]) == (
        "excluded_split_gap",
        "score_chain_interrupted",
    )
    assert not gap["transitions"] and not after["transitions"]


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("no_decisive_contact", None),
        ("tracking_gap", None),
        ("serve_not_observed", "serve_not_observed"),
        ("ambiguous_event_order", "ambiguous_event_order"),
        ("first_fault_without_second_serve", "first_fault_without_second_serve"),
        ("serve_restart_tracking_gap", "serve_restart_tracking_gap"),
    ],
)
def test_candidate_score_ledger_distinguishes_point_structure_from_winner_hold(
    reason: str, expected: str | None,
) -> None:
    point = _point(1, 1)
    point["winner_team"] = None
    point["evidence_json"].update(hold_reason=reason, winner_side=None)
    ledger = reconstruct_auto_ledger(_settings(), [_clip(1, 0)], [point])
    evidence = score_evidence(ledger.points[1])
    assert evidence["observations"]["point_inference_hold"] == reason
    assert evidence["hold_reason"] == expected
    assert {edge["winner"] for edge in evidence["transitions"]} == (
        {"A", "B"} if expected is None else set()
    )


@pytest.mark.parametrize("boundaries", ["observed", "oracle_clip"])
def test_candidate_score_ledger_rejects_an_unknown_point_hold_reason(boundaries: str) -> None:
    point = _point(1, 1)
    point["evidence_json"]["hold_reason"] = "unknown_to_score_reconstruction"
    with pytest.raises(ValueError, match="Unknown rule point hold reason"):
        reconstruct_auto_ledger(
            _settings(boundaries=boundaries),
            [_clip(1, 0, boundaries=boundaries)], [point],
        )


@pytest.mark.parametrize(
    "hold", ["contact_side_unknown", "first_fault_without_second_serve", "terminal_landing_followed_by_contact"],
)
def test_oracle_ledger_branches_on_a_structural_hold_and_keeps_its_reason(hold: str) -> None:
    first, following = _point(1, 1), _point(2, 2)
    first["winner_team"] = None
    first["evidence_json"].update(hold_reason=hold, winner_side=None)
    ledger = reconstruct_auto_ledger(
        _settings(boundaries="oracle_clip"),
        [_clip(1, 0, boundaries="oracle_clip"), _clip(2, 10, boundaries="oracle_clip")],
        [first, following],
    )
    scores = [score_evidence(state) for state in ledger.points.values()]
    assert [score["hold_reason"] for score in scores] == [None, None]
    assert scores[0]["observations"]["point_inference_hold"] == hold
    assert {edge["winner"] for edge in scores[0]["transitions"]} == {"A", "B"}
    assert len(scores[1]["transitions"]) == 4


@pytest.mark.parametrize("hold", ["multiple_points_or_server_conflict", None])
def test_oracle_ledger_uses_only_uncontested_service_to_filter_candidates(
    hold: str | None,
) -> None:
    first, following = _point(1, 1, server="B"), _point(2, 2)
    first["winner_team"] = None
    first["evidence_json"].update(
        hold_reason=hold, winner_side=None, server_frame=0, server_pair_assignment_id=1,
    )
    pair = {
        "id": 1, "clip_id": 1, "court_side": 1, "start_frame": 0, "end_frame": 10,
        "scoring_team": "B",
    }
    ledger = reconstruct_auto_ledger(
        _settings(boundaries="oracle_clip"),
        [_clip(1, 0, boundaries="oracle_clip"), _clip(2, 10, boundaries="oracle_clip")],
        [first, following], [pair],
    )
    opening, later = (score_evidence(state) for state in ledger.points.values())
    if hold is None:
        assert opening["observations"]["service"]["team"] == "B"
        assert opening["hold_reason"] == "score_server_conflict"
        assert later["hold_reason"] == "score_chain_interrupted"
    else:
        assert opening["observations"]["service"] is None
        assert opening["observations"]["service_observation_hold"] == hold
        assert {edge["winner"] for edge in opening["transitions"]} == {"A", "B"}
        assert opening["hold_reason"] is later["hold_reason"] is None


@pytest.mark.parametrize("boundaries", ["observed", "oracle_clip"])
def test_conflicting_s3_team_assignments_follow_the_boundary_policy(boundaries: str) -> None:
    point = _point(1, 1)
    point.update(server_team=None, winner_team=None)
    point["evidence_json"].update(
        server_frame=0, winner_frame=5, server_pair_assignment_id=1, winner_pair_assignment_id=2,
    )
    pairs = [
        {"id": 1, "clip_id": 1, "court_side": 1, "start_frame": 0, "end_frame": 4, "scoring_team": "A"},
        {"id": 2, "clip_id": 1, "court_side": 1, "start_frame": 4, "end_frame": 10, "scoring_team": "B"},
    ]
    ledger = reconstruct_auto_ledger(
        _settings(boundaries=boundaries), [_clip(1, 0, boundaries=boundaries)],
        [point], pairs,
    )
    evidence = score_evidence(ledger.points[1])
    assert evidence["observations"]["service_observation_hold"] == "court_side_team_conflict"
    if boundaries == "oracle_clip":
        assert evidence["hold_reason"] is None
        assert {edge["winner"] for edge in evidence["transitions"]} == {"A", "B"}
    else:
        assert evidence["hold_reason"] == "court_side_team_conflict"
        assert evidence["transitions"] == []


@pytest.mark.parametrize("kind", [None, "unrecognized"])
def test_auto_score_requires_a_declared_boundary_kind(kind: str | None) -> None:
    settings = _settings()
    if kind is None:
        del settings["point_inference"]
    else:
        settings["point_inference"]["boundaries"] = kind
    with pytest.raises(ValueError, match="Unknown point boundary source"):
        reconstruct_auto_ledger(settings, [_clip(1, 0)], [_point(1, 1)])


def test_auto_score_rejects_a_clip_with_conflicting_boundaries() -> None:
    with pytest.raises(ValueError, match="Point boundaries disagree with the Auto ingest"):
        reconstruct_auto_ledger(
            _settings(boundaries="oracle_clip"), [_clip(1, 0)], [_point(1, 1)],
        )


@pytest.mark.parametrize("hypotheses", [
    [],
    [{"winner_side": 1, "weight": 0.5}, {"winner_side": -1, "weight": 0.5}],
], ids=["no-observation", "equal-support"])
def test_auto_score_persists_tied_weights_with_both_winners(
    hypotheses: list[dict[str, float]],
) -> None:
    point = _point(1, 1)
    point["evidence_json"].update(
        hold_reason="near_line", point_decision={"hypotheses": hypotheses},
    )
    ledger = reconstruct_auto_ledger(_settings(), [_clip(1, 0)], [point])
    evidence = score_evidence(ledger.points[1])
    assert {edge["winner"] for edge in evidence["transitions"]} == {"A", "B"}
    expected = 0.5 if hypotheses else 0.0
    assert evidence["transition_weights"] == [expected, expected]
