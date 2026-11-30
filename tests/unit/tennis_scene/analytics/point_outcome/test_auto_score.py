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
    ScoreState,
    reconstruct_scores,
)
from src.tennis_scene.clip_studio.project import MatchSettings
from src.utils.tennis_scoring import ScoreCount, SoftTennisRules, TennisRules

pytestmark = pytest.mark.unit


def _settings(score: tuple[int, int] = (0, 0), *, legacy: bool = True) -> dict[str, Any]:
    return {
        "team_a_court_side": 1,
        "initial_score": {"games": [0, 0], "points": list(score)},
        SCORE_EVIDENCE: score_configuration(
            {"type": "soft_tennis", "match_games": 9}, "A", legacy=legacy,
        ),
    }


def _clip(clip_id: int, start: float, points: int = 1) -> dict[str, Any]:
    return {
        "id": clip_id,
        "clip_id": f"clip_{clip_id}",
        "global_start_sec": start,
        "global_end_sec": start + 10,
        "metadata_json": {"point_inference": {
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
            "server_team_missing_reason": None,
            "match_point_key_missing_reason": None,
        },
    }


def test_ledger_follows_time_and_validates_a_pair_change_with_the_new_server() -> None:
    # Two points in one clip close A's game. B serves from +Y after the swap.
    before_swap, after_swap = _clip(2, 10.0, points=2), _clip(1, 20.0)
    first, closing, following = _point(99, 2), _point(42, 2, 120), _point(7, 1, server="B")
    ledger = reconstruct_auto_ledger(
        _settings((2, 0)), [after_swap, before_swap], [closing, following, first],
    )
    assert list(ledger.points) == [99, 42, 7]
    first_state, closing_state, following_state = ledger.points.values()
    assert isinstance(first_state, ScoreState)
    assert isinstance(closing_state, ScoreState)
    assert isinstance(following_state, ScoreState)
    assert first_state.after == closing_state.before == ScoreCount(points=(3, 0))
    assert closing_state.game_ended
    assert closing_state.after == following_state.before == ScoreCount(games=(1, 0))
    assert (following_state.server, following_state.team_a_court_side) == ("B", -1)
    assert following_state.after == ScoreCount(games=(1, 0), points=(0, 1))


@pytest.mark.parametrize(
    ("issue", "reason"),
    [
        ("empty", "no_point_segment_detected"),
        ("winner", "winner_side_unresolved"),
        ("server", "server_or_winner_conflict"),
        ("pair_conflict", "court_side_team_conflict"),
        ("overlap", "overlapping_clip_point_identity_unresolved"),
    ],
)
def test_ledger_holds_the_first_bad_row_and_never_resumes(
    issue: str, reason: str,
) -> None:
    clips = [_clip(1, 0.0), _clip(2, 20.0, points=int(issue != "empty")), _clip(3, 30.0)]
    first, stop, following = _point(1, 1), _point(2, 2), _point(3, 3)
    evidence = stop["evidence_json"]
    if issue == "winner":
        stop["winner_team"] = evidence["winner_side"] = None
    elif issue == "server":
        stop["server_team"] = stop["winner_team"] = "B"
    elif issue == "pair_conflict":
        stop["server_team"] = stop["winner_team"] = None
        evidence["server_team_missing_reason"] = reason
    elif issue == "overlap":
        stop["match_point_key"] = None
        evidence["match_point_key_missing_reason"] = reason
    points = [first, following] if issue == "empty" else [first, stop, following]
    ledger = reconstruct_auto_ledger(_settings(), clips, points)
    held = ledger.empty_clips[2] if issue == "empty" else ledger.points[2]
    restored, blocked = ledger.points[1], ledger.points[3]
    assert isinstance(held, ScoreState)
    assert isinstance(restored, ScoreState)
    assert isinstance(blocked, ScoreState)
    assert restored.after == ScoreCount(points=(1, 0))
    assert held.hold_reason == reason
    assert score_columns(held) == {
        "score_status": "unknown",
        "score_source": None,
        "score_before_json": None,
        "score_after_json": None,
    }
    assert blocked.hold_reason == "score_chain_interrupted"
    assert blocked.before is blocked.after is None


@pytest.mark.parametrize("a_side", [None, -1])
def test_opening_side_must_agree_with_operator_settings(a_side: int | None) -> None:
    ledger = reconstruct_auto_ledger(
        {**_settings(), "team_a_court_side": a_side}, [_clip(1, 0)], [_point(1, 1)]
    )
    state = ledger.points[1]
    assert isinstance(state, ScoreState)
    assert state.hold_reason == (
        "initial_court_side_unavailable" if a_side is None else "initial_court_side_conflict"
    )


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
    match = MatchSettings("A", "B", SoftTennisRules(9), "A")
    with pytest.raises(ValueError, match="rejects confirmed anchors"):
        reconstruct_scores(
            match,
            [ScoreInput("unknown"), ScoreInput("retry", anchor=ConfirmedAnchor(ScoreCount(), "A"))],
            "P0",
            initial_score=ScoreCount(),
        )


def test_later_tennis_set_without_earlier_games_holds_the_service_order() -> None:
    match = MatchSettings("A", "B", TennisRules(3, False, "tie_break"), "A")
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
    settings = _settings(legacy=False)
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
    ledger = reconstruct_auto_ledger(_settings(legacy=False), [_clip(1, 0)], [point])
    evidence = score_evidence(ledger.points[1])
    assert evidence["observations"]["point_inference_hold"] == reason
    assert evidence["hold_reason"] == expected
    assert {edge["winner"] for edge in evidence["transitions"]} == (
        {"A", "B"} if expected is None else set()
    )


def test_candidate_score_ledger_rejects_an_unknown_point_hold_reason() -> None:
    point = _point(1, 1)
    point["evidence_json"]["hold_reason"] = "unknown_to_score_reconstruction"
    with pytest.raises(ValueError, match="Unknown rule point hold reason"):
        reconstruct_auto_ledger(_settings(legacy=False), [_clip(1, 0)], [point])
