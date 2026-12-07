from __future__ import annotations

import pytest

from src.tennis_scene.analytics.point_outcome.scoring import (
    AnchorPolicy,
    ConfirmedAnchor,
    PointStatus,
    ScoreInput,
    reconstruct_scores,
)
from src.tennis_scene.human_annotation.project import MatchSettings
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount

_MATCH = MatchSettings("Team A", "Team B", ScoringRules.soft_tennis(3), "A")
_OPENING = ConfirmedAnchor(ScoreCount(), "A")


@pytest.mark.parametrize(
    ("policy", "resume", "game_start"),
    [("P0", False, False), ("P1", False, True), ("P2", True, True)],
)
def test_anchor_policies_after_unknown_winner(
    policy: AnchorPolicy,
    resume: bool,
    game_start: bool,
) -> None:
    rows = [
        ScoreInput("0", winner_team="A", anchor=_OPENING, initial=True),
        ScoreInput("pause", status="not_point"),
        ScoreInput("1"),
        ScoreInput(
            "2", winner_team="A", anchor=ConfirmedAnchor(ScoreCount(points=(2, 0)), "A")
        ),
        ScoreInput(
            "3", winner_team="B", anchor=ConfirmedAnchor(ScoreCount(games=(1, 0)), "B")
        ),
    ]
    first, pause, unknown, next_point, next_game = reconstruct_scores(
        _MATCH, rows, policy
    ).states
    assert first.after == ScoreCount(points=(1, 0))
    assert pause.hold_reason == "not_point"
    assert unknown.before == first.after and unknown.after is None
    assert unknown.hold_reason == "winner_unknown"
    assert (next_point.after is not None) == resume
    assert next_point.anchor_recovery_attempt == resume
    assert (next_game.after is not None) == game_start
    assert next_game.anchor_recovery_attempt == (policy == "P1")


@pytest.mark.parametrize("status", ["point_missing", "multiple_points"])
def test_gap_clears_state_without_advancing_a_score(status: PointStatus) -> None:
    rows = [
        ScoreInput("0", winner_team="A", anchor=_OPENING, initial=True),
        ScoreInput("gap", status=status),
        ScoreInput("2", winner_team="B"),
    ]
    _, gap, blocked = reconstruct_scores(_MATCH, rows, "P0").states
    assert gap.hold_reason == status
    assert blocked.hold_reason == "awaiting_anchor"
    assert blocked.before is blocked.after is None


def test_server_conflict_stops_and_anchor_handles_clip_side_change() -> None:
    rows = [
        ScoreInput(
            "0",
            winner_side=-1,
            serving_court_side=1,
            anchor=_OPENING,
            initial=True,
        ),
        ScoreInput(
            "1",
            winner_side=1,
            serving_court_side=1,
            team_a_court_side=-1,
        ),
        ScoreInput(
            "2",
            winner_side=-1,
            serving_court_side=-1,
            team_a_court_side=-1,
            anchor=ConfirmedAnchor(ScoreCount(points=(1, 1)), "A"),
        ),
    ]
    first, conflict, resumed = reconstruct_scores(_MATCH, rows, "P2").states
    assert (first.winner_team, first.team_a_court_side) == ("B", 1)
    assert conflict.hold_reason == "server_or_winner_conflict"
    assert conflict.after is None
    assert resumed.anchor_recovery_attempt
    assert (resumed.winner_team, resumed.team_a_court_side) == ("A", -1)
    assert resumed.after == ScoreCount(points=(2, 1))


def test_mid_match_anchor_applies_hard_tennis_set_service_order() -> None:
    match = MatchSettings("A", "B", ScoringRules.tennis(3, False, "tie_break"), "A")
    before = ScoreCount(games=(2, 1), points=(1, 0), sets=(0, 1))
    chain = reconstruct_scores(
        match,
        [
            ScoreInput(
                "later",
                winner_team="B",
                anchor=ConfirmedAnchor(before, "B"),
                initial=True,
            )
        ],
        "P0",
    )
    assert chain.states[0].after == ScoreCount(games=(2, 1), points=(1, 1), sets=(0, 1))
    assert chain.states[0].server == "B"
    assert not chain.match_complete


def test_point_after_predicted_match_end_breaks_chain() -> None:
    match = MatchSettings("A", "B", ScoringRules.soft_tennis(3), "A")
    before = ScoreCount(games=(1, 1), points=(6, 3))
    won, extra = reconstruct_scores(
        match,
        [
            ScoreInput(
                "0", winner_team="A", anchor=ConfirmedAnchor(before, "A"), initial=True
            ),
            ScoreInput("1", winner_team="B"),
        ],
        "P0",
    ).states
    assert won.match_ended and won.game_ended
    assert extra.hold_reason == "point_after_match_end"
