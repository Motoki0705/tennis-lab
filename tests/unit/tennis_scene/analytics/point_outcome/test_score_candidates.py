from __future__ import annotations

import pytest

from src.tennis_scene.analytics.point_outcome.score_candidates import (
    ObservationPolicy,
    reconstruct_score_candidates,
)
from src.tennis_scene.analytics.point_outcome.scoring import ConfirmedAnchor, ScoreInput
from src.tennis_scene.human_annotation.project import MatchSettings
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount

pytestmark = pytest.mark.unit
MATCH = MatchSettings("A", "B", ScoringRules.soft_tennis(9), "A")


def test_next_service_resolves_the_previous_unknown_winner() -> None:
    first, following = reconstruct_score_candidates(
        MATCH,
        [ScoreInput("p1"), ScoreInput("p2", observed_server_team="A")],
        initial_score=ScoreCount(points=(3, 0)),
        team_a_court_side=1,
        observation_policy="service",
    )
    assert first.following == 2
    [edge] = first.transitions
    assert edge.winner == "B" and edge.after.position.count == ScoreCount(points=(3, 1))
    assert {edge.before for edge in following.transitions} == {edge.after}


def test_merged_deuce_states_keep_two_feasible_histories() -> None:
    first, second, third = reconstruct_score_candidates(
        MATCH,
        [
            ScoreInput("p1"),
            ScoreInput("p2"),
            ScoreInput("p3", observed_server_team="A"),
        ],
        initial_score=ScoreCount(points=(3, 3)),
        team_a_court_side=1,
        observation_policy="service",
    )
    assert len(first.transitions) == len(second.transitions) == 2
    assert len({edge.after for edge in second.transitions}) == 1
    assert second.following == 3
    assert third.incoming == 3 and third.matching == 1
    assert {edge.before.position.count.points for edge in third.transitions} == {(3, 3)}


@pytest.mark.parametrize("policy", ["service", "service_and_end"])
def test_end_filter_requires_a_legal_side_change(policy: ObservationPolicy) -> None:
    first, second, later = reconstruct_score_candidates(
        MATCH,
        [
            ScoreInput("p1"),
            ScoreInput("p2", team_a_court_side=1, observed_server_team="B"),
            ScoreInput("p3", observed_server_team="B", team_a_court_side=-1),
        ],
        initial_score=ScoreCount(points=(3, 0)),
        team_a_court_side=1,
        observation_policy=policy,
    )
    if policy == "service":
        [transition] = first.transitions
        assert transition.winner == "A"
        assert transition.after.team_a_court_side == -1
        assert second.hold_reason is later.hold_reason is None
    else:
        assert len(first.transitions) == 2
        assert second.hold_reason == "score_court_end_conflict"
        assert later.hold_reason == "score_chain_interrupted"


def test_missing_point_and_candidate_limit_both_hold_the_suffix() -> None:
    timeline = [
        ScoreInput("first"),
        ScoreInput("gap", status="point_missing"),
        ScoreInput("later"),
    ]
    first, gap, later = reconstruct_score_candidates(
        MATCH,
        timeline,
        initial_score=ScoreCount(),
        team_a_court_side=1,
        observation_policy="service",
    )
    assert len(first.transitions) == 2
    assert (gap.hold_reason, later.hold_reason) == (
        "point_missing",
        "score_chain_interrupted",
    )
    limited = reconstruct_score_candidates(
        MATCH,
        timeline,
        initial_score=ScoreCount(),
        team_a_court_side=1,
        observation_policy="service",
        limit=1,
    )
    assert limited[0].hold_reason == "score_candidate_limit_exceeded"
    assert limited[0].following == 2 and not limited[0].transitions
    assert all(step.hold_reason == "score_chain_interrupted" for step in limited[1:])


def test_soft_tennis_final_game_changes_ends_after_two_points() -> None:
    first, second = reconstruct_score_candidates(
        MATCH,
        [
            ScoreInput("p1"),
            ScoreInput("p2", observed_server_team="B", team_a_court_side=-1),
        ],
        initial_score=ScoreCount(games=(4, 4), points=(1, 0)),
        team_a_court_side=1,
        observation_policy="service_and_end",
    )
    assert {edge.after.position.count.points for edge in first.transitions} == {
        (2, 0),
        (1, 1),
    }
    assert {edge.before.team_a_court_side for edge in second.transitions} == {-1}


def test_normalized_hard_tiebreak_retains_end_phase_alternatives() -> None:
    match = MatchSettings("A", "B", ScoringRules.tennis(3, False, "tie_break"), "A")
    [step] = reconstruct_score_candidates(
        match,
        [ScoreInput("p1", winner_team="A")],
        initial_score=ScoreCount(games=(6, 6), points=(7, 6), sets=(0, 0)),
        team_a_court_side=1,
        observation_policy="service_and_end",
    )
    assert {edge.before.hard_tiebreak_phase for edge in step.transitions} == {1, 3, 5}


def test_candidate_mode_rejects_anchors_after_a_hold() -> None:
    with pytest.raises(ValueError, match="rejects confirmed anchors"):
        reconstruct_score_candidates(
            MATCH,
            [
                ScoreInput("gap", status="point_missing"),
                ScoreInput("retry", anchor=ConfirmedAnchor(ScoreCount(), "A")),
            ],
            initial_score=ScoreCount(),
            team_a_court_side=1,
            observation_policy="service",
        )
