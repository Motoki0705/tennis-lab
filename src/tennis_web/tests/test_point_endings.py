from __future__ import annotations

from dataclasses import replace

import pytest

from src.tennis_scene.analytics.facts.sequence_path import SelectedPoint
from src.tennis_scene.analytics.metrics import MatchPointId
from src.tennis_scene.analytics.statistics_confirmation import (
    ConfirmationRoute as Route,
)
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_scene.analytics.statistics_outcome_gt import GtRef
from src.tennis_scene.analytics.statistics_outcomes import PointFacts
from src.tennis_web.backend.matches import _confirmed_loss, _games, _project_point
from src.tennis_web.backend.schemas import (
    PointMedia,
    PointWinner,
    ResolutionStatus,
    TerminalCause,
)
from src.tennis_web.backend.shots import ShotProjection
from src.utils.tennis_rules import ScoringRules

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("winner_status", "cause_route", "cause", "counted"),
    [
        ("confirmed", Route.REVIEWED_TERMINAL, "net_error", True),
        ("confirmed", Route.NET_DOUBLE_FAULT, "double_fault", True),
        ("estimated", Route.REVIEWED_TERMINAL, "net_error", False),
        ("confirmed", Route.RULE_TERMINAL, "net_error", False),
        (None, Route.REVIEWED_TERMINAL, "net_error", False),
        ("confirmed", None, "unknown", False),
    ],
    ids=(
        "reviewed",
        "certain_annotation",
        "estimated_winner",
        "estimated_cause",
        "unknown_winner",
        "unknown_cause",
    ),
)
def test_point_endings_require_confirmed_winner_and_cause(
    winner_status: ResolutionStatus | None,
    cause_route: Route | None,
    cause: TerminalCause,
    counted: bool,
) -> None:
    view = PointFacts(
        row={},
        clip={},
        shots=(),
        attempts=(),
        pairs={},
        pair_assignment_ids={},
        cause="net_error"
        if cause == "net_error"
        else "double_fault"
        if cause == "double_fault"
        else None,
        cause_route=cause_route,
    )
    point = CanonicalPoint(
        local=(view,), key=MatchPointId(1, "fixture"), clip_id=1, reason=None
    )
    winner = (
        PointWinner(
            side="B", status=winner_status,
            source="projects_json" if winner_status == "confirmed" else "inferred",
        )
        if winner_status is not None
        else None
    )
    assert _confirmed_loss(point, winner, cause) == ((cause, "A") if counted else None)


def test_point_endings_exclude_low_confidence_outcome_gt() -> None:
    view = PointFacts(
        row={},
        clip={},
        shots=(),
        attempts=(),
        pairs={},
        pair_assignment_ids={},
        cause="net_error",
        cause_route=Route.GT_TERMINAL,
        outcome_gt=GtRef(label_id=1, source_kind="review", confidence="medium"),
    )
    point = CanonicalPoint(
        local=(view,), key=MatchPointId(1, "fixture"), clip_id=1, reason=None
    )
    assert (
        _confirmed_loss(point, PointWinner(side="B", status="confirmed", source="projects_json"), "net_error")
        is None
    )


def test_selected_game_closure_agrees_with_projected_point_and_match_result() -> None:
    before = {"games": [1, 0], "points": [3, 0]}
    after = {"games": [2, 0], "points": [0, 0]}
    view = PointFacts(
        row={"id": 1, "score_source": "match_sequence", "score_status": "auto", "evidence_json": {},
             "score_before_json": before, "score_after_json": after, "server_team": "A", "winner_team": "A",
             "start_frame": None, "end_frame": None},
        clip={"id": 1}, shots=(), attempts=(), pairs={}, pair_assignment_ids={},
    )
    sequence = {"facts": {"games_before": {"confirmed": [1, 0]}, "game_boundary": {"confirmed": None},
                          "games_after": {"confirmed": None}}}
    point = CanonicalPoint((view,), None, 1, None, sequence=sequence)
    projection = ShotProjection({"clips": [], "team_pair_assignments": [], "player_identity_maps": [],
                                 "net_plane_crossings": []})
    media = PointMedia(video_available=False, clip_id=None)
    rules = ScoringRules.soft_tennis(3)
    strict = _project_point(point, 1, projection, None, media)
    assert _games([strict], rules)[1].winner is None
    pick = SelectedPoint({"facts": {"score_before": before, "score_after": after, "game_boundary": True}}, {})
    projected = _project_point(replace(point, selected=pick), 1, projection, None, media)
    [game], result = _games([projected], rules)
    assert projected.point.score_after is not None and game.games_after == projected.point.score_after.games
    assert game.winner == result.winner == "A" and result.status == "estimated"
    assert result.games == game.games_after
