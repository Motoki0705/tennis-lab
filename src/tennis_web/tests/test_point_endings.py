from __future__ import annotations

import pytest

from src.tennis_scene.analytics.metrics import MatchPointId
from src.tennis_scene.analytics.statistics_confirmation import (
    ConfirmationRoute as Route,
)
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_scene.analytics.statistics_outcome_gt import GtRef
from src.tennis_scene.analytics.statistics_outcomes import PointFacts
from src.tennis_web.backend.matches import _confirmed_loss
from src.tennis_web.backend.schemas import PointWinner, ResolutionStatus, TerminalCause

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
