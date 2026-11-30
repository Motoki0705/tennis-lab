"""Stored state-machine points: bounds, attempt numbering bases and team mapping."""

from __future__ import annotations

from typing import Any

import pytest

from src.tennis_scene.analytics.db.auto_points import (
    _number_reasons,
    _team_at,
    point_frames,
)
from src.tennis_scene.analytics.point_outcome.auto_point import (
    AutoPointInference,
    PointSegment,
)
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt


def _attempt(number: int | None, result: Any) -> ServeAttempt:
    return ServeAttempt(number, 0, result, None, "rule:1:shot", None)


@pytest.mark.parametrize(
    ("attempts", "reasons"),
    [
        (
            [(1, "fault"), (2, "let"), (2, "in")],
            [
                "rule_first_serve_after_clip_start",
                "rule_fault_transition",
                "rule_let_replay",
            ],
        ),
        (
            [(None, "fault"), (None, "in")],
            ["rule_serve_within_clip_lead_in", "serve_number_unknown"],
        ),
    ],
)
def test_attempt_numbering_basis_names_the_rule_that_set_the_number(
    attempts: list[tuple[int | None, str]], reasons: list[str]
) -> None:
    rows = [_attempt(number, result) for number, result in attempts]
    assert _number_reasons(rows, "clip_start") == reasons


@pytest.mark.parametrize(("terminal", "end"), [(80, 80), (None, 119)])
def test_point_ends_at_its_terminal_contact_or_the_segment_end(
    terminal: int | None, end: int
) -> None:
    inference = AutoPointInference(
        "point",
        PointSegment(5, 120, "oracle_clip"),
        PointOutcome(terminal_frame=terminal),
        (),
        frozenset(),
        "a" * 64,
        {},
    )
    assert point_frames(inference) == (5, end)


_PAIRS: list[dict[str, Any]] = [
    {"id": 1, "court_side": 1, "start_frame": 0, "end_frame": 60, "scoring_team": "A"},
    {"id": 2, "court_side": 1, "start_frame": 60, "end_frame": 90, "scoring_team": None},
    {"id": 3, "court_side": -1, "start_frame": 0, "end_frame": 90, "scoring_team": "B"},
    {"id": 4, "court_side": -1, "start_frame": 40, "end_frame": 90, "scoring_team": "A"},
]


@pytest.mark.parametrize(
    ("side", "frame", "expected"),
    [
        (1, 59, ("A", 1, None)),
        # Pair spans are half-open, so frame 60 belongs to the next pair.
        (1, 60, (None, 2, "scoring_team_unresolved")),
        (1, 90, (None, None, "court_pair_unresolved")),
        (-1, 10, ("B", 3, None)),
        (-1, 50, (None, None, "court_pair_unresolved")),
        (None, 10, (None, None, "court_side_undecided")),
        (1, None, (None, None, "court_side_undecided")),
    ],
)
def test_court_side_maps_to_one_scoring_team_at_the_cited_frame(
    side: int | None, frame: int | None, expected: tuple[Any, ...]
) -> None:
    assert _team_at(_PAIRS, side, frame) == expected
