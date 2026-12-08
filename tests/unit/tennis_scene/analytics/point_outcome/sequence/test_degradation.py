from __future__ import annotations

from dataclasses import replace

import pytest

from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.point_outcome.sequence.baseline import infer_baseline
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import build_graph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    evaluate_joint,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import reachability
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    OutcomeObservationEdit,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    project_sequence,
)
from src.utils.paths import PROJECT_ROOT
from tests.unit.tennis_scene.analytics.point_outcome.sequence.test_baseline import (
    BOUNCE,
    OPENING,
    _clip,
    _match,
)

RUN = PROJECT_ROOT / "knowledge/runs/run-i3391-match-sequence-robustness"
_OBSERVED_RETURN = GeometryEvent(
    "return", 32, "shot", "groundstroke_forehand", court_side=-1, status="certain"
)


def _served_clip(index: int) -> ClipObservation:
    second = replace(BOUNCE, source_event_id="second", frame=44)
    clip: ClipObservation = _clip(
        index,
        (OPENING, BOUNCE, second),
        {20: (-2, 11, 2), 32: (2, -4, 0.04), 44: (2, -7, 0.04)},
    )
    return clip


def test_missing_terminal_time_keeps_the_outcome_but_hides_its_clock() -> None:
    clip = _served_clip(0)
    clean = infer_baseline(_match(clip)).clips[0].points[0]
    assert clean.outcome.terminal_frame == 44
    altered = replace(
        clip, outcome_edit=OutcomeObservationEdit("second", "terminal_time_missing")
    )
    result = infer_baseline(_match(altered)).clips[0].points[0]
    assert result.outcome.terminal_frame is result.outcome.terminal_time_s is None
    assert result.outcome.terminal_event_id is None
    assert result.outcome.winner_side == clean.outcome.winner_side
    assert result.outcome.terminal_cause == clean.outcome.terminal_cause
    assert result.winning_pair_end == clean.winning_pair_end


@pytest.mark.parametrize("hide_cause", (False, True), ids=("observed", "missing"))
def test_double_fault_keeps_observed_winner_and_terminal_time(hide_cause: bool) -> None:
    clip: ClipObservation = _clip(
        0,
        (
            OPENING,
            GeometryEvent("net-1", 30, "net", "net_fault", status="certain"),
            replace(OPENING, source_event_id="second", frame=80),
            GeometryEvent("net-2", 90, "net", "net_fault", status="certain"),
        ),
        {20: (-2, 11, 2), 30: (0, 0, 0.5), 80: (-2, 11, 2), 90: (0, 0, 0.5)},
    )
    if hide_cause:
        clip = replace(
            clip, outcome_edit=OutcomeObservationEdit("net-2", "cause_missing")
        )
    observed = _match(clip)
    graph = build_graph(observed, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    support = reachability(graph.lattice)
    assert support.rejected == 0
    surviving = [
        graph.choices[arc.choice] for layer in support.connected for arc in layer
    ]
    assert {item.double_fault for item in surviving} == {True}
    assert {
        item.point.outcome.terminal_frame
        for item in surviving
        if item.point is not None
    } == {90}

    references = References(
        (
            ReferencePoint(
                clip.clip_id,
                "train",
                start_frame=20,
                terminal_frame=90,
                winner_side=-1,
                terminal_cause="double_fault",
            ),
        ),
        {},
    )
    evaluated = evaluate_joint(
        graph, support.connected, support.connected, observed, references
    )["groups"]["overall"]["facts"]
    assert evaluated["point_end_within_window"]["correct"] == 1
    assert evaluated["winner_side"]["correct"] == 1
    assert evaluated["terminal_cause"]["decided"] == (0 if hide_cause else 1)


@pytest.mark.parametrize(
    ("first_contact", "height", "hold_reason"),
    [
        (BOUNCE, 0.04, "point_start_unresolved"),
        (_OBSERVED_RETURN, 1.0, "serve_not_observed"),
        (replace(_OBSERVED_RETURN, court_side=0), 1.0, "contact_side_unknown"),
    ],
)
def test_missing_first_serve_holds_the_point_start_with_a_later_serve(
    first_contact: GeometryEvent, height: float, hold_reason: str
) -> None:
    later = replace(OPENING, source_event_id="later", frame=40)
    clip = _clip(0, (first_contact, later), {32: (2, -9, height), 40: (-2, 11, 2)})
    match = _match(clip)
    evidence = PlayerEvidence({}, {}, {})
    graph = build_graph(match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
    support = reachability(graph.lattice).connected
    rules = reachability(graph.lattice, rules_only=True).connected
    reference = ReferencePoint(clip.clip_id, "train", start_frame=20)

    scored = evaluate_joint(graph, support, rules, match, References((reference,), {}))
    [row] = scored["rows"]
    assert hold_reason in row["holds"]
    assert "point_start_within_window" not in row["wrong"]
    assert row["predicted_points"] == 0

    projected = project_sequence(match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
    [point] = [
        row for row in projected.points if row["anchor_source_event_id"] == "later"
    ]
    assert point["anchor_frame"] == 40
    assert point["facts"]["point_start"]["confirmed"] is None
    assert point["facts"]["point_start"]["candidates"] == []
    assert point["attempts"]["later"]["frame"] == 40
    assert point["facts"]["score_after"]["candidates"]


def test_observed_serve_keeps_its_start_when_the_side_is_unknown() -> None:
    serve = replace(OPENING, court_side=0)
    clip = _clip(0, (serve,), {20: (2, 11, 2)})
    projected = project_sequence(
        _match(clip), PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy"
    )

    [point] = projected.points
    assert point["facts"]["point_start"]["confirmed"] == 20
    assert any(
        row["status"] == "supported"
        and row["evidence"]["local_outcome"]["hold_reason"] == "contact_side_unknown"
        for row in projected.options
    )
