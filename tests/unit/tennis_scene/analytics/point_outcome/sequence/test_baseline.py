from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.point_outcome.sequence.baseline import infer_baseline
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import build_graph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    evaluate_joint,
    score_candidates,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import reachability
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    CourtRoster,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    Candidate,
    PlayerAttempt,
    PlayerEvidence,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.utils.tennis_match import InitialCondition, MatchSetup
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount

XYZ = tuple[float, float, float]
RULES = ScoringRules.soft_tennis(9)
KNOWN_OPENING = InitialCondition(ScoreCount(), "A", 1)
ORIGIN = (2.0, 11.0, 2.0)
OPENING = GeometryEvent(
    "serve", 20, "shot", "serve_overhead", court_side=1, status="certain"
)
BOUNCE = GeometryEvent("first_bounce", 32, "bounce", "bounce", status="certain")
LEGAL = (-2.0, -4.0, 0.04)


def _clip(
    index: int,
    events: tuple[GeometryEvent, ...],
    knots: dict[int, XYZ],
) -> ClipObservation:
    frames = max(60, max(knots) + 15)
    timeline = np.arange(frames)
    samples = sorted(knots)
    positions = np.asarray([knots[frame] for frame in samples])
    track = BallTrajectory(
        np.column_stack([np.interp(timeline, samples, axis) for axis in positions.T]),
        np.ones(frames, dtype=np.bool_),
        20,
    )
    return ClipObservation(
        f"clip-{index}",
        30 * index,
        30 * index + 20,
        track,
        events,
        (CourtRoster(0, frames, (("p1", "p2"), ("p3", "p4"))),),
    )


def _match(
    *clips: ClipObservation,
    opening: InitialCondition = KNOWN_OPENING,
) -> MatchInput:
    return MatchInput(
        MatchSetup(RULES, "doubles", (opening,)),
        SOFT_TENNIS_STANDARD,
        clips,
        "observed",
    )


def test_observed_point_merges_fault_and_let_restarts_before_double_fault() -> None:
    clip = _clip(
        0,
        (
            OPENING,
            BOUNCE,
            replace(OPENING, source_event_id="second", frame=120),
            GeometryEvent("let", 130, "net", "service_let", status="certain"),
            replace(
                OPENING, source_event_id="replay", frame=225, subtype="serve_underhand"
            ),
            GeometryEvent("net", 245, "net", "net_fault", status="certain"),
        ),
        {
            20: ORIGIN,
            32: (-2, -9, 0.04),
            120: ORIGIN,
            130: (0, 0, 1.05),
            225: ORIGIN,
            245: (0, 0, 0.5),
        },
    )
    [prediction] = infer_baseline(_match(clip)).clips
    [point] = prediction.points
    assert point.merged_segments == 3
    assert [
        (
            serve.attempt.serve_number,
            serve.attempt.replay_index,
            serve.attempt.result,
            serve.attempt.fault_cause,
        )
        for serve in point.serves
    ] == [(1, 0, "fault", "long"), (2, 0, "let", None), (2, 1, "fault", "net")]
    assert (
        point.outcome.terminal_cause,
        point.outcome.winner_side,
        point.outcome.terminal_frame,
    ) == ("double_fault", -1, 245)
    [step] = prediction.steps
    assert {edge.after.match.count.points for edge in step.transitions} == {(0, 1)}


@pytest.mark.parametrize(
    ("origin", "landing", "missing", "reason", "court"),
    [
        (ORIGIN, (0, -4, 0.04), False, "near_line", "left"),
        ((0, 11, 2), LEGAL, False, "service_box_side_unknown", None),
        (ORIGIN, LEGAL, True, "tracking_gap", None),
    ],
    ids=("line", "service-box", "clip-028-window"),
)
def test_return_keeps_the_unresolved_service_and_point_on_hold(
    origin: XYZ,
    landing: XYZ,
    missing: bool,
    reason: str,
    court: str | None,
) -> None:
    reply = GeometryEvent(
        "reply", 44, "shot", "groundstroke_backhand", court_side=-1, status="certain"
    )
    net = GeometryEvent("net", 50, "net", "net_fault", status="certain")
    clip = _clip(
        0,
        (replace(OPENING, frame_uncertainty=5), BOUNCE, reply, net),
        {20: origin, 32: landing, 44: (-2, -5, 1.0), 50: (0, 0, 0.5)},
    )
    coverage = clip.track.valid.copy()
    if missing:
        # As in clip_028, all event centres are covered and the start of the
        # service contact window remains outside annotation coverage.
        coverage[15:20] = False
    clip = replace(clip, track=replace(clip.track, event_coverage=coverage))
    [prediction] = infer_baseline(_match(clip)).clips
    [point] = prediction.points
    [serve] = point.serves
    assert serve.court == court
    assert (serve.attempt.result, serve.attempt.hold_reason) == ("unknown", reason)
    assert (point.outcome.terminal_cause, point.outcome.winner_side) == (
        "unknown",
        None,
    )
    assert point.outcome.hold_reason == reason
    assert point.outcome.evidence_event_ids == ("serve", "first_bounce", "reply")


def test_next_serving_pair_reduces_the_accepted_c4_prefix_under_c12_rules() -> None:
    first = _clip(0, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    second = replace(first, clip_id="clip-1", source_start_s=30, source_end_s=50)
    opening = InitialCondition(ScoreCount(points=(3, 0)), "A", 1, (0, 0))

    earlier, later = infer_baseline(_match(first, second, opening=opening)).clips
    [prefix] = earlier.steps
    [following] = later.steps
    assert prefix.following == 3
    assert {edge.winner for edge in prefix.transitions} == {"B"}
    assert {edge.after.match.count for edge in prefix.transitions} == {
        ScoreCount(points=(3, 1))
    }
    assert {edge.server for edge in following.transitions} == {"A"}


def test_missing_point_stops_the_score_without_stopping_local_inference() -> None:
    first = _clip(0, (), {0: ORIGIN})
    second = _clip(1, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    empty, later = infer_baseline(_match(first, second)).clips
    assert not empty.points
    assert empty.steps[0].hold_reason == "point_missing"
    assert later.points[0].serves[0].attempt.result == "in"
    assert later.steps[0].hold_reason == "score_chain_interrupted"


def test_unknown_opening_preserves_both_labels_for_the_same_scoring_end() -> None:
    second_bounce = replace(BOUNCE, source_event_id="second_bounce", frame=44)
    clip = _clip(
        0,
        (OPENING, BOUNCE, second_bounce),
        {20: ORIGIN, 32: LEGAL, 44: (-2.0, -7.0, 0.04)},
    )
    [prediction] = infer_baseline(
        _match(clip, opening=InitialCondition(ScoreCount()))
    ).clips
    assert prediction.points[0].outcome.winner_side == 1
    assert {edge.winner for edge in prediction.steps[0].transitions} == {"A", "B"}
    with pytest.raises(ValueError, match="condition"):
        replace(_match(clip), condition="auto")  # type: ignore[arg-type]


def test_joint_uses_next_serving_pair_to_resolve_a_winner() -> None:
    first = _clip(0, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    second = _clip(1, (OPENING, BOUNCE), {20: (-2, 11, 2), 32: (2, -4, 0.04)})
    initial = InitialCondition(ScoreCount(points=(3, 0)), "A", 1)
    match = _match(first, second, opening=initial)
    evidence = PlayerEvidence(
        {},
        {(second.clip_id, "serve"): PlayerAttempt({"server_pair": Candidate(1, 1)})},
        {},
    )
    graph = build_graph(match, evidence)
    reach = reachability(graph.lattice)
    prefix = score_candidates(graph, reach.through_windows(graph.window_layers), 0, 20)
    both = score_candidates(graph, reach.connected, 0, 20)
    assert prefix["winner_team"]["candidates"] == {"A", "B"}
    assert both["winner_team"]["candidates"] == {"B"}
    assert both["winner_team"]["confirmed"]
    assert both["score_after"]["bounds"]["points"] == [3, 3, 1, 1]


def test_joint_keeps_an_unseen_window_and_continues_without_a_gt_anchor() -> None:
    empty = _clip(0, (), {0: ORIGIN})
    empty = replace(
        empty, track=replace(empty.track, valid=np.zeros(60, dtype=np.bool_))
    )
    later = _clip(1, (OPENING, BOUNCE), {20: (-2, 11, 2), 32: (2, -4, 0.04)})
    match = _match(empty, later)
    graph = build_graph(match, PlayerEvidence({}, {}, {}))
    reach = reachability(graph.lattice)
    rules = reachability(graph.lattice, rules_only=True)
    assert any(
        graph.choices[arc.choice].reason == "unobserved_point_opening"
        for arc in rules.connected[0]
    )
    assert any(
        graph.choices[arc.choice].point is not None for arc in reach.connected[1]
    )
    candidates = score_candidates(graph, rules.connected, 0, 20)["score_after"]
    assert candidates["candidates"] == {
        ScoreCount(points=(1, 0)),
        ScoreCount(points=(0, 1)),
    }
    assert not candidates["confirmed"]


def test_joint_reference_changes_only_scoring_and_development_omits_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    point = _clip(0, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    second = replace(point, clip_id="clip-1", source_start_s=30, source_end_s=50)
    match = _match(point, second)
    allowlist = {"serve", "first_bounce"}
    assert {event.source_event_id for event in point.events} == allowlist

    def denied(*args: object, **kwargs: object) -> None:
        raise AssertionError("Inference unexpectedly opened a file")

    with monkeypatch.context() as patcher:
        patcher.setattr("pathlib.Path.open", denied)
        patcher.setattr("builtins.open", denied)
        graph = build_graph(match, PlayerEvidence({}, {}, {}))
        supported = reachability(graph.lattice).connected
    prediction = score_candidates(graph, supported, 0, 20)
    original = ReferencePoint(
        point.clip_id,
        "train",
        20,
        terminal_frame=44,
        winner_side=1,
        winner="A",
        after=ScoreCount(points=(1, 0)),
        terminal_cause="unreturned",
        game_ended=False,
    )
    changed = replace(
        original,
        terminal_frame=48,
        winner_side=-1,
        winner="B",
        after=ScoreCount(points=(4, 0)),
        terminal_cause="double_fault",
        game_ended=True,
    )
    test = ReferencePoint(second.clip_id, "test", 20, after=ScoreCount())

    def report(ref: ReferencePoint) -> dict[str, object]:
        return evaluate_joint(
            graph,
            supported,
            supported,
            match,
            References((ref, test), {}),
            splits=frozenset({"train"}),
        )

    first, altered = report(original), report(changed)
    assert first != altered
    assert "whole_score_path_included" not in first
    rows = first["rows"]
    assert isinstance(rows, list)
    assert [row["clip_id"] for row in rows] == [point.clip_id]
    assert score_candidates(graph, supported, 0, 20) == prediction
