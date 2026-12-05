from __future__ import annotations

import builtins
import io
import json
import sys
from argparse import Namespace
from collections.abc import Callable
from dataclasses import asdict, replace
from functools import partial
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from runpy import run_path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.analytics.comparison.sequence_baseline import project_score_prefix
from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.ingest.v4_reader import V4Release
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_SHA256
from src.tennis_scene.analytics.point_outcome.sequence import evaluate_confirmation
from src.tennis_scene.analytics.point_outcome.sequence.baseline import infer_baseline
from src.tennis_scene.analytics.point_outcome.sequence.confirmation.__main__ import (
    _resolver,
)
from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    score_match,
)
from src.tennis_scene.analytics.point_outcome.sequence.connections import (
    RelaxedConstraint,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    TERMINAL_MODES,
    MatchInput,
    TerminalMode,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferenceAttempt,
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import (
    DiagnosticArc,
    JointGraph,
    OnePointPerClipError,
    build_graph,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    Layers,
    evaluate_joint,
    score_candidates,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    WeightedPaths,
    reachability,
    weighted_paths,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import MeijiObservations
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    CourtRoster,
)
from src.tennis_scene.analytics.point_outcome.sequence.opening import (
    OpeningEnd,
    first_server_as_a,
)
from src.tennis_scene.analytics.point_outcome.sequence.perturbations import (
    CONDITIONS,
    Condition,
    EditedObservations,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    Candidate,
    PlayerAttempt,
    PlayerEvidence,
    _attempt_fields,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_match import InitialCondition, MatchSetup, PointWon, transition
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount, match_over
from tests.support import process_rss
from tests.support.module_process import assert_module_succeeds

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
    assert set(asdict(point.serves[0])) == {
        "frame", "end", "court", "attempt", "opening_pair_end",
    }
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


def test_stats_projection_keeps_local_winner_after_score_prefix_stops() -> None:
    contacts = (OPENING, BOUNCE, replace(BOUNCE, source_event_id="last", frame=44))
    knots = {20: ORIGIN, 32: LEGAL, 44: (-2.0, -7.0, 0.04)}
    first = _clip(0, contacts, knots)
    missing = _clip(1, (), {0: ORIGIN})
    later = _clip(2, contacts, knots)
    match = _match(first, missing, later, opening=InitialCondition(ScoreCount()))

    projection = project_score_prefix(match, infer_baseline(match))

    earlier, gap, tail = projection.points
    assert earlier["facts"]["winner_team"]["confirmed"] is None
    assert set(earlier["facts"]["winner_team"]["candidates"]) == {"A", "B"}
    assert earlier["facts"]["winner_team"]["hold_reason"] == "multiple_candidates"
    assert {row["clip_id"] for row in projection.transitions} == {first.clip_id}
    assert gap["facts"]["score_after"]["hold_reason"] == "point_missing"
    assert tail["facts"]["score_after"] == {
        "confirmed": None,
        "candidates": [],
        "bounds": None,
        "missing_value": True,
        "hold_reason": "score_chain_interrupted",
    }
    assert tail["facts"]["winner_side"]["confirmed"] == 1
    assert tail["attempts"]["serve"]["facts"]["result"]["confirmed"] == "in"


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
    graph = build_graph(match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
    reach = reachability(graph.lattice)
    prefix = score_candidates(graph, reach.through_windows(graph.window_layers), 0, 20)
    both = score_candidates(graph, reach.connected, 0, 20)
    assert prefix["winner_team"]["candidates"] == {"A", "B"}
    assert both["winner_team"]["candidates"] == {"B"}
    assert both["winner_team"]["confirmed"]
    assert both["score_after"]["bounds"]["points"] == [3, 3, 1, 1]


@pytest.mark.parametrize("mode", TERMINAL_MODES)
def test_research_labels_the_first_team_and_dp_uses_the_supplied_start(
    mode: TerminalMode,
) -> None:
    serve = replace(OPENING, court_side=-1)
    clip = _clip(0, (serve,), {20: (2, -11, 2)})
    match = _match(clip, opening=InitialCondition(ScoreCount(), "B", 1))
    evidence = PlayerEvidence({}, {}, {})
    fixed = build_graph(match, evidence, terminal_mode=mode, sequence_rules="legacy")
    assert {
        (fixed.states[state].match.position.first_server, fixed.states[state].opening_a_end)
        for state in fixed.lattice.initial
    } == {("B", 1)}
    research, opening = first_server_as_a(match, sequence_rules="legacy")
    assert opening == OpeningEnd(-1, "serve")
    graph = build_graph(research, evidence, terminal_mode=mode, sequence_rules="legacy")
    assert {
        (graph.states[state].match.position.first_server, graph.states[state].opening_a_end)
        for state in graph.lattice.initial
    } == {("A", -1)}


def test_research_holds_the_opening_end_when_only_a_later_clip_has_service() -> None:
    first = _clip(0, (), {0: ORIGIN})
    later = _clip(1, (OPENING,), {20: ORIGIN})
    research, opening = first_server_as_a(_match(first, later), sequence_rules="legacy")
    assert opening == OpeningEnd(None, hold_reason="opening_serve_unobserved")
    graph = build_graph(research, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    assert {
        (graph.states[state].match.position.first_server, graph.states[state].opening_a_end)
        for state in graph.lattice.initial
    } == {("A", -1), ("A", 1)}


def test_joint_requires_a_mode_and_filters_incomplete_matches_only_when_requested() -> None:
    clip = _clip(0, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    opening = InitialCondition(ScoreCount(games=(4, 1), points=(3, 0)), "A", 1)
    match = _match(clip, opening=opening)
    evidence = PlayerEvidence({}, {}, {})
    omitted: dict[str, Any] = {}
    with pytest.raises(TypeError, match="terminal_mode"):
        build_graph(match, evidence, sequence_rules="legacy", **omitted)
    with pytest.raises(TypeError, match="sequence_rules"):
        build_graph(match, evidence, terminal_mode="unconstrained", **omitted)
    for mode in TERMINAL_MODES:
        graph = build_graph(match, evidence, terminal_mode=mode, sequence_rules="legacy")
        support = reachability(graph.lattice)
        states = {
            graph.score_after(arc).match.count
            for layer in support.connected for arc in layer
            if arc.stop == len(graph.lattice.layers) - 1
        }
        assert states
        assert {match_over(match.setup.rules, count) for count in states} == (
            {True, False} if mode == "unconstrained" else {True}
        )
    incomplete = build_graph(_match(clip), evidence, terminal_mode="match_complete", sequence_rules="legacy")
    with pytest.raises(ValueError, match="required terminal match state"):
        reachability(incomplete.lattice)


def test_one_point_policy_keeps_non_scoring_intervals_and_resets_each_clip() -> None:
    later = replace(OPENING, source_event_id="later-serve", frame=60)
    bounce = replace(BOUNCE, source_event_id="later-bounce", frame=72)
    first = _clip(
        0, (OPENING, BOUNCE, later, bounce),
        {20: ORIGIN, 32: LEGAL, 60: ORIGIN, 72: LEGAL},
    )
    last = _clip(1, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    match = _match(first, last)
    evidence = PlayerEvidence({}, {}, {})
    baseline = build_graph(match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
    constrained = build_graph(
        match, evidence, terminal_mode="unconstrained", sequence_rules="bounded_single_point",
    )
    paths = reachability(constrained.lattice, rules_only=True).connected
    first_stop = constrained.window_layers[0][1]
    assert {
        sum(constrained.score_after(arc).match.count.points)
        for row in paths[:first_stop] for arc in row if arc.stop == first_stop
    } == {1}
    assert {
        sum(constrained.score_after(arc).match.count.points)
        for row in paths for arc in row if arc.stop == len(paths) - 1
    } == {2}

    def skips(graph: JointGraph, layers: Layers) -> set[tuple[int, int, int]]:
        stop = graph.window_layers[0][1]
        return {
            (option.start_frame, option.stop_frame, arc.cost.rejected)
            for row in layers[:stop] for arc in row
            if (option := graph.choices[arc.choice]).point is None
        }

    assert skips(constrained, paths) == skips(
        baseline, reachability(baseline.lattice, rules_only=True).connected,
    ) == {(0, 60, 3), (60, len(first.track.valid), 3)}
    baseline_paths = reachability(baseline.lattice, rules_only=True).connected
    assert {
        sum(baseline.score_after(arc).match.count.points)
        for row in baseline_paths[:baseline.window_layers[0][1]]
        for arc in row if arc.stop == baseline.window_layers[0][1]
    } == {0, 1, 2}


def test_one_point_policy_reports_an_infeasible_clip_or_match_end() -> None:
    empty = _clip(0, (), {0: ORIGIN})
    played = _clip(1, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    evidence = PlayerEvidence({}, {}, {})
    with pytest.raises(OnePointPerClipError, match="exactly one point in each clip"):
        build_graph(
            _match(empty, played), evidence, terminal_mode="unconstrained",
            sequence_rules="bounded_single_point",
        )
    with pytest.raises(OnePointPerClipError, match="and completes the match"):
        build_graph(
            _match(played), evidence, terminal_mode="match_complete",
            sequence_rules="bounded_single_point",
        )


def test_infeasible_clip_holds_all_facts_and_keeps_scoring_remaining_conditions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = (OPENING, BOUNCE, replace(BOUNCE, source_event_id="last", frame=44))
    first = _clip(0, events, {20: ORIGIN, 32: LEGAL, 44: (-2.0, -7.0, 0.04)})
    later = replace(
        _clip(1, events, {20: (-2, 11, 2), 32: (2, -4, 0.04), 44: (2, -7, 0.04)}),
        clip_id="unreported-clip",
    )
    release = V4Release("fixture", "meiji_4cam", "video_000", "manifest", "sums", 0, 0, ())
    observed = MeijiObservations(_match(first, later), release, {})
    empty = replace(_clip(1, (), {0: ORIGIN}), clip_id="unreported-clip")
    ref = ReferencePoint(
        first.clip_id, "train", start_frame=20, terminal_frame=44, winner_side=1,
        terminal_cause="unreturned", before=ScoreCount(), after=ScoreCount(points=(1, 0)),
        server="A", winner="A", game_ended=False,
        attempts=(ReferenceAttempt(20, 1, 0, "in", None, 1, "fixture"),),
    )
    references = References(
        (ref, replace(ref, clip_id=later.clip_id, split="val")),
        {
            "terminal_gt_sha256": TERMINAL_GT_SHA256,
            "known_terminal_causes": 2,
            "terminal_cause_exclusions": {},
            "v4_manifest_sha256": "manifest",
            "projects_sha256": "scores",
            "serve_observations_sha256": "serves",
        },
    )
    failed = "E4-1-s42"

    def prepare(_: Path, original: MeijiObservations, case: Condition) -> EditedObservations:
        if case.label == failed:
            original = replace(original, match=_match(first, empty))
        return EditedObservations(original, {})

    def run_inline(target: Callable[..., None], _label: str, *args: Any) -> float:
        target(*args)
        return 1.0

    monkeypatch.setattr(evaluate_confirmation, "source_commit", lambda: "a" * 40)
    monkeypatch.setattr(evaluate_confirmation, "read_pinned_json", lambda *_: {})
    monkeypatch.setattr(evaluate_confirmation, "read_meiji_observations", lambda *_, **__: observed)
    monkeypatch.setattr(evaluate_confirmation, "prepare_condition", prepare)
    monkeypatch.setattr(evaluate_confirmation, "rebuild_player_observations", lambda *_: {})
    monkeypatch.setattr(
        evaluate_confirmation, "project_player_evidence", lambda *_, **__: PlayerEvidence({}, {}, {}),
    )
    monkeypatch.setattr(evaluate_confirmation, "read_meiji_references", lambda *_, **__: references)
    monkeypatch.setattr(evaluate_confirmation, "_run_isolated", run_inline)

    report = evaluate_confirmation.run_evaluation(
        root=tmp_path, resolver=_resolver(tmp_path), players=tmp_path / "players",
        terminal_reference=(tmp_path / "gt", TERMINAL_GT_SHA256),
        terminal_modes=("unconstrained",), requested_splits=("train",),
        sequence_rules="bounded_single_point", candidate="fixture",
    )

    mode = report["modes"]["unconstrained"]
    assert mode["conditions"].keys() == {case.label for case in CONDITIONS}
    assert "unreported-clip" not in json.dumps(report)
    assert [
        label for label, condition in mode["conditions"].items() if "hold_reason" in condition
    ] == [failed]
    held = mode["conditions"][failed]
    assert held["hold_reason"] == "one_point_per_clip_infeasible"
    assert held["opening"] is None
    assert held["point_status"] == [{
        "clip_id": first.clip_id, "correct_facts": [], "wrong_facts": [],
        "included_facts": [], "holds": ["one_point_per_clip_infeasible"],
    }]
    train = held["splits"]["train"]
    for metric in ("M1", "M2", "M3"):
        assert train[metric] == {"eligible": 1, "correct": 0, "correct_points": []}
    assert train["confirmed_winners"] == {"winner_team": {}, "winner_side": {}}
    assert train["score_after_inclusion"] == {"included": 0, "eligible": 1}
    assert train["score_path_included"] is held["splits"]["overall"]["score_path_included"] is False
    assert all(
        field["emitted"] == field["wrong"] == 0
        for scores in (train["facts"], train["serve_attempts"])
        for field in scores.values()
    )
    summary = mode["splits"]["train"]
    assert summary["conditions"][failed]["hold_reason"] == held["hold_reason"]
    for label, retained in [(failed, 0), ("E4-2-s44", 1)]:
        retention = summary["M4"][label]
        assert (retention["retained"], retention["control_confirmed"]) == (retained, 1)
        winner_end = retention["winner_end"]
        assert (winner_end["retained"], winner_end["control_confirmed"]) == (retained, 1)


def test_scoring_a_split_checks_one_path_with_other_clips_unconstrained() -> None:
    first = _clip(0, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    later = _clip(1, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    match = _match(first, later)
    graph = build_graph(match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    support = reachability(graph.lattice, rules_only=True)
    train = ReferencePoint(
        first.clip_id, "train", start_frame=20, before=ScoreCount(),
        after=ScoreCount(points=(1, 0)), server="A", winner="A", game_ended=False,
    )
    incompatible = replace(train, clip_id=later.clip_id, split="test")
    refs = References((train, incompatible), {})
    groups, _ = score_match(graph, support.connected, match, refs, splits=frozenset(("train",)))
    assert groups.keys() == {"train", "overall"}
    assert groups["train"]["score_path_included"] is True
    assert groups["overall"]["score_path_included"] is True
    assert score_match(graph, support.connected, match, refs, splits=None)[0]["overall"]["score_path_included"] is False


def test_joint_keeps_an_unseen_window_and_continues_without_a_gt_anchor() -> None:
    empty = _clip(0, (), {0: ORIGIN})
    empty = replace(
        empty, track=replace(empty.track, valid=np.zeros(60, dtype=np.bool_))
    )
    later = _clip(1, (OPENING, BOUNCE), {20: (-2, 11, 2), 32: (2, -4, 0.04)})
    match = _match(empty, later)
    graph = build_graph(match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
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


def test_joint_holds_equal_values_when_serves_belong_to_different_points() -> None:
    second = replace(OPENING, source_event_id="second", frame=40)
    on_center = (0.0, 11.0, 2.0)
    clip = _clip(0, (OPENING, second), {20: on_center, 40: on_center})
    match = _match(clip)
    graph = build_graph(match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    support = reachability(graph.lattice).connected
    assert {
        choice.point.serves[0].frame
        for arc in (arc for layer in support for arc in layer)
        if (choice := graph.choices[arc.choice]).start_frame <= 40 < choice.stop_frame
        and choice.point is not None
    } == {20, 40}
    boundary = score_candidates(graph, support, 0, 40)["game_boundary"]
    assert boundary["candidates"] == {False}
    assert not boundary["confirmed"]
    assert boundary["hold"] == "point_correspondence_unresolved"

    references = References(
        (ReferencePoint(clip.clip_id, "train", 40, game_ended=False),), {}
    )
    scored = evaluate_joint(graph, support, support, match, references)
    fact = scored["groups"]["overall"]["facts"]["game_boundary"]
    assert (fact["included"], fact["decided"], fact["correct"]) == (1, 0, 0)


def test_joint_holds_number_and_replay_with_unobserved_service_lead_in() -> None:
    clip = _clip(0, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    coverage = clip.track.valid.copy()
    coverage[:20] = False
    clip = replace(clip, track=replace(clip.track, event_coverage=coverage))
    match = _match(clip)
    [baseline] = infer_baseline(match).clips
    [point] = baseline.points
    [serve] = point.serves
    assert (serve.attempt.serve_number, serve.attempt.replay_index) == (None, None)
    graph = build_graph(match, PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    support = reachability(graph.lattice).connected
    reference = ReferencePoint(
        clip.clip_id,
        "train",
        20,
        attempts=(ReferenceAttempt(20, 2, 1, "in", None, 1, "visual"),),
    )
    scored = evaluate_joint(
        graph, support, support, match, References((reference,), {})
    )
    group = scored["groups"]["overall"]
    assert group["serve_detections"]["matched"] == 1
    for name in ("number", "replay_index"):
        assert group["serve_attempts"][name]["decided"] == 0
        assert group["serve_attempts"][name]["wrong"] == 0


def test_joint_keeps_the_observed_point_and_allows_one_unobserved_score_after_it() -> (
    None
):
    clip = _clip(0, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    coverage = clip.track.valid.copy()
    coverage[40:] = False
    clip = replace(clip, track=replace(clip.track, event_coverage=coverage))
    graph = build_graph(_match(clip), PlayerEvidence({}, {}, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    for rules_only in (False, True):
        visible, gap, end = reachability(graph.lattice, rules_only=rules_only).connected
        assert not end
        assert any(
            arc.stop == 2 and graph.choices[arc.choice].point is not None
            for arc in visible
        )
        incoming = {
            arc.after
            for arc in visible
            if arc.stop == 1
            and (point := graph.choices[arc.choice].point) is not None
            and [serve.frame for serve in point.serves] == [20]
        }
        assert incoming
        hidden = [
            arc
            for arc in gap
            if arc.before in incoming
            and graph.choices[arc.choice].reason == "unobserved_point_in_gap"
        ]
        assert hidden
        assert all(
            arc.stop == 2 and sum(graph.states[arc.after].match.count.points) == 2
            for arc in hidden
        )


def test_joint_rejects_service_and_linked_return_as_one_contact() -> None:
    reply = GeometryEvent(
        "reply", 44, "shot", "groundstroke_backhand", court_side=-1, status="certain"
    )
    clip = _clip(
        0, (OPENING, BOUNCE, reply), {20: ORIGIN, 32: LEGAL, 44: (-2, -5, 1.0)}
    )
    coverage = clip.track.valid.copy()
    coverage[50:] = False
    clip = replace(clip, track=replace(clip.track, event_coverage=coverage))
    match = _match(clip)
    [baseline] = infer_baseline(match).clips
    assert baseline.points[0].serves[0].attempt.result == "in"
    evidence = PlayerEvidence(
        {},
        {(clip.clip_id, "serve"): PlayerAttempt({}, return_event="reply")},
        {},
    )
    graph = build_graph(match, evidence, terminal_mode="unconstrained", sequence_rules="legacy")
    rejected = [
        arc.cost
        for arc in graph.lattice.layers[0]
        if graph.choices[arc.choice].rejected_contacts == {"serve"}
    ]
    assert rejected
    assert all(cost.rejected == 1 for cost in rejected)
    assert all(cost.log_weight(players=2.0, repairs=0.0) == -1 for cost in rejected)


def test_joint_charges_both_ends_of_one_roster_span_once_across_points() -> None:
    second = replace(OPENING, source_event_id="second", frame=40)
    on_center = (0.0, 11.0, 2.0)
    clip = _clip(0, (OPENING, second), {20: on_center, 40: on_center})
    attempts = {}
    for serve, confidence in ((OPENING, 0.5), (second, 1.0)):
        row: dict[str, Any] = {
            "frame": serve.frame,
            "return_event_id": None,
            "observations": {
                key: {"status": "missing", "reasons": []}
                for key in (
                    "server_player",
                    "server_team",
                    "serve_end",
                    "service_court",
                    "receiver",
                )
            },
            "evidence": {},
        }
        for team, end in (("a", -1), ("b", 1)):
            key = f"{serve.source_event_id}:roster:{end}"
            row["evidence"][key] = {"method": "s3_stable_roster", "span": [0, 60]}
            row["observations"][f"team_{team}_end"] = {
                "status": "resolved",
                "candidates": [
                    {"value": end, "confidence": confidence, "evidence": [key]}
                ],
            }
        attempts[(clip.clip_id, serve.source_event_id)] = _attempt_fields(
            clip.clip_id, row, {"A": 1, "B": -1}
        )
    assert {
        candidate.roster_span
        for attempt in attempts.values()
        for candidate in attempt.fields.values()
    } == {(clip.clip_id, 0, 60)}
    graph = build_graph(_match(clip), PlayerEvidence({}, attempts, {}), terminal_mode="unconstrained", sequence_rules="legacy")
    first, second_layer, _ = graph.lattice.layers

    def awarded(arc: Arc) -> bool:
        option = graph.choices[arc.choice]
        return option.point is not None and not option.double_fault

    merged = [arc for arc in first if arc.stop == 2 and awarded(arc)]
    split = [
        (left, right)
        for left in first
        if left.stop == 1 and awarded(left)
        for right in second_layer
        if right.before == left.after and awarded(right)
    ]
    assert merged and split
    assert all((arc.cost.rejected, arc.cost.players) == (1, 1.0) for arc in merged)
    assert all(
        (left.cost.rejected, left.cost.players, right.cost.rejected, right.cost.players)
        == (1, 0.5, 0, 0.5)
        for left, right in split
    )


@pytest.mark.skipif(sys.platform != "linux", reason="Condition RSS uses Linux procfs")
def test_joint_reference_changes_only_scoring_and_development_omits_test(
    tmp_path: Path,
) -> None:
    assert_module_succeeds(__file__, str(tmp_path), cwd=PROJECT_ROOT)


def _check_joint_reference_changes_only_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = PROJECT_ROOT / "knowledge/runs/run-i3353-match-sequence/compare.py"
    # A file import can cache bytecode next to the script.
    runner = tmp_path / source.name
    runner.write_bytes(source.read_bytes())
    spec = spec_from_file_location("meiji_match_comparison", runner)
    assert spec is not None and spec.loader is not None
    comparison = module_from_spec(spec)
    spec.loader.exec_module(comparison)
    # Use the resettable counter in both ConditionBudget.check and receipt.
    # An exec can preserve ru_maxrss.
    monkeypatch.setattr(
        comparison,
        "resource",
        SimpleNamespace(
            RUSAGE_SELF=comparison.resource.RUSAGE_SELF,
            getrusage=lambda _: SimpleNamespace(ru_maxrss=process_rss.rss_kib("VmHWM")),
        ),
    )
    stable_report = run_path(str(source.with_name("compare_reproduction.py")))[
        "stable_report"
    ]

    second_bounce = replace(BOUNCE, source_event_id="second_bounce", frame=44)
    train = _clip(
        0,
        (OPENING, BOUNCE, second_bounce),
        {20: (-2, 11, 2), 32: (2, -4, 0.04), 44: (2, -7, 0.04)},
    )
    val = _clip(1, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    test = _clip(2, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    release = V4Release(
        "fixture", "meiji_4cam", "video_000", "manifest", "sums", 0, 0, ()
    )
    observed = MeijiObservations(_match(train, val, test), release, {})
    monkeypatch.setattr(comparison, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(comparison, "build_graph", partial(build_graph, terminal_mode="unconstrained"))
    monkeypatch.setattr(
        comparison, "read_meiji_observations", lambda *args, **kwargs: observed
    )
    monkeypatch.setattr(
        comparison,
        "load_player_evidence",
        lambda *args, **kwargs: PlayerEvidence({}, {}, {}),
    )
    monkeypatch.setattr(comparison, "GRID", ((1.0, 1.0),))

    root = tmp_path / "data/tennis_multiview/processed/meiji_4cam"
    scores = root / "projects.json"
    terminal = root / "point_outcome_gt/terminal_cause_gt.v1.json"
    serves = root / "point_outcome_gt/observations_v1/serves.tsv"
    serves.parent.mkdir(parents=True)
    guarded_paths = {scores, terminal, serves}
    guarded_names = {path.name for path in guarded_paths}
    opened: set[Path] = set()
    predictions: list[WeightedPaths] = []
    inference_finished = False
    original_open = io.open

    def guard(file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, Path)) and Path(file).name in guarded_names:
            path = Path(file).resolve()
            if path in guarded_paths:
                assert inference_finished, (
                    f"read {path.name} before inference completed"
                )
                opened.add(path)
        return original_open(file, *args, **kwargs)

    def finish_inference(*args: Any, **kwargs: Any) -> WeightedPaths:
        nonlocal inference_finished
        assert not inference_finished
        prediction = weighted_paths(*args, **kwargs)
        predictions.append(prediction)
        inference_finished = True
        return prediction

    def read_references(dataset: Path, *args: Any, **kwargs: Any) -> References:
        assert dataset == root
        score = json.loads(scores.read_text())
        test_score = score.pop("test_score")
        test_attempts = test_score.pop("attempts")
        test_a, test_b = test_score.pop("points")
        test_after = ScoreCount(points=(test_a, test_b))
        count = ScoreCount(points=(score.pop("points_a"), score.pop("points_b")))
        attempt = ReferenceAttempt(20, 1, 0, serves.read_text(), None, 1, "visual")
        return References(
            (
                ReferencePoint(
                    train.clip_id,
                    "train",
                    20,
                    after=count,
                    attempts=(attempt,),
                    **score,
                    **json.loads(terminal.read_text()),
                ),
                ReferencePoint(val.clip_id, "val", 20),
                ReferencePoint(
                    test.clip_id,
                    "test",
                    20,
                    after=test_after,
                    attempts=(attempt,) * test_attempts,
                    **test_score,
                ),
            ),
            {
                "ledger_points": 3,
                "game_boundaries": int(score["game_ended"])
                + int(test_score["game_ended"]),
                "known_causes": 1 + int(test_score["terminal_cause"] is not None),
                "serve_attempts": 1 + test_attempts,
            },
        )

    monkeypatch.setattr(comparison, "weighted_paths", finish_inference)
    monkeypatch.setattr(comparison, "read_meiji_references", read_references)
    options = Namespace(
        scope="development",
        boundaries="observed",
        opening="c2",
        identity="match_default",
        players=root / "player-observations.json",
    )

    def run(
        side: int,
        winner: str,
        frame: int,
        cause: str,
        service: str,
        *,
        change_test: bool = False,
    ) -> dict[str, Any]:
        nonlocal inference_finished
        inference_finished = False
        opened.clear()
        scores.write_text(
            json.dumps(
                {
                    "winner": winner,
                    "winner_side": side,
                    "game_ended": side == -1,
                    "points_a": int(side == 1),
                    "points_b": int(side == -1),
                    "test_score": {
                        "winner": "B" if change_test else "A",
                        "winner_side": -1 if change_test else 1,
                        "game_ended": change_test,
                        "terminal_cause": "double_fault" if change_test else None,
                        "terminal_frame": 51 if change_test else None,
                        "attempts": 2 if change_test else 0,
                        "points": [0, 1] if change_test else [1, 0],
                    },
                }
            )
        )
        terminal.write_text(
            json.dumps({"terminal_frame": frame, "terminal_cause": cause})
        )
        serves.write_text(service)
        with monkeypatch.context() as guarded:
            guarded.setattr(io, "open", guard)
            guarded.setattr(builtins, "open", guard)
            process_rss.reset_rss_peak()
            budget = comparison.ConditionBudget()
            result: dict[str, Any] = comparison.run(options, budget)
            budget.check(budget.arcs, budget.states)
            result["execution"] = budget.receipt()
        assert opened == guarded_paths
        return result

    original = run(1, "A", 44, "unreturned", "in")
    changed = run(-1, "B", 56, "double_fault", "fault")
    changed_test = run(1, "A", 44, "unreturned", "in", change_test=True)
    assert predictions[0] == predictions[1] == predictions[2]
    assert stable_report(original) == stable_report(changed_test)
    first, altered = original["connected_dp"], changed["connected_dp"]
    for name in ("score_after", "winner_side", "terminal_cause", "game_boundary"):
        assert first["groups"]["train"]["facts"][name]["correct"] == 1
        assert altered["groups"]["train"]["facts"][name]["wrong"] == 1
    assert "test" not in first["groups"]
    assert "whole_score_path_included" not in first
    assert [row["clip_id"] for row in first["rows"]] == [train.clip_id, val.clip_id]
    _check_condition_budget_limit(comparison, monkeypatch)


def _check_condition_budget_limit(
    comparison: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise the original limit without allocating 2 GiB in CI.
    peak_kib = 2 * 1024**2

    def read_peak(field: str) -> int:
        assert field == "VmHWM"
        return peak_kib

    with monkeypatch.context() as measurement:
        measurement.setattr(process_rss, "rss_kib", read_peak)
        budget = comparison.ConditionBudget()
        budget.check(6, 6)
        assert budget.receipt()["peak_rss_kib"] == peak_kib

        peak_kib += 1
        with pytest.raises(
            RuntimeError,
            match=rf"^Condition budget exceeded: .*'peak_rss_kib': {peak_kib},",
        ):
            budget.check(6, 6)


@pytest.mark.parametrize(
    "constraint", ["service_order", "end_changes", "game_boundary"]
)
def test_diagnostic_connects_legal_moves_across_only_the_selected_field(
    constraint: RelaxedConstraint,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _clip(0, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    gap = _clip(1, (), {0: ORIGIN})
    last = _clip(2, (OPENING, BOUNCE), {20: ORIGIN, 32: LEGAL})
    match = _match(first, gap, last)
    evidence = PlayerEvidence({}, {}, {})
    graph = build_graph(match, evidence, terminal_mode="unconstrained", sequence_rules="legacy", relaxed_constraint=constraint)
    support = reachability(graph.lattice, rules_only=True)
    first_layer, last_layer = support.connected[0], support.connected[2]
    following = next(
        arc
        for arc in first_layer
        if isinstance(arc, DiagnosticArc)
        and graph.score_edge(arc).after.match.count == ScoreCount(points=(0, 1))
    )
    point = graph.score_edge(following)
    actual = point.after.match
    assert following.before in graph.lattice.initial
    assert point.before.match.count == ScoreCount()

    found = []
    for arc in last_layer:
        if arc.before != following.after or not isinstance(arc, DiagnosticArc):
            continue
        move = graph.score_edge(arc)
        before = move.before.match
        assert (
            move.after.match
            in transition(match.setup, before, PointWon(move.winner)).states
        )
        if constraint == "game_boundary":
            assert (
                replace(before, position=replace(before.position, count=actual.count))
                == actual
            )
            if before.count.points == (3, 2) and move.game_ended:
                found.append(arc)
        elif constraint == "service_order":
            assert (
                replace(
                    before,
                    position=replace(
                        before.position, first_server=actual.position.first_server
                    ),
                    first_players=actual.first_players,
                )
                == actual
            )
            if move.server == "B":
                found.append(arc)
        else:
            assert replace(before, team_a_end=actual.team_a_end) == actual
            if before.team_a_end == -1:
                found.append(arc)
    assert found
    assert graph.relaxed_constraint == constraint
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    report = import_module("knowledge.runs.run-i3390-match-sequence-ablation.report")
    joins = report.diagnostic_connections(graph, support, match, {last.clip_id})
    assert any(
        row["constraint"] == constraint
        and row["previous_move_after"] == asdict(point.after)
        and row["next_move_before"] == asdict(graph.score_edge(candidate).before)
        for row in joins
        for candidate in found
    )
    with pytest.raises(ValueError, match="diagnostic scoring"):
        score_candidates(graph, support.connected, 2, 20)


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as child_patches:
        _check_joint_reference_changes_only_scoring(Path(sys.argv[1]), child_patches)
