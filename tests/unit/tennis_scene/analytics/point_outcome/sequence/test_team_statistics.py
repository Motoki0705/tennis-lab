from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy as np

from src.tennis_scene.analytics.geometry import BallTrajectory
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    LocalPoint,
    MatchInput,
    ObservedServe,
    SequenceState,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferenceAttempt,
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import PointOption
from src.tennis_scene.analytics.point_outcome.sequence.joint import JointGraph
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    EvidenceCost,
    Lattice,
    reachability,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
)
from src.tennis_scene.analytics.point_outcome.sequence.team_statistics import (
    add_rejection_slack,
    evaluate_path_intervals,
    evaluate_team_statistics,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.utils.tennis_match import (
    InitialCondition,
    MatchSetup,
    PointWon,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ScoreCount, Side

Game = tuple[Side, tuple[Side, ...]]
GAMES: tuple[tuple[Game, ...], ...] = (
    (
        ("A", ("A", "A", "A", "A")),
        ("B", ("B", "B", "B", "B")),
        ("A", ("B", "B", "B", "B")),
    ),
    (
        ("A", ("A", "B", "B", "B", "B")),
        ("B", ("A", "A", "A", "A")),
        ("A", ("A", "A", "A", "A")),
    ),
)
HELD_OUT = 5


def _cause(server: Side, winner: Side, index: int) -> TerminalCause:
    return "double_fault" if winner != server and index == 1 else "net_error"


def _match() -> tuple[JointGraph, MatchInput, References]:
    setup = MatchSetup(
        ScoringRules.soft_tennis(9),
        "doubles",
        (InitialCondition(ScoreCount(), "A", 1),),
    )
    state = initial_states(setup)[0]
    states = [SequenceState(state, 1)]
    contexts = [point_context(setup, state)]
    track = BallTrajectory(np.zeros((20, 3)), np.ones(20, dtype=np.bool_), 30)
    clips = tuple(ClipObservation(str(i), i, i + 1, track, ()) for i in range(13))
    match = MatchInput(setup, SOFT_TENNIS_STANDARD, clips, "observed")
    choose: list[PointOption] = []
    layers: list[list[Arc]] = [[] for _ in range(len(clips) + 1)]
    refs = []
    # The final variant has a rejected edge. Distinct node IDs on each path
    # mean there are exactly these complete matches before evidence filtering.
    for variant, games in enumerate((*GAMES, GAMES[0])):
        index = source = 0
        for server, winners in games:
            for winner in winners:
                before = states[source].match
                context = point_context(setup, before)
                assert context.server.team == server
                moved = transition(setup, before, PointWon(winner))
                after = moved.states[0]
                target = len(states)
                states.append(SequenceState(after, 1))
                contexts.append(point_context(setup, after))
                cause = _cause(server, winner, index)
                df = cause == "double_fault"
                calls = ("fault", "fault") if df else ("in",)
                serves = tuple(
                    ObservedServe(
                        4 + number,
                        context.court_end,
                        None,
                        ServeAttempt(
                            number,
                            0,
                            call,
                            None,
                            f"serve-{number}",
                            None,
                        ),
                    )
                    for number, call in enumerate(calls, start=1)
                )
                outcome = PointOutcome(
                    terminal_cause=cause, winner_side=before.end_for(winner)
                )
                point = LocalPoint(0, 20, outcome, serves)
                layers[index].append(
                    Arc(
                        source,
                        target,
                        index + 1,
                        len(choose),
                        EvidenceCost(rejected=int(variant == 2 and index == 0)),
                    )
                )
                choose.append(
                    PointOption(index + 1, point, double_fault=df, stop_frame=20)
                )
                if variant == 1:
                    refs.append(
                        ReferencePoint(
                            str(index),
                            "val" if index == HELD_OUT else "train",
                            terminal_cause=cause,
                            before=before.count,
                            after=after.count,
                            server=server,
                            winner=winner,
                            game_ended=moved.game_ended,
                            attempts=tuple(
                                ReferenceAttempt(
                                    serve.frame,
                                    serve.attempt.serve_number,
                                    0,
                                    serve.attempt.result,
                                    None,
                                    context.court_end,
                                    "synthetic",
                                )
                                for serve in serves
                            ),
                        )
                    )
                index += 1
                source = target
        if index < len(clips):
            layers[index].append(
                Arc(source, source, index + 1, len(choose), EvidenceCost())
            )
            choose.append(PointOption(index + 1, stop_frame=20))
    graph = JointGraph(
        Lattice((0,), tuple(tuple(layer) for layer in layers)),
        tuple(states),
        tuple(contexts),
        tuple(choose),
        tuple((i, i + 1) for i in range(len(clips))),
        0,
        0,
    )
    return graph, match, References(tuple(refs), {})


def _tally(games: tuple[Game, ...]) -> dict[tuple[str, str, str | None], Fraction]:
    points = []
    complete_games = []
    index = 0
    for server, winners in games:
        if not index <= HELD_OUT < index + len(winners):
            complete_games.append((server, winners[-1]))
        for winner in winners:
            if index != HELD_OUT:
                points.append((server, winner, _cause(server, winner, index)))
            index += 1
    values: dict[tuple[str, str, str | None], Fraction] = {}
    for team in ("A", "B"):
        serves = [(winner, cause) for server, winner, cause in points if server == team]
        returns = [winner for server, winner, _ in points if server != team]
        games_served = [winner for server, winner in complete_games if server == team]
        games_returned = [winner for server, winner in complete_games if server != team]
        values["point.played_count", team, None] = Fraction(len(points))
        values["serve.point_win_rate", team, None] = Fraction(
            sum(winner == team for winner, _ in serves),
            len(serves),
        )
        values["return.point_win_rate", team, None] = Fraction(
            returns.count(team), len(returns)
        )
        values["serve.double_fault_count", team, None] = Fraction(
            sum(cause == "double_fault" for _, cause in serves),
        )
        values["serve.first_in_rate", team, None] = Fraction(
            sum(cause != "double_fault" for _, cause in serves),
            len(serves),
        )
        if games_served:
            values["game.service_win_rate", team, None] = Fraction(
                games_served.count(team), len(games_served)
            )
        if games_returned:
            values["game.return_win_rate", team, None] = Fraction(
                games_returned.count(team), len(games_returned)
            )
        for cause in ("net_error", "double_fault"):
            for won, metric in (
                (True, "point.terminal_cause_win_count"),
                (False, "point.terminal_cause_count"),
            ):
                values[metric, team, cause] = Fraction(
                    sum(
                        (winner == team) == won and reason == cause
                        for _, winner, reason in points
                    )
                )
    return values


def test_three_games_match_enumerated_team_statistics() -> None:
    graph, match, refs = _match()
    support = reachability(graph.lattice)
    report = evaluate_team_statistics(graph, support.connected, match, refs)
    assert report["train_windows"] == 12
    assert report["confirmed_openings"] == 11
    rows = {
        (row["metric"], row["team"], row["terminal_cause"]): row
        for row in report["cells"]
    }
    left, right = map(_tally, GAMES)
    for key, expected in left.items():
        row: dict[str, Any] = rows[key]
        lo, hi = sorted((expected, right[key]))
        assert Fraction(row["path"]["lower"]) == lo, key
        assert Fraction(row["path"]["upper"]) == hi, key
        assert (
            Fraction(row["pointwise"]["lower"])
            <= lo
            <= hi
            <= Fraction(row["pointwise"]["upper"])
        )
        assert row["path"]["contains_reference_range"] is True, key
    no_game = rows["game.service_win_rate", "B", None]["path"]
    assert no_game["lower"] is None
    assert no_game["hold_reason"] == "no_positive_denominator"
    service = rows["serve.point_win_rate", "A", None]
    assert Fraction(service["path"]["width"]) < Fraction(service["pointwise"]["width"])


def test_mixed_split_game_prefixes_survive_a_score_state_merge() -> None:
    source, match, _ = _match()
    opening = source.lattice.layers[0][0]
    skip = len(source.choices)
    # The same opening point lies in window 0 on one path and in held-out
    # window 1 on the other. Both paths merge after window 1 at 1–0.
    layers = (
        (opening, Arc(0, 0, 1, skip, EvidenceCost())),
        (
            replace(opening, stop=2),
            Arc(opening.after, opening.after, 2, skip, EvidenceCost()),
        ),
        *((replace(source.lattice.layers[i][0], stop=i + 2),) for i in range(1, 4)),
        (),
    )
    graph = replace(
        source,
        lattice=Lattice((0,), layers),
        window_layers=tuple((i, i + 1) for i in range(5)),
        choices=(*source.choices, PointOption(0, stop_frame=20)),
    )
    match = replace(match, clips=match.clips[:5])
    reference = []
    for index, row in enumerate(layers[:-1]):
        if index == 1:
            reference.append(ReferencePoint("1", "val"))
            continue
        edge = graph.score_edge(row[0])
        reference.append(
            ReferencePoint(
                str(index),
                "train",
                before=edge.before.match.count,
                after=edge.after.match.count,
                server=edge.server,
                winner=edge.winner,
                game_ended=edge.game_ended,
            )
        )
    report = evaluate_team_statistics(
        graph, layers, match, References(tuple(reference), {})
    )
    game = next(
        row
        for row in report["cells"]
        if row["metric"] == "game.service_win_rate" and row["team"] == "A"
    )
    assert game["path"]["lower"] == game["path"]["upper"] == "1"
    assert game["path"]["zero_denominator_possible"] is True
    assert game["confirmed_only"]["value"] is None


def test_reference_overlap_keeps_the_train_attempt_evidence() -> None:
    graph, match, refs = _match()
    altered = list(refs.points)
    for index in (0, HELD_OUT):
        ref = altered[index]
        [attempt] = ref.attempts
        altered[index] = replace(ref, attempts=(replace(attempt, result=None),))
    refs = replace(refs, points=tuple(altered))
    support = reachability(graph.lattice)
    report = evaluate_team_statistics(graph, support.connected, match, refs)
    rate = next(
        row
        for row in report["cells"]
        if row["metric"] == "serve.first_in_rate" and row["team"] == "A"
    )
    assert rate["path"]["lower"] == "8/9"
    assert rate["reference"]["range"]["lower"] == "7/9"
    assert rate["reference"]["range"]["upper"] == "8/9"
    assert rate["path"]["contains_reference_range"] is False
    assert rate["path"]["overlaps_reference_range"] is True
    assert rate["reference"]["unresolved_points"] == [
        {
            "clip_id": "0",
            "reason": "serve_number_or_result_unresolved",
            "attempts": [
                {
                    "ordinal": 1,
                    "frame": 5,
                    "serve_number": 1,
                    "replay_index": 0,
                    "result": None,
                    "basis": "synthetic",
                }
            ],
        }
    ]
    assert all(
        point["clip_id"] != str(HELD_OUT)
        for row in report["cells"]
        for point in row["reference"]["unresolved_points"]
    )

    selected = tuple(point.split == "train" for point in refs.points)
    intervals = evaluate_path_intervals(
        graph, support.connected, match.setup.rules, selected
    )
    add_rejection_slack(report, 0, intervals)
    assert all(
        row["path"] == row["path_by_rejection_slack"]["0"] for row in report["cells"]
    )
