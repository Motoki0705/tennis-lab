"""Evaluate C21 score- and outcome-based team statistics on connected paths."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from typing import Any, cast

from src.tennis_scene.analytics.metrics import (
    MATCH_SEQUENCE_SOURCE,
    TERMINAL_CAUSES_BY_SOURCE,
    ScoreRateOutcome,
    TerminalCause,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import MatchInput
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferencePoint,
    References,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import JointGraph
from src.tennis_scene.analytics.point_outcome.sequence.joint_evaluation import (
    Layers,
    arc_projection,
    observed_opening,
)
from src.tennis_scene.analytics.point_outcome.sequence.path_intervals import (
    LOST,
    OUTSIDE,
    WON,
    Interval,
    Outcomes,
    StatisticArc,
    StatisticPaths,
    independent_interval,
    path_interval,
    uncertain_windows,
)
from src.tennis_scene.analytics.statistics_score_candidates import opportunity_outcome
from src.tennis_scene.analytics.statistics_scoring import (
    ScoreOpportunity,
    opportunities_at,
)
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import ZERO, ScoreCount, Side, other_side, require_side

Row = dict[str, Any]
UNKNOWN = LOST | WON
RATE_OUTCOMES: dict[ScoreRateOutcome, Outcomes] = {
    "outside": OUTSIDE,
    "lost": LOST,
    "won": WON,
}
RATES = (
    "point.win_rate",
    "serve.point_win_rate",
    "return.point_win_rate",
    "serve.first_in_rate",
    "serve.first_point_win_rate",
    "serve.second_point_win_rate",
    "serve.double_fault_rate",
    "game.service_win_rate",
    "game.return_win_rate",
    "score.break_point_conversion_rate",
    "score.break_point_saved_rate",
    "score.game_point_conversion_rate",
    "score.match_point_conversion_rate",
)


@dataclass(frozen=True, slots=True)
class Statistic:
    metric: str
    team: Side
    rate: bool = False
    cause: TerminalCause | None = None


@dataclass(frozen=True, slots=True)
class PointFacts:
    server: Side
    winner: Side
    opportunity: ScoreOpportunity
    game_in_scope: bool
    first_in: bool | None
    double_fault: bool | None
    cause: TerminalCause | None


def _statistics() -> Iterable[Statistic]:
    teams: tuple[Side, Side] = ("A", "B")
    for team in teams:
        yield from (Statistic(metric, team, rate=True) for metric in RATES)
        yield Statistic("point.played_count", team)
        yield Statistic("serve.double_fault_count", team)
        for cause in TERMINAL_CAUSES_BY_SOURCE[MATCH_SEQUENCE_SOURCE]:
            yield Statistic("point.terminal_cause_count", team, cause=cause)
            yield Statistic("point.terminal_cause_win_count", team, cause=cause)


def _binary(value: bool | None) -> Outcomes:
    if value is None:
        return UNKNOWN
    return WON if value else LOST


def _cause(point: PointFacts, cause: TerminalCause) -> Outcomes:
    if cause == "double_fault" or point.double_fault is True:
        if cause != "double_fault":
            return LOST
        return _binary(point.double_fault)
    return _binary(None if point.cause is None else point.cause == cause)


def _outcomes(stat: Statistic, point: PointFacts | None) -> Outcomes:
    if point is None:
        return OUTSIDE
    metric = stat.metric
    won = _binary(stat.team == point.winner)
    if stat.cause is not None:
        won_population = metric == "point.terminal_cause_win_count"
        return (
            _cause(point, stat.cause)
            if (stat.team == point.winner) == won_population
            else OUTSIDE
        )
    if metric == "point.played_count":
        return WON
    if metric == "point.win_rate":
        return won
    if metric.startswith("score."):
        return RATE_OUTCOMES[
            opportunity_outcome(
                metric,
                stat.team,
                point.server,
                point.winner,
                point.opportunity,
            )
        ]
    returning = metric in ("return.point_win_rate", "game.return_win_rate")
    if stat.team != (other_side(point.server) if returning else point.server):
        return OUTSIDE
    if metric.startswith("game."):
        return won if point.game_in_scope else OUTSIDE
    if metric in ("return.point_win_rate", "serve.point_win_rate"):
        return won
    if metric in ("serve.double_fault_count", "serve.double_fault_rate"):
        return _binary(point.double_fault)
    if metric == "serve.first_in_rate":
        return _binary(point.first_in)
    if metric not in ("serve.first_point_win_rate", "serve.second_point_win_rate"):
        raise ValueError(f"Unknown path statistic: {metric}")
    if point.first_in is None:
        return OUTSIDE | won
    return (
        won if point.first_in == (metric == "serve.first_point_win_rate") else OUTSIDE
    )


def _first_in(attempts: Iterable[tuple[int | None, str | None]]) -> bool | None:
    first = set[str]()
    second = False
    for number, result in attempts:
        if number == 1 and result in ("in", "fault"):
            first.add(result)
        elif number == 2:
            second = True
    if second:
        return None if "in" in first else False
    if len(first) == 1:
        return "in" in first
    return None


def _prediction(
    graph: JointGraph,
    layers: Layers,
    rules: ScoringRules,
    selected: tuple[bool, ...],
    *,
    include_confirmed: bool = True,
) -> tuple[StatisticPaths, list[PointFacts | None], list[set[int]]]:
    if graph.relaxed_constraint is not None:
        raise ValueError("Team statistics require connected legal score transitions")
    first_nodes = tuple(2 * state for state in graph.lattice.initial)
    reachable = [set[int]() for _ in layers]
    reachable[0].update(first_nodes)
    weighted: list[list[StatisticArc]] = [[] for _ in layers]
    fact_ids: dict[PointFacts | None, int] = {None: 0}
    confirmed = []

    @cache
    def opportunity(before: ScoreCount, server: Side) -> ScoreOpportunity:
        return opportunities_at(rules, before, server)

    @cache
    def observed_first_in(choice: int) -> bool | None:
        point = graph.choices[choice].point
        assert point is not None
        return _first_in(
            (item.attempt.serve_number, item.attempt.result) for item in point.serves
        )

    for (first, stop), in_scope in zip(graph.window_layers, selected, strict=True):
        # A game counts only if every point in it belongs to the split. Keep
        # this flag alongside the score state when otherwise identical paths merge.
        options: dict[int, set[int]] = defaultdict(set)
        openings: dict[int, tuple[int, str] | None] = {}
        for start in range(first, stop):
            for arc in layers[start]:
                choice = graph.choices[arc.choice]
                point = None
                game_ended = False
                game_opening = False
                if in_scope and choice.point is not None:
                    arc_facts = arc_projection(graph, arc)
                    before = arc_facts["score_before"]
                    assert isinstance(before, ScoreCount)
                    server = require_side(arc_facts["server_team"], "statistics server")
                    winner = require_side(arc_facts["winner_team"], "statistics winner")
                    game_opening = before.points == ZERO
                    game_ended = bool(arc_facts["game_boundary"])
                    cause = cast(TerminalCause | None, arc_facts["terminal_cause"])
                    first_in = observed_first_in(arc.choice)
                    double = choice.double_fault or cause == "double_fault"
                    df: bool | None = double
                    if (
                        not double
                        and cause is None
                        and choice.latent
                        and winner != server
                        and first_in is not True
                    ):
                        df = None
                    point = PointFacts(
                        server,
                        winner,
                        opportunity(before, server),
                        False,
                        False if double else first_in,
                        df,
                        cause,
                    )
                for prefix_in_scope in (False, True):
                    # An even node has an out-of-scope or unobserved game prefix.
                    source = 2 * arc.before + int(prefix_in_scope)
                    if source not in reachable[start]:
                        continue
                    if choice.point is None:
                        game_in_scope = prefix_in_scope
                    else:
                        game_in_scope = in_scope and (game_opening or prefix_in_scope)
                    successor = 2 * arc.after + int(game_in_scope and not game_ended)
                    facts = point
                    if (
                        point is not None
                        and game_in_scope
                        and game_ended
                        and point.opportunity.regular_game
                    ):
                        facts = replace(point, game_in_scope=True)
                    key = fact_ids.setdefault(facts, len(fact_ids))
                    weighted[start].append(
                        StatisticArc(source, successor, arc.stop, key)
                    )
                    reachable[arc.stop].add(successor)
                    if in_scope and include_confirmed:
                        options[arc.choice].add(key)
                        if arc.choice not in openings:
                            openings[arc.choice] = observed_opening(graph, arc)
            reachable[start].clear()
        # Use the C21 identity check: every feasible option covering an observed
        # serve frame must select the same opening. A skipped frame disproves it.
        for opening in set(openings.values()) - {None}:
            assert opening is not None
            frame, _ = opening
            covering = [
                index
                for index in options
                if graph.choices[index].start_frame
                <= frame
                < graph.choices[index].stop_frame
            ]
            if covering and all(openings[index] == opening for index in covering):
                confirmed.append(set().union(*(options[index] for index in covering)))

    paths = StatisticPaths(
        first_nodes,
        tuple(tuple(row) for row in weighted),
        frozenset(start for start, _ in graph.window_layers),
    )
    return paths, list(fact_ids), confirmed


def _reference(
    references: References, rules: ScoringRules, selected: tuple[bool, ...]
) -> list[PointFacts]:
    result = []
    game_in_scope = False
    for ref, in_scope in zip(references.points, selected, strict=True):
        if not in_scope:
            game_in_scope = False
            continue
        if (
            ref.before is None
            or ref.server is None
            or ref.winner is None
            or ref.game_ended is None
        ):
            raise ValueError(
                "Selected reference points require a confirmed score ledger"
            )
        game_in_scope |= ref.before.points == ZERO
        opportunity = opportunities_at(rules, ref.before, ref.server)
        cause = ref.terminal_cause
        first_in = _first_in((item.number, item.result) for item in ref.attempts)
        double: bool | None = None
        if cause is not None:
            double = cause == "double_fault"
        elif ref.winner == ref.server or any(
            item.result == "in" for item in ref.attempts
        ):
            double = False
        result.append(
            PointFacts(
                ref.server,
                ref.winner,
                opportunity,
                ref.game_ended and opportunity.regular_game and game_in_scope,
                False if double else first_in,
                double,
                cause,
            )
        )
        if ref.game_ended:
            game_in_scope = False
    return result


def _scalar(units: Sequence[Outcomes], *, rate: bool) -> Row:
    numerator = denominator = 0
    for choices in units:
        if len(choices) == 1:
            n, d = next(iter(choices))
            numerator += n
            denominator += d
    value = (
        (Fraction(numerator, denominator) if rate else Fraction(numerator))
        if denominator
        else None
    )
    return {
        "value": str(value) if value is not None else None,
        "numerator": numerator,
        "denominator": denominator,
        "hold_reason": "no_confirmed_eligible_units" if value is None else None,
    }


def _interval_record(interval: Interval) -> Row:
    low, high = interval.lower, interval.upper
    return {
        "lower": str(low) if low is not None else None,
        "upper": str(high) if high is not None else None,
        "width": str(high - low) if low is not None and high is not None else None,
        "zero_denominator_possible": interval.zero_denominator_possible,
        "hold_reason": "no_positive_denominator" if low is None else None,
    }


def _contains(
    interval: Interval, lower: Fraction | None, upper: Fraction | None
) -> bool | None:
    if lower is None or upper is None:
        return None
    return (
        interval.lower is not None
        and interval.upper is not None
        and interval.lower <= lower
        and upper <= interval.upper
    )


def _compare_interval(interval: Interval, reference: Row) -> Row:
    value = reference["value"]
    reference_value = Fraction(value) if value is not None else None
    low = reference["range"]["lower"]
    high = reference["range"]["upper"]
    low = Fraction(low) if low is not None else None
    high = Fraction(high) if high is not None else None
    overlaps = None
    if low is not None and high is not None:
        overlaps = (
            interval.lower is not None
            and interval.upper is not None
            and interval.lower <= high
            and low <= interval.upper
        )
    return {
        **_interval_record(interval),
        "contains_reference_value": _contains(
            interval, reference_value, reference_value
        ),
        "contains_reference_range": _contains(interval, low, high),
        "overlaps_reference_range": overlaps,
    }


def _reference_uncertainty(
    stat: Statistic, point: ReferencePoint, exclusions: dict[str, str]
) -> Row:
    if stat.metric.startswith(("serve.first_", "serve.second_")):
        reason = (
            "serve_number_or_result_unresolved"
            if point.attempts
            else "no_reference_serve_attempts"
        )
    else:
        reason = exclusions.get(point.clip_id, "terminal_cause_unresolved")
    return {
        "clip_id": point.clip_id,
        "reason": reason,
        "attempts": [
            {
                "ordinal": ordinal,
                "frame": attempt.frame,
                "serve_number": attempt.number,
                "replay_index": attempt.replay,
                "result": attempt.result,
                "basis": attempt.basis,
            }
            for ordinal, attempt in enumerate(point.attempts, start=1)
        ],
    }


def evaluate_path_intervals(
    graph: JointGraph, layers: Layers, rules: ScoringRules, selected: tuple[bool, ...]
) -> tuple[Interval, ...]:
    """Compute intervals only. A relaxed budget does not change any confirmations."""
    paths, facts, _ = _prediction(
        graph, layers, rules, selected, include_confirmed=False
    )

    @cache
    def bounds(outcomes: tuple[Outcomes, ...], rate: bool) -> Interval:
        return path_interval(paths, outcomes, rate=rate)

    return tuple(
        bounds(tuple(_outcomes(stat, point) for point in facts), stat.rate)
        for stat in _statistics()
    )


def add_rejection_slack(stats: Row, slack: int, intervals: Sequence[Interval]) -> None:
    for row, interval in zip(stats["cells"], intervals, strict=True):
        row.setdefault("path_by_rejection_slack", {})[str(slack)] = _compare_interval(
            interval,
            row["reference"],
        )


def evaluate_team_statistics(
    graph: JointGraph, layers: Layers, observed: MatchInput, references: References
) -> Row:
    """Aggregate train windows on complete paths without using reference scores in inference."""
    if tuple(point.clip_id for point in references.points) != tuple(
        clip.clip_id for clip in observed.clips
    ):
        raise ValueError("Reference clips must match the statistics chronology")
    selected = tuple(point.split == "train" for point in references.points)
    if not any(selected):
        raise ValueError("Team statistics require a nonempty train population")
    paths, facts, confirmed = _prediction(graph, layers, observed.setup.rules, selected)
    reference = _reference(references, observed.setup.rules, selected)
    train_points = [point for point in references.points if point.split == "train"]
    exclusions = references.audit.get("terminal_cause_exclusions", {})

    @cache
    def bounds(
        outcomes: tuple[Outcomes, ...], rate: bool, independent: bool
    ) -> Interval:
        return path_interval(paths, outcomes, rate=rate, independent=independent)

    @cache
    def count_uncertain(outcomes: tuple[Outcomes, ...]) -> int:
        return uncertain_windows(paths, outcomes)

    rows = []
    for stat in _statistics():
        outcomes = tuple(_outcomes(stat, point) for point in facts)
        scalar = _scalar(
            [
                frozenset().union(*(outcomes[index] for index in unit))
                for unit in confirmed
            ],
            rate=stat.rate,
        )
        reference_units = [_outcomes(stat, point) for point in reference]
        ref_scalar = _scalar(reference_units, rate=stat.rate)
        ref_range = independent_interval(reference_units, rate=stat.rate)
        unresolved = [
            _reference_uncertainty(stat, point, exclusions)
            for point, unit in zip(train_points, reference_units, strict=True)
            if len(unit) > 1
        ]
        ref_record = {
            **ref_scalar,
            "unresolved_units": len(unresolved),
            "unresolved_points": unresolved,
            "range": _interval_record(ref_range),
        }
        rows.append(
            {
                "metric": stat.metric,
                "team": stat.team,
                "terminal_cause": stat.cause,
                "confirmed_only": scalar,
                "uncertain_train_windows": count_uncertain(outcomes),
                "reference": ref_record,
                "pointwise": _compare_interval(
                    bounds(outcomes, stat.rate, True), ref_record
                ),
                "path": _compare_interval(
                    bounds(outcomes, stat.rate, False), ref_record
                ),
            }
        )
    return {
        "train_windows": sum(selected),
        "confirmed_openings": len(confirmed),
        "cells": rows,
    }
