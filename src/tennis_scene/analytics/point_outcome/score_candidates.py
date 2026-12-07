"""Follow feasible score transitions under automatic point observations."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import isclose, isfinite
from typing import Any, Generic, Literal, TypeVar

from src.tennis_scene.analytics.point_outcome.scoring import (
    ScoreInput,
    initial_position,
    side_for_team,
)
from src.tennis_scene.human_annotation.project import (
    MatchSettings,
    count_from_dict,
    count_to_dict,
)
from src.utils.tennis_scoring import (
    CourtEnd,
    ScoreCount,
    ScorePosition,
    Side,
    end_changes_after_point,
    game_ended,
    game_rule,
    match_over,
)

ObservationPolicy = Literal["service", "service_and_end"]
OBSERVATION_POLICIES: tuple[ObservationPolicy, ...] = ("service", "service_and_end")
MAX_SCORE_CANDIDATES = 1024
SCORE_TIE_ABS_TOLERANCE = 1e-12
_Edge = TypeVar("_Edge")
_State = TypeVar("_State")
_Observation = TypeVar("_Observation")


@dataclass(frozen=True, slots=True)
class ScoreCandidate:
    position: ScorePosition
    team_a_court_side: CourtEnd
    hard_tiebreak_phase: int = 0

    def to_record(self) -> dict[str, Any]:
        return {
            "count": count_to_dict(self.position.count),
            "first_server": self.position.first_server,
            "team_a_court_side": self.team_a_court_side,
            "hard_tiebreak_phase": self.hard_tiebreak_phase,
        }

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> ScoreCandidate:
        return cls(
            ScorePosition(count_from_dict(row["count"]), row["first_server"]),
            row["team_a_court_side"],
            row["hard_tiebreak_phase"],
        )

    def advance(self, match: MatchSettings, winner: Side) -> ScoreCandidate:
        before = self.position.count
        rules = match.rules
        following = self.position.advance(rules, winner)
        hard_break = (
            rules.sport == "tennis" and game_rule(rules, before).kind != "regular"
        )
        phase = self.hard_tiebreak_phase if hard_break else sum(before.points)
        change = end_changes_after_point(rules, before, following.count, phase)
        next_phase = (
            (phase + 1) % rules.ends.break_interval
            if hard_break and not game_ended(before, following.count)
            else 0
        )
        a_side = (
            side_for_team("B", self.team_a_court_side)
            if change
            else self.team_a_court_side
        )
        return ScoreCandidate(following, a_side, next_phase)


@dataclass(frozen=True, slots=True)
class ScoreTransition:
    before: ScoreCandidate
    after: ScoreCandidate
    server: Side
    winner: Side

    def to_record(self) -> dict[str, Any]:
        return {
            "before": self.before.to_record(),
            "after": self.after.to_record(),
            "server": self.server,
            "winner": self.winner,
        }

    @classmethod
    def from_record(cls, row: Mapping[str, Any]) -> ScoreTransition:
        return cls(
            ScoreCandidate.from_record(row["before"]),
            ScoreCandidate.from_record(row["after"]),
            row["server"],
            row["winner"],
        )


def select_score_transition(
    transitions: Sequence[ScoreTransition], previous: ScoreCandidate | None,
) -> tuple[int, ScoreTransition]:
    """Use persisted order for equally supported edges in the feasible prefix."""
    for index, edge in enumerate(transitions):
        if previous is None or edge.before == previous:
            return index, edge
    raise ValueError("Candidate score transitions do not extend the selected path")


def ranked_score_transitions(
    transitions: Sequence[ScoreTransition],
    previous: Collection[ScoreCandidate] | None,
    weights: Sequence[float] | None,
) -> tuple[tuple[int, ScoreTransition], ...]:
    """Carry every equally supported observation-based transition forward."""
    if weights is not None and (
        len(weights) != len(transitions) or not all(isfinite(weight) for weight in weights)
    ):
        raise ValueError("Candidate score weights must align with all transitions")
    if weights is None and (previous is None or len(previous) == 1):
        # Historical ledgers record their ranking as an ordered list.
        return (select_score_transition(transitions, next(iter(previous)) if previous else None),)
    available = tuple(
        (index, edge)
        for index, edge in enumerate(transitions)
        if previous is None or edge.before in previous
    )
    if not available:
        raise ValueError("Candidate score transitions do not extend the selected path")
    if weights is None:
        return available
    peak = max(weights[index] for index, _ in available)
    return tuple(
        (index, edge) for index, edge in available
        if isclose(weights[index], peak, rel_tol=0, abs_tol=SCORE_TIE_ABS_TOLERANCE)
    )


@dataclass(frozen=True, slots=True)
class CandidateStep(Generic[_Edge]):
    transitions: tuple[_Edge, ...] = ()
    hold_reason: str | None = None
    incoming: int = 0
    matching: int = 0
    following: int = 0


def forward_score_prefix(
    timeline: Iterable[_Observation],
    candidates: tuple[_State, ...],
    advance: Callable[
        [tuple[_State, ...], _Observation],
        tuple[CandidateStep[_Edge], tuple[_State, ...]],
    ],
) -> tuple[CandidateStep[_Edge], ...]:
    """Propagate candidates through the first uninterrupted run of points."""
    steps: list[CandidateStep[_Edge]] = []
    interrupted = False
    for point in timeline:
        if interrupted:
            step: CandidateStep[_Edge] = CandidateStep(hold_reason="score_chain_interrupted")
        else:
            step, candidates = advance(candidates, point)
        steps.append(step)
        interrupted = step.hold_reason is not None
    return tuple(steps)


def retain_score_prefix(
    steps: tuple[CandidateStep[_Edge], ...],
    before: Callable[[_Edge], _State],
    after: Callable[[_Edge], _State],
) -> tuple[CandidateStep[_Edge], ...]:
    """Keep the earlier edges that can still reach the end of the prefix."""
    reachable: set[_State] | None = None
    retained = list(steps)
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        if not step.transitions:
            continue
        transitions = tuple(
            edge for edge in step.transitions if reachable is None or after(edge) in reachable
        )
        reachable = {before(edge) for edge in transitions}
        retained[index] = replace(step, transitions=transitions)
    return tuple(retained)


def _initial_candidates(
    match: MatchSettings, count: ScoreCount, a_side: CourtEnd | None
) -> tuple[tuple[ScoreCandidate, ...], str | None]:
    position = initial_position(match, count)
    if position is None:
        return (), "initial_service_order_unknown"
    if a_side is None:
        return (), "initial_court_side_unavailable"
    game = game_rule(match.rules, count)
    phases: tuple[int, ...] = (0,)
    if match.rules.sport == "tennis" and game.kind != "regular":
        phases = game.possible_phases(count.points, match.rules.ends.break_interval)
    return tuple(ScoreCandidate(position, a_side, phase) for phase in phases), None


def _matches_end(candidate: ScoreCandidate, server: Side, point: ScoreInput) -> bool:
    a_side = candidate.team_a_court_side
    return point.team_a_court_side in (None, a_side) and (
        point.serving_court_side in (None, side_for_team(server, a_side))
    )


def _advance_candidates(
    match: MatchSettings,
    candidates: tuple[ScoreCandidate, ...],
    point: ScoreInput,
    policy: ObservationPolicy,
    limit: int,
) -> tuple[CandidateStep[ScoreTransition], tuple[ScoreCandidate, ...]]:
    incoming = len(candidates)
    playable = [
        (candidate, candidate.position.server(match.rules))
        for candidate in candidates
        if not match_over(match.rules, candidate.position.count)
    ]
    if not playable:
        return CandidateStep(hold_reason="point_after_match_end", incoming=incoming), ()
    matching = [
        (candidate, server)
        for candidate, server in playable
        if point.observed_server_team in (None, server)
    ]
    if not matching:
        return CandidateStep(hold_reason="score_server_conflict", incoming=incoming), ()
    if policy == "service_and_end":
        matching = [
            (candidate, server)
            for candidate, server in matching
            if _matches_end(candidate, server, point)
        ]
        if not matching:
            return CandidateStep(
                hold_reason="score_court_end_conflict", incoming=incoming
            ), ()
    winners: tuple[Side, ...] = (
        (point.winner_team,) if point.winner_team is not None else ("A", "B")
    )
    transitions = tuple(
        ScoreTransition(candidate, candidate.advance(match, winner), server, winner)
        for candidate, server in matching
        for winner in winners
    )
    following = tuple(dict.fromkeys(edge.after for edge in transitions))
    if len(following) > limit:
        return CandidateStep(
            hold_reason="score_candidate_limit_exceeded",
            incoming=incoming,
            matching=len(matching),
            following=len(following),
        ), ()
    return CandidateStep(
        transitions, incoming=incoming, matching=len(matching), following=len(following)
    ), following


def reconstruct_score_candidates(
    match: MatchSettings,
    timeline: Iterable[ScoreInput],
    *,
    initial_score: ScoreCount,
    team_a_court_side: CourtEnd | None,
    observation_policy: ObservationPolicy,
    limit: int = MAX_SCORE_CANDIDATES,
) -> tuple[CandidateStep[ScoreTransition], ...]:
    """Return all transitions consistent with the longest accepted prefix.

    A later observation can prune earlier alternatives by making their next
    state unreachable. The first failing observation ends the prefix.
    """
    if (
        observation_policy not in OBSERVATION_POLICIES
        or type(limit) is not int
        or limit < 1
    ):
        raise ValueError("Invalid automatic score candidate configuration")
    candidates, initial_hold = _initial_candidates(
        match, initial_score, team_a_court_side
    )
    if len(candidates) > limit:
        initial_hold = "score_candidate_limit_exceeded"
    def checked() -> Iterator[ScoreInput]:
        seen: set[str] = set()
        for point in timeline:
            if point.anchor is not None or point.initial:
                raise ValueError("An explicit initial score rejects confirmed anchors")
            if point.clip_id in seen:
                raise ValueError(f"Duplicate clip in score timeline: {point.clip_id}")
            seen.add(point.clip_id)
            yield point

    def advance(
        states: tuple[ScoreCandidate, ...], point: ScoreInput,
    ) -> tuple[CandidateStep[ScoreTransition], tuple[ScoreCandidate, ...]]:
        if point.hold_reason or point.status != "point" or initial_hold:
            return CandidateStep(
                hold_reason=point.hold_reason or initial_hold or point.status,
                incoming=len(states),
            ), ()
        return _advance_candidates(match, states, point, observation_policy, limit)

    steps = forward_score_prefix(checked(), candidates, advance)
    return retain_score_prefix(steps, lambda edge: edge.before, lambda edge: edge.after)
