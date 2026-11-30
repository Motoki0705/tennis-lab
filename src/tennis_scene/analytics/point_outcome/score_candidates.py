"""Follow feasible score transitions under automatic point observations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from src.tennis_scene.analytics.point_outcome.rules import CourtSide
from src.tennis_scene.analytics.point_outcome.scoring import (
    ScoreInput,
    game_ended,
    initial_position,
    side_for_team,
)
from src.tennis_scene.clip_studio.project import (
    MatchSettings,
    count_from_dict,
    count_to_dict,
)
from src.tennis_scene.clip_studio.score_chain import Position
from src.utils.tennis_scoring import (
    ScoreCount,
    Side,
    SoftTennisRules,
    TennisRules,
    _point_target,
    match_over,
)

ObservationPolicy = Literal["service", "service_and_end"]
OBSERVATION_POLICIES: tuple[ObservationPolicy, ...] = ("service", "service_and_end")
MAX_SCORE_CANDIDATES = 1024


@dataclass(frozen=True, slots=True)
class ScoreCandidate:
    position: Position
    team_a_court_side: CourtSide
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
            Position(count_from_dict(row["count"]), row["first_server"]),
            row["team_a_court_side"],
            row["hard_tiebreak_phase"],
        )

    def advance(self, match: MatchSettings, winner: Side) -> ScoreCandidate:
        before = self.position.count
        following = self.position.advance(match, winner)
        next_phase = 0
        change = False
        if game_ended(before, following.count):
            change = sum(before.games) % 2 == 0
        elif _point_target(match.rules, before) > 4:
            if isinstance(match.rules, SoftTennisRules):
                # The final game changes ends after 2, 6, 10, ... points.
                change = (sum(before.points) + 1) % 4 == 2
            else:
                next_phase = (self.hard_tiebreak_phase + 1) % 6
                change = next_phase == 0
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


@dataclass(frozen=True, slots=True)
class CandidateStep:
    transitions: tuple[ScoreTransition, ...] = ()
    hold_reason: str | None = None
    incoming: int = 0
    matching: int = 0
    following: int = 0


def _initial_candidates(
    match: MatchSettings, count: ScoreCount, a_side: CourtSide | None
) -> tuple[tuple[ScoreCandidate, ...], str | None]:
    position = initial_position(match, count)
    if position is None:
        return (), "initial_service_order_unknown"
    if a_side is None:
        return (), "initial_court_side_unavailable"
    target = _point_target(match.rules, count)
    phases: tuple[int, ...] = (0,)
    if isinstance(match.rules, TennisRules) and target > 4:
        # Removing four points preserves service blocks. A normalized mid-game
        # count at deuce can stand for three different points modulo six.
        phases = (0, 4, 8) if min(count.points) >= target - 1 else (0,)
        phases = tuple((sum(count.points) + extra) % 6 for extra in phases)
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
) -> tuple[CandidateStep, tuple[ScoreCandidate, ...]]:
    incoming = len(candidates)
    playable = [
        (candidate, candidate.position.server(match))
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
    team_a_court_side: CourtSide | None,
    observation_policy: ObservationPolicy,
    limit: int = MAX_SCORE_CANDIDATES,
) -> tuple[CandidateStep, ...]:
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
    steps: list[CandidateStep] = []
    seen: set[str] = set()
    interrupted = False
    for point in timeline:
        if point.anchor is not None or point.initial:
            raise ValueError("An explicit initial score rejects confirmed anchors")
        if point.clip_id in seen:
            raise ValueError(f"Duplicate clip in score timeline: {point.clip_id}")
        seen.add(point.clip_id)
        if interrupted:
            step = CandidateStep(hold_reason="score_chain_interrupted")
        elif point.hold_reason or point.status != "point" or initial_hold:
            step = CandidateStep(
                hold_reason=point.hold_reason or initial_hold or point.status,
                incoming=len(candidates),
            )
        else:
            step, candidates = _advance_candidates(
                match, candidates, point, observation_policy, limit
            )
        steps.append(step)
        interrupted = step.hold_reason is not None

    reachable: set[ScoreCandidate] | None = None
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        if not step.transitions:
            continue
        transitions = tuple(
            edge
            for edge in step.transitions
            if reachable is None or edge.after in reachable
        )
        reachable = {edge.before for edge in transitions}
        steps[index] = replace(step, transitions=transitions)
    return tuple(steps)
