"""Project feasible score transitions onto the score and regular-game rates."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache

from src.tennis_scene.analytics.metrics import ScoreRateOutcome
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    ScoreCandidate,
    ScoreTransition,
)
from src.tennis_scene.analytics.statistics_attribution import only_known
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint
from src.tennis_scene.analytics.statistics_scoring import (
    GAME_SERVER_PLAYER_UNRESOLVED,
    SERVER_PLAYER_UNKNOWN,
    ScoreOpportunity,
    opening_server,
    opportunities_at,
    single_server_player,
)
from src.utils.tennis_rules import ScoringRules
from src.utils.tennis_scoring import (
    ZERO,
    Side,
    game_ended,
    match_over,
    other_side,
    require_side,
)


@dataclass(frozen=True)
class RateUnit:
    point_id: int | None
    outcomes: frozenset[ScoreRateOutcome] = frozenset()
    hold_reason: str | None = None
    point_ids: tuple[int, ...] = ()
    estimates: tuple[EstimatedInput, ...] = ()


def player_score_unit(
    point_id: int | None,
    subject_id: str,
    outcomes: set[ScoreRateOutcome],
    player_choices: Sequence[tuple[str | None, ScoreRateOutcome]],
    *,
    point_ids: tuple[int, ...] = (),
    game: bool = False,
    opening: CanonicalPoint | None = None,
) -> RateUnit:
    estimates: tuple[EstimatedInput, ...] = ()
    if player_choices:
        player = single_server_player(actor for actor, _ in player_choices)
        if game and player is None and opening is not None:
            player, estimates = opening_server(opening)
        if player is None:
            hold = GAME_SERVER_PLAYER_UNRESOLVED if game else SERVER_PLAYER_UNKNOWN
            return RateUnit(point_id, hold_reason=hold, point_ids=point_ids)
        if player == subject_id:
            outcomes = outcomes.union(result for _, result in player_choices)
        else:
            outcomes = {"outside"}
    return RateUnit(point_id, frozenset(outcomes), point_ids=point_ids, estimates=estimates)


@dataclass(frozen=True)
class CandidateGame:
    # The earliest possible opening covers all feasible start frames for
    # this same transition, so pair participation requires the whole slice.
    start: int
    regular: bool
    complete: bool
    server: Side
    winner: Side


@dataclass(frozen=True)
class CandidatePoint:
    point: CanonicalPoint
    transitions: tuple[ScoreTransition, ...]
    opportunities: tuple[ScoreOpportunity, ...]
    games: tuple[CandidateGame | None, ...]


@dataclass(frozen=True)
class CandidateRatePopulation:
    points: tuple[CandidatePoint, ...]
    game_tail_reason: str | None
    best_estimate: bool = False

    def units(
        self,
        metric_id: str,
        subject_type: str,
        subject_id: str,
    ) -> Iterator[RateUnit]:
        sides = (
            [require_side(subject_id, "statistics team")] * len(self.points)
            if subject_type == "team"
            else [item.point.pairs.get(subject_id) for item in self.points]
        )
        if metric_id.startswith("game."):
            by_id = {item.point.id: item.point for item in self.points}
            for index, point in enumerate(self.points):
                if any(point.games):
                    unit = self._game_unit(
                        metric_id, index, sides,
                        player=subject_id if subject_type == "player" else None,
                    )
                    if subject_type == "pair":
                        unit = replace(unit, estimates=tuple(
                            estimate for key in unit.point_ids for estimate in by_id[key].pair_team_inputs
                        ))
                    yield unit
            if self.game_tail_reason is not None:
                yield RateUnit(None, hold_reason=self.game_tail_reason)
        else:
            for item, side in zip(self.points, sides, strict=True):
                event_id = item.point.id
                if item.point.score_hold_reason is not None:
                    yield RateUnit(event_id, hold_reason=item.point.score_hold_reason)
                elif subject_type == "player":
                    unit = self._player_break_point_unit(item, subject_id)
                    yield replace(unit, estimates=item.point.identity_inputs("server_estimates"))
                elif side is None:
                    yield RateUnit(event_id, hold_reason="pair_participation_unknown")
                else:
                    outcomes = frozenset(
                        _opportunity_outcome(metric_id, side, edge, opportunity)
                        for edge, opportunity in zip(
                            item.transitions, item.opportunities, strict=True
                        )
                    )
                    yield RateUnit(event_id, outcomes, estimates=(
                        item.point.pair_team_inputs if subject_type == "pair" else ()
                    ))

    @staticmethod
    def _player_break_point_unit(item: CandidatePoint, player: str) -> RateUnit:
        outcomes: set[ScoreRateOutcome] = set()
        choices: list[tuple[str | None, ScoreRateOutcome]] = []
        identified, _ = item.point.server_identity
        for edge, opportunity in zip(item.transitions, item.opportunities, strict=True):
            if opportunity.break_point is None:
                outcomes.add("outside")
            else:
                choices.append((
                    identified if item.point.server in (None, edge.server) else None,
                    _played_outcome(edge.server, edge.winner),
                ))
        return player_score_unit(item.point.id, player, outcomes, choices)

    def _game_unit(
        self,
        metric_id: str,
        index: int,
        sides: list[Side | None],
        *, player: str | None,
    ) -> RateUnit:
        item = self.points[index]
        event_id = item.point.id
        outcomes: set[ScoreRateOutcome] = set()
        choices: list[tuple[str | None, ScoreRateOutcome]] = []
        regular_games = tuple(game for game in item.games if game is not None and game.regular)
        opening = min((game.start for game in regular_games), default=index)
        # Only games with a known opening can be scoped to a subset of the ledger.
        support = (
            tuple(
                point.point.id
                for point in self.points[opening : index + 1]
                if point.point.id is not None
            )
            if all(game.complete for game in regular_games)
            else ()
        )
        for game in item.games:
            if game is None or not game.regular:
                outcomes.add("outside")
                continue
            if not game.complete:
                return RateUnit(event_id, hold_reason="game_boundaries_unresolved")
            if player is not None:
                identified = single_server_player(
                    row.point.server_identity[0] if row.point.server in (None, game.server) else None
                    for row in self.points[game.start : index + 1]
                )
                choices.append((identified, _played_outcome(game.server, game.winner)))
                continue
            game_sides = set(sides[game.start : index + 1])
            side = only_known(game_sides)
            if side is None or None in game_sides:
                return RateUnit(
                    event_id, hold_reason="game_subject_unknown", point_ids=support
                )
            role = (
                game.server
                if metric_id == "game.service_win_rate"
                else other_side(game.server)
            )
            outcomes.add(
                _played_outcome(side, game.winner) if side == role else "outside"
            )
        if player is not None:
            unit = player_score_unit(
                event_id, player, outcomes, choices, point_ids=support, game=True,
                opening=self.points[opening].point if self.best_estimate else None,
            )
            if unit.estimates:
                return unit
            return replace(unit, estimates=tuple(
                estimate for row in self.points[opening : index + 1]
                for estimate in row.point.identity_inputs("server_estimates")
            ))
        return RateUnit(event_id, frozenset(outcomes), point_ids=support)


def _played_outcome(side: Side, winner: Side) -> ScoreRateOutcome:
    return "won" if side == winner else "lost"


def _opportunity_outcome(
    metric_id: str,
    side: Side,
    edge: ScoreTransition,
    opportunity: ScoreOpportunity,
) -> ScoreRateOutcome:
    return opportunity_outcome(metric_id, side, edge.server, edge.winner, opportunity)


def opportunity_outcome(
    metric_id: str,
    side: Side,
    server: Side,
    winner: Side,
    opportunity: ScoreOpportunity,
) -> ScoreRateOutcome:
    if metric_id == "score.break_point_conversion_rate":
        eligible = side == opportunity.break_point
    elif metric_id == "score.break_point_saved_rate":
        eligible = opportunity.break_point is not None and side == server
    elif metric_id == "score.game_point_conversion_rate":
        eligible = side in opportunity.game_point
    else:
        eligible = side in opportunity.match_point
    return _played_outcome(side, winner) if eligible else "outside"


def score_candidate_population(
    points: tuple[CanonicalPoint, ...],
    rules: ScoringRules,
    *, best_estimate: bool = False,
) -> CandidateRatePopulation:
    """Keep observation coverage and possible game openings across merged states."""
    starts: dict[ScoreCandidate, int] = {}
    rows: list[CandidatePoint] = []
    stop = None
    last_transitions: tuple[ScoreTransition, ...] = ()
    opening_count = None

    @cache
    def opportunities(candidate: ScoreCandidate, server: Side) -> ScoreOpportunity:
        return opportunities_at(rules, candidate.position.count, server)

    for index, point in enumerate(points):
        evidence = (
            point.local[0].row["evidence_json"].get(SCORE_EVIDENCE, {})
            if point.local
            else {}
        )
        transitions = tuple(
            ScoreTransition.from_record(row) for row in evidence.get("transitions", ())
        )
        if not transitions:
            if point.score_hold_reason is None:
                raise ValueError(
                    "A candidate score point requires transitions or a hold reason"
                )
            rows.append(CandidatePoint(point, (), (), ()))
            stop = stop or point.score_hold_reason
            continue
        if stop is not None:
            raise ValueError("Candidate score transitions resume after a hold")
        if opening_count is None:
            opening_count = transitions[0].before.position.count
            starts = dict.fromkeys((edge.before for edge in transitions), index)
        next_starts: dict[ScoreCandidate, int] = {}
        games = []
        facts = []
        for edge in transitions:
            before, after = edge.before.position.count, edge.after.position.count
            start = starts[edge.before]
            closing = game_ended(before, after)
            opportunity = opportunities(edge.before, edge.server)
            complete = opening_count.points == ZERO or (before.games, before.sets) != (
                opening_count.games,
                opening_count.sets,
            )
            games.append(
                CandidateGame(
                    start, opportunity.regular_game, complete, edge.server, edge.winner
                )
                if closing
                else None
            )
            facts.append(opportunity)
            following = index + 1 if closing else start
            next_starts[edge.after] = min(
                following, next_starts.get(edge.after, following)
            )
        starts = next_starts
        last_transitions = transitions
        rows.append(CandidatePoint(point, transitions, tuple(facts), tuple(games)))
    if stop is None and any(
        edge.after.position.count.points != ZERO
        and not match_over(rules, edge.after.position.count)
        for edge in last_transitions
    ):
        stop = "game_boundaries_unresolved"
    return CandidateRatePopulation(tuple(rows), stop, best_estimate)
