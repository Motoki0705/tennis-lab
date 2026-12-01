"""Legal transitions of a match with individual servers and court ends."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from math import lcm
from typing import Literal

from src.utils.tennis_rules import Discipline, ScoringRules
from src.utils.tennis_scoring import (
    CourtEnd,
    GameKind,
    GameRule,
    ScoreCount,
    ScorePosition,
    Side,
    end_changes_after_point,
    game_ended,
    game_rule,
    match_over,
    other_side,
    require_side,
    service_turn,
    validate_before,
)
from src.utils.tennis_service import ServiceCall, ServiceState

ServiceCourt = Literal["right", "left"]
_SIDES: tuple[Side, ...] = ("A", "B")
_ENDS: tuple[CourtEnd, ...] = (-1, 1)
_COURTS: tuple[ServiceCourt, ...] = ("right", "left")


def _is_court_end(value: object) -> bool:
    return type(value) is int and value in _ENDS


@dataclass(frozen=True, slots=True)
class Player:
    team: Side
    slot: int

    def __post_init__(self) -> None:
        require_side(self.team, "player team")
        if type(self.slot) is not int or self.slot not in (0, 1):
            raise ValueError("Player slot must be 0 or 1")


@dataclass(frozen=True, slots=True)
class InitialCondition:
    """One initial score hypothesis and any known choices at that position."""

    count: ScoreCount
    first_server: Side | None = None
    team_a_end: CourtEnd | None = None
    first_players: tuple[int | None, int | None] = (None, None)
    point_phase: int | None = None
    deciding_court: ServiceCourt | None = None
    service: ServiceState = ServiceState()


@dataclass(frozen=True, slots=True)
class MatchSetup:
    rules: ScoringRules
    discipline: Discipline
    initial: tuple[InitialCondition, ...]

    def __post_init__(self) -> None:
        if self.discipline not in ("singles", "doubles"):
            raise ValueError("Choose singles or doubles")
        if not isinstance(self.initial, tuple) or not self.initial:
            raise ValueError("Supply at least one initial score hypothesis")


@dataclass(frozen=True, slots=True)
class MatchState:
    position: ScorePosition
    team_a_end: CourtEnd
    first_players: tuple[int, int]
    point_phase: int
    service: ServiceState = ServiceState()
    deciding_court: ServiceCourt | None = None

    @property
    def count(self) -> ScoreCount:
        return self.position.count

    def end_for(self, team: Side) -> CourtEnd:
        require_side(team, "court-end team")
        if team == "A":
            return self.team_a_end
        return 1 if self.team_a_end == -1 else -1


@dataclass(frozen=True, slots=True)
class PointContext:
    server: Player
    court_end: CourtEnd
    service_court: ServiceCourt
    game: GameKind


def _phase_period(setup: MatchSetup, game: GameRule) -> int:
    rules = setup.rules
    if game.kind == "regular":
        return (
            4 if setup.discipline == "doubles" and rules.sport == "soft_tennis" else 2
        )
    return lcm(8 if setup.discipline == "doubles" else 4, rules.ends.break_interval)


def _deciding_courts(
    game: GameRule, count: ScoreCount
) -> tuple[ServiceCourt | None, ...]:
    if game.margin == 1 and count.points == (3, 3):
        return _COURTS
    return (None,)


def _orders(
    setup: MatchSetup,
    position: ScorePosition,
    first_players: tuple[int | None, int | None] = (None, None),
) -> tuple[tuple[int, int], ...]:
    if not isinstance(first_players, tuple) or len(first_players) != 2:
        raise ValueError("Supply the first player slot for A and B")
    if any(
        slot is not None and (type(slot) is not int or slot not in (0, 1))
        for slot in first_players
    ):
        raise ValueError("First player slot must be 0 or 1")
    rules, count = setup.rules, position.count
    slots: tuple[tuple[int, ...], tuple[int, ...]]
    if setup.discipline == "singles":
        slots = ((0,), (0,))
    elif rules.sport == "soft_tennis" and game_rule(rules, count).kind == "regular":
        slots = ((0, 1), (0,)) if position.server(rules) == "A" else ((0,), (0, 1))
    else:
        slots = ((0, 1), (0, 1))
    choices: list[tuple[int, ...]] = []
    for selected, allowed in zip(first_players, slots, strict=True):
        if selected is not None and selected not in allowed:
            return ()
        choices.append(allowed if selected is None else (selected,))
    a_choices, b_choices = choices
    return tuple((a, b) for a, b in product(a_choices, b_choices))


def _validate_service(rules: ScoringRules, state: ServiceState) -> None:
    if state.number > rules.profile.service_attempts:
        raise ValueError("Service attempt exceeds the rule limit")


def initial_states(setup: MatchSetup) -> tuple[MatchState, ...]:
    """Expand each hypothesis and deduplicate without ranking the possibilities."""
    states: list[MatchState] = []
    for opening in setup.initial:
        rules, count = setup.rules, opening.count
        validate_before(rules, count)
        _validate_service(rules, opening.service)
        game = game_rule(rules, count)
        phases = game.possible_phases(count.points, _phase_period(setup, game))
        if opening.point_phase is not None:
            if (
                type(opening.point_phase) is not int
                or opening.point_phase not in phases
            ):
                raise ValueError("Point phase is impossible for the initial score")
            phases = (opening.point_phase,)
        ends = _ENDS
        if opening.team_a_end is not None:
            if not _is_court_end(opening.team_a_end):
                raise ValueError("Team A court end must be -1 or +1")
            ends = (opening.team_a_end,)
        courts = _deciding_courts(game, count)
        if opening.deciding_court is not None:
            if opening.deciding_court not in courts:
                raise ValueError(
                    "A service-court choice requires a no-ad deciding point"
                )
            courts = (opening.deciding_court,)
        teams = (
            _SIDES
            if opening.first_server is None
            else (require_side(opening.first_server, "opening service team"),)
        )
        for team in teams:
            position = ScorePosition(count, team)
            orders = _orders(setup, position, opening.first_players)
            if not orders and opening.first_server is not None:
                raise ValueError(
                    "First player slot violates the discipline or current service order"
                )
            states.extend(
                MatchState(position, end, order, phase, opening.service, court)
                for end, order, phase, court in product(ends, orders, phases, courts)
            )
    if not states:
        raise ValueError("First player slot violates all possible service orders")
    return tuple(dict.fromkeys(states))


def point_context(setup: MatchSetup, state: MatchState) -> PointContext:
    """Return who must serve, from which end and half, in a playable state."""
    rules, count = setup.rules, state.count
    validate_before(rules, count)
    require_side(state.position.first_server, "opening service team")
    _validate_service(rules, state.service)
    if not _is_court_end(state.team_a_end):
        raise ValueError("Team A court end must be -1 or +1")
    game = game_rule(rules, count)
    phase = state.point_phase
    if type(phase) is not int or phase not in game.possible_phases(
        count.points, _phase_period(setup, game)
    ):
        raise ValueError("Point phase is impossible for the score")
    if state.first_players not in _orders(setup, state.position, state.first_players):
        raise ValueError("A playable state requires concrete player slots")
    if state.deciding_court not in _deciding_courts(game, count):
        raise ValueError("Invalid service court choice for this score")

    turn = service_turn(rules, count, phase)
    opening = state.position.first_server
    team = other_side(opening) if turn % 2 else opening
    slot = state.first_players[team == "B"]
    if setup.discipline == "doubles":
        if rules.profile.doubles_service == "two_points_in_game":
            rotation = phase if game.kind == "regular" else turn - sum(count.games)
        else:
            rotation = turn
        slot = (slot + rotation // 2) % 2
    court = state.deciding_court or _COURTS[phase % 2]
    return PointContext(Player(team, slot), state.end_for(team), court, game.kind)


@dataclass(frozen=True, slots=True)
class PointWon:
    winner: Side


@dataclass(frozen=True, slots=True)
class Serve:
    call: ServiceCall


@dataclass(frozen=True, slots=True)
class PointLet:
    """An adjudicated whole-point replay during live play."""


@dataclass(frozen=True, slots=True)
class MatchTransition:
    states: tuple[MatchState, ...]
    point_winner: Side | None = None
    game_ended: bool = False
    set_ended: bool = False
    match_ended: bool = False


def _point_won(setup: MatchSetup, state: MatchState, winner: Side) -> MatchTransition:
    rules, before = setup.rules, state.count
    position = state.position.advance(rules, winner)
    after = position.count
    closed_game = game_ended(before, after)
    closed_set = before.sets != after.sets
    finished = match_over(rules, after)
    game = game_rule(rules, after)
    phase = 0 if closed_game else (state.point_phase + 1) % _phase_period(setup, game)
    change = end_changes_after_point(rules, before, after, state.point_phase)
    end = state.end_for("B" if change else "A")
    orders: tuple[tuple[int, int], ...] = (state.first_players,)
    if not finished and (
        closed_set
        or (closed_game and rules.profile.doubles_service == "two_points_in_game")
    ):
        orders = _orders(setup, position)
    states = tuple(
        MatchState(position, end, order, phase, deciding_court=court)
        for order, court in product(orders, _deciding_courts(game, after))
    )
    return MatchTransition(states, winner, closed_game, closed_set, finished)


def transition(
    setup: MatchSetup,
    state: MatchState,
    event: PointWon | Serve | PointLet,
    *,
    observed_server: Player | None = None,
    observed_end: CourtEnd | None = None,
    observed_service_court: ServiceCourt | None = None,
) -> MatchTransition:
    """Apply one adjudicated event and optional constraints on its service."""
    context = point_context(setup, state)
    if observed_server is not None and observed_server != context.server:
        raise ValueError("Observed server violates the service order")
    if observed_end is not None and (
        not _is_court_end(observed_end) or observed_end != context.court_end
    ):
        raise ValueError("Observed serving end violates the change-of-ends rule")
    if (
        observed_service_court is not None
        and observed_service_court != context.service_court
    ):
        raise ValueError("Observed service court is illegal for this point")

    if isinstance(event, PointWon):
        return _point_won(setup, state, event.winner)
    if isinstance(event, PointLet):
        if not state.service.in_play:
            raise ValueError("A whole-point let requires live play")
        return MatchTransition((replace(state, service=ServiceState()),))
    if not isinstance(event, Serve):
        raise ValueError(f"Unknown match event: {event!r}")
    rules = setup.rules
    service = state.service.after_attempt(
        event.call,
        attempts=rules.profile.service_attempts,
        net_service_let=rules.net_service_let,
    )
    if service is None:
        return _point_won(setup, state, other_side(context.server.team))
    return MatchTransition((replace(state, service=service),))
