"""Counterfactual connections between otherwise legal scoring moves."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from typing import Literal

from src.tennis_scene.analytics.point_outcome.sequence.contracts import SequenceState
from src.utils.tennis_match import (
    InitialCondition,
    MatchSetup,
    PointWon,
    initial_states,
    transition,
)
from src.utils.tennis_scoring import CourtEnd, match_over

RelaxedConstraint = Literal["service_order", "end_changes", "game_boundary"]


def connection_key(
    state: SequenceState, constraint: RelaxedConstraint
) -> tuple[object, ...]:
    match = state.match
    return (
        state.opening_a_end,
        match.count.games,
        match.count.sets,
        match.point_phase,
        match.service,
        match.deciding_court,
        None if constraint == "service_order" else match.position.first_server,
        None if constraint == "service_order" else match.first_players,
        None if constraint == "end_changes" else match.team_a_end,
        None if constraint == "game_boundary" else match.count.points,
    )


def connection_members(
    setup: MatchSetup, constraint: RelaxedConstraint
) -> Callable[[SequenceState], tuple[SequenceState, ...]]:
    if constraint == "game_boundary":
        # The finite C12 score inventory includes the normalized deuce states.
        pending = [
            SequenceState(state, state.team_a_end) for state in initial_states(setup)
        ]
        seen = set(pending)
        groups: dict[tuple[object, ...], list[SequenceState]] = defaultdict(list)
        for state in pending:
            if match_over(setup.rules, state.match.count):
                continue
            groups[connection_key(state, constraint)].append(state)
            for result in (
                transition(setup, state.match, PointWon("A")),
                transition(setup, state.match, PointWon("B")),
            ):
                for after in result.states:
                    candidate = SequenceState(after, state.opening_a_end)
                    if candidate not in seen:
                        seen.add(candidate)
                        pending.append(candidate)
        return lambda state: tuple(groups[connection_key(state, constraint)])

    if constraint == "end_changes":

        def ends(state: SequenceState) -> tuple[SequenceState, ...]:
            other: CourtEnd = state.match.end_for("B")
            return state, replace(state, match=replace(state.match, team_a_end=other))

        return ends

    if constraint != "service_order":
        raise ValueError(f"Unknown diagnostic constraint: {constraint!r}")

    def orders(state: SequenceState) -> tuple[SequenceState, ...]:
        match = state.match
        opening = InitialCondition(
            match.count,
            team_a_end=match.team_a_end,
            point_phase=match.point_phase,
            deciding_court=match.deciding_court,
            service=match.service,
        )
        return tuple(
            SequenceState(member, state.opening_a_end)
            for member in initial_states(replace(setup, initial=(opening,)))
        )

    return orders
