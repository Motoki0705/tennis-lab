"""Construct the match lattice and project legal states to observed facts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from time import perf_counter

from src.tennis_scene.analytics.point_outcome.sequence.baseline import opening_roster
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    MatchInput,
    SequenceEdge,
    SequenceState,
)
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import (
    PointOption,
    clip_options,
)
from src.tennis_scene.analytics.point_outcome.sequence.lattice import (
    Arc,
    EvidenceCost,
    Lattice,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.utils.tennis_match import (
    PointContext,
    PointWon,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_scoring import Side, match_over, other_side
from src.utils.tennis_service import ServiceState


@dataclass(frozen=True, slots=True)
class JointGraph:
    lattice: Lattice
    states: tuple[SequenceState, ...]
    contexts: tuple[PointContext | None, ...]
    choices: tuple[PointOption, ...]
    # [start, stop) of outgoing layers for each input clip.
    window_layers: tuple[tuple[int, int], ...]
    local_seconds: float
    graph_seconds: float

    def score_edge(self, arc: Arc) -> SequenceEdge:
        before, after = self.states[arc.before], self.states[arc.after]
        context = self.contexts[arc.before]
        assert context is not None
        winner = (
            other_side(context.server.team)
            if self.choices[arc.choice].double_fault
            else _winner(before, after)
        )
        return SequenceEdge(
            before,
            after,
            context.server.team,
            winner,
            before.match.count.games != after.match.count.games
            or before.match.count.sets != after.match.count.sets,
        )


def _winner(before: SequenceState, after: SequenceState) -> Side:
    previous, current = before.match.count, after.match.count
    for a, b in ((previous.sets, current.sets), (previous.games, current.games)):
        if a is not None and b is not None and a != b:
            return "A" if b[0] > a[0] else "B"
    return (
        "A"
        if current.points[0] - current.points[1]
        > previous.points[0] - previous.points[1]
        else "B"
    )


def _pair(state: SequenceState, team: Side) -> int:
    return 1 if (state.opening_a_end == 1) == (team == "A") else -1


def _cost(
    option: PointOption,
    evidence: PlayerEvidence,
    context: PointContext,
    state: SequenceState,
    winner: Side,
) -> EvidenceCost:
    point = option.point
    assert point is not None
    rejected, local, players = option.rejected, float(option.rejected), 0.0
    if point.outcome.winner_side not in (None, state.match.end_for(winner)):
        rejected += 1
        local += 0.5 if point.outcome.confidence == "low" else 1.0
    server, receiver = context.server.team, other_side(context.server.team)
    expected = {
        "server_pair": _pair(state, server),
        "serve_end": context.court_end,
        "service_court": context.service_court,
        f"pair_end_{_pair(state, 'A')}": state.match.team_a_end,
        f"pair_end_{_pair(state, 'B')}": state.match.end_for("B"),
    }
    for serve, contact in zip(point.serves, option.contacts, strict=True):
        observed_local = (serve.end, serve.court, serve.opening_pair_end)
        if contact is not None and "possible_track_relink" in contact.holds:
            observed_local = (serve.end, serve.court, None)
        rejected_contact = any(
            actual not in (None, wanted)
            for actual, wanted in zip(
                observed_local,
                (context.court_end, context.service_court, _pair(state, server)),
                strict=True,
            )
        )
        player_votes: dict[str, float] = {}
        roster_votes: dict[str, float] = {}
        if contact is not None:
            for key, item in contact.fields.items():
                if key == "server_player":
                    slot = evidence.slots.get(str(item.value))
                    mismatch = slot is not None and slot != (
                        _pair(state, server),
                        context.server.slot,
                    )
                elif key == "receiver":
                    slot = evidence.slots.get(str(item.value))
                    mismatch = slot is not None and slot[0] != _pair(state, receiver)
                else:
                    mismatch = item.value != expected[key]
                if mismatch:
                    votes = (
                        roster_votes if key.startswith("pair_end_") else player_votes
                    )
                    votes[key] = item.confidence
        rejected += int(rejected_contact or bool(player_votes)) + int(
            bool(roster_votes)
        )
        local += int(rejected_contact)
        players += max(player_votes.values(), default=0.0) + max(
            roster_votes.values(), default=0.0
        )
    return EvidenceCost(rejected, local, players, option.repairs)


def build_graph(
    observed: MatchInput,
    evidence: PlayerEvidence,
    *,
    check_budget: Callable[[int, int], None] | None = None,
) -> JointGraph:
    """Use C12 for the canonical states and every scoring move."""
    setup = observed.setup
    if setup.discipline != "doubles" or setup.rules.match_format != "game_match":
        raise ValueError("Joint inference requires a doubles game match")
    if any(item.service != ServiceState() for item in setup.initial):
        raise ValueError("Joint inference starts at a point opening")
    if any(
        left.source_end_s > right.source_start_s
        for left, right in pairwise(observed.clips)
    ):
        raise ValueError("Joint inference requires nonoverlapping clip windows")

    started = perf_counter()
    opening = opening_roster(observed)
    windows = tuple(
        clip_options(clip, observed, opening, evidence) for clip in observed.clips
    )
    ranges = []
    choices: list[PointOption] = []
    indexed: list[tuple[tuple[int, int], ...]] = []
    for window in windows:
        offset = len(indexed)
        ranges.append((offset, offset + len(window)))
        for options in window:
            indexed.append(
                tuple(
                    (len(choices) + i, offset + option.stop)
                    for i, option in enumerate(options)
                )
            )
            choices.extend(options)
    local_seconds = perf_counter() - started

    started = perf_counter()
    states: list[SequenceState] = []
    ids: dict[SequenceState, int] = {}

    def state_id(state: SequenceState) -> int:
        if state not in ids:
            ids[state] = len(states)
            states.append(state)
        return ids[state]

    @cache
    def service_context(state: int) -> PointContext | None:
        match = states[state].match
        return (
            None
            if match_over(setup.rules, match.count)
            else point_context(setup, match)
        )

    @cache
    def advance(state: int, winner: Side) -> tuple[int, ...]:
        before = states[state]
        return tuple(
            state_id(SequenceState(after, before.opening_a_end))
            for after in transition(setup, before.match, PointWon(winner)).states
        )

    # Equivalent counts have the same observation cost when their contest context agrees.
    contact_costs: dict[tuple[object, ...], EvidenceCost] = {}
    initial = tuple(
        state_id(SequenceState(state, state.team_a_end))
        for state in initial_states(setup)
    )
    reached = [set[int]() for _ in range(len(indexed) + 1)]
    reached[0].update(initial)
    layers = []
    count = 0
    for start, row in enumerate(indexed):
        arcs: list[Arc] = []
        for index, stop in row:
            option = choices[index]
            if option.point is None:
                skip_cost = EvidenceCost(
                    option.rejected, float(option.rejected), repairs=option.repairs
                )
                arcs.extend(
                    Arc(state, state, stop, index, skip_cost)
                    for state in sorted(reached[start])
                )
                reached[stop].update(reached[start])
                continue
            for state in sorted(reached[start]):
                context = service_context(state)
                if context is None:
                    continue
                winners: tuple[Side, ...] = (
                    (other_side(context.server.team),)
                    if option.double_fault
                    else ("A", "B")
                )
                for winner in winners:
                    key = (index, context, states[state].opening_a_end, winner)
                    penalty = contact_costs.get(key)
                    if penalty is None:
                        penalty = _cost(
                            option, evidence, context, states[state], winner
                        )
                        contact_costs[key] = penalty
                    for after in advance(state, winner):
                        arcs.append(Arc(state, after, stop, index, penalty))
                        reached[stop].add(after)
        count += len(arcs)
        if check_budget is not None:
            check_budget(count, len(states))
        layers.append(tuple(arcs))
    layers.append(())
    return JointGraph(
        Lattice(initial, tuple(layers)),
        tuple(states),
        tuple(service_context(state) for state in range(len(states))),
        tuple(choices),
        tuple(ranges),
        local_seconds,
        perf_counter() - started,
    )
