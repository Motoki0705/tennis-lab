"""Construct the match lattice and project legal states to observed facts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise
from time import perf_counter
from typing import Any

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.point_outcome.evidence import FlightEvidence
from src.tennis_scene.analytics.point_outcome.rules import court_side
from src.tennis_scene.analytics.point_outcome.sequence.baseline import opening_roster
from src.tennis_scene.analytics.point_outcome.sequence.connections import (
    RelaxedConstraint,
    connection_key,
    connection_members,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    CLIP_POLICIES,
    TERMINAL_MODES,
    ClipPolicy,
    MatchInput,
    SequenceEdge,
    SequenceState,
    TerminalMode,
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
    RosterSpan,
)
from src.utils.tennis_match import (
    PointContext,
    PointWon,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_scoring import CourtEnd, ScoreCount, Side, match_over, other_side
from src.utils.tennis_service import ServiceState

RosterVotes = tuple[tuple[RosterSpan, float], ...]


@dataclass(frozen=True, slots=True)
class DiagnosticArc(Arc):
    """The lattice endpoints are connection keys; these are the legal move endpoints."""

    score_before: int
    score_after: int


@dataclass(frozen=True, slots=True)
class OpeningEnd:
    end: CourtEnd | None
    source_event_id: str | None = None
    hold_reason: str | None = None


def _opening_end(observed: MatchInput) -> OpeningEnd:
    first = observed.clips[0]
    shot = next(
        (event for event in first.events if event.in_point and event.kind == "shot"),
        None,
    )
    if shot is None or shot.subtype not in SERVE_SUBTYPES:
        return OpeningEnd(None, hold_reason="opening_serve_unobserved")
    coverage = first.track.event_coverage
    if coverage is not None and not coverage[:shot.frame].all():
        return OpeningEnd(None, shot.source_event_id, "opening_serve_lead_in_unobserved")
    end = court_side(shot.court_side)
    evidence = FlightEvidence(
        first.track, (shot,), observed.profile, corroborate=shot.status == "probable"
    )
    if (
        end is None
        or not evidence.contact_is_supported(shot)
        or not evidence.covers(*evidence.window(shot))
    ):
        return OpeningEnd(None, shot.source_event_id, "opening_serve_end_unobserved")
    return OpeningEnd(end, shot.source_event_id)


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
    relaxed_constraint: RelaxedConstraint | None = None
    roster_history: tuple[RosterVotes, ...] = ()
    window_choices: tuple[tuple[int, int], ...] = ()
    opening: OpeningEnd | None = None

    def point_context(self, arc: Arc) -> PointContext | None:
        return self.contexts[
            arc.score_before if isinstance(arc, DiagnosticArc) else arc.before
        ]

    def score_after(self, arc: Arc) -> SequenceState:
        return self.states[
            arc.score_after if isinstance(arc, DiagnosticArc) else arc.after
        ]

    def score_edge(self, arc: Arc) -> SequenceEdge:
        before = self.states[
            arc.score_before if isinstance(arc, DiagnosticArc) else arc.before
        ]
        after = self.score_after(arc)
        context = self.point_context(arc)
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
    *,
    reasons: list[dict[str, Any]] | None = None,
) -> tuple[EvidenceCost, RosterVotes]:
    point = option.point
    assert point is not None
    rejected, local, players = option.rejected, float(option.rejected), 0.0
    shared = []
    roster_votes: dict[RosterSpan, float] = {}
    if point.outcome.winner_side not in (None, state.match.end_for(winner)):
        rejected += 1
        local += 0.5 if point.outcome.confidence == "low" else 1.0
        if reasons is not None:
            reasons.append({
                "kind": "terminal_end_conflict",
                "source_event_ids": list(point.outcome.evidence_event_ids),
            })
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
        rejected_contact = (
            serve.attempt.source_event_id in option.rejected_contacts
            or any(
                actual not in (None, wanted)
                for actual, wanted in zip(
                    observed_local,
                    (context.court_end, context.service_court, _pair(state, server)),
                    strict=True,
                )
            )
        )
        player_vote = None
        player_conflicts: list[str] | None = [] if reasons is not None else None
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
                    span = item.roster_span
                    if span is not None:
                        roster_votes[span] = max(
                            roster_votes.get(span, 0.0), item.confidence
                        )
                        if reasons is not None:
                            reasons.append({
                                "kind": "roster_end_conflict", "roster_span": list(span),
                                "field": key, "source_event_id": serve.attempt.source_event_id,
                            })
                    else:
                        player_vote = max(player_vote or 0.0, item.confidence)
                        if player_conflicts is not None:
                            player_conflicts.append(key)
        if reasons is not None and (rejected_contact or player_conflicts):
            reasons.append({
                "kind": "service_contact_conflict",
                "source_event_id": serve.attempt.source_event_id,
                "local_conflict": bool(rejected_contact),
                "player_fields": sorted(player_conflicts or ()),
            })
        rejected += int(rejected_contact or player_vote is not None)
        if rejected_contact and player_vote is not None:
            shared.append((1.0, player_vote))
        else:
            local += int(rejected_contact)
            players += player_vote or 0.0
    return EvidenceCost(rejected, local, players, option.repairs, tuple(shared)), tuple(
        sorted(roster_votes.items())
    )


def arc_rejection_evidence(
    graph: JointGraph, arc: Arc, evidence: PlayerEvidence
) -> list[dict[str, Any]]:
    """Explain the same per-contact and per-roster charges used by reachability."""
    option = graph.choices[arc.choice]
    if option.point is None:
        return []
    state = arc.score_before if isinstance(arc, DiagnosticArc) else arc.before
    context = graph.point_context(arc)
    assert context is not None
    details: list[dict[str, Any]] = []
    _cost(
        option, evidence, context, graph.states[state],
        graph.score_edge(arc).winner, reasons=details,
    )
    paid = {span for span, _ in graph.roster_history[state]}
    for item in details:
        if item["kind"] == "roster_end_conflict":
            item["charged_on_earlier_edge"] = tuple(item["roster_span"]) in paid
    return details


def _charge_rosters(
    cost: EvidenceCost,
    paid: RosterVotes,
    votes: RosterVotes,
    future: frozenset[RosterSpan],
) -> tuple[EvidenceCost, RosterVotes]:
    # Keep a span's highest penalty until its last possible use, including
    # when that span has contacts on opposite sides of a point boundary.
    charged = dict(paid)
    rejected, players = cost.rejected, cost.players
    for span, vote in votes:
        old = charged.get(span)
        if old is None:
            rejected += 1
        if old is None or vote > old:
            players += vote - (old or 0.0)
            charged[span] = vote
    return replace(cost, rejected=rejected, players=players), tuple(
        sorted((span, vote) for span, vote in charged.items() if span in future)
    )


class OnePointPerClipError(ValueError):
    """The required one-point-per-clip path does not exist."""


def _one_point_window(
    window: tuple[tuple[PointOption, ...], ...],
) -> tuple[tuple[PointOption, ...], ...]:
    """Track whether a point has been awarded at each internal layer."""
    layers = {
        key: index
        for index, key in enumerate(
            (start, scored)
            for start in range(len(window))
            for scored in (False, True)
            if start or not scored
        )
    }
    constrained = []
    for start, scored in layers:
        row = []
        for option in window[start]:
            awards_point = option.point is not None
            if scored and awards_point:
                continue
            scored_after = scored or awards_point
            if option.stop == len(window):
                if scored_after:
                    row.append(replace(option, stop=len(layers)))
            else:
                row.append(replace(option, stop=layers[option.stop, scored_after]))
        constrained.append(tuple(row))
    return tuple(constrained)


def build_graph(
    observed: MatchInput,
    evidence: PlayerEvidence,
    *,
    terminal_mode: TerminalMode,
    clip_policy: ClipPolicy = "variable_points",
    check_budget: Callable[[int, int], None] | None = None,
    relaxed_constraint: RelaxedConstraint | None = None,
    retain_roster_history: bool = False,
) -> JointGraph:
    """Use C12 for the canonical states and every scoring move."""
    if terminal_mode not in TERMINAL_MODES:
        raise ValueError("Choose an explicit terminal mode for whole-match DP")
    if clip_policy not in CLIP_POLICIES:
        raise ValueError("Unknown clip scoring policy")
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
    match_opening = (
        _opening_end(observed)
        if all(item.count == ScoreCount() for item in setup.initial)
        else None
    )
    initial_setup = setup
    if match_opening is not None:
        initial_setup = replace(
            setup,
            initial=tuple(
                replace(item, first_server="A", team_a_end=match_opening.end)
                for item in setup.initial
            ),
        )
    opening = opening_roster(observed)
    windows = tuple(
        clip_options(clip, observed, opening, evidence) for clip in observed.clips
    )
    if clip_policy == "one_point_per_clip":
        windows = tuple(_one_point_window(window) for window in windows)
    ranges = []
    choice_ranges = []
    choices: list[PointOption] = []
    indexed: list[tuple[tuple[int, int], ...]] = []
    future_rosters: list[frozenset[RosterSpan]] = []
    for window in windows:
        offset = len(indexed)
        first_choice = len(choices)
        ranges.append((offset, offset + len(window)))
        spans: set[RosterSpan] = set()
        remaining = []
        for options in reversed(window):
            spans.update(
                item.roster_span
                for option in options
                for contact in option.contacts
                if contact is not None
                for item in contact.fields.values()
                if item.roster_span is not None
            )
            remaining.append(frozenset(spans))
        future_rosters.extend(reversed(remaining))
        for options in window:
            indexed.append(
                tuple(
                    (len(choices) + i, offset + option.stop)
                    for i, option in enumerate(options)
                )
            )
            choices.extend(options)
        choice_ranges.append((first_choice, len(choices)))
    future_rosters.append(frozenset())
    local_seconds = perf_counter() - started

    started = perf_counter()
    states: list[SequenceState] = []
    paid_rosters: list[RosterVotes] = []
    can_join: list[bool] = []
    ids: dict[tuple[SequenceState, RosterVotes, bool], int] = {}
    representatives: dict[tuple[tuple[object, ...], RosterVotes], int] = {}
    members = (
        None
        if relaxed_constraint is None
        else connection_members(setup, relaxed_constraint)
    )

    def state_id(
        state: SequenceState, paid: RosterVotes = (), *, joined: bool = False
    ) -> int:
        key = state, paid, joined
        if key not in ids:
            ids[key] = len(states)
            states.append(state)
            paid_rosters.append(paid)
            can_join.append(joined)
        return ids[key]

    @cache
    def service_context(state: int) -> PointContext | None:
        match = states[state].match
        return (
            None
            if match_over(setup.rules, match.count)
            else point_context(setup, match)
        )

    @cache
    def representative(state: int) -> int:
        if relaxed_constraint is None or not can_join[state]:
            return state
        if service_context(state) is None:
            return state
        key = connection_key(states[state], relaxed_constraint), paid_rosters[state]
        return representatives.setdefault(key, state)

    @cache
    def possible_starts(state: int) -> tuple[int, ...]:
        if members is None or not can_join[state] or service_context(state) is None:
            return (state,)
        return tuple(
            state_id(before, paid_rosters[state], joined=True)
            for before in members(states[state])
        )

    @cache
    def advance(state: int, winner: Side) -> tuple[int, ...]:
        before = states[state]
        return tuple(
            state_id(
                SequenceState(after, before.opening_a_end), joined=members is not None
            )
            for after in transition(setup, before.match, PointWon(winner)).states
        )

    charge_rosters = cache(_charge_rosters)
    # Equivalent counts have the same observation cost when their contest context agrees.
    contact_costs: dict[tuple[object, ...], tuple[EvidenceCost, RosterVotes]] = {}
    initial = tuple(
        state_id(SequenceState(state, state.team_a_end))
        for state in initial_states(initial_setup)
    )
    reached = [set[int]() for _ in range(len(indexed) + 1)]
    reached[0].update(initial)
    layers = []
    count = 0
    for start, row in enumerate(indexed):
        arcs: list[Arc] = []
        incoming = sorted(reached[start])
        starts = (
            tuple((state, state) for state in incoming)
            if members is None
            else tuple(
                (key, state) for key in incoming for state in possible_starts(key)
            )
        )
        for index, stop in row:
            option = choices[index]
            future = future_rosters[stop]
            if option.point is None:
                skip_cost = EvidenceCost(
                    option.rejected, float(option.rejected), repairs=option.repairs
                )
                for state in incoming:
                    paid = paid_rosters[state]
                    following = (
                        state_id(
                            states[state],
                            tuple(row for row in paid if row[0] in future),
                            joined=can_join[state],
                        )
                        if paid
                        else state
                    )
                    if members is not None:
                        following = representative(following)
                    arcs.append(Arc(state, following, stop, index, skip_cost))
                    reached[stop].add(following)
                continue
            for source, state in starts:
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
                    evidence_cost = contact_costs.get(key)
                    if evidence_cost is None:
                        evidence_cost = _cost(
                            option, evidence, context, states[state], winner
                        )
                        contact_costs[key] = evidence_cost
                    penalty, votes = evidence_cost
                    paid = paid_rosters[state]
                    if votes or paid:
                        penalty, paid = charge_rosters(penalty, paid, votes, future)
                    for after in advance(state, winner):
                        if paid:
                            after = state_id(
                                states[after], paid, joined=can_join[after]
                            )
                        if members is None:
                            arcs.append(Arc(state, after, stop, index, penalty))
                            reached[stop].add(after)
                        else:
                            target = representative(after)
                            arcs.append(
                                DiagnosticArc(
                                    source, target, stop, index, penalty, state, after
                                )
                            )
                            reached[stop].add(target)
        count += len(arcs)
        if check_budget is not None:
            check_budget(count, len(states))
        layers.append(tuple(arcs))
    layers.append(())
    allowed_final = (
        frozenset(state for state in reached[-1] if service_context(state) is None)
        if terminal_mode == "match_complete"
        else None
    )
    if clip_policy == "one_point_per_clip":
        if not reached[-1]:
            raise OnePointPerClipError(
                "No legal path scores exactly one point in each clip"
            )
        if allowed_final is not None and not allowed_final:
            raise OnePointPerClipError(
                "No legal path scores exactly one point in each clip and completes the match"
            )
    return JointGraph(
        Lattice(initial, tuple(layers), allowed_final),
        tuple(states),
        tuple(service_context(state) for state in range(len(states))),
        tuple(choices),
        tuple(ranges),
        local_seconds,
        perf_counter() - started,
        relaxed_constraint=relaxed_constraint,
        roster_history=tuple(paid_rosters) if retain_roster_history else (),
        window_choices=tuple(choice_ranges) if retain_roster_history else (),
        opening=match_opening,
    )
