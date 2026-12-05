"""Enumerate observation-compatible worlds with independent tennis rule replay."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, cast, get_args

from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.sequence.baseline import opening_roster
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    MatchInput,
    TerminalMode,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import ReferencePoint
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import (
    PointOption,
    clip_options,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.utils.tennis_match import (
    MatchSetup,
    MatchState,
    PointContext,
    PointWon,
    Serve,
    initial_states,
    point_context,
    transition,
)
from src.utils.tennis_scoring import CourtEnd, match_over, other_side
from src.utils.tennis_service import AdjudicatedServiceCall, ServiceState

from .local_evidence import ITEMS, Fact, attempt_values

LOCAL_ITEMS = ("terminal_cause", "deciding_shot", "serve_attempts", "point_start")
KNOWN_CAUSES: tuple[str, ...] = tuple(
    value for value in get_args(TerminalCause) if value != "unknown"
)
SERVE_CALLS: tuple[AdjudicatedServiceCall, ...] = ("fault", "in", "let")
UNOBSERVED = "<unobserved value>"
MAX_EXACT_AMBIGUOUS = 22


@dataclass(frozen=True, slots=True)
class Reference:
    point: ReferencePoint
    local: dict[str, Hashable | None]

    def value(self, name: str) -> Hashable | None:
        if name in self.local:
            return self.local[name]
        fields: dict[str, Hashable | None] = {
            "winner_side": self.point.winner_side,
            "winner_team": self.point.winner,
            "score_after": self.point.after,
        }
        return fields[name]


@dataclass(frozen=True, slots=True)
class MaskRow:
    option: PointOption
    serves: tuple[tuple[Any, ...], ...]
    fixed: dict[str, Hashable]

    @property
    def winner_side(self) -> Hashable | None:
        point = self.option.point
        assert point is not None
        observed: Hashable | None = point.outcome.winner_side
        return self.fixed.get("winner_side", observed)


@dataclass(frozen=True, slots=True)
class Mask:
    clips: tuple[tuple[MaskRow, ...], ...]
    slots: dict[str, tuple[CourtEnd, int]]
    opening_a_end: CourtEnd | None
    use_end: bool = True
    use_court: bool = True


def opening_setup(
    setup: MatchSetup, a_end: CourtEnd | None, first_server_is_a: bool
) -> MatchSetup:
    return replace(
        setup,
        initial=tuple(
            replace(
                state,
                first_server="A" if first_server_is_a else state.first_server,
                team_a_end=a_end if a_end is not None else state.team_a_end,
            )
            for state in setup.initial
        ),
    )


def validate_reference(
    setup: MatchSetup,
    refs: Sequence[Reference],
    mode: TerminalMode,
    *,
    first_server_is_a: bool,
) -> tuple[tuple[MatchState, ...], ...]:
    """Recompute every reference score independently, with no mid-match anchors."""
    setup = opening_setup(
        setup, refs[0].point.reference_opening_a_end, first_server_is_a
    )
    states = initial_states(setup)
    chronology = []
    for index, ref in enumerate(refs):
        point = ref.point
        winner = point.winner
        if winner is None:
            raise ValueError("Reference winner missing during replay")
        following: set[MatchState] = set()
        origins = []
        for state in states:
            if match_over(setup.rules, state.count) or state.count != point.before:
                continue
            before_state = state
            context = point_context(setup, state)
            if context.server.team != point.server or (
                point.winner_side is not None
                and state.end_for(winner) != point.winner_side
            ):
                continue
            # Reference service labels can be partial. A verified final fault also
            # checks the scoring transition with the adjudicated service sequence.
            action = PointWon(winner)
            if point.terminal_cause == "double_fault":
                if winner != other_side(context.server.team):
                    continue
                for _ in range(setup.rules.profile.service_attempts - 1):
                    (state,) = transition(setup, state, Serve("fault")).states
                moved = transition(setup, state, Serve("fault"))
            else:
                moved = transition(setup, state, action)
            if moved.game_ended != point.game_ended:
                continue
            origins.append(before_state)
            following.update(
                state for state in moved.states if state.count == point.after
            )
        states = tuple(following)
        chronology.append(tuple(origins))
        if not states or (
            index + 1 < len(refs)
            and all(match_over(setup.rules, state.count) for state in states)
        ):
            raise ValueError(
                "Independent reference replay disagrees with the score ledger"
            )
    if mode == "match_complete" and not any(
        match_over(setup.rules, state.count) for state in states
    ):
        raise ValueError("Reference replay did not end on the last point")
    return tuple(chronology)


def make_rows(
    match: MatchInput,
    players: PlayerEvidence,
) -> tuple[tuple[MaskRow, ...], ...]:
    opening = opening_roster(match)
    windows = []
    for clip in match.clips:
        options = clip_options(clip, match, opening, players)
        # The ledger has one point per clip. Keep local options for this one
        # scored span, before any match scoring, lattice costs or reachability.
        windows.append(
            tuple(
                MaskRow(option, attempt_values(option.point.serves), {})
                for layer in options
                for option in layer
                if option.point is not None
                and option.start_frame == 0
                and option.stop_frame == len(clip.track.valid)
                and option.rejected == 0
                and not option.rejected_contacts
            )
        )
    return tuple(windows)


def mask_with_replacements(
    mask: Mask,
    replacements: Sequence[dict[str, Fact]],
) -> Mask:
    rows = []
    for options, changes in zip(mask.clips, replacements, strict=True):
        fixed = {
            name: fact.value
            for name, fact in changes.items()
            if (name not in ("score_after", "winner_team") and fact.value is not None)
        }
        rows.append(tuple(replace(row, fixed=fixed) for row in options))
    return replace(mask, clips=tuple(rows))


def service_matches(
    row: MaskRow,
    context: PointContext,
    state: MatchState,
    start: CourtEnd,
    mask: Mask,
) -> bool:
    point = row.option.point
    assert point is not None
    server = context.server.team
    server_pair = start if server == "A" else -start
    expected = {
        "serve_end": context.court_end,
        "service_court": context.service_court,
        "server_pair": server_pair,
        f"pair_end_{start}": state.team_a_end,
        f"pair_end_{-start}": -state.team_a_end,
    }
    skip = set()
    if not mask.use_end:
        skip.add("serve_end")
    if not mask.use_court:
        skip.add("service_court")
    for serve, contact in zip(point.serves, row.option.contacts, strict=True):
        if mask.use_end and serve.end not in (None, context.court_end):
            return False
        if mask.use_court and serve.court not in (None, context.service_court):
            return False
        if (contact is None or "possible_track_relink" not in contact.holds) and (
            serve.opening_pair_end not in (None, server_pair)
        ):
            return False
        if contact is None:
            continue
        for key, candidate in contact.fields.items():
            if key in skip:
                continue
            if key in ("server_player", "receiver"):
                slot = mask.slots.get(str(candidate.value))
                if slot is not None and (
                    slot != (server_pair, context.server.slot)
                    if key == "server_player"
                    else slot[0] == server_pair
                ):
                    return False
            elif candidate.value != expected[key]:
                return False
    return True


def _service_realizations(
    observed: tuple[tuple[Any, ...], ...],
    setup: MatchSetup,
    *,
    double_fault: bool,
    incomplete: bool,
    point_replay: bool,
) -> frozenset[Hashable]:
    """Resolve the calls and retry counters permitted by one local option."""
    if not observed:
        return frozenset()
    rules = setup.rules
    limit = rules.profile.service_attempts
    paths: list[tuple[ServiceState | None, tuple[tuple[Any, ...], ...]]] = [
        (ServiceState(first), ())
        for first in range(1, (limit if observed[0][1] is None else 1) + 1)
    ]
    for event_id, number, replay, result in observed:
        following: list[tuple[ServiceState | None, tuple[tuple[Any, ...], ...]]] = []
        for state, history in paths:
            if state is None:
                continue
            if state.in_play:
                if not point_replay:
                    continue
                state = ServiceState()
            if number not in (None, state.number) or replay not in (
                None,
                state.replay_index,
            ):
                continue
            for call in SERVE_CALLS:
                if result not in (None, call):
                    continue
                after = state.after_attempt(
                    call,
                    attempts=limit,
                    net_service_let=rules.net_service_let,
                )
                following.append(
                    (
                        after,
                        (*history, (event_id, state.number, state.replay_index, call)),
                    )
                )
        paths = following
    return frozenset(
        history
        for state, history in paths
        if (state is None and double_fault)
        or (
            state is not None
            and (state.in_play and not double_fault or incomplete and not state.in_play)
        )
    )


def _admissible_fields(
    row: MaskRow,
    setup: MatchSetup,
    receiver_won: bool,
) -> tuple[dict[str, frozenset[Hashable] | None], ...]:
    option = row.option
    point = option.point
    assert point is not None
    outcome = point.outcome
    cause: Hashable = row.fixed.get("terminal_cause", outcome.terminal_cause)
    causes = KNOWN_CAUSES if cause == "unknown" else (cause,)
    replaced_calls = "serve_attempts" in row.fixed
    may_be_double = (
        option.double_fault or option.latent or not row.serves or replaced_calls
    )
    may_be_rally = not option.double_fault or replaced_calls
    attempts = cast(
        tuple[tuple[Any, ...], ...], row.fixed.get("serve_attempts", row.serves)
    )
    shot = row.fixed.get("deciding_shot", outcome.deciding_contact_event_id)
    start = row.fixed.get(
        "point_start",
        point.serves[0].frame
        if point.serves
        and outcome.hold_reason not in ("point_start_unresolved", "serve_not_observed")
        else None,
    )
    outcomes = []
    for double_fault, eligible in (
        (False, may_be_rally),
        (True, may_be_double and receiver_won),
    ):
        domain = frozenset(
            value for value in causes if (value == "double_fault") == double_fault
        )
        if not eligible or not domain:
            continue
        serve_values = (
            _service_realizations(
                attempts,
                setup,
                double_fault=double_fault,
                incomplete=option.latent,
                point_replay=option.reason == "point_replay_in_gap",
            )
            if attempts
            else None
        )
        if attempts and not serve_values:
            continue
        outcomes.append(
            {
                "terminal_cause": domain,
                "deciding_shot": frozenset((shot,)) if shot is not None else None,
                "serve_attempts": serve_values,
                "point_start": frozenset((start,)) if start is not None else None,
            }
        )
    return tuple(outcomes)


@dataclass(frozen=True, slots=True)
class Projection:
    reference_allowed: bool
    # Each value receives the smallest additional change to this point.
    values: dict[str, dict[Hashable, int]]


def project(
    rows: Sequence[MaskRow],
    setup: MatchSetup,
    ref: Reference,
    winner: CourtEnd,
    receiver_won: bool,
) -> Projection | None:
    values: dict[str, dict[Hashable, int]] = {name: {} for name in LOCAL_ITEMS}
    compatible = False
    alternatives = (
        choices
        for row in rows
        if row.winner_side in (None, winner)
        for choices in _admissible_fields(row, setup, receiver_won)
    )
    for choices in alternatives:
        # A missing observation admits the reference and a distinct value.
        # Two witnesses suffice for the uniqueness query on that field.
        pools = {
            name: domain
            if domain is not None
            else frozenset(
                value for value in (ref.value(name), UNOBSERVED) if value is not None
            )
            for name, domain in choices.items()
        }
        agrees = ref.point.winner_side in (winner, None) and all(
            ref.value(name) is None or ref.value(name) in pool
            for name, pool in pools.items()
        )
        compatible |= agrees
        for name, pool in pools.items():
            reference = ref.value(name)
            for value in pool:
                distance = int(
                    not agrees or reference is not None and value != reference
                )
                values[name][value] = min(values[name].get(value, 1), distance)
    if not any(values["terminal_cause"]):
        return None
    return Projection(compatible, values)


@dataclass(slots=True)
class SearchResult:
    worlds: dict[int, int]
    values: dict[int, list[dict[str, set[Hashable]]]]


def enumerate_worlds(
    setup: MatchSetup,
    refs: Sequence[Reference],
    mask: Mask,
    mode: TerminalMode,
    *,
    distances: Collection[int],
    varying: Collection[int] | None = None,
    first_server_is_a: bool = True,
) -> SearchResult:
    """Visit legal sequences of winners, factoring independent point-local values."""
    setup = opening_setup(setup, mask.opening_a_end, first_server_is_a)
    limits = sorted(distances)
    values: dict[int, list[dict[str, set[Hashable]]]] = {
        limit: [{name: set() for name in ITEMS} for _ in refs] for limit in limits
    }
    counts = dict.fromkeys(limits, 0)
    path: list[tuple[Projection, dict[str, Hashable]]] = []
    movable = frozenset(range(len(refs)) if varying is None else varying)

    @cache
    def moves(state: MatchState, winner_side: CourtEnd) -> tuple[MatchState, ...]:
        winner = "A" if state.team_a_end == winner_side else "B"
        return cast(
            tuple[MatchState, ...], transition(setup, state, PointWon(winner)).states
        )

    @cache
    def context_for(state: MatchState) -> PointContext:
        return point_context(setup, state)

    # Scoring state can repeat across visits. This memoizes rule calls and
    # individual point predicates, without joining prefixes or suffixes.
    @cache
    def options(
        index: int,
        context: PointContext,
        a_end: CourtEnd,
        start: CourtEnd,
        end: CourtEnd,
    ) -> Projection | None:
        state = replace(initial[0], team_a_end=a_end)
        rows = tuple(
            row
            for row in mask.clips[index]
            if service_matches(row, context, state, start, mask)
            and (not row.option.double_fault or end != context.court_end)
        )
        return project(rows, setup, refs[index], end, end != context.court_end)

    def absorb(distance: int) -> None:
        for limit in limits:
            if distance > limit:
                continue
            counts[limit] += 1
            for index, (projection, facts) in enumerate(path):
                projected = values[limit][index]
                for name, value in facts.items():
                    projected[name].add(value)
                base = int(not projection.reference_allowed)
                for name, choices in projection.values.items():
                    for value, cost in choices.items():
                        if distance - base + cost <= limit and (
                            not cost or index in movable
                        ):
                            projected[name].add(value)

    def walk(index: int, state: MatchState, start: CourtEnd, distance: int) -> None:
        finished = match_over(setup.rules, state.count)
        if index == len(refs):
            if mode == "unconstrained" or finished:
                absorb(distance)
            return
        if finished:
            return
        context = context_for(state)
        for end in (-1, 1):
            evidence = options(index, context, state.team_a_end, start, end)
            if evidence is None:
                continue
            cost = int(not evidence.reference_allowed)
            if distance + cost > limits[-1] or cost and index not in movable:
                continue
            winner = "A" if state.team_a_end == end else "B"
            for following in moves(state, end):
                path.append(
                    (
                        evidence,
                        {
                            "winner_side": end,
                            "winner_team": winner,
                            "score_after": following.count,
                        },
                    )
                )
                walk(index + 1, following, start, distance + cost)
                path.pop()

    initial = initial_states(setup)
    if all(mask.clips):
        for state in initial:
            walk(0, state, state.team_a_end, 0)
    return SearchResult(counts, values)


def ambiguous_indices(mask: Mask) -> tuple[int, ...]:
    """Only a winner can branch the score replay (local values are factored)."""
    return tuple(
        index
        for index, rows in enumerate(mask.clips)
        if {row.winner_side for row in rows} not in ({-1}, {1})
    )


def reference_exclusions(
    setup: MatchSetup,
    refs: Sequence[Reference],
    chronology: Sequence[tuple[MatchState, ...]],
    mask: Mask,
) -> dict[str, list[str]]:
    """Explain the train points rejected by the strict, one-point mask."""
    result = {}
    for ref, states, rows in zip(refs, chronology, mask.clips, strict=True):
        point = ref.point
        if point.split != "train":
            continue
        if point.winner is None or point.reference_opening_a_end is None:
            raise ValueError("Reference score replay lacks a winner or starting end")
        causes = []
        for state in states:
            context = point_context(setup, state)
            winner_end = state.end_for(point.winner)
            receiver_won = winner_end != context.court_end
            for row in rows:
                violations = set()
                if row.winner_side not in (None, winner_end):
                    violations.add("winner_side")
                if not service_matches(
                    row, context, state, point.reference_opening_a_end, mask
                ):
                    violations.add("serve_observations")
                allowed = _admissible_fields(row, setup, receiver_won)
                if not allowed:
                    violations.add("incompatible_service_and_terminal_cause")
                    causes.append(violations)
                    continue
                for option in allowed:
                    causes.append(
                        violations
                        | {
                            name
                            for name, domain in option.items()
                            if domain is not None
                            and (value := ref.value(name)) is not None
                            and value not in domain
                        }
                    )
        if not causes:
            result[point.clip_id] = ["no_unrejected_one_point_option"]
        elif all(causes):
            least = min(map(len, causes))
            result[point.clip_id] = sorted(
                set().union(*(items for items in causes if len(items) == least))
            )
    return result
