"""Enumerate observation-compatible worlds with independent tennis rule replay."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, cast, get_args

from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.sequence.baseline import opening_roster
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    TERMINAL_MODES,
    MatchInput,
    SequenceState,
    TerminalMode,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import ReferencePoint
from src.tennis_scene.analytics.point_outcome.sequence.hypotheses import (
    PointOption,
    clip_options,
)
from src.tennis_scene.analytics.point_outcome.sequence.joint import _cost
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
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
UNREACHABLE = 10**9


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
    skipped_rejections: int = 0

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
    return tuple(
        one_point_options(clip_options(clip, match, opening, players))
        for clip in match.clips
    )


def one_point_options(window: Sequence[Sequence[PointOption]]) -> tuple[MaskRow, ...]:
    """Cover the entire clip with one score and any number of rejected intervals."""

    def walk(
        index: int,
        chosen: PointOption | None,
        skipped: int,
    ) -> Iterator[MaskRow]:
        if index == len(window):
            if chosen is not None and chosen.point is not None:
                yield MaskRow(chosen, attempt_values(chosen.point.serves), {}, skipped)
            return
        for option in window[index]:
            if not index < option.stop <= len(window):
                raise ValueError("A local option must advance within its clip")
            if option.point is None:
                yield from walk(option.stop, chosen, skipped + option.rejected)
            elif chosen is None:
                yield from walk(option.stop, option, skipped)

    return tuple(walk(0, None, 0))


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


def _cost_option(row: MaskRow, mask: Mask) -> PointOption:
    option = row.option
    point = option.point
    assert point is not None
    removed = {
        name
        for name, enabled in (
            ("serve_end", mask.use_end),
            ("service_court", mask.use_court),
        )
        if not enabled
    }
    if removed:
        contacts = tuple(
            replace(
                contact,
                fields={
                    name: value
                    for name, value in contact.fields.items()
                    if name not in removed
                },
            )
            if contact is not None
            else None
            for contact in option.contacts
        )
        serves = tuple(
            replace(
                serve,
                end=serve.end if mask.use_end else None,
                court=serve.court if mask.use_court else None,
                opening_pair_end=serve.opening_pair_end if mask.use_end else None,
            )
            for serve in point.serves
        )
        option = replace(option, point=replace(point, serves=serves), contacts=contacts)
    if "winner_side" in row.fixed:
        point = option.point
        assert point is not None
        winner = cast(CourtEnd, row.fixed["winner_side"])
        option = replace(
            option,
            point=replace(
                point,
                outcome=replace(point.outcome, winner_side=winner),
            ),
        )
    return option


def rejection_count(
    row: MaskRow,
    option: PointOption,
    evidence: PlayerEvidence,
    context: PointContext,
    state: MatchState,
    start: CourtEnd,
    winner: CourtEnd,
    *,
    reasons: list[dict[str, Any]] | None = None,
) -> int:
    team = "A" if winner == state.team_a_end else "B"
    cost, roster_conflicts = _cost(
        option,
        evidence,
        context,
        SequenceState(state, start),
        team,
        reasons=reasons,
    )
    # A roster span is clip-scoped. Each path has just one scored option
    # in this clip, so each conflicting distinct span is charged once.
    return int(cost.rejected) + len(roster_conflicts) + row.skipped_rejections


def _service_realizations(
    observed: tuple[tuple[Any, ...], ...],
    setup: MatchSetup,
    *,
    double_fault: bool,
    incomplete: bool,
    point_replay: bool,
    linked_returns: frozenset[str],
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
                if result not in (None, call) or (
                    event_id in linked_returns and call != "in"
                ):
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
    winner: CourtEnd,
    receiver_won: bool,
) -> tuple[dict[str, frozenset[Hashable] | None], ...]:
    option = row.option
    point = option.point
    assert point is not None
    outcome = point.outcome
    terminal_rejected = row.winner_side not in (None, winner)
    cause: Hashable = (
        "unknown"
        if terminal_rejected
        else row.fixed.get("terminal_cause", outcome.terminal_cause)
    )
    causes = KNOWN_CAUSES if cause == "unknown" else (cause,)
    replaced_calls = "serve_attempts" in row.fixed
    may_be_double = (
        option.double_fault or option.latent or not row.serves or replaced_calls
    )
    may_be_rally = not option.double_fault or replaced_calls
    attempts = cast(
        tuple[tuple[Any, ...], ...], row.fixed.get("serve_attempts", row.serves)
    )
    shot = (
        None
        if terminal_rejected
        else row.fixed.get(
            "deciding_shot",
            outcome.deciding_contact_event_id,
        )
    )
    starts_with_observed_serve = bool(point.serves) and (
        outcome.hold_reason not in ("point_start_unresolved", "serve_not_observed")
        and not (
            outcome.hold_reason == "contact_side_unknown"
            and not outcome.serve_attempts
            and outcome.evidence_event_ids
            and outcome.evidence_event_ids[0] != point.serves[0].attempt.source_event_id
        )
    )
    start = row.fixed.get(
        "point_start",
        point.serves[0].frame if starts_with_observed_serve else None,
    )
    linked_returns = frozenset(
        serve.attempt.source_event_id
        for serve, contact in zip(point.serves, option.contacts, strict=True)
        if contact is not None
        and contact.return_event is not None
        and serve.attempt.source_event_id not in option.rejected_contacts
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
                linked_returns=linked_returns,
            )
            if attempts
            else None
        )
        if attempts and not serve_values:
            continue
        decisive = (
            attempts[-1][0]
            if double_fault and option.double_fault and attempts
            else shot
        )
        outcomes.append(
            {
                "terminal_cause": domain,
                "deciding_shot": frozenset((decisive,))
                if decisive is not None
                else None,
                "serve_attempts": serve_values,
                "point_start": frozenset((start,)) if start is not None else None,
            }
        )
    return tuple(outcomes)


PointValues = dict[str, frozenset[Hashable]]
CostProfile = tuple[int, ...]
StateKey = tuple[MatchState, CourtEnd]
Points = list[dict[str, set[Hashable]]]
Distance = int | str


def point_worlds(
    choices: dict[str, frozenset[Hashable] | None],
    ref: Reference,
    winner: CourtEnd,
) -> Iterator[tuple[int, PointValues]]:
    """Group point values by whether any known point-local fact changed."""
    anchors = {name: ref.value(name) for name in LOCAL_ITEMS}
    pools = {}
    for name, domain in choices.items():
        anchor = anchors[name]
        if domain is None:
            # For an unobserved field the reference and another possible value
            # suffice to witness ambiguity without assigning a fabricated value.
            domain = (
                frozenset((UNOBSERVED,))
                if anchor is None
                else frozenset((anchor, UNOBSERVED))
            )
        pools[name] = domain
    if ref.point.winner_side not in (None, winner) or any(
        value is not None and value not in pools[name]
        for name, value in anchors.items()
    ):
        yield 1, pools
        return
    yield (
        0,
        {
            name: domain if anchors[name] is None else frozenset((anchors[name],))
            for name, domain in pools.items()
        },
    )
    changeable = {
        name
        for name, value in anchors.items()
        if value is not None and len(pools[name]) > 1
    }
    if len(changeable) == 1:
        [name] = changeable
        yield 1, {**pools, name: pools[name] - {anchors[name]}}
    elif changeable:
        yield 1, pools


@dataclass(slots=True)
class SearchResult:
    """Projected support of all legal and globally minimum-rejection worlds."""

    rejection_by_distance: dict[Distance, int | None]
    values: dict[Distance, Points]
    minimum_values: dict[Distance, Points]

    @property
    def minimum_rejected(self) -> int | None:
        return self.rejection_by_distance["exact"]

    def exists(self, distance: Distance, *, minimum_only: bool) -> bool:
        cost = self.rejection_by_distance[distance]
        return cost is not None and (not minimum_only or cost == self.minimum_rejected)


@dataclass(slots=True)
class CandidateWorlds:
    charges: tuple[int, int]
    values: dict[tuple[int, int], dict[str, set[Hashable]]]


def _add_cost(
    accumulated: CostProfile,
    adjoining: CostProfile,
    increments: tuple[int, int],
) -> CostProfile:
    """Accumulate the minimum with each change budget and without a budget."""
    unchanged, changed = increments
    limited = tuple(
        min(
            previous,
            adjoining[budget] + unchanged,
            adjoining[budget - 1] + changed if budget else UNREACHABLE,
        )
        for budget, previous in enumerate(accumulated[:-1])
    )
    return (*limited, min(accumulated[-1], adjoining[-1] + min(increments)))


def _joined_cost(
    prefix: CostProfile,
    suffix: CostProfile,
    limit: Distance,
    changed: int,
) -> int:
    if limit == "exact":
        return prefix[-1] + suffix[-1]
    assert isinstance(limit, int)
    return min(
        (
            prefix[index] + suffix[limit - changed - index]
            for index in range(limit - changed + 1)
        ),
        default=UNREACHABLE,
    )


def enumerate_worlds(
    setup: MatchSetup,
    refs: Sequence[Reference],
    mask: Mask,
    mode: TerminalMode,
    *,
    distances: Collection[int],
    first_server_is_a: bool = True,
) -> SearchResult:
    """Enumerate complete one-score-per-clip replays, sharing identical rule states.

    A prefix affects its continuation only through the replay state, opening end,
    change budget and integer charge. Keeping the minimum prefix and suffix
    charge for each budget is sufficient to test whether each scored hypothesis
    belongs to a legal world or to a global minimum-rejection world.
    """
    if mode not in TERMINAL_MODES or not distances or min(distances) < 0:
        raise ValueError("Choose a terminal mode and nonnegative search distances")
    if len(refs) != len(mask.clips):
        raise ValueError("Supply one mask for each point in the reference chronology")
    setup = opening_setup(setup, mask.opening_a_end, first_server_is_a)
    limits: tuple[Distance, ...] = (*sorted(set(distances)), "exact")
    profile_size = max(distances) + 2
    empty = (UNREACHABLE,) * profile_size
    zero = (0,) * profile_size
    evidence = PlayerEvidence(mask.slots, {}, {})
    priced = tuple(
        tuple((row, _cost_option(row, mask)) for row in options)
        for options in mask.clips
    )

    @cache
    def is_final(state: MatchState) -> bool:
        return bool(match_over(setup.rules, state.count))

    @cache
    def context_for(state: MatchState) -> PointContext:
        return point_context(setup, state)

    @cache
    def advance(state: MatchState, end: CourtEnd) -> tuple[MatchState, ...]:
        winner = "A" if state.team_a_end == end else "B"
        return cast(
            tuple[MatchState, ...], transition(setup, state, PointWon(winner)).states
        )

    @cache
    def alternatives(
        index: int,
        context: PointContext,
        state_end: CourtEnd,
        start: CourtEnd,
        winner: CourtEnd,
    ) -> CandidateWorlds:
        # The evidence cost and local admissibility depend on the service
        # context and ends, independent of the current numeric score.
        state = replace(initial[0], team_a_end=state_end)
        values: dict[tuple[int, int], dict[str, set[Hashable]]] = {}
        cheapest = [UNREACHABLE, UNREACHABLE]
        for row, option in priced[index]:
            receiver_won = winner != context.court_end
            if option.double_fault and not receiver_won:
                continue
            options = _admissible_fields(row, setup, winner, receiver_won)
            if not options:
                continue
            cost = rejection_count(row, option, evidence, context, state, start, winner)
            for choices in options:
                for changed, pools in point_worlds(choices, refs[index], winner):
                    cheapest[changed] = min(cheapest[changed], cost)
                    grouped = values.setdefault(
                        (changed, cost), {name: set() for name in LOCAL_ITEMS}
                    )
                    for name, domain in pools.items():
                        grouped[name].update(domain)
        return CandidateWorlds((cheapest[0], cheapest[1]), values)

    def local_moves(
        index: int,
        state: MatchState,
        start: CourtEnd,
    ) -> Iterator[tuple[CourtEnd, CandidateWorlds, StateKey]]:
        if is_final(state):
            return
        for end in (-1, 1):
            options = alternatives(
                index, context_for(state), state.team_a_end, start, end
            )
            if min(options.charges) == UNREACHABLE:
                continue
            for following in advance(state, end):
                if index + 1 == len(refs):
                    if mode == "match_complete" and not is_final(following):
                        continue
                elif is_final(following):
                    continue
                yield end, options, (following, start)

    initial = initial_states(setup)
    prefixes: list[dict[StateKey, CostProfile]] = [
        {(state, state.team_a_end): zero for state in initial}
    ]
    for index in range(len(refs)):
        future: dict[StateKey, CostProfile] = {}
        for (state, start), costs in prefixes[-1].items():
            for _, local, key in local_moves(index, state, start):
                future[key] = _add_cost(future.get(key, empty), costs, local.charges)
        prefixes.append(future)

    minimum = tuple(
        min((profile[i] for profile in prefixes[-1].values()), default=UNREACHABLE)
        for i in range(profile_size)
    )
    global_minimum = minimum[-1]
    best = {
        limit: None if cost == UNREACHABLE else cost
        for limit in limits
        for cost in (minimum[-1] if limit == "exact" else minimum[cast(int, limit)],)
    }
    all_values: dict[Distance, Points] = {
        limit: [{name: set() for name in ITEMS} for _ in refs] for limit in limits
    }
    minimum_values: dict[Distance, Points] = {
        limit: [{name: set() for name in ITEMS} for _ in refs] for limit in limits
    }
    suffixes = dict.fromkeys(prefixes[-1], zero)
    for index in reversed(range(len(refs))):
        current = {}
        for (state, start), prefix_costs in prefixes[index].items():
            suffix_costs = empty
            for end, local, key in local_moves(index, state, start):
                tail = suffixes.get(key)
                if tail is None:
                    continue
                suffix_costs = _add_cost(suffix_costs, tail, local.charges)
                if refs[index].point.split != "train":
                    continue
                # Projection is existential. Every point hypothesis is checked
                # against a compatible prefix and suffix with the exact same
                # replay state. No scores from outside train enter the report.
                facts: dict[str, Hashable] = {
                    "winner_side": end,
                    "winner_team": "A" if state.team_a_end == end else "B",
                    "score_after": key[0].count,
                }
                for limit in limits:
                    joined = (
                        _joined_cost(prefix_costs, tail, limit, 0),
                        _joined_cost(prefix_costs, tail, limit, 1),
                    )
                    for (changed, charge), pool in local.values.items():
                        total = joined[changed] + charge
                        if total >= UNREACHABLE:
                            continue
                        targets = [all_values[limit][index]]
                        if total == global_minimum:
                            targets.append(minimum_values[limit][index])
                        for target in targets:
                            for name, value in facts.items():
                                target[name].add(value)
                            for name, domain in pool.items():
                                target[name].update(domain)
            if suffix_costs[-1] != UNREACHABLE:
                current[(state, start)] = suffix_costs
        suffixes = current
    return SearchResult(best, all_values, minimum_values)


def reference_rejections(
    setup: MatchSetup,
    refs: Sequence[Reference],
    chronology: Sequence[tuple[MatchState, ...]],
    mask: Mask,
    clips: Sequence[ClipObservation],
) -> dict[str, dict[str, Any]]:
    """Record the cheapest local hypotheses realizing each adjudicated train point."""
    result: dict[str, dict[str, Any]] = {}
    evidence = PlayerEvidence(mask.slots, {}, {})
    for ref, states, rows, clip in zip(
        refs, chronology, mask.clips, clips, strict=True
    ):
        point = ref.point
        if point.split != "train":
            continue
        if point.winner is None or point.reference_opening_a_end is None:
            raise ValueError("Reference score replay lacks a winner or starting end")
        playable = []
        for state in states:
            context = point_context(setup, state)
            end = state.end_for(point.winner)
            for row in rows:
                option = _cost_option(row, mask)
                domains = _admissible_fields(row, setup, end, end != context.court_end)
                if not any(
                    change == 0
                    for values in domains
                    for change, _ in point_worlds(values, ref, end)
                ):
                    continue
                reasons: list[dict[str, Any]] = []
                rejection = rejection_count(
                    row,
                    option,
                    evidence,
                    context,
                    state,
                    point.reference_opening_a_end,
                    end,
                    reasons=reasons,
                )
                playable.append((rejection, row, reasons))
        if not playable:
            result[point.clip_id] = {"minimum_rejected": None}
            continue
        cost, row, reasons = min(playable, key=lambda candidate: candidate[0])
        if not cost:
            continue
        frames = {event.source_event_id: event.frame for event in clip.events}
        local = row.option.point
        assert local is not None
        contacts = []
        for serve, observed in zip(local.serves, row.option.contacts, strict=True):
            event = serve.attempt.source_event_id
            if event not in row.option.rejected_contacts:
                continue
            reply = observed.return_event if observed is not None else None
            contacts.append(
                {
                    "serve_event_id": event,
                    "serve_frame": frames[event],
                    "linked_return_event_id": reply,
                    "linked_return_frame": frames[reply] if reply is not None else None,
                }
            )
        result[point.clip_id] = {
            "minimum_rejected": cost,
            "skipped_rejections": row.skipped_rejections,
            "span": [row.option.start_frame, row.option.stop_frame],
            "double_fault": row.option.double_fault,
            "rejected_contacts": contacts,
            "reasons": reasons,
        }
    return result
