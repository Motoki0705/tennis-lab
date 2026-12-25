"""Build point and service alternatives from the observed contact windows."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, floor

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES, GeometryEvent
from src.tennis_scene.analytics.point_outcome.auto_point import PointSegment
from src.tennis_scene.analytics.point_outcome.contact_timing import (
    CONTACT_TIME_ORDER_UNRESOLVED,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    PointOutcome,
    ServeAttempt,
    court_side,
)
from src.tennis_scene.analytics.point_outcome.sequence.baseline import infer_local_point
from src.tennis_scene.analytics.point_outcome.sequence.contracts import (
    LocalPoint,
    MatchInput,
    ObservedServe,
)
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    CourtRoster,
    measured_service_court,
    opening_pair_end,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerAttempt,
    PlayerEvidence,
)
from src.utils.tennis_service import AdjudicatedServiceCall, ServiceState

_CALLS: tuple[AdjudicatedServiceCall, ...] = ("in", "fault", "let")


@dataclass(frozen=True, slots=True)
class PointOption:
    """An edge either awards one point or accounts for an unused interval."""

    stop: int
    point: LocalPoint | None = None
    contacts: tuple[PlayerAttempt | None, ...] = ()
    double_fault: bool = False
    latent: bool = False
    rejected: int = 0
    repairs: int = 0
    reason: str | None = None
    start_frame: int = 0
    stop_frame: int = 0
    rejected_contacts: frozenset[str] = frozenset()
    observation_window: tuple[int, int] | None = None
    source_event_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _ServicePath:
    attempts: tuple[ObservedServe, ...] = ()
    pending: ServiceState | None = ServiceState()
    rejected_contacts: frozenset[str] = frozenset()
    replays: int = 0
    opening_observed: bool = True


def _has_gap(clip: ClipObservation, start: int, stop: int) -> bool:
    if clip.timing and not 0 <= start <= stop <= len(clip.track.valid):
        return True
    shared = clip.track.last_shared_frame + 1
    if start < shared < stop == len(clip.track.valid):
        # Until the end of the clip means until the end of the shared footage.
        stop = shared
    return (
        not clip.track.valid[start:stop].all()
        or (
            clip.track.event_coverage is not None
            and not clip.track.event_coverage[start:stop].all()
        )
        or (
            bool(clip.timing)
            and clip.track.estimated is not None
            and bool(clip.track.estimated[start:stop].any())
        )
    )


def _service_paths(
    serves: tuple[ObservedServe, ...],
    contacts: tuple[PlayerAttempt | None, ...],
    clip: ClipObservation,
    observed: MatchInput,
    start: int,
    conditional_serve_id: str | None = None,
) -> tuple[_ServicePath, ...]:
    service_limit = observed.setup.rules.profile.service_attempts
    first = serves[0]
    opening_observed = first.attempt.serve_number is not None and not _has_gap(
        clip, start, first.time_bounds[1]
    )
    # Unseen earlier faults can change the pending attempt. Unseen lets leave
    # the set of legal calls unchanged but make the replay index unknown.
    paths = [
        _ServicePath(pending=ServiceState(number), opening_observed=opening_observed)
        for number in range(1, (1 if opening_observed else service_limit) + 1)
    ]
    for index, (serve, contact) in enumerate(zip(serves, contacts, strict=True)):
        observed_call = serve.attempt.result
        following = []
        for path in paths:
            pending, replays = path.pending, path.replays
            numbering_observed = path.opening_observed
            if pending is None:
                continue
            if pending.in_play:
                previous_first, previous_last = serves[index - 1].time_bounds
                following_first, following_last = serve.time_bounds
                if not _has_gap(clip, previous_first, following_last):
                    continue
                # A replay of a live point starts again with first service.
                pending, replays = ServiceState(), replays + 1
                numbering_observed = 0 <= previous_last <= following_first < len(
                    clip.track.valid
                ) and _has_gap(clip, previous_last, following_first)
            for call in _CALLS:
                after = pending.after_attempt(
                    call,
                    attempts=service_limit,
                    net_service_let=observed.setup.rules.net_service_let,
                )
                disagreement = observed_call not in ("unknown", call)
                suppresses_return = (
                    contact is not None
                    and contact.return_event is not None
                    and call != "in"
                    and serve.attempt.source_event_id != conditional_serve_id
                )
                rejected_contacts = path.rejected_contacts
                if disagreement or suppresses_return:
                    rejected_contacts = rejected_contacts | {
                        serve.attempt.source_event_id
                    }
                hold = serve.attempt.hold_reason
                if disagreement or suppresses_return:
                    hold = "rejected_service_observation"
                elif not numbering_observed and hold is None:
                    hold = "service_lead_in_unobserved"
                attempt = replace(
                    serve.attempt,
                    serve_number=pending.number if numbering_observed else None,
                    replay_index=pending.replay_index if numbering_observed else None,
                    result=call if observed_call == call else "unknown",
                    fault_cause=serve.attempt.fault_cause
                    if observed_call == call
                    else None,
                    hold_reason=hold,
                )
                following.append(
                    _ServicePath(
                        (*path.attempts, replace(serve, attempt=attempt)),
                        after,
                        rejected_contacts,
                        replays,
                        numbering_observed,
                    )
                )
        paths = following
    return tuple(paths)


def _serve(
    clip: ClipObservation,
    observed: MatchInput,
    opening: CourtRoster | None,
    event: GeometryEvent,
    found: ObservedServe | None,
) -> ObservedServe:
    if found is not None:
        return found
    timing = clip.timing.get(event.source_event_id)
    disordered = event.source_event_id in clip.ambiguous_order
    start, stop = ceil(event.lower), floor(event.upper) + 1
    end = (
        court_side(event.court_side)
        if event.status == "certain"
        and not disordered
        and 0 <= start < stop <= len(clip.track.valid)
        and not _has_gap(clip, start, stop)
        else None
    )
    return ObservedServe(
        event.frame,
        end,
        measured_service_court(clip.track, event, observed.profile) if end else None,
        ServeAttempt(
            None,
            None,
            "unknown",
            None,
            event.source_event_id,
            None,
            CONTACT_TIME_ORDER_UNRESOLVED if disordered else "serve_result_unobserved",
        ),
        opening_pair_end(opening, clip.contact_roster(event), end),
    ).with_timing(timing)


def _point_options(
    clip: ClipObservation,
    observed: MatchInput,
    opening: CourtRoster | None,
    evidence: PlayerEvidence,
    *,
    segment: PointSegment,
    stop: int,
    shots: tuple[GeometryEvent, ...],
    repairs: int,
    bounded_contacts: bool,
    serving_players: Mapping[str, str | int],
) -> Iterator[PointOption]:
    local = infer_local_point(
        clip, observed, segment, opening, bounded_contacts=bounded_contacts,
        serving_players=serving_players,
    )
    found = {serve.attempt.source_event_id: serve for serve in local.serves}
    serve_events = tuple(shot for shot in shots if shot.subtype in SERVE_SUBTYPES)
    if not serve_events:
        if (
            shots
            or _has_gap(clip, segment.start, segment.end)
            or observed.boundaries == "oracle_clip"
        ):
            yield PointOption(
                stop,
                point=local,
                latent=True,
                repairs=repairs + 1,
                reason="unobserved_point_opening",
            )
        return
    serves = tuple(
        _serve(clip, observed, opening, event, found.get(event.source_event_id))
        for event in serve_events
    )
    original_events = (
        {
            proposal.event.source_event_id: proposal.event
            for proposal in clip.contact_proposals
        }
        if clip.timing and clip.contact_proposals is not None
        else {}
    )

    def player_vote(serve: ObservedServe) -> PlayerAttempt | None:
        source_id = serve.attempt.source_event_id
        vote = evidence.attempts.get((clip.clip_id, source_id))
        original = original_events.get(source_id)
        if original is None or vote is None:
            return vote
        first, last = serve.time_bounds
        if local.outcome.hold_reason == CONTACT_TIME_ORDER_UNRESOLVED:
            return None
        if original.lower <= first <= last <= original.upper:
            return vote
        # A roster span can still support the pair assignment after retiming.
        # Pointwise hitter and return observations remain tied to their own windows.
        fields = {
            key: item
            for key, item in vote.fields.items()
            if item.roster_span is not None
            and item.roster_span[1] <= first <= last < item.roster_span[2]
        }
        return PlayerAttempt(fields, (*vote.holds, "player_contact_time_unresolved"))

    contacts = tuple(player_vote(serve) for serve in serves)
    missing_tail = _has_gap(clip, serves[-1].time_bounds[0], segment.end)
    options: dict[
        tuple[LocalPoint | None, bool, bool, frozenset[str]], PointOption
    ] = {}
    decision = local.outcome.decision
    conditional_serve = (
        decision.final_serve_id
        if decision is not None and any(row.serve_call == "fault" for row in decision.hypotheses)
        else None
    )
    for path in _service_paths(
        serves, contacts, clip, observed, segment.start, conditional_serve
    ):
        latent = path.pending is not None and not path.pending.in_play
        if latent and not missing_tail:
            continue
        double = path.pending is None
        outcome = local.outcome
        cause_conflict = outcome.terminal_cause != "unknown" and (
            double != (outcome.terminal_cause == "double_fault")
        )
        if (latent or cause_conflict) and outcome.winner_side is not None:
            outcome = replace(
                PointOutcome(hold_reason="service_and_terminal_conflict"),
                evidence_event_ids=outcome.evidence_event_ids,
            )
        rejected = int(
            local.outcome.winner_side is not None and outcome.winner_side is None
        )
        reason = (
            "point_replay_in_gap"
            if path.replays
            else ("unobserved_point_completion" if latent else outcome.hold_reason)
        )
        option = PointOption(
            stop,
            replace(local, outcome=outcome, serves=path.attempts),
            contacts,
            double,
            latent,
            rejected,
            repairs + path.replays + int(latent),
            reason,
            rejected_contacts=path.rejected_contacts,
        )
        # Several unobserved service calls can have the same emitted evidence.
        key = (
            option.point,
            option.double_fault,
            option.latent,
            option.rejected_contacts,
        )
        old = options.get(key)
        if old is None or (option.rejected, option.repairs) < (
            old.rejected,
            old.repairs,
        ):
            options[key] = option
    yield from options.values()


def _gaps_after_contacts(
    clip: ClipObservation, cuts: tuple[int, ...]
) -> dict[int, int]:
    """Find a slot for one latent score after a served span's last contact."""
    gaps = {}
    coverage = clip.track.event_coverage
    if coverage is None:
        coverage = clip.track.valid
    for start, stop in pairwise(cuts):
        events = [
            event
            for event in clip.events
            if event.in_point and start <= event.frame < stop
        ]
        if not any(
            event.kind == "shot" and event.subtype in SERVE_SUBTYPES for event in events
        ):
            continue
        after_contacts = max(floor(event.upper) + 1 for event in events)
        # No contact separates the uncovered runs in this tail. They give the
        # same score alternatives, and supply no exact opening time.
        shared = min(stop, clip.track.last_shared_frame + 1)
        missing = next(
            (i for i in range(after_contacts, shared) if not coverage[i]), None
        )
        if missing is not None:
            gaps[stop] = missing
    return gaps


def clip_options(
    clip: ClipObservation,
    observed: MatchInput,
    opening: CourtRoster | None,
    evidence: PlayerEvidence,
    *,
    bounded_contacts: bool,
) -> tuple[tuple[PointOption, ...], ...]:
    """Join or split observed contacts and allow a score in a supported gap."""
    shots = tuple(
        event for event in clip.events if event.kind == "shot" and event.in_point
    )
    serving_players = {
        shot.source_event_id: player.value
        for shot in shots
        if shot.subtype in SERVE_SUBTYPES
        and (vote := evidence.attempts.get((clip.clip_id, shot.source_event_id))) is not None
        and "possible_track_relink" not in vote.holds
        and (player := vote.fields.get("server_player")) is not None
    }
    frames = len(clip.track.valid)
    starts = [0]
    if observed.boundaries == "observed":
        starts.extend(
            sorted(
                {
                    shot.frame
                    for shot in shots[1:]
                    if shot.subtype in SERVE_SUBTYPES and 0 < shot.frame < frames
                }
            )
        )
        if clip.added_point_boundary is not None:
            starts = sorted({*starts, clip.added_point_boundary})
    observed_cuts = (*starts, frames)
    gaps = (
        _gaps_after_contacts(clip, observed_cuts)
        if observed.boundaries == "observed"
        else {}
    )
    cuts = tuple(sorted({*observed_cuts, *gaps.values()}))
    cut_bounds: dict[int, tuple[int, int]] = {
        shot.frame: clip.timing[shot.source_event_id].admissible
        for shot in shots
        if shot.frame in starts[1:] and shot.source_event_id in clip.timing
    }

    def bounds(frame: int) -> tuple[int, int]:
        return cut_bounds.get(frame, (frame, frame))

    index = {frame: i for i, frame in enumerate(cuts)}
    rows: list[list[PointOption]] = [[] for _ in cuts[:-1]]
    for i, (start, next_frame) in enumerate(pairwise(observed_cuts)):
        options = rows[index[start]]
        if observed.boundaries == "observed":
            used = [event for event in shots if start <= event.frame < next_frame]
            options.append(
                PointOption(
                    index[next_frame],
                    rejected=2 + len(used) if used else 0,
                    repairs=1 if used else 0,
                    reason="point_observation_rejected"
                    if used
                    else "no_observed_point",
                )
            )
        for stop in observed_cuts[i + 1 :]:
            segment = PointSegment(
                start,
                stop,
                "oracle_clip"
                if observed.boundaries == "oracle_clip"
                else ("serve_after_gap" if i else "clip_start"),
                start if i else None,
            )
            # A retained internal boundary or a replay is an explicit hypothesis.
            repairs = int(stop < frames)
            for option in _point_options(
                clip,
                observed,
                opening,
                evidence,
                segment=segment,
                stop=index[stop],
                shots=tuple(shot for shot in shots if start <= shot.frame < stop),
                repairs=repairs,
                bounded_contacts=bounded_contacts,
                serving_players=serving_players,
            ):
                options.append(option)
                # Take the original edge for zero extra points, or route it
                # through the gap for exactly one extra point.
                if stop in gaps and option.point is not None and option.point.serves:
                    options.append(replace(option, stop=index[gaps[stop]]))
    for stop, gap in gaps.items():
        reason = "unobserved_point_in_gap"
        rows[index[gap]].append(
            PointOption(
                index[stop],
                point=LocalPoint(gap, stop, PointOutcome(hold_reason=reason)),
                latent=True,
                repairs=1,
                reason=reason,
            )
        )
    def finalize(option: PointOption, start: int) -> PointOption:
        stop = cuts[option.stop]
        observation_window = None
        event_ids: tuple[str, ...] = ()
        if bounded_contacts:
            # A point can route through a gap after its local evidence was scored.
            observed_start, observed_stop = (
                (option.point.start, option.point.end)
                if option.point is not None
                else (start, stop)
            )
            observation_window = (observed_start, observed_stop)
            event_ids = tuple(
                event.source_event_id
                for event in clip.events_in_window(observed_start, observed_stop)
            )
        return replace(
            option,
            start_frame=max(0, bounds(start)[0]),
            stop_frame=min(frames, bounds(stop)[1]),
            observation_window=observation_window,
            source_event_ids=event_ids,
        )

    return tuple(
        tuple(finalize(option, start) for option in options)
        for start, options in zip(cuts[:-1], rows, strict=True)
    )
