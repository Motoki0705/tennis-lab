"""Build point and service alternatives from the observed contact windows."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, floor

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES, GeometryEvent
from src.tennis_scene.analytics.point_outcome.auto_point import PointSegment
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


@dataclass(frozen=True, slots=True)
class _ServicePath:
    attempts: tuple[ObservedServe, ...] = ()
    pending: ServiceState | None = ServiceState()
    rejections: int = 0
    replays: int = 0
    suppressed_return: int = 0


def _has_gap(clip: ClipObservation, start: int, stop: int) -> bool:
    return not clip.track.valid[start:stop].all() or (
        clip.track.event_coverage is not None
        and not clip.track.event_coverage[start:stop].all()
    )


def _service_paths(
    serves: tuple[ObservedServe, ...],
    contacts: tuple[PlayerAttempt | None, ...],
    clip: ClipObservation,
    observed: MatchInput,
) -> tuple[_ServicePath, ...]:
    paths = [_ServicePath()]
    for index, (serve, contact) in enumerate(zip(serves, contacts, strict=True)):
        observed_call = serve.attempt.result
        following = []
        for path in paths:
            pending, replays = path.pending, path.replays
            if pending is None:
                continue
            if pending.in_play:
                if not _has_gap(clip, serves[index - 1].frame, serve.frame):
                    continue
                # A replay of a live point starts again with first service.
                pending, replays = ServiceState(), replays + 1
            for call in _CALLS:
                after = pending.after_attempt(
                    call,
                    attempts=observed.setup.rules.profile.service_attempts,
                    net_service_let=observed.setup.rules.net_service_let,
                )
                disagreement = observed_call not in ("unknown", call)
                attempt = replace(
                    serve.attempt,
                    serve_number=pending.number,
                    replay_index=pending.replay_index,
                    result=call if observed_call == call else "unknown",
                    fault_cause=serve.attempt.fault_cause
                    if observed_call == call
                    else None,
                    hold_reason="rejected_service_observation"
                    if disagreement
                    else serve.attempt.hold_reason,
                )
                following.append(
                    _ServicePath(
                        (*path.attempts, replace(serve, attempt=attempt)),
                        after,
                        path.rejections + disagreement,
                        replays,
                        path.suppressed_return
                        + int(
                            contact is not None
                            and contact.return_event is not None
                            and call != "in"
                        ),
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
    start, stop = ceil(event.lower), floor(event.upper) + 1
    end = (
        court_side(event.court_side)
        if event.status == "certain"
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
            "serve_result_unobserved",
        ),
        opening_pair_end(opening, clip.roster(event.frame), end),
    )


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
) -> Iterator[PointOption]:
    local = infer_local_point(clip, observed, segment, opening)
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
    contacts = tuple(
        evidence.attempts.get((clip.clip_id, event.source_event_id))
        for event in serve_events
    )
    missing_tail = _has_gap(clip, serves[-1].frame, segment.end)
    options: dict[tuple[LocalPoint | None, bool, bool], PointOption] = {}
    for path in _service_paths(serves, contacts, clip, observed):
        latent = path.pending is not None and not path.pending.in_play
        if latent and not missing_tail:
            continue
        double = path.pending is None
        outcome = local.outcome
        if (
            latent or (double != (outcome.terminal_cause == "double_fault"))
        ) and outcome.winner_side is not None:
            outcome = replace(
                PointOutcome(hold_reason="service_and_terminal_conflict"),
                evidence_event_ids=outcome.evidence_event_ids,
            )
        rejected = (
            path.rejections
            + path.suppressed_return
            + int(local.outcome.winner_side is not None and outcome.winner_side is None)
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
        )
        # Several unobserved service calls can have the same emitted evidence.
        key = (option.point, option.double_fault, option.latent)
        old = options.get(key)
        if old is None or (option.rejected, option.repairs) < (
            old.rejected,
            old.repairs,
        ):
            options[key] = option
    yield from options.values()


def clip_options(
    clip: ClipObservation,
    observed: MatchInput,
    opening: CourtRoster | None,
    evidence: PlayerEvidence,
) -> tuple[tuple[PointOption, ...], ...]:
    """Consider point intervals whose internal boundaries are observed serves."""
    shots = tuple(
        event for event in clip.events if event.kind == "shot" and event.in_point
    )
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
    cuts = (*starts, frames)
    rows = []
    for i, (start, next_frame) in enumerate(pairwise(cuts)):
        options = []
        if observed.boundaries == "observed":
            used = [event for event in shots if start <= event.frame < next_frame]
            options.append(
                PointOption(
                    i + 1,
                    rejected=2 + len(used) if used else 0,
                    repairs=1 if used else 0,
                    reason="point_observation_rejected"
                    if used
                    else "no_observed_point",
                )
            )
        for j in range(i + 1, len(cuts)):
            stop = cuts[j]
            segment = PointSegment(
                start,
                stop,
                "oracle_clip"
                if observed.boundaries == "oracle_clip"
                else ("serve_after_gap" if i else "clip_start"),
                start if i else None,
            )
            # A retained internal boundary or a replay is an explicit hypothesis.
            repairs = int(j < len(starts))
            options.extend(
                _point_options(
                    clip,
                    observed,
                    opening,
                    evidence,
                    segment=segment,
                    stop=j,
                    shots=tuple(shot for shot in shots if start <= shot.frame < stop),
                    repairs=repairs,
                )
            )
        rows.append(
            tuple(
                replace(option, start_frame=start, stop_frame=cuts[option.stop])
                for option in options
            )
        )
    return tuple(rows)
