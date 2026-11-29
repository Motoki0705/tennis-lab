"""Infer a point from contact sequences and court-space geometry."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

from src.tennis_scene.analytics.geometry import (
    DEFINITION_VERSION,
    SERVE_SUBTYPES,
    BallTrajectory,
    GeometryEvent,
    MatchFormat,
    ShotGeometry,
    extract_geometry,
)
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.evidence import (
    LINE_GUARD_M,
    OUT_CALLS,
    OUT_DIRECTION_UNCERTAIN,
    FlightEvidence,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile

RULE_VERSION = f"point-outcome-v2/{DEFINITION_VERSION}"
SERVE_LEAD_IN_S = 0.5
SERVE_RESTART_GAP_S = 0.85

InputMode = Literal["oracle_v4", "auto_events"]
CourtSide = Literal[-1, 1]
FaultCause = Literal["net", "long", "wide", "long_wide", "other"]
AttemptResult = Literal["in", "fault", "let", "unknown"]
_OUT_FAULTS: dict[str, FaultCause] = {
    "out_long": "long",
    "out_wide": "wide",
    "out_both": "long_wide",
}


def court_side(value: int) -> CourtSide | None:
    return cast(CourtSide, value) if value in (-1, 1) else None


@dataclass(frozen=True, slots=True)
class ServeAttempt:
    serve_number: int | None
    replay_index: int | None
    result: AttemptResult
    fault_cause: FaultCause | None
    source_event_id: str
    outcome_event_id: str | None
    hold_reason: str | None = None
    corroborating_bounce_frame: int | None = None


@dataclass(frozen=True, slots=True)
class PointOutcome:
    terminal_cause: TerminalCause = "unknown"
    cause_detail: str | None = None
    server_side: CourtSide | None = None
    winner_side: CourtSide | None = None
    terminal_frame: int | None = None
    terminal_time_s: float | None = None
    deciding_contact_event_id: str | None = None
    terminal_event_id: str | None = None
    evidence_event_ids: tuple[str, ...] = ()
    serve_attempts: tuple[ServeAttempt, ...] = ()
    confidence: Literal["high", "low", "undetermined"] = "undetermined"
    hold_reason: str | None = None
    cause_hold_reason: str | None = None


@dataclass(frozen=True, slots=True)
class _Flight:
    contacts: tuple[GeometryEvent, ...]
    next_shot: GeometryEvent | None
    interruption: str | None

    @property
    def bounces(self) -> tuple[GeometryEvent, ...]:
        return tuple(event for event in self.contacts if event.kind == "bounce")


def _flight(events: Sequence[GeometryEvent], start: int) -> _Flight:
    contacts: list[GeometryEvent] = []
    interruption = None
    for event in events[start + 1 :]:
        if event.kind == "shot" and event.in_point:
            return _Flight(tuple(contacts), event, interruption)
        if interruption is not None:
            continue
        if event.excluded_reason is not None or event.kind == "unknown":
            interruption = "unknown_contact"
        elif not event.in_point:
            interruption = "point_boundary"
        else:
            contacts.append(event)
    return _Flight(tuple(contacts), None, interruption)


def _net_stop(
    evidence: FlightEvidence, shot: GeometryEvent, flight: _Flight
) -> GeometryEvent | None:
    if not flight.contacts or flight.contacts[0].kind != "net":
        return None
    net = flight.contacts[0]
    if net.subtype == "net_fault":
        return net
    # A coarse contact can be net-in. Check how far the ball actually
    # progressed after contact, including sign jitter close to the net.
    bounces = flight.bounces
    if (
        net.subtype is None
        and bounces
        and evidence.stopped_at_net(shot, net, bounces[0])
    ):
        return net
    return None


def _net_support(flight: _Flight, net: GeometryEvent) -> tuple[GeometryEvent, ...]:
    return (flight.bounces[0],) if net.subtype is None else ()


def _landing_call(
    evidence: FlightEvidence, geo: ShotGeometry, flight: _Flight
) -> tuple[set[str], str | None]:
    if not flight.bounces:
        return set(), flight.interruption or geo.landing.missing_reason or "no_landing"
    calls, reason = evidence.landing(geo, flight.bounces[0])
    if "in" in calls and calls != {"in"}:
        return set(), "uncertain_landing"
    return calls, reason


def _fault_direction(calls: set[str]) -> FaultCause | None:
    if len(calls) == 1:
        return _OUT_FAULTS[next(iter(calls))]
    if calls == {"out_wide", "out_both"}:
        return "wide"
    if calls == {"out_long", "out_both"}:
        return "long"
    return None


def _serve_result(
    evidence: FlightEvidence, geo: ShotGeometry, flight: _Flight
) -> tuple[AttemptResult, FaultCause | None, GeometryEvent | None, str | None]:
    shot = geo.shot_event
    first = flight.contacts[0] if flight.contacts else None
    if first is not None and first.subtype == "service_let":
        reason = evidence.link_hold(shot, first)
        return ("unknown" if reason else "let"), None, first, reason
    net = _net_stop(evidence, shot, flight)
    if net is not None:
        reason = evidence.link_hold(shot, net)
        return (
            ("unknown" if reason else "fault"),
            (None if reason else "net"),
            net,
            reason,
        )
    calls, reason = _landing_call(evidence, geo, flight)
    bounce = flight.bounces[0] if flight.bounces else None
    if calls and calls <= OUT_CALLS:
        return "fault", _fault_direction(calls), bounce, None
    if (
        bounce is not None
        and reason == "self_court_bounce"
        and evidence.own_half_bounce(shot, bounce)
    ):
        return "fault", "other", bounce, None
    if calls == {"in"}:
        if (
            first is not None
            and first.kind == "net"
            and first.subtype is None
            and evidence.link_hold(shot, first) is None
        ):
            return "let", None, first, None
        return "in", None, bounce, None
    return "unknown", None, bounce, reason


def _legal_return(
    evidence: FlightEvidence, shot: GeometryEvent, flight: _Flight
) -> bool:
    reply = flight.next_shot
    return bool(
        reply is not None
        and flight.interruption is None
        and reply.subtype not in SERVE_SUBTYPES
        and reply.court_side == -shot.court_side
        and flight.bounces
        and evidence.link_hold(shot, flight.bounces[0]) is None
        and evidence.link_hold(flight.bounces[0], reply) is None
        and shot.court_side * evidence.track.xyz(flight.bounces[0].frame)[1]
        < -LINE_GUARD_M
        and all(
            event.kind != "net" or event.subtype in ("net_in", None)
            for event in flight.contacts
        )
    )


def _automatic_retry(
    events: Sequence[GeometryEvent],
    outcome: GeometryEvent,
    side: CourtSide,
    fps: float,
    candidates: Collection[str],
) -> int | None:
    earliest = outcome.upper + SERVE_RESTART_GAP_S * fps
    return next(
        (
            index
            for index, event in enumerate(events)
            if event.source_event_id in candidates
            and event.kind == "shot"
            and event.in_point
            and event.court_side == side
            and event.lower >= earliest
        ),
        None,
    )


def predict_point(
    trajectory: BallTrajectory,
    events: Sequence[GeometryEvent],
    *,
    mode: InputMode,
    profile: CourtNetProfile,
    match_format: MatchFormat,
    retry_candidates: Collection[str] = (),
) -> PointOutcome:
    evidence = FlightEvidence(
        trajectory, events, profile, corroborate=mode == "oracle_v4"
    )
    geometry = extract_geometry(
        trajectory, events, profile=profile, match_format=match_format
    )
    shots = {shot.shot_event.source_event_id: shot for shot in geometry.shots}
    attempts: list[ServeAttempt] = []
    server_side: CourtSide | None = None
    serve_number: int | None = 1
    replay: int | None = 0
    rally = False
    last_shot: GeometryEvent | None = None
    skip_until = 0
    observed_events = list(events)

    def hold(reason: str, *evidence: GeometryEvent) -> PointOutcome:
        return PointOutcome(
            server_side=server_side,
            serve_attempts=tuple(attempts),
            hold_reason=reason,
            evidence_event_ids=tuple(event.source_event_id for event in evidence),
        )

    def decided(
        cause: TerminalCause,
        shot: GeometryEvent,
        terminal: GeometryEvent,
        winner: CourtSide,
        *,
        detail: str | None = None,
        extra: tuple[GeometryEvent, ...] = (),
        cause_hold: str | None = None,
    ) -> PointOutcome:
        return PointOutcome(
            cause,
            detail,
            server_side,
            winner,
            terminal.frame,
            terminal.center / trajectory.fps,
            shot.source_event_id,
            terminal.source_event_id,
            tuple(
                dict.fromkeys(
                    [attempt.source_event_id for attempt in attempts]
                    + [
                        attempt.outcome_event_id
                        for attempt in attempts
                        if attempt.outcome_event_id
                    ]
                    + [
                        shot.source_event_id,
                        *(event.source_event_id for event in extra),
                        terminal.source_event_id,
                    ]
                )
            ),
            tuple(attempts),
            "high"
            if mode == "oracle_v4"
            and all(event.status == "certain" for event in (shot, terminal, *extra))
            else "low",
            cause_hold_reason=cause_hold,
        )

    for index in range(len(observed_events)):
        if index < skip_until:
            continue
        shot = observed_events[index]
        geo = shots.get(shot.source_event_id)
        if geo is None:
            if not attempts and shot.in_point:
                return hold("point_start_unresolved", shot)
            continue
        is_serve = shot.subtype in SERVE_SUBTYPES
        side = court_side(shot.court_side)
        if side is None:
            return hold("contact_side_unknown", shot)
        if not attempts and not is_serve:
            return hold("serve_not_observed", shot)
        flight = _flight(observed_events, index)
        reply = flight.next_shot
        next_serve = reply is not None and reply.subtype in SERVE_SUBTYPES
        if is_serve:
            if rally or (server_side is not None and side != server_side):
                return hold("multiple_points_or_server_conflict", shot)
            if not attempts:
                if shot.status in ("probable", "uncertain"):
                    return hold("serve_contact_uncertain", shot)
                server_side = side
                before = trajectory.event_coverage
                if (
                    shot.frame < SERVE_LEAD_IN_S * trajectory.fps
                    or (
                        mode == "oracle_v4"
                        and before is not None
                        and not before[: shot.frame].all()
                    )
                    or any(
                        event.excluded_reason and event.kind == "shot"
                        for event in events[:index]
                    )
                ):
                    serve_number = replay = None

            result, fault, outcome, reason = _serve_result(evidence, geo, flight)
            corroborating_bounce = None
            if (
                reason == "uncertain_contact"
                and outcome is not None
                and outcome.subtype == "service_let"
                and outcome.status == "probable"
                and next_serve
                and reply is not None
            ):
                corroborating_bounce = evidence.service_let_bounce(shot, outcome, reply)
                if corroborating_bounce is not None:
                    result, reason = "let", None
            attempts.append(
                ServeAttempt(
                    serve_number,
                    replay,
                    result,
                    fault,
                    shot.source_event_id,
                    outcome.source_event_id if outcome else None,
                    reason,
                    corroborating_bounce,
                )
            )
            if (
                mode == "auto_events"
                and not next_serve
                and outcome is not None
                and result in ("fault", "let")
                and retry_candidates
            ):
                retry = _automatic_retry(
                    observed_events, outcome, side, trajectory.fps, retry_candidates
                )
                if retry is not None:
                    observed_events[retry] = replace(
                        observed_events[retry], subtype=SERVE_SUBTYPES[0]
                    )
                    geometry = extract_geometry(
                        trajectory,
                        observed_events,
                        profile=profile,
                        match_format=match_format,
                    )
                    shots = {s.shot_event.source_event_id: s for s in geometry.shots}
                    skip_until, next_serve = retry, True
            if result == "let":
                if next_serve:
                    replay = replay + 1 if replay is not None else None
                    continue
                return hold("service_let_without_replay", shot)
            if result == "fault":
                assert outcome is not None
                if reply is not None and not next_serve:
                    return hold(
                        "service_fault_followed_by_return", shot, outcome, reply
                    )
                if serve_number == 2 and not next_serve:
                    return decided(
                        "double_fault",
                        shot,
                        outcome,
                        -side,
                        extra=_net_support(flight, outcome) if fault == "net" else (),
                    )
                if serve_number == 1 and next_serve:
                    serve_number, replay = 2, 0
                    continue
                if serve_number is None and next_serve:
                    continue
                return hold(
                    "serve_attempt_number_unknown"
                    if serve_number is None
                    else (
                        "first_fault_without_second_serve"
                        if serve_number == 1
                        else "multiple_points_or_server_conflict"
                    ),
                    shot,
                    outcome,
                )
            if next_serve:
                return hold(
                    "serve_restart_unresolved"
                    if result == "unknown"
                    else "legal_serve_followed_by_serve",
                    shot,
                )
            if result == "unknown":
                if _legal_return(evidence, shot, flight):
                    rally, last_shot = True, shot
                    continue
                if (
                    reply is not None
                    and reply.subtype is not None
                    and reply.subtype.startswith("volley_")
                    and reply.court_side == -side
                    and flight.interruption is None
                    and not flight.bounces
                    and evidence.link_hold(shot, reply) is None
                    and any(
                        crossing.is_primary
                        and crossing.arc_index == geo.flight_arc_index
                        for crossing in geometry.crossings
                    )
                ):
                    return decided(
                        "other",
                        reply,
                        reply,
                        side,
                        detail="serve_volleyed_before_bounce",
                        extra=(shot,),
                    )
                return hold(reason or "serve_result_unknown", shot)
            rally = True
        elif not rally or last_shot is None or last_shot.court_side != -side:
            return hold("same_side_or_unresolved_consecutive_contacts", shot)

        net = _net_stop(evidence, shot, flight)
        first_bounce = flight.bounces[0] if flight.bounces else None
        calls, line_hold = _landing_call(evidence, geo, flight)
        if net is not None:
            reason = evidence.link_hold(shot, net)
            if reason or reply is not None:
                return hold(reason or "net_fault_followed_by_contact", shot, net)
            return decided(
                "net_error",
                shot,
                net,
                -side,
                extra=_net_support(flight, net),
            )
        if next_serve:
            assert reply is not None
            return hold("multiple_points_or_server_conflict", shot, reply)
        if reply is not None and (mode == "oracle_v4" or reply.court_side != 0):
            if flight.interruption is not None:
                return hold(flight.interruption, shot, reply)
            last_shot = shot
            continue
        if first_bounce is not None:
            if calls and calls <= OUT_CALLS:
                cause = (
                    cast(TerminalCause, next(iter(calls)))
                    if len(calls) == 1
                    else "unknown"
                )
                return decided(
                    cause,
                    shot,
                    first_bounce,
                    -side,
                    cause_hold=OUT_DIRECTION_UNCERTAIN if cause == "unknown" else None,
                )
            if line_hold == "self_court_bounce" and evidence.own_half_bounce(
                shot, first_bounce
            ):
                return decided(
                    "other", shot, first_bounce, -side, detail="failed_to_clear_no_net"
                )
        if calls == {"in"} and len(flight.bounces) >= 2:
            first, second = flight.bounces[:2]
            reason = evidence.link_hold(first, second)
            if reason:
                return hold(reason, shot, first, second)
            if side * trajectory.xyz(second.frame)[1] < -LINE_GUARD_M:
                detail = "serve_ace" if is_serve else "rally_untouched"
                return decided(
                    "unreturned", shot, second, side, detail=detail, extra=(first,)
                )
            return hold("second_bounce_side_unresolved", shot, first, second)
        if reply is not None:
            last_shot = shot
            continue
        return hold(line_hold or flight.interruption or "no_decisive_contact", shot)
    return hold("no_live_contact")
