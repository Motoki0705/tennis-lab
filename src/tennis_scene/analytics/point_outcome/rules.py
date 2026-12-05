"""Infer a point from contact sequences and court-space geometry."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from math import ceil, floor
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
    OUT_CALLS,
    OUT_DIRECTION_UNCERTAIN,
    FlightEvidence,
)
from src.tennis_scene.analytics.point_outcome.flight_bounds import (
    FLIGHT_GAP_HOLDS,
    GAP_BOUNDARY_UNCERTAIN,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.utils.tennis_rules import standard_rule_profile
from src.utils.tennis_scoring import CourtEnd
from src.utils.tennis_service import ServiceState

RULE_VERSION = f"point-outcome-v3/{DEFINITION_VERSION}"
SERVE_LEAD_IN_S = 0.5
SERVE_RESTART_GAP_S = 0.85
# E008 borrows the E002 train residual estimate as clearance for a measured serve landing.
DETAILED_SERVICE_LINE_ERROR_M = 0.12

InputMode = Literal["oracle_v4", "auto_events"]
DETAILED_ANNOTATIONS: Literal["detailed_annotations"] = "detailed_annotations"
EvidenceMode = InputMode | Literal["detailed_annotations"]
FaultCause = Literal["net", "long", "wide", "long_wide", "other"]
AttemptResult = Literal["in", "fault", "let", "unknown"]
_OUT_FAULTS: dict[str, FaultCause] = {
    "out_long": "long",
    "out_wide": "wide",
    "out_both": "long_wide",
}


def court_side(value: int) -> CourtEnd | None:
    return cast(CourtEnd, value) if value in (-1, 1) else None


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
    server_side: CourtEnd | None = None
    winner_side: CourtEnd | None = None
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
) -> tuple[GeometryEvent | None, str | None]:
    if not flight.contacts or flight.contacts[0].kind != "net":
        return None, None
    net = flight.contacts[0]
    if net.subtype == "net_fault":
        return net, None
    # A coarse contact can be net-in. Check how far the ball actually
    # progressed after contact, including sign jitter close to the net.
    bounces = flight.bounces
    if net.subtype is None and bounces:
        reason = evidence.net_stop_hold(shot, net, bounces[0])
        if reason is None:
            return net, None
        if reason in FLIGHT_GAP_HOLDS:
            return None, reason
    return None, None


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
    evidence: FlightEvidence,
    geo: ShotGeometry,
    flight: _Flight,
    *,
    use_detailed_service_line: bool,
) -> tuple[AttemptResult, FaultCause | None, GeometryEvent | None, str | None]:
    shot = geo.shot_event
    first = flight.contacts[0] if flight.contacts else None
    if first is not None and first.subtype == "service_let":
        reason = evidence.link_hold(shot, first)
        return ("unknown" if reason else "let"), None, first, reason
    net, net_hold = _net_stop(evidence, shot, flight)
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
    if (
        calls
        and bounce is not None
        and evidence.interval_timing
        and shot.source_event_id not in evidence.matches
        and bounce.source_event_id not in evidence.matches
    ):
        return "unknown", None, bounce, "service_contacts_uncorroborated"
    reply = flight.next_shot
    if (
        use_detailed_service_line
        and evidence.profile.sport_type == "soft_tennis"
        and reason == "near_line"
        and bounce is not None
        and flight.contacts == (bounce,)
        and bounce.source_event_id in evidence.matches
        and "line_call_bounds_m" in geo.quality
        and reply is not None
        and evidence.covers(*evidence.flight_span(shot, reply))
        and _returned_after_bounce(evidence, shot, flight)
    ):
        calibrated, _ = evidence.landing(
            geo, bounce, guard_m=DETAILED_SERVICE_LINE_ERROR_M
        )
        if calibrated == {"in"}:
            return "in", None, bounce, None
    if calls and calls <= OUT_CALLS:
        return "fault", _fault_direction(calls), bounce, None
    if bounce is not None and reason == "self_court_bounce":
        reason = evidence.own_half_bounce_hold(shot, bounce)
        if reason is None:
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
    return "unknown", None, bounce, net_hold or reason


def _returned_after_bounce(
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
        and evidence.lands_across_net(shot, flight.bounces[0])
        and all(
            event.kind != "net" or event.subtype in ("net_in", None)
            for event in flight.contacts
        )
    )


def _automatic_retry(
    events: Sequence[GeometryEvent],
    outcome: GeometryEvent,
    side: CourtEnd,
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


def _serve_restart_problem(
    evidence: FlightEvidence,
    events: Sequence[GeometryEvent],
    outcome: GeometryEvent,
    restart: GeometryEvent,
    dead_ball_ids: Collection[str],
) -> tuple[str, tuple[GeometryEvent, ...]] | None:
    if outcome.upper >= restart.lower:
        return "ambiguous_event_order", ()
    first, last = evidence.flight_span(outcome, restart)
    if not evidence.covers(first, last):
        return "serve_restart_tracking_gap", ()
    # A labelled dead-ball observation can sit between attempts. An
    # unidentified contact or an unclassified exclusion can hide play there.
    unresolved = next(
        (
            event
            for event in events
            if evidence.flight_span(event, event)[1] >= first
            and evidence.flight_span(event, event)[0] <= last
            and event.source_event_id
            not in (outcome.source_event_id, restart.source_event_id)
            and (
                event.kind == "unknown"
                or (
                    event.excluded_reason not in (None, "dead_ball")
                    and event.source_event_id not in dead_ball_ids
                )
                or (event.in_point and not evidence.contact_is_supported(event))
            )
        ),
        None,
    )
    if unresolved is not None:
        return "serve_restart_unknown_contact", (unresolved,)
    if not evidence.contact_is_supported(restart):
        return "serve_restart_unknown_contact", ()
    return None


def predict_point(
    trajectory: BallTrajectory,
    events: Sequence[GeometryEvent],
    *,
    mode: EvidenceMode,
    profile: CourtNetProfile,
    match_format: MatchFormat,
    retry_candidates: Collection[str] = (),
    dead_ball_ids: Collection[str] = (),
    flight_error_m: float | None = None,
    excluded_contact_windows: Sequence[tuple[float, float]] = (),
    interval_timing: bool = False,
    detailed_service_line: bool = True,
) -> PointOutcome:
    if mode not in ("oracle_v4", "auto_events", DETAILED_ANNOTATIONS):
        raise ValueError(f"Unknown point evidence mode: {mode!r}")
    if flight_error_m is not None and mode != DETAILED_ANNOTATIONS:
        raise ValueError("Flight bounds require detailed contact annotations")
    annotated = mode != "auto_events"
    evidence = FlightEvidence(
        trajectory,
        events,
        profile,
        corroborate=annotated,
        flight_error_m=flight_error_m,
        excluded_contact_windows=excluded_contact_windows,
        interval_timing=interval_timing,
    )
    geometry = extract_geometry(
        trajectory, events, profile=profile, match_format=match_format
    )
    shots = {shot.shot_event.source_event_id: shot for shot in geometry.shots}
    attempts: list[ServeAttempt] = []
    server_side: CourtEnd | None = None
    service: ServiceState | None = ServiceState()
    attempt_limit = standard_rule_profile(profile.sport_type).service_attempts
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
        winner: CourtEnd,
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
            if annotated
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
                earliest, latest = evidence.flight_span(shot, shot)
                if (
                    earliest < SERVE_LEAD_IN_S * trajectory.fps
                    or (annotated and before is not None and not before[:latest].all())
                    or any(
                        event.excluded_reason and event.kind == "shot"
                        for event in events[:index]
                    )
                ):
                    service = None

            result, fault, outcome, reason = _serve_result(
                evidence,
                geo,
                flight,
                use_detailed_service_line=mode == DETAILED_ANNOTATIONS
                and detailed_service_line,
            )
            uncovered_serve = mode == DETAILED_ANNOTATIONS and not evidence.covers(
                ceil(shot.lower), floor(shot.upper)
            )
            corroborating_bounce = None
            if uncovered_serve:
                result, fault, reason = "unknown", None, evidence.contact_gap_reason()
            elif (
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

            volley = volley_net = None
            if (
                result == "unknown"
                and not uncovered_serve
                and reply is not None
                and reply.subtype is not None
                and reply.subtype.startswith("volley_")
                and reply.court_side == -side
                and flight.interruption is None
                and not flight.bounces
            ):
                link_hold = evidence.link_hold(shot, reply)
                if link_hold in FLIGHT_GAP_HOLDS:
                    reason = link_hold
                if link_hold is None and (
                    any(
                        crossing.is_primary
                        and crossing.arc_index == geo.flight_arc_index
                        for crossing in geometry.crossings
                    )
                    or evidence.crosses_in_gap(shot, reply)
                ):
                    volley = reply
                    nets = [
                        contact for contact in flight.contacts if contact.kind == "net"
                    ]
                    if nets:
                        confirmed = next(
                            (
                                contact
                                for contact in nets
                                if evidence.link_hold(shot, contact) is None
                                and evidence.link_hold(contact, reply) is None
                            ),
                            None,
                        )
                        volley_net = outcome = confirmed or nets[0]
                        if confirmed is not None:
                            result, reason = "let", None
                        else:
                            reason = "serve_volley_net_contact_unresolved"
            attempts.append(
                ServeAttempt(
                    service.number if service is not None else None,
                    service.replay_index if service is not None else None,
                    result,
                    fault,
                    shot.source_event_id,
                    outcome.source_event_id if outcome else None,
                    reason,
                    corroborating_bounce,
                )
            )
            retry = None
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
                    reply, next_serve = observed_events[retry], True
            if next_serve and result in ("fault", "let"):
                assert outcome is not None and reply is not None
                if reply.court_side != side:
                    return hold(
                        "multiple_points_or_server_conflict"
                        if reply.court_side
                        else "contact_side_unknown",
                        shot,
                        outcome,
                        reply,
                    )
                problem = _serve_restart_problem(
                    evidence, observed_events, outcome, reply, dead_ball_ids
                )
                if problem is not None:
                    restart_reason, interruptions = problem
                    return hold(restart_reason, shot, outcome, *interruptions, reply)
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
                skip_until = retry
            if result == "let":
                if next_serve:
                    if service is not None:
                        service = service.after_attempt(
                            "let", attempts=attempt_limit, net_service_let=True
                        )
                    continue
                if volley is not None and volley_net is not None:
                    return hold("service_let_without_replay", shot, volley_net, volley)
                return hold("service_let_without_replay", shot)
            if result == "fault":
                assert outcome is not None
                if reply is not None and not next_serve:
                    return hold(
                        "service_fault_followed_by_return", shot, outcome, reply
                    )
                following = (
                    service.after_attempt(
                        "fault", attempts=attempt_limit, net_service_let=True
                    )
                    if service is not None
                    else None
                )
                if service is not None and following is None and not next_serve:
                    return decided(
                        "double_fault",
                        shot,
                        outcome,
                        -side,
                        extra=_net_support(flight, outcome) if fault == "net" else (),
                    )
                if next_serve and (service is None or following is not None):
                    service = following
                    continue
                return hold(
                    "serve_attempt_number_unknown"
                    if service is None
                    else (
                        "first_fault_without_second_serve"
                        if following is not None
                        else "multiple_points_or_server_conflict"
                    ),
                    shot,
                    outcome,
                )
            if next_serve:
                if reason is not None and reason in FLIGHT_GAP_HOLDS:
                    return hold(reason, shot)
                return hold(
                    "serve_restart_unresolved"
                    if result == "unknown"
                    else "legal_serve_followed_by_serve",
                    shot,
                )
            if result == "unknown":
                if _returned_after_bounce(evidence, shot, flight):
                    if mode == DETAILED_ANNOTATIONS:
                        assert reply is not None
                        # The bounce and reply document continued play. The result
                        # of the scored point still depends on the service call.
                        return hold(
                            reason or "serve_result_unknown",
                            shot,
                            flight.bounces[0],
                            reply,
                        )
                    rally, last_shot = True, shot
                    continue
                if volley is not None:
                    if volley_net is not None:
                        assert reason is not None
                        return hold(reason, shot, volley_net, volley)
                    return decided(
                        "other",
                        volley,
                        volley,
                        side,
                        detail="serve_volleyed_before_bounce",
                        extra=(shot,),
                    )
                return hold(reason or "serve_result_unknown", shot)
            rally = True
        elif not rally or last_shot is None or last_shot.court_side != -side:
            return hold("same_side_or_unresolved_consecutive_contacts", shot)

        net, net_hold = _net_stop(evidence, shot, flight)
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
        live_reply = (
            reply
            if reply is not None and (annotated or reply.court_side != 0)
            else None
        )
        if live_reply is not None and (
            reason := flight.interruption or evidence.link_hold(shot, live_reply)
        ):
            return hold(reason, shot, live_reply)
        if first_bounce is not None:
            if calls and calls <= OUT_CALLS:
                if live_reply is not None:
                    return hold(
                        "terminal_landing_followed_by_contact",
                        shot,
                        first_bounce,
                        live_reply,
                    )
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
            if line_hold == "self_court_bounce":
                line_hold = evidence.own_half_bounce_hold(shot, first_bounce)
                if line_hold is None:
                    if live_reply is not None:
                        return hold(
                            "terminal_landing_followed_by_contact",
                            shot,
                            first_bounce,
                            live_reply,
                        )
                    return decided(
                        "other",
                        shot,
                        first_bounce,
                        -side,
                        detail="failed_to_clear_no_net",
                    )
        if calls == {"in"} and len(flight.bounces) >= 2:
            first, second = flight.bounces[:2]
            reason = evidence.link_hold(first, second)
            side_error_m = evidence.gap_error(*evidence.flight_span(first, second))
            if reason:
                if live_reply is None:
                    return hold(reason, shot, first, second)
            elif evidence.lands_across_net(shot, second, error_m=side_error_m or 0.0):
                if live_reply is not None:
                    return hold(
                        "terminal_landing_followed_by_contact",
                        shot,
                        first,
                        second,
                        live_reply,
                    )
                detail = "serve_ace" if is_serve else "rally_untouched"
                return decided(
                    "unreturned", shot, second, side, detail=detail, extra=(first,)
                )
            elif live_reply is None:
                return hold(
                    GAP_BOUNDARY_UNCERTAIN
                    if side_error_m is not None
                    else "second_bounce_side_unresolved",
                    shot,
                    first,
                    second,
                )
        if reply is not None:
            last_shot = shot
            continue
        return hold(
            net_hold or line_hold or flight.interruption or "no_decisive_contact", shot
        )
    return hold("no_live_contact")
