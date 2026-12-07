"""Resolve a bounded point from its service trials and potential endings."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil, floor
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import (
    SERVE_SUBTYPES,
    BallTrajectory,
    GeometryEvent,
    GeometryResult,
    MatchFormat,
    ShotGeometry,
    extract_geometry,
)
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.evidence import (
    OUT_CALLS,
    FlightEvidence,
    landing_error_m,
)
from src.tennis_scene.analytics.point_outcome.rules import (
    EvidenceMode,
    PointDecision,
    PointHypothesis,
    PointOutcome,
    RestartEvidence,
    ServeAttempt,
    _automatic_retry,
    _Flight,
    _flight,
    _landing_call,
    _net_stop,
    _predict_ordered,
    _returned_after_bounce,
    _serve_restart_problem,
    _serve_result,
    court_side,
)
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    FLIGHT_MEASUREMENT_ERROR_M,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.utils.tennis_rules import standard_rule_profile
from src.utils.tennis_service import AdjudicatedServiceCall, ServiceState

_LINE_HOLDS = frozenset(
    ("near_line", "uncertain_landing", "flight_gap_boundary_uncertain")
)
_NON_SCORING_CALLS: tuple[AdjudicatedServiceCall, ...] = ("fault", "let")


@dataclass(frozen=True, slots=True, kw_only=True)
class _RestartContact(GeometryEvent):
    first_covered_frame: int

    @property
    def lower(self) -> float:
        return float(self.first_covered_frame)


def _covered_restart_window(
    track: BallTrajectory,
    evidence: FlightEvidence,
    contact: GeometryEvent,
    outcome: GeometryEvent,
    dead_ball_windows: Sequence[tuple[int, int]],
) -> int | None:
    first, last = ceil(contact.lower), floor(contact.upper)
    if (
        contact.status != "certain"
        or contact.center != contact.frame
        or not 0 <= first <= contact.frame <= last < len(track.valid)
        or not evidence.positions_observed[first : last + 1].all()
    ):
        return None
    candidates = [
        end + 1
        for start, end in dead_ball_windows
        if outcome.upper < start <= first <= end < contact.frame
        and not evidence.measured[first : end + 1].any()
        and evidence.covers(end + 1, last)
    ]
    return candidates[0] if len(candidates) == 1 else None


def _restart(
    evidence: FlightEvidence,
    events: Sequence[GeometryEvent],
    shot: GeometryEvent,
    attempt: ServeAttempt,
    outcome: GeometryEvent | None,
    next_serve: GeometryEvent,
    serving_players: Mapping[str, str | int],
    dead_ball_ids: Collection[str],
    dead_ball_windows: Sequence[tuple[int, int]],
    restart_blockers: Sequence[int] | None,
    flight: _Flight,
) -> tuple[GeometryEvent, RestartEvidence] | str:
    previous_player, next_player = (
        serving_players.get(event.source_event_id) for event in (shot, next_serve)
    )
    if (
        next_serve.court_side != shot.court_side
        or not next_serve.court_side
        or (
            None not in (previous_player, next_player)
            and previous_player != next_player
        )
    ):
        return "multiple_points_or_server_conflict"
    if (outcome or shot).upper >= next_serve.lower or not evidence.contact_is_supported(
        next_serve
    ):
        return "serve_restart_unknown_contact"
    if attempt.result == "in":
        reply = flight.next_shot
        if (
            reply is not None
            and reply.subtype not in SERVE_SUBTYPES
            and reply.court_side == -shot.court_side
        ):
            # A labeled return still competes with the replay explanation
            # when a gap in the flight prevents confirming the return.
            return "legal_serve_followed_by_serve"
        if len(flight.bounces) >= 2:
            first_bounce, second_bounce = flight.bounces[:2]
            if (
                evidence.lands_across_net(shot, second_bounce)
                and evidence.link_hold(first_bounce, second_bounce) is None
            ):
                return "multiple_points_or_server_conflict"
    if attempt.result not in ("fault", "let") or outcome is None:
        return next_serve, RestartEvidence(
            shot.source_event_id, next_serve.source_event_id, "same_side_replay"
        )
    problem: tuple[str, tuple[GeometryEvent, ...]] | None = _serve_restart_problem(
        evidence, events, outcome, next_serve, dead_ball_ids
    )
    if problem is None:
        return next_serve, RestartEvidence(
            shot.source_event_id, next_serve.source_event_id, "covered_restart"
        )
    reason, _ = problem
    if reason != "serve_restart_tracking_gap":
        return reason
    if any(
        outcome.upper < frame < next_serve.upper for frame in (restart_blockers or ())
    ) or any(
        outcome.upper < event.center < next_serve.center
        and event.source_event_id not in dead_ball_ids
        and (
            event.kind == "unknown"
            or event.excluded_reason not in (None, "dead_ball")
            or (
                event.in_point
                and (
                    not evidence.contact_is_supported(event)
                    or not evidence.covers(ceil(event.lower), floor(event.upper))
                )
            )
        )
        for event in events
    ):
        return "serve_restart_unknown_contact"
    first, last = ceil(next_serve.lower), floor(next_serve.upper)
    if evidence.covers(first, last):
        condition = (
            f"same_player_after_confirmed_{attempt.result}"
            if previous_player is not None and previous_player == next_player
            else f"same_side_after_confirmed_{attempt.result}"
        )
        return next_serve, RestartEvidence(
            shot.source_event_id, next_serve.source_event_id, condition
        )
    if (
        attempt.result == "fault"
        and previous_player is not None
        and previous_player == next_player
    ):
        covered_start = _covered_restart_window(
            evidence.track, evidence, next_serve, outcome, dead_ball_windows
        )
        if covered_start is not None:
            original = {
                name: getattr(next_serve, name)
                for name in GeometryEvent.__dataclass_fields__
            }
            return _RestartContact(
                **original, first_covered_frame=covered_start
            ), RestartEvidence(
                shot.source_event_id,
                next_serve.source_event_id,
                "residual_ball_before_covered_serve_window",
                (covered_start, last),
            )
    return reason


def _serve_attempt(
    evidence: FlightEvidence,
    geo: ShotGeometry,
    events: Sequence[GeometryEvent],
    index: int,
    previous: ServeAttempt | None,
    states: set[ServiceState],
) -> tuple[ServeAttempt, GeometryEvent | None]:
    flight = _flight(events, index)
    result, fault, outcome, reason = _serve_result(evidence, geo, flight)
    event = geo.shot_event
    if not evidence.contact_is_supported(event) or not evidence.covers(
        *evidence.flight_span(event, event)
    ):
        result, fault, reason = "unknown", None, evidence.contact_gap_reason()
    number = {state.number for state in states}
    replay = {state.replay_index for state in states}
    if (
        previous is not None
        and previous.result != "unknown"
        and reason != "service_box_side_unknown"
    ):
        # This includes the measured tape-and-replay let from the shared rules.
        return replace(
            previous,
            serve_number=next(iter(number)) if len(number) == 1 else None,
            replay_index=next(iter(replay)) if len(replay) == 1 else None,
        ), outcome
    return ServeAttempt(
        next(iter(number)) if len(number) == 1 else None,
        next(iter(replay)) if len(replay) == 1 else None,
        result,
        fault,
        event.source_event_id,
        outcome.source_event_id if outcome is not None else None,
        reason,
    ), outcome


def _terminal_hint(
    evidence: FlightEvidence,
    events: Sequence[GeometryEvent],
    geometry: Mapping[str, ShotGeometry],
) -> PointHypothesis | None:
    for index in range(len(events) - 1, -1, -1):
        shot = events[index]
        if shot.source_event_id not in geometry or not shot.in_point:
            continue
        side = court_side(shot.court_side)
        if side is None:
            return None
        flight = _flight(events, index)
        if (net := _net_stop(evidence, shot, flight)[0]) is not None:
            return PointHypothesis(
                court_side(-side),
                "net_error",
                weight=0.4,
                observations=(f"terminal_net:{net.source_event_id}",),
            )
        geo = geometry[shot.source_event_id]
        if not flight.bounces:
            return None
        calls, reason = _landing_call(evidence, geo, flight)
        margin = geo.landing.line_margin_m
        if reason == "self_court_bounce":
            return PointHypothesis(
                court_side(-side),
                "other",
                weight=0.2,
                observations=(f"own_half_landing:{shot.source_event_id}",),
            )
        if calls == {"in"} or (not calls and margin is not None and margin > 0):
            winner, cause = side, "unreturned"
        elif (calls and calls <= OUT_CALLS) or (
            not calls and margin is not None and margin < 0
        ):
            winner = court_side(-side)
            cause = next(iter(calls)) if len(calls) == 1 else "unknown"
        else:
            return None
        return PointHypothesis(
            winner,
            cast(TerminalCause, cause),
            weight=0.4 if calls else 0.2,
            observations=(f"terminal_landing:{flight.bounces[0].source_event_id}",),
        )
    return None


def explain_clip(
    track: BallTrajectory,
    events: Sequence[GeometryEvent],
    initial_geometry: GeometryResult,
    *,
    original: PointOutcome,
    mode: EvidenceMode,
    profile: CourtNetProfile,
    match_format: MatchFormat,
    bounded_contacts: bool,
    retry_candidates: Collection[str],
    dead_ball_ids: Collection[str],
    excluded_contact_windows: Sequence[tuple[float, float]],
    serving_players: Mapping[str, str | int],
    dead_ball_windows: Sequence[tuple[int, int]],
    restart_blockers: Sequence[int] | None,
    ball_out_of_reach: NDArray[np.bool_] | None,
    unadopted_shot_frames: Sequence[int] | None,
) -> PointOutcome:
    contacts = list(events)
    saved = {attempt.source_event_id: attempt for attempt in original.serve_attempts}
    if mode == "auto_events":
        # The ordered pass can admit a retry candidate after a proven fault
        # without editing the rule stream that supplied the original contact.
        contacts = [
            replace(event, subtype=SERVE_SUBTYPES[0])
            if event.source_event_id in saved and event.subtype is None
            else event
            for event in contacts
        ]
    if mode == "auto_events" and original.hold_reason == "serve_restart_tracking_gap":
        failed = original.serve_attempts[-1]
        stop = next(
            event
            for event in contacts
            if event.source_event_id == failed.outcome_event_id
        )
        side = original.server_side
        if (
            side is not None
            and (
                index := _automatic_retry(
                    contacts, stop, side, track.fps, retry_candidates
                )
            )
            is not None
        ):
            contacts[index] = replace(contacts[index], subtype=SERVE_SUBTYPES[0])
    serves = [
        index
        for index, event in enumerate(contacts)
        if event.kind == "shot" and event.in_point and event.subtype in SERVE_SUBTYPES
    ]
    restarts: list[RestartEvidence] = []
    attempts: list[ServeAttempt] = []

    fitted = initial_geometry
    if contacts != list(events):
        fitted = extract_geometry(
            track, contacts, profile=profile, match_format=match_format
        )
    geometry = {shot.shot_event.source_event_id: shot for shot in fitted.shots}
    continuation_only = (
        mode == "auto_events"
        and original.serve_attempts
        and original.serve_attempts[-1].result == "unknown"
        and original.cause_detail != "serve_volleyed_before_bounce"
    )
    if original.winner_side is not None and not continuation_only and not any(
        attempt.result == "in"
        and (service := geometry.get(attempt.source_event_id)) is not None
        and service.quality.get("landing_context_reason") == "service_box_side_unknown"
        for attempt in original.serve_attempts
    ):
        return original

    def flight_evidence() -> FlightEvidence:
        return FlightEvidence(
            track,
            contacts,
            profile,
            corroborate=mode != "auto_events",
            flight_error_m=FLIGHT_MEASUREMENT_ERROR_M if bounded_contacts else None,
            excluded_contact_windows=excluded_contact_windows,
            interval_timing=bounded_contacts,
            use_uncovered_motion=True,
            unadopted_shot_frames=unadopted_shot_frames,
        )
    evidence = flight_evidence()
    hint = _terminal_hint(evidence, contacts, geometry)

    def published_attempts() -> tuple[ServeAttempt, ...]:
        # A replay can establish which delivery began the scored rally.
        # Keep line calls that first appear on that recovered annotated path
        # open as separate facts. The landing remains available as evidence.
        return tuple(
            replace(attempt, result="unknown", hold_reason="replay_service_line_unconfirmed")
            if (
                mode == "detailed_annotations"
                and restarts
                and attempt.result == "in"
                and (
                    (prior := saved.get(attempt.source_event_id)) is None
                    or prior.result != "in"
                )
            )
            else attempt
            for attempt in attempts
        )

    def held(
        reason: str | None,
        *,
        hypotheses: tuple[PointHypothesis, ...] = (),
        margin: float | None = None,
        error_m: float | None = None,
        final_id: str | None = None,
    ) -> PointOutcome:
        return PointOutcome(
            server_side=original.server_side,
            hold_reason=reason,
            evidence_event_ids=original.evidence_event_ids,
            serve_attempts=published_attempts() or original.serve_attempts,
            decision=PointDecision(
                final_id,
                hypotheses or ((hint,) if hint is not None else ()),
                tuple(restarts),
                margin,
                error_m,
                reason,
            ),
        )

    if not serves:
        return held(original.hold_reason)
    limit = standard_rule_profile(profile.sport_type).service_attempts
    opening = saved.get(contacts[serves[0]].source_event_id)
    opening_known = opening is not None and opening.serve_number is not None
    states = {
        ServiceState(number) for number in range(1, 2 if opening_known else limit + 1)
    }
    for index, following in zip(serves, serves[1:], strict=False):
        shot, reply = contacts[index], contacts[following]
        attempt, outcome = _serve_attempt(
            evidence,
            geometry[shot.source_event_id],
            contacts,
            index,
            saved.get(shot.source_event_id),
            states,
        )
        restart = _restart(
            evidence,
            contacts,
            shot,
            attempt,
            outcome,
            reply,
            serving_players,
            dead_ball_ids,
            dead_ball_windows,
            restart_blockers,
            _flight(contacts, index),
        )
        if isinstance(restart, str):
            return held(restart)
        contacts[following], support = restart
        restarts.append(support)
        if contacts[following] != reply:
            evidence = flight_evidence()
            fitted = extract_geometry(
                track, contacts, profile=profile, match_format=match_format
            )
            geometry = {shot.shot_event.source_event_id: shot for shot in fitted.shots}
        if attempt.result == "in":
            attempt = replace(
                attempt, result="unknown", hold_reason="replay_call_unobserved"
            )
        attempts.append(attempt)
        calls = (
            (attempt.result,)
            if attempt.result in _NON_SCORING_CALLS
            else _NON_SCORING_CALLS
        )
        states = {
            after
            for state in states
            for call in calls
            if (
                after := state.next_attempt(
                    cast(AdjudicatedServiceCall, call), attempts=limit
                )
            )
            is not None
        }
        if not states:
            return held("multiple_points_or_server_conflict")

    index = serves[-1]
    shot = contacts[index]
    final_id = shot.source_event_id
    geo = geometry[final_id]
    flight = _flight(contacts, index)
    attempt, bounce = _serve_attempt(
        evidence, geo, contacts, index, saved.get(final_id), states
    )
    attempts.append(attempt)
    if not opening_known:
        attempts[:] = [replace(record, replay_index=None) for record in attempts]
    if not restarts and index != next(
        i for i, event in enumerate(contacts) if event.in_point
    ):
        return held(original.hold_reason, final_id=final_id)
    side = court_side(shot.court_side)
    if side is None:
        return held("contact_side_unknown", final_id=final_id)
    margin = geo.landing.line_margin_m
    error_m = landing_error_m(geo)
    close_call = (
        attempt.result == "unknown"
        and attempt.hold_reason in _LINE_HOLDS
        and flight.contacts == flight.bounces[:1]
        and _returned_after_bounce(evidence, shot, flight)
    )
    # Use the same flight checks as the unbounded rule. Only the final serve
    # begins live play in this explanation. A line call remains conditional.
    live = _predict_ordered(
        track,
        contacts[index:],
        fitted,
        mode=mode,
        profile=profile,
        match_format=match_format,
        bounded_contacts=bounded_contacts,
        excluded_contact_windows=excluded_contact_windows,
        full_clip=True,
        play_serve_id=final_id if close_call else None,
        ball_out_of_reach=ball_out_of_reach,
        unadopted_shot_frames=unadopted_shot_frames,
    )
    if (
        not close_call
        and attempt.result == "unknown"
        and attempt.hold_reason != "service_box_side_unknown"
        and live.serve_attempts
    ):
        measured = live.serve_attempts[0]
        if measured.result != "unknown":
            attempt = replace(
                attempt,
                result=measured.result,
                fault_cause=measured.fault_cause,
                outcome_event_id=measured.outcome_event_id,
                hold_reason=None,
            )
            attempts[-1] = attempt

    hypotheses: list[PointHypothesis] = []
    condition = "service_and_terminal_observed"
    strength = min(abs(margin or 0.0) / error_m, 1.0) if error_m else 0.0
    if close_call:
        live_side = live.winner_side
        if live_side is None and hint is not None:
            live_side = hint.winner_side
        hypotheses.append(
            PointHypothesis(
                live_side,
                live.terminal_cause if live.winner_side is not None else "unknown",
                "in",
                0.25
                + 0.25 * (live.winner_side is not None)
                + strength * ((margin or 0) > 0),
                (
                    "covered_return_after_landing",
                    "observed_terminal"
                    if live.winner_side is not None
                    else "terminal_candidate",
                ),
            )
        )
    possible_double = any(state.number == limit for state in states)
    if close_call or attempt.result == "fault":
        if possible_double:
            call: Literal["fault"] = "fault"
            hypotheses.append(
                PointHypothesis(
                    court_side(-side),
                    "double_fault",
                    call,
                    strength if (margin or 0) < 0 else 0.0,
                    ("second_serve_fault_possible",),
                )
            )
        if any(state.number < limit for state in states):
            if (
                close_call
                and live.winner_side is not None
                and evidence.observed_until_last_possible_serve(shot, restart_blockers)
            ):
                condition = "bounded_point_excludes_unfinished_first_fault"
            else:
                hypotheses.append(
                    PointHypothesis(
                        None, "unknown", "fault", observations=("missing_second_serve",)
                    )
                )
    if close_call:
        if any(hypothesis.winner_side != live.winner_side for hypothesis in hypotheses):
            return held(
                attempt.hold_reason,
                hypotheses=tuple(hypotheses),
                margin=margin,
                error_m=error_m,
                final_id=final_id,
            )
        if live.winner_side is not None and possible_double:
            live = replace(
                live,
                terminal_cause="unknown",
                cause_detail=None,
                cause_hold_reason=attempt.hold_reason,
                terminal_event_id=None,
                deciding_contact_event_id=None,
                terminal_frame=None,
                terminal_time_s=None,
            )
            condition = "in_and_fault_agree_on_winner"
    elif (
        attempt.result == "fault"
        and bounce is not None
        and flight.next_shot is None
        and possible_double
        and all(state.number == limit for state in states)
    ):
        live = PointOutcome(
            "double_fault",
            server_side=side,
            winner_side=court_side(-side),
            terminal_frame=bounce.frame,
            terminal_time_s=bounce.center / track.fps,
            deciding_contact_event_id=final_id,
            terminal_event_id=bounce.source_event_id,
            evidence_event_ids=(final_id, bounce.source_event_id),
            confidence="high"
            if mode != "auto_events" and shot.status == bounce.status == "certain"
            else "low",
        )
    if live.winner_side is None or (
        attempt.result == "unknown"
        and not close_call
        and live.cause_detail != "serve_volleyed_before_bounce"
    ):
        return held(
            attempt.hold_reason
            if attempt.hold_reason == "service_box_side_unknown"
            else live.hold_reason or original.hold_reason,
            hypotheses=tuple(hypotheses),
            margin=margin if close_call else None,
            error_m=error_m if close_call else None,
            final_id=final_id,
        )
    observed_through_frame = None
    if live.terminal_cause == "unreturned" and live.terminal_event_id is not None:
        terminal = next(
            event
            for event in contacts
            if event.source_event_id == live.terminal_event_id
        )
        contacts_after_shot = _flight(
            contacts,
            next(
                i
                for i, event in enumerate(contacts)
                if event.source_event_id == live.deciding_contact_event_id
            ),
        ).bounces
        if contacts_after_shot and terminal == contacts_after_shot[0]:
            if condition == "service_and_terminal_observed":
                condition = "legal_landing_and_observed_clip_tail"
            observed_through_frame = len(track.valid) - 1
            live = replace(
                live, terminal_frame=None, terminal_time_s=None, terminal_event_id=None
            )
    return replace(
        live,
        server_side=side,
        serve_attempts=published_attempts(),
        evidence_event_ids=tuple(
            dict.fromkeys(
                (
                    *(record.source_event_id for record in attempts),
                    *(
                        record.outcome_event_id
                        for record in attempts
                        if record.outcome_event_id
                    ),
                    *live.evidence_event_ids,
                )
            )
        ),
        decision=PointDecision(
            final_id,
            tuple(hypotheses),
            tuple(restarts),
            margin if close_call else None,
            error_m if close_call else None,
            condition,
            observed_through_frame,
        ),
    )
