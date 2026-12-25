"""Samples whose unit is a point, serve attempt, return, game or rally."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from src.tennis_scene.analytics.metrics import MATCH_SEQUENCE_SOURCE, POINT_RULE_SOURCE
from src.tennis_scene.analytics.serve_analysis import Serve
from src.tennis_scene.analytics.serve_conditions import (
    SERVE_COURSE_SHARE,
    SERVE_MEAN_SPEED,
    SERVE_TYPE_SHARE,
)
from src.tennis_scene.analytics.statistics_attribution import Row, only_known
from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    NUMBER_DEPENDS_ON_RESULT,
    OUTCOME_DEPENDENT_CONFIRMATION,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint, Contact
from src.tennis_scene.analytics.statistics_outcome_gt import attempt_gt_ref
from src.tennis_scene.analytics.statistics_outcomes import SHOT_ERRORS
from src.tennis_scene.analytics.statistics_samples import (
    GT_ROUTES,
    NUMBERED_POINT_METRICS,
    Sample,
    Subject,
    common_number_basis,
    exclude_disputed_landing,
    excluded_unit,
    geometry_unresolved,
    resolved_unit,
    trace_geometry_numbering,
    unknown_unit,
    with_legal_serve_gt,
    with_outcome_gt,
)
from src.tennis_scene.analytics.statistics_scoring import (
    GAME_SERVER_PLAYER_UNRESOLVED,
    SERVER_PLAYER_UNKNOWN,
    Game,
    ScoreOpportunity,
    opening_server,
    single_server_player,
)
from src.tennis_scene.analytics.statistics_serves import (
    SECOND_SERVE_AFTER_FAULT,
    serve_number_evidence,
    serve_outcome_route,
)
from src.utils.tennis_scoring import Side, other_side, require_side

PLAYER_LOSS_METRICS = {
    "point.terminal_cause_count", "point.forced_error_count", "point.unforced_error_count",
}


def _point_base(point: CanonicalPoint) -> Sample | None:
    if point.reason == "score_not_point":
        return excluded_unit(point.id, point.reason)
    return unknown_unit(point.id, point.reason) if point.reason else None


def _point_team(point: CanonicalPoint, subject: Subject) -> Side | None:
    if subject.kind == "team":
        return require_side(subject.id, "statistics team")
    return point.pairs.get(subject.id)


def point_role(metric_id: str) -> str | None:
    if metric_id.startswith("serve.") or metric_id == "score.break_point_saved_rate":
        return "serve"
    if (
        metric_id.startswith("return.")
        or metric_id == "score.break_point_conversion_rate"
    ):
        return "return"
    return None


def _point_role_team(point: CanonicalPoint, role: str) -> Side | None:
    if point.server is None:
        return None
    return point.server if role == "serve" else other_side(point.server)


def _point_opportunity(
    point: CanonicalPoint,
    side: Side | None,
    metric_id: str,
    score: ScoreOpportunity | None,
    *, player: str | None = None,
) -> Sample:
    assert point.id is not None
    if score is None:
        return unknown_unit(point.id, "game_boundaries_or_score_unavailable")
    if "break_point" in metric_id:
        if not score.regular_game:
            return excluded_unit(point.id, "final_game_or_tiebreak")
        if point.server is None:
            return unknown_unit(point.id, "server_unknown")
        eligible = score.break_point is not None
    else:
        opportunities = (
            score.game_point
            if metric_id == "score.game_point_conversion_rate"
            else score.match_point
        )
        eligible = side in opportunities
    if not eligible:
        return excluded_unit(point.id, "not_a_played_opportunity")
    if player is not None:
        identified, hold = point.server_identity
        if identified is None:
            return unknown_unit(point.id, hold or SERVER_PLAYER_UNKNOWN)
        if identified != player:
            return excluded_unit(point.id, "other_player")
    if point.winner is None:
        return unknown_unit(point.id, "winner_unknown")
    return resolved_unit(
        point.id,
        point.winner == side,
        points=score.point_ids,
    )


def _first_serve_reference(
    metric_id: str, point: CanonicalPoint, side: Side, attempts: tuple[Row, ...],
) -> Sample | None:
    calls = [
        (attempt["id"], shot)
        for shot in point.shots if shot.role == "serve"
        and (shot.reference_line_call is not None or shot.reference_line_hold is not None)
        and shot.eligibility_reason is None and len(shot.attempts) == 1
        for attempt in shot.attempts
    ]
    if not calls:
        return None
    numbered = [
        (attempt, basis)
        for attempt in attempts if attempt["serve_number"] == 1 and attempt["result"] != "let"
        for basis, hold in (serve_number_evidence(attempt),) if hold is None
    ]
    if len(numbered) != 1:
        return None
    attempt, basis = numbered[0]
    linked = [shot for attempt_id, shot in calls if attempt_id == attempt["id"]]
    if len(linked) != 1:
        return None
    shot = linked[0]
    existing = serve_outcome_route(attempt) if attempt["result"] in ("in", "fault") else None
    assert point.id is not None
    call = shot.reference_line_call if shot.reference_line_hold is None else None
    if call is None:
        if existing is not None or shot.reference_line_hold is None:
            return None
        sample = geometry_unresolved(point.id, shot.reference_line_hold).with_estimates(
            *shot.geometry_inputs.get("line", ()),
        )
        return trace_geometry_numbering(replace(
            sample, number_basis=basis,
            attempts=(attempt["id"], *(row["id"] for row in shot.reference_second_serves)),
        ), numbered)
    route = CONFIRMATION_POLICIES[metric_id].choose((existing, ConfirmationRoute.GEOMETRY_LINE_CALL))
    if route != ConfirmationRoute.GEOMETRY_LINE_CALL:
        return None
    if metric_id == "serve.first_in_rate":
        sample = resolved_unit(point.id, call.result == "in")
    elif call.result != "in":
        sample = excluded_unit(point.id, "other_serve_number")
    elif point.winner is None:
        return unknown_unit(point.id, "winner_unknown")
    else:
        sample = resolved_unit(point.id, point.winner == side)
    return trace_geometry_numbering(replace(
        sample, route=route, number_basis=basis, attempts=(attempt["id"],), geometry_line_call=call,
    ).with_estimates(*shot.geometry_inputs.get("line", ())), numbered)


def _numbered_point(
    metric_id: str, point: CanonicalPoint, side: Side, *, reference_below_high: bool,
    practical: bool = False,
) -> Sample:
    event_id = point.id
    assert event_id is not None
    second = metric_id == "serve.second_point_win_rate"
    route = None
    attempts = point.attempts
    if not practical and not second and (reference := _first_serve_reference(
        metric_id, point, side, attempts,
    )) is not None:
        return reference
    evidence: list[tuple[Row, str, str | None, bool | None]] = []
    for attempt in attempts:
        number, result = attempt["serve_number"], attempt["result"]
        if number == 1 and result != "let":
            eligible = (result == "fault") if second else (result == "in")
            value = eligible if result in ("in", "fault") else None
        elif second and number == 2:
            value = True
        else:
            continue
        basis, hold = serve_number_evidence(attempt)
        if practical and hold == NUMBER_DEPENDS_ON_RESULT:
            hold = None
        evidence.append((attempt, basis, hold, value))
    accepted = [
        (attempt, basis, value)
        for attempt, basis, hold, value in evidence
        if hold is None and value is not None
    ]
    # A result-dependent first fault cannot clear a disputed second serve.
    if second and (number_hold := only_known(attempt.get("number_hold") for attempt in attempts)):
        basis = common_number_basis(serve_number_evidence(attempt)[0] for attempt in attempts)
        support = tuple(attempt["id"] for attempt in attempts)
        sample = unknown_unit(event_id, number_hold)
    elif accepted:
        if second and any(attempt["serve_number"] == 2 for attempt, _, _ in accepted):
            # A numbered second serve is the direct evidence for the opportunity.
            # Preserve a conflict if an independent first serve was called in.
            accepted = [
                (attempt, basis, value)
                for attempt, basis, value in accepted
                if attempt["serve_number"] == 2 or value is False
            ]
        basis = common_number_basis(basis for _, basis, _ in accepted)
        support = tuple(attempt["id"] for attempt, _, _ in accepted)
        value = only_known(value for _, _, value in accepted)
        route = (
            ConfirmationRoute.SECOND_OPPORTUNITY
            if second
            and any(
                attempt["serve_number"] == 2
                and (numbering == SECOND_SERVE_AFTER_FAULT or
                     attempt["source_kind"] not in (POINT_RULE_SOURCE, MATCH_SEQUENCE_SOURCE))
                for attempt, numbering, _ in accepted
            )
            else CONFIRMATION_POLICIES[metric_id].choose(
                serve_outcome_route(attempt) for attempt, _, _ in accepted
            )
        )
        if value is None:
            sample = unknown_unit(event_id, "conflicting_numbered_serve_evidence")
        elif metric_id == "serve.first_in_rate":
            sample = resolved_unit(event_id, value)
        elif not value:
            sample = excluded_unit(event_id, "other_serve_number")
        elif point.winner is None:
            sample = unknown_unit(event_id, "winner_unknown")
        else:
            sample = resolved_unit(event_id, point.winner == side)
            if point.inferred:
                route = ConfirmationRoute.RULE_WINNER
    elif evidence:
        basis = common_number_basis(basis for _, basis, _, _ in evidence)
        support = tuple(attempt["id"] for attempt, _, _, _ in evidence)
        holds = {hold or "serve_result_unknown" for _, _, hold, _ in evidence}
        if holds == {NUMBER_DEPENDS_ON_RESULT}:
            sample = excluded_unit(event_id, NUMBER_DEPENDS_ON_RESULT)
            route = ConfirmationRoute.OWN_FAULT_NUMBERING
        else:
            sample = unknown_unit(
                event_id, only_known(holds) or "serve_number_or_result_unknown"
            )
    else:
        basis = common_number_basis(serve_number_evidence(attempt)[0] for attempt in attempts)
        support = tuple(attempt["id"] for attempt in attempts)
        sample = unknown_unit(
            event_id,
            "first_serve_result_unknown"
            if not second
            else "serve_number_or_result_unknown",
        )
    sample = replace(sample, number_basis=basis, attempts=support, route=route)
    if any(view.reviewed_play is not None for view in point.local):
        sample = sample.with_estimates(*(
            item for shot in point.shots for view in shot.views
            if view.attempt is not None and view.attempt["id"] in support
            for item in (*view.number_estimates, *view.immediate_estimates)
        ))
    refs = tuple(
        ref for attempt in attempts
        if (not reference_below_high or attempt["id"] in support)
        and (ref := attempt_gt_ref(attempt)) is not None
    )
    # An admitted GT attempt can supply the number on the fixed opportunity route.
    trace_opportunity = reference_below_high and route == ConfirmationRoute.SECOND_OPPORTUNITY and bool(refs)
    return with_outcome_gt(sample, refs, used=True if trace_opportunity else None)


def _gt_hold(point: CanonicalPoint) -> str | None:
    """The reason a run's GT policy held this point's label, if it did."""
    hold: str | None = only_known(view.outcome_gt_hold for view in point.local)
    return hold


def _loss_player(point: CanonicalPoint, winner: Side) -> str | None:
    cause = only_known(view.cause for view in point.local)
    if cause == "double_fault" and point.server == other_side(winner):
        server: str | None
        server, _ = point.server_identity
        return server
    terminal_ids = {view.terminal_shot_id for view in point.local}
    terminal = [
        shot for shot in point.shots
        if any(view.id in terminal_ids for view in shot.views)
    ]
    if len(terminal) != 1 or terminal[0].identity_conflict:
        return None
    [shot] = terminal
    if cause in SHOT_ERRORS and shot.team == other_side(winner):
        player: str | None = shot.player
        return player
    if cause == "unreturned" and shot.role == "serve" and point.server == winner:
        receiver: str | None = only_known(view.receiver_player for view in point.local)
        return receiver
    return None


def last_contact(point: CanonicalPoint) -> Contact | None:
    return next((
        shot for shot in reversed(point.shots)
        if shot.exclusion is None and shot.eligibility_reason is None
    ), None)


def _unreturned_doubles_rally(point: CanonicalPoint) -> Sample | None:
    """A winning return or rally shot does not identify either opponent as the loser."""
    if len(point.local) != 1:
        return None
    [local] = point.local
    review = local.reviewed_play
    if review is None or not review.doubles or local.cause != "unreturned" or review.serve_ace:
        return None
    last = last_contact(point)
    if (
        last is None or last.role not in ("return", "rally") or last.team != point.winner
        or last.id != point.unreturned_shot_id or review.deciding_id not in (None, last.id)
    ):
        return None
    sample = excluded_unit(local.id, "unreturned_doubles_rally").with_estimates(
        *last.estimates, *last.role_estimates, *last.attribution_inputs("team"),
        *local.play_inputs.get("unreturned", ()), *local.play_inputs.get("terminal_cause", ()),
        EstimatedInput("points", local.id, "individual_loss_applicable", "loss_player_unresolved",
                       "exclude_unreturned_doubles_rally", False),
    )
    return with_outcome_gt(sample, point.outcome_gt, used=point.terminal_from_gt)


def _estimated_loss_player(
    point: CanonicalPoint, winner: Side,
) -> tuple[str | None, tuple[EstimatedInput, ...]]:
    """Never charge the winner or search back past the actual final hitter."""
    last = last_contact(point)
    if last is None or last.team != other_side(winner) or last.player is None:
        return None, ()
    failure_inputs: tuple[EstimatedInput, ...] = ()
    if point.selected is not None:
        rule = "last_contact_hitter"
    else:
        cause = only_known(view.cause for view in point.local)
        if not any(
            view.reviewed_play is not None and view.reviewed_play.deciding_id in (None, last.id)
            for view in point.local
        ):
            return None, ()
        if cause == "other":
            # Other endings include partner infractions. Require a failed shot.
            if last.immediate != "other":
                return None, ()
            failure_inputs = last.immediate_estimates
        elif cause not in SHOT_ERRORS:
            return None, ()
        rule = "last_losing_side_contact_hitter"
    return last.player, (
        *last.estimates, *last.attribution_inputs("team"), *last.attribution_inputs("player"), *failure_inputs,
        *(item for view in point.local for item in view.play_inputs.get("terminal_cause", ())),
        EstimatedInput("ball_events", last.id, "loss_player", "loss_player_unresolved", rule, last.player),
    )


def point_identity(sample: Sample, subject: Subject, point: CanonicalPoint, metric_id: str) -> Sample:
    if point.reason or sample.reason == "error_assessment_undetermined":
        return sample
    if subject.kind == "pair":
        sample = sample.with_estimates(*point.identity_inputs("pair_estimates"))
        if metric_id != "point.played_count":
            sample = sample.with_estimates(*point.identity_inputs("team_estimates"))
    elif subject.kind == "player":
        role = point_role(metric_id)
        if role and sample.reason != "server_unknown" and (
            not metric_id.startswith("score.") or sample.reason in (None, "other_player")
        ):
            field = "server_estimates" if role == "serve" else "receiver_estimates"
            sample = sample.with_estimates(*point.identity_inputs(field))
        if metric_id in PLAYER_LOSS_METRICS and point.winner is not None:
            cause = only_known(view.cause for view in point.local)
            if cause == "double_fault":
                return sample.with_estimates(*point.identity_inputs("server_estimates"))
            terminal = {local.terminal_shot_id for local in point.local}
            for shot in point.shots:
                if not any(view.id in terminal for view in shot.views):
                    continue
                if cause == "unreturned" and shot.role == "serve":
                    return sample.with_estimates(*point.identity_inputs("receiver_estimates"))
                if cause in SHOT_ERRORS:
                    return sample.with_estimates(*shot.attribution_inputs("team"), *shot.attribution_inputs("player"))
    return sample


def point_sample(
    metric_id: str,
    subject: Subject,
    point: CanonicalPoint,
    filters: dict[str, Any],
    opportunities: dict[int, ScoreOpportunity],
    *,
    reference_below_high: bool,
    practical: bool = False,
    best_estimate: bool = False,
) -> Sample:
    if (
        best_estimate and metric_id in ("point.forced_error_count", "point.unforced_error_count")
        and only_known(view.assessment for view in point.local) is None
    ):
        return excluded_unit(point.id, "error_assessment_undetermined")
    if (hold := _point_base(point)) is not None:
        return hold
    event_id = point.id
    assert event_id is not None
    if subject.kind == "player" and metric_id == "score.break_point_saved_rate":
        return _point_opportunity(
            point, point.server, metric_id, opportunities.get(event_id), player=subject.id,
        )
    role = point_role(metric_id)
    side = _point_team(point, subject)
    if subject.kind == "pair" and subject.id not in point.pairs:
        return unknown_unit(event_id, "pair_participation_unknown")
    pairs = point.pair_evidence(subject.id) if subject.kind == "pair" else ()
    inferred = point.inferred
    if metric_id == "point.played_count":
        return resolved_unit(
            event_id,
            True,
            pairs=pairs,
            route=ConfirmationRoute.RULE_SEGMENT if inferred else None,
        )

    if role is not None:
        role_team = _point_role_team(point, role)
        if role_team is None:
            return unknown_unit(event_id, "server_unknown")
        if subject.kind == "player":
            player, player_hold = point.server_identity if role == "serve" else (
                only_known(view.receiver_player for view in point.local), "designated_receiver_unknown",
            )
            if player is None:
                return unknown_unit(event_id, player_hold or SERVER_PLAYER_UNKNOWN)
            if player != subject.id:
                return excluded_unit(event_id, "other_player")
            side = role_team
        elif side is not None and side != role_team:
            return excluded_unit(event_id, "other_point_role")
    loss_inputs: tuple[EstimatedInput, ...] = ()
    if subject.kind == "player" and metric_id in PLAYER_LOSS_METRICS:
        if point.winner is None:
            return unknown_unit(event_id, "winner_unknown")
        player = _loss_player(point, point.winner)
        if player is None and best_estimate:
            if (outside := _unreturned_doubles_rally(point)) is not None:
                return outside
            player, loss_inputs = _estimated_loss_player(point, point.winner)
        if player is None:
            return unknown_unit(event_id, "loss_player_unresolved")
        if player != subject.id:
            return excluded_unit(event_id, "other_player").with_estimates(*loss_inputs)
        side = other_side(point.winner)
    if side is None:
        return unknown_unit(event_id, "scoring_team_unknown")
    if metric_id.startswith("score."):
        return replace(
            _point_opportunity(point, side, metric_id, opportunities.get(event_id)),
            pairs=pairs,
        )

    attempts = tuple(attempt["id"] for attempt in point.attempts)
    if metric_id in NUMBERED_POINT_METRICS:
        sample = _numbered_point(
            metric_id, point, side, reference_below_high=reference_below_high, practical=practical,
        )
        return replace(sample, pairs=pairs)
    if metric_id in (
        "serve.double_fault_count",
        "serve.double_fault_rate",
        "serve.ace_count",
        "serve.ace_rate",
    ):
        double_fault = "double_fault" in metric_id
        result = only_known(
            view.double_fault if double_fault else view.ace for view in point.local
        )
        if result is None:
            return unknown_unit(
                event_id,
                _gt_hold(point)
                or (
                    "double_fault_status_unknown"
                    if double_fault
                    else "ace_status_unknown"
                ),
            )
        underlying = [
            view.double_fault_route if double_fault else view.ace_route
            for view in point.local
        ]
        route = CONFIRMATION_POLICIES[metric_id].choose(underlying)
        return with_outcome_gt(
            resolved_unit(
                event_id,
                result,
                attempts=attempts,
                shots=point.return_evidence_ids,
                estimates=tuple(
                    item for view in point.local if not double_fault and view.ace == result
                    and (route is None or view.ace_route == route)
                    for item in view.ace_estimates
                ),
                pairs=pairs,
                route=route,
            ),
            (*point.outcome_gt, *point.serve_outcome_gt),
            used=any(item in GT_ROUTES for item in underlying),
        )
    if point.winner is None:
        if point.sequence is not None and metric_id in (
            "point.win_rate", "serve.point_win_rate", "return.point_win_rate",
        ):
            field = "winner_team" if subject.kind == "team" else "winner_pair"
            if point.sequence["facts"][field]["candidates"]:
                return Sample(
                    event_id, pairs=pairs, route=ConfirmationRoute.RULE_WINNER,
                    excluded=True, reason=OUTCOME_DEPENDENT_CONFIRMATION,
                )
        return unknown_unit(event_id, "winner_unknown")
    if metric_id in ("point.win_rate", "serve.point_win_rate", "return.point_win_rate"):
        server_views = point.local if subject.kind == "player" and role == "serve" else ()
        return resolved_unit(
            event_id,
            point.winner == side,
            attempts=attempts if subject.kind == "player" else (),
            pairs=tuple(sorted({*pairs, *(row_id for view in server_views for row_id in view.server_pair_assignment_ids)})),
            shots=tuple(sorted({view.server_contact_id for view in server_views if view.server_contact_id is not None})),
            route=ConfirmationRoute.RULE_WINNER if inferred else None,
        )
    if point.winner == side:
        return excluded_unit(event_id, "point_won")
    if metric_id == "point.terminal_cause_count":
        cause = only_known(view.cause for view in point.local)
        unknown_reason = only_known(view.cause_unknown_reason for view in point.local)
        return (
            unknown_unit(event_id, unknown_reason or "terminal_cause_unknown")
            if cause is None
            else with_outcome_gt(
                resolved_unit(
                    event_id,
                    cause == filters["terminal_cause"],
                    pairs=pairs,
                    route=CONFIRMATION_POLICIES[metric_id].choose(
                        view.cause_route for view in point.local if view.cause == cause
                    ),
                    shots=tuple(
                        sorted(
                            {
                                key
                                for view in point.local
                                for key in view.terminal_event_ids
                                if view.cause == cause
                            }
                        )
                    ),
                    attempts=tuple(
                        sorted(
                            {
                                key
                                for view in point.local
                                for key in view.terminal_attempt_ids
                                if view.cause == cause
                            }
                        )
                    ),
                ),
                point.outcome_gt,
            )
        ).with_estimates(*loss_inputs)
    assessment = only_known(view.assessment for view in point.local)
    if assessment is None:
        return unknown_unit(event_id, "error_assessment_undetermined").with_estimates(*loss_inputs)
    expected = "forced" if metric_id == "point.forced_error_count" else "unforced"
    return resolved_unit(
        event_id, assessment == expected, pairs=pairs, estimates=loss_inputs,
        shots=tuple(sorted({key for view in point.local for key in view.terminal_event_ids}))
        if subject.kind == "player" else (),
        attempts=tuple(sorted({key for view in point.local for key in view.terminal_attempt_ids}))
        if subject.kind == "player" else (),
    )


def serve_analysis_sample(
    metric_id: str, subject: Subject, serve: Serve, bins: dict[str, str],
    *, practical: bool = False,
) -> Sample:
    attempt_id = serve.attempt_id
    if serve.result.value == "let":
        return excluded_unit(attempt_id, "service_let")
    score = serve.score
    inputs = [score.estimates["server_team"]] if "server_team" in score.estimates else []
    if subject.kind == "team" and score.server is not None and score.server != subject.id:
        return excluded_unit(attempt_id, "other_service_team").with_estimates(*inputs)
    if serve.shot is not None:
        inputs.extend(
            EstimatedInput("ball_events", view.id, "serve_contact", "serve_contact_uncertain",
                           "count_probable_serve", {"kind": "shot", "subtype": view.event["subtype"]})
            for view in serve.shot.views if view.event.get("estimated_from_status") == "probable"
        )
        if serve.contact_side is not None:
            inputs.extend(serve.shot.geometry_inputs.get("contact_x_side", ()))
    if serve.side.value is not None:
        if "score_before" in score.estimates:
            inputs.append(score.estimates["score_before"])
        if serve.side.value != bins["serve_side"]:
            return excluded_unit(attempt_id, "outside_serve_condition").with_estimates(*inputs)
    if serve.point_outcome.value is not None:
        if "winner_team" in score.estimates:
            inputs.append(score.estimates["winner_team"])
        if serve.point_outcome.value != bins["point_outcome"]:
            return excluded_unit(attempt_id, "outside_serve_condition").with_estimates(*inputs)
    if serve.shot is not None:
        inputs.extend(serve.shot.immediate_estimates)
        if metric_id == SERVE_COURSE_SHARE:
            inputs.extend(item for view in serve.shot.views for item in view.bounce_estimates)
    if subject.kind == "player":
        if serve.point is not None:
            inputs.extend(serve.point.identity_inputs("server_estimates"))
        if serve.shot is not None:
            inputs.extend(serve.shot.attribution_inputs("player"))
            if score.server is not None:
                inputs.extend(serve.shot.attribution_inputs("team"))
    return _serve_condition(metric_id, subject, serve, bins, practical=practical).with_estimates(*inputs)


def _serve_condition(
    metric_id: str, subject: Subject, serve: Serve, bins: dict[str, str],
    *, practical: bool,
) -> Sample:
    attempt_id = serve.attempt_id
    player_hold = None
    if subject.kind == "player":
        player = serve.player
        if player.value is not None and player.value != subject.id:
            return excluded_unit(attempt_id, "other_player")
        player_hold = player.missing_reason
        if player_hold not in (None, "server_player_unknown"):
            return unknown_unit(attempt_id, player_hold)
    practical_course = practical and metric_id == SERVE_COURSE_SHARE
    course = serve.practical_course if practical_course else serve.course
    if metric_id == SERVE_COURSE_SHARE and serve.shot is not None:
        if serve.shot.disputed_landing:
            return exclude_disputed_landing(attempt_id, serve.shot)
        landing = serve.shot.geometry_inputs.get("landing", ())
        for item in landing:
            if item.reason == "net_stopped" or (
                item.reason == "no_active_ball" and not any(v.adopted_bounce_xy is not None for v in serve.shot.views)
            ):
                return excluded_unit(attempt_id, item.reason).with_estimates(*landing)
    result_hold = course.missing_reason if practical_course else serve.result.missing_reason
    if hold := result_hold or serve.side.missing_reason or serve.point_outcome.missing_reason or player_hold:
        return unknown_unit(attempt_id, hold)
    point, shot = serve.point, serve.shot
    assert attempt_id is not None and point is not None and point.id is not None and shot is not None
    evidence = {
        "points": (point.id,),
        "shots": serve.event_ids,
        "geometry_ids": shot.geometry_ids,
        "sequence_points": point.sequence_point_ids,
    }
    if metric_id == SERVE_MEAN_SPEED:
        if serve.speed_kmh.value is None:
            assert serve.speed_kmh.missing_reason is not None
            return unknown_unit(attempt_id, serve.speed_kmh.missing_reason)
        sources = (*serve.practical_result_sources, *serve.practical_speed_sources) if practical else ()
        return resolved_unit(attempt_id, True, measurement=serve.speed_kmh.value, practical_sources=sources,
                       **evidence).with_estimates(*shot.geometry_inputs.get("outgoing_speed_mps", ()))
    axis = "serve_type" if metric_id == SERVE_TYPE_SHARE else "serve_course"
    fact = serve.serve_type if metric_id == SERVE_TYPE_SHARE else course
    landing_inputs = shot.geometry_inputs.get("landing", ()) if metric_id == SERVE_COURSE_SHARE else ()
    if fact.value is None:
        assert fact.missing_reason is not None
        return unknown_unit(attempt_id, fact.missing_reason).with_estimates(*landing_inputs)
    return resolved_unit(
        attempt_id, fact.value == bins[axis], **evidence,
        practical_sources=(
            (*serve.practical_result_sources, *serve.practical_course_sources) if practical_course
            else serve.practical_result_sources if practical else ()
        ),
    ).with_estimates(*fact.estimates, *landing_inputs)


def return_sample(subject: Subject, point: CanonicalPoint) -> Sample:
    attempt_id = point.serve_attempt_id
    if point.reason == "score_not_point":
        return excluded_unit(attempt_id, point.reason)
    if point.reason:
        return unknown_unit(attempt_id, point.reason)
    receiver = _point_role_team(point, "return")
    if receiver is None:
        return unknown_unit(attempt_id, "server_unknown")
    if subject.kind == "player":
        player = only_known(view.receiver_player for view in point.local)
        if player is not None and player != subject.id:
            return excluded_unit(attempt_id, "other_player")
    else:
        side = _point_team(point, subject)
        if side is not None and side != receiver:
            return excluded_unit(attempt_id, "other_point_role")
    if only_known(view.double_fault for view in point.local) is True:
        return excluded_unit(attempt_id, "double_fault")
    if attempt_id is None:
        return unknown_unit(None, "legal_serve_unknown")
    if subject.kind == "player" and player is None:
        return unknown_unit(attempt_id, "designated_receiver_unknown")
    if subject.kind != "player" and side is None:
        return unknown_unit(attempt_id, "scoring_team_unknown")
    result = only_known(view.return_in_play for view in point.local)
    if result is None:
        return unknown_unit(attempt_id, "return_result_unknown")
    assert point.id is not None
    sample = with_outcome_gt(
        resolved_unit(
            attempt_id,
            result,
            points=(point.id,),
            shots=point.return_evidence_ids,
            attempts=point.serve_attempt_ids,
            estimates=tuple(
                item for shot in point.shots if any(view.id in point.return_evidence_ids for view in shot.views)
                for item in (*shot.role_estimates, *shot.immediate_estimates)
            ),
            pairs=point.pair_evidence(subject.id) if subject.kind == "pair" else (),
            route=CONFIRMATION_POLICIES["return.in_play_rate"].choose(
                view.return_route for view in point.local
            ),
        ),
        (*point.outcome_gt, *point.serve_outcome_gt),
    )
    refs = tuple(
        ref
        for shot in point.shots
        if any(view.id in point.return_evidence_ids for view in shot.views)
        for ref in shot.role_gt
    )
    return with_outcome_gt(sample, (*sample.outcome_gt, *refs), used=True) if refs else sample


def game_sample(
    metric_id: str, subject: Subject, game: Game, points: dict[int, CanonicalPoint], *, best_estimate: bool = False,
) -> Sample:
    event_id = game.id
    if not game.regular:
        return excluded_unit(event_id, "final_game_or_tiebreak")
    if game.reason is not None:
        return unknown_unit(event_id, game.reason)
    if game.server is None or game.winner is None or event_id is None:
        return unknown_unit(event_id, "game_server_or_winner_unknown")
    estimates: tuple[EstimatedInput, ...] = ()
    if subject.kind == "player":
        identified = single_server_player(points[point_id].server_identity[0] for point_id in game.point_ids)
        if identified is None and best_estimate:
            identified, estimates = opening_server(points[game.point_ids[0]])
        else:
            estimates = tuple(
                item for key in game.point_ids for item in points[key].identity_inputs("server_estimates")
            )
        if identified is None:
            return unknown_unit(event_id, GAME_SERVER_PLAYER_UNRESOLVED)
        if identified != subject.id:
            return excluded_unit(event_id, "other_player").with_estimates(*estimates)
        side = game.server
    else:
        if subject.kind == "pair":
            estimates = tuple(
                item for key in game.point_ids for item in points[key].pair_team_inputs
            )
        sides = [_point_team(points[point_id], subject) for point_id in game.point_ids]
        side = only_known(sides)
        if side is None or None in sides:
            return unknown_unit(event_id, "game_subject_unknown")
        eligible = game.server if metric_id == "game.service_win_rate" else other_side(game.server)
        if eligible != side:
            return excluded_unit(event_id, "other_game_role").with_estimates(*estimates)
    return resolved_unit(
        event_id,
        game.winner == side,
        points=game.point_ids,
        estimates=estimates,
    )


def rally_sample(metric_id: str, point: CanonicalPoint) -> Sample:
    if (hold := _point_base(point)) is not None:
        return hold
    values = (
        point.rally_contact_ids
        if metric_id == "rally.contact_count"
        else point.rally_completed_ids
    )
    if values is None:
        return unknown_unit(point.id, "rally_boundaries_or_contacts_unknown")
    refs = [*point.outcome_gt] if point.terminal_from_gt else []
    refs.extend(
        ref
        for shot in point.shots
        if shot.id in (point.rally_contact_ids or ())
        for ref in (*shot.context_gt, *shot.role_gt)
    )
    coverage = min((view.rally_estimates for view in point.local if view.rally_contact_ids is not None),
                   key=len, default=())
    sample = Sample(point.id, values).with_estimates(*coverage, *(
        item for shot in point.shots if shot.id in (point.rally_contact_ids or ())
        for item in (*shot.estimates, *shot.role_estimates)
    ))
    return with_legal_serve_gt(sample, refs, (view.rally_start_gt for view in point.local))
