"""Samples whose unit is a shot, or a point selected by a shot."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from math import isfinite
from typing import Any

from src.tennis_scene.analytics.facts.contracts import FactKind
from src.tennis_scene.analytics.facts.metric_evidence import PracticalSource
from src.tennis_scene.analytics.facts.statistics_reading import (
    StatisticsReading,
    practical_sources,
)
from src.tennis_scene.analytics.geometry import DEPTH_BINS, LANES
from src.tennis_scene.analytics.metrics import MetricDefinition
from src.tennis_scene.analytics.serve_conditions import (
    SERVE_METRIC_AXES,
    serve_metric_bins,
)
from src.tennis_scene.analytics.shot_analysis import (
    ANALYSIS_STROKES,
    SHOT_ANALYSIS_METRICS,
    SHOT_MEASUREMENT_UNITS,
    SHOT_MISS_RESULTS,
    shot_conditions,
)
from src.tennis_scene.analytics.shot_outcomes import (
    GEOMETRY_OUTCOME_CONFLICT,
    practical_contact_sources,
    practical_landing,
    practical_shot_outcome,
    practical_zone,
    shot_analysis_outcome,
)
from src.tennis_scene.analytics.statistics_attribution import Row, only_known
from src.tennis_scene.analytics.statistics_confirmation import (
    CONFIRMATION_POLICIES,
    NUMBER_DEPENDS_ON_RESULT,
    OUTCOME_DEPENDENT_CONFIRMATION,
    ConfirmationPolicy,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_estimates import EstimatedInput
from src.tennis_scene.analytics.statistics_inputs import CanonicalPoint, Contact
from src.tennis_scene.analytics.statistics_line_calls import (
    GEOMETRY_FIRST_SERVE_CONFLICT,
    OVERLAPPING_LINE_CONFLICT,
    GeometryLineCall,
)
from src.tennis_scene.analytics.statistics_outcome_gt import GtRef
from src.tennis_scene.analytics.statistics_outcomes import (
    OUT_CAUSES,
    SHOT_ERRORS,
    SHOT_FAILURES,
)
from src.tennis_scene.analytics.statistics_point_samples import last_contact
from src.tennis_scene.analytics.statistics_samples import (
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
from src.tennis_scene.analytics.statistics_serves import (
    legal_serve_gt_ref,
    serve_number_evidence,
    serve_outcome_route,
)
from src.tennis_scene.ball_event_labels import (
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)
from src.utils.tennis_scoring import Side

SHOT_SUBTYPES = tuple(
    EVENT_SUBTYPES_V4[index] for index in EVENT_SUBTYPES_BY_KIND_V4[0]
)
SHOT_ROLES = ("serve", "return", "rally")
CAUSES = (*SHOT_ERRORS, "double_fault", "unreturned", "other")
_LANDING_CALL_METRICS = (
    "conditional.landing_out_rate",
    "conditional.landing_geometry_out_rate",
)
_ROLE_OPTIONAL_METRICS = {
    "conditional.point_win_rate",
    "conditional.landing_point_win_rate",
    *_LANDING_CALL_METRICS,
}


def _shot_bins(shot: Contact) -> dict[str, str]:
    bins = dict(shot.bins)
    if shot.role is not None:
        bins["shot_role"] = shot.role
    if shot.subtype is not None:
        bins["shot_subtype"] = shot.subtype
    return bins


def _missing_bin(shot: Contact, axis: str) -> str:
    if axis == "zone":
        reason: str | None = shot.zone.missing_reason
        assert reason is not None
        return reason
    if axis in ("shot_role", "shot_subtype"):
        return f"{axis}_unknown"
    reasons: dict[str, str] = shot.bin_reasons
    if axis in reasons:
        return reasons[axis]
    row = shot.landing_geometry if axis.startswith("landing_") else shot.geometry
    if row is None:
        return "geometry_missing"
    quality = row["quality_json"]
    if axis == "contact_height":
        if quality.get("contact_height_bin_ambiguous"):
            return "contact_height_boundary_spanned"
        return "contact_height_bin_unassigned"
    return (
        quality.get("landing_bin_evidence", {}).get(axis, {}).get("held_reason")
        or f"{axis}_unassigned"
    )


def _shot_owner(shot: Contact, subject: Subject) -> tuple[str | None, Side | None]:
    if subject.kind == "team":
        team = shot.team
        return team, team
    field = "pair" if subject.kind == "pair" else "player"
    actor = shot.player if subject.kind == "player" else only_known(
        view.attribution.pair for view in shot.views if view.excluded is None
    )
    # Team credit for a player's or pair's point requires consistent team
    # evidence among the copies in which that subject is attributed.
    actor_team = (
        only_known(
            view.attribution.team
            for view in shot.views
            if view.excluded is None and getattr(view.attribution, field) == actor
        )
        if actor is not None
        else None
    )
    return actor, actor_team


def _shot_population(
    shot: Contact, subject: Subject, metric_id: str, filters: dict[str, Any],
    *, reading: StatisticsReading | None = None,
) -> Sample | None:
    reading = reading if reading is not None and reading.practical else None
    analysis = metric_id in SHOT_ANALYSIS_METRICS
    exclusion = shot.analysis_exclusion if analysis else shot.exclusion
    if exclusion is not None:
        return excluded_unit(shot.id, exclusion)
    role = shot.role
    required_role = filters.get("shot_role")
    if metric_id == "shot.terminal_error_rate":
        required_role = "non_serve"
    if required_role == "non_serve" and role == "serve":
        return excluded_unit(shot.id, "serve_attempt")
    if required_role in SHOT_ROLES and role is not None and role != required_role:
        return excluded_unit(shot.id, "other_shot_role").with_estimates(*shot.estimates, *shot.role_estimates)
    actor, _ = _shot_owner(shot, subject)
    landing = shot.landing_geometry
    if metric_id.startswith("conditional.landing_") and landing is not None:
        if shot.disputed_landing:
            if actor is not None and actor != subject.id:
                return excluded_unit(shot.id, "other_shot_subject").with_estimates(*shot.attribution_inputs(subject.kind))
            return exclude_disputed_landing(shot.id, shot).with_estimates(*shot.attribution_inputs(subject.kind))
        source = landing["landing_source_kind"]
        if source is None:
            reason = landing["landing_missing_reason"]
            if reason in (
                "net_stopped",
                "no_active_ball",
                "intercepted_before_bounce",
                "self_court_bounce",
                "bounce_outside_point",
                "let_after_bounce",
                "service_let",
            ):
                exclusion_sample = excluded_unit(shot.id, reason)
                if actor is not None and actor != subject.id:
                    return exclusion_sample
                return exclusion_sample.with_estimates(*shot.geometry_inputs.get("landing", ()))
            if actor is not None and actor != subject.id:
                return excluded_unit(shot.id, "other_shot_subject").with_estimates(*shot.attribution_inputs(subject.kind))
            return unknown_unit(shot.id, reason or "landing_missing")
        if source != "observed" and not (
            source == "estimated" and (reading is not None or "landing" in shot.geometry_inputs)
        ):
            return excluded_unit(shot.id, "estimated_landing")
    bins = filters.get("bins", {})
    actual = (
        _ledger_landing_bins(shot, reading)
        if reading is not None and metric_id.startswith("conditional.landing_") else _shot_bins(shot)
    )
    if analysis:
        if "stroke" in bins and shot.stroke not in ANALYSIS_STROKES:
            reason = "volley_center" if shot.stroke == "volley_center" else "shot_subtype_unknown"
            return excluded_unit(shot.id, reason)
        if shot.stroke is not None:
            actual["stroke"] = shot.stroke
        zone = practical_zone(shot, reading)[0] if reading is not None else shot.zone.zone
        if zone is not None:
            actual["zone"] = zone
    if "shot_role" in bins and role is not None and role != bins["shot_role"]:
        return excluded_unit(shot.id, "other_bin").with_estimates(*shot.estimates, *shot.role_estimates)
    for axis, key in bins.items():
        if axis in actual and actual[axis] != key:
            sample = excluded_unit(shot.id, "other_bin")
            if actor is None or actor == subject.id:
                sample = sample.with_estimates(*shot.geometry_inputs.get(axis, ()))
            return sample
    if actor is not None and actor != subject.id:
        return excluded_unit(shot.id, "other_shot_subject").with_estimates(*shot.attribution_inputs(subject.kind))
    if reading is not None and not any(
        "estimated_from_status" in view.event or reading.value(FactKind.CONTACT_KIND, "ball_events", view.id) == "shot"
        for view in shot.views if view.excluded is None
    ):
        return unknown_unit(shot.id, "contact_not_admitted")
    detected_contact = shot.predicted and metric_id in ("shot.count", "shot.type_share")
    if not detected_contact and (reason := shot.eligibility_reason) is not None:
        return unknown_unit(shot.id, reason)
    if (
        role is None
        and metric_id not in _ROLE_OPTIONAL_METRICS
        and not detected_contact
        and not (analysis and shot.stroke is not None)
    ):
        return unknown_unit(shot.id, "shot_role_unknown")
    for axis in bins:
        if axis not in actual:
            return unknown_unit(shot.id, _missing_bin(shot, axis))
    if actor is None:
        reason = only_known(
            getattr(view.attribution, f"{subject.kind}_missing_reason")
            for view in shot.views
            if view.excluded is None
        )
        return unknown_unit(shot.id, reason or f"shot_{subject.kind}_unknown")
    return None


def _uses_role(metric_id: str, filters: dict[str, Any]) -> bool:
    return (
        metric_id not in _ROLE_OPTIONAL_METRICS
        or "shot_role" in filters
        or "shot_role" in filters.get("bins", {})
    )


def _shot_population_gt(
    shot: Contact, metric_id: str, filters: dict[str, Any]
) -> tuple[GtRef, ...]:
    return (*shot.context_gt, *(shot.role_gt if _uses_role(metric_id, filters) else ()))


def _shot_inputs(shot: Contact, metric_id: str, filters: Row) -> tuple[EstimatedInput, ...]:
    inputs: tuple[EstimatedInput, ...] = shot.estimates
    if shot.geometry_inputs:
        inputs = (*inputs, *(item for axis in filters.get("bins", {}) for item in shot.geometry_inputs.get(axis, ())))
        if metric_id.startswith("conditional.landing_"):
            inputs = (*inputs, *shot.geometry_inputs.get("landing", ()))
    if _uses_role(metric_id, filters) and not (
        metric_id in SHOT_ANALYSIS_METRICS and shot.stroke is not None and "shot_role" not in filters.get("bins", {})
    ):
        return (*inputs, *shot.role_estimates)
    return inputs


def shot_sample(
    metric_id: str, subject: Subject, shot: Contact, filters: dict[str, Any],
    *, reading: StatisticsReading | None = None,
) -> Sample:
    if (hold := _shot_population(shot, subject, metric_id, filters, reading=reading)) is not None:
        return hold if hold.excluded else hold.with_estimates(
            *_shot_inputs(shot, metric_id, filters), *shot.attribution_inputs(subject.kind),
        )
    attribution = shot.attribution_inputs(subject.kind)
    practical = reading is not None and reading.practical
    if metric_id == "shot.count":
        sample = resolved_unit(shot.id, True)
    elif metric_id == "shot.type_share":
        sample = (
            unknown_unit(shot.id, "shot_subtype_unknown")
            if shot.subtype is None
            else resolved_unit(shot.id, shot.subtype == filters["shot_subtype"])
        )
    elif metric_id in SHOT_MEASUREMENT_UNITS:
        sample = _shot_measurement(shot, metric_id, reading=reading if practical else None)
    elif metric_id in SHOT_MISS_RESULTS and practical:
        outcome = practical_shot_outcome(shot, reading)
        if outcome is None:
            return unknown_unit(shot.id, "shot_outcome_not_admitted").with_estimates(*attribution)
        requested = SHOT_MISS_RESULTS[metric_id]
        sample = resolved_unit(
            shot.id,
            outcome.result in SHOT_FAILURES if requested is None else outcome.result == requested,
            practical_sources=outcome.sources,
        )
    elif metric_id in SHOT_MISS_RESULTS:
        sample = with_outcome_gt(
            _shot_miss_sample(shot, metric_id, reading), shot.outcome_gt
        )
    else:
        attempts = tuple(row["id"] for row in shot.attempts)
        policy = CONFIRMATION_POLICIES[metric_id]
        refs = (
            shot.landing_outcome_gt
            if metric_id == "conditional.landing_out_rate" and shot.landing_outcome_gt is not None
            else shot.outcome_gt
        )
        sample = with_outcome_gt(
            _shot_result(metric_id, shot, filters, attempts, policy), refs
        )
        if practical:
            assert reading is not None
            sample = _ledger_shot_result(metric_id, shot, filters, sample, reading)
    sample = sample.with_estimates(*_shot_inputs(shot, metric_id, filters), *attribution)
    if sample.number_basis is not None:
        sample = sample.with_estimates(*(item for view in shot.views for item in view.number_estimates))
    if sample.route == ConfirmationRoute.REVIEWED_OUT_SUBTYPE:
        assert shot.reviewed_out is not None and shot.shot_analysis_line_call is not None
        sample = replace(sample, geometry_ids=shot.shot_analysis_line_call.shot_geometry_ids)
        sample = sample.with_estimates(
            shot.reviewed_out, *shot.immediate_estimates, *shot.geometry_inputs.get("line", ()),
        )
    # A conflict uses both inputs even though neither result enters the denominator.
    conflict = sample.reason == GEOMETRY_OUTCOME_CONFLICT
    if sample.geometry_line_call is not None or conflict or sample.reason in (
        OVERLAPPING_LINE_CONFLICT, GEOMETRY_FIRST_SERVE_CONFLICT,
    ):
        sample = sample.with_estimates(*shot.geometry_inputs.get("line", ()))
    if conflict or (sample.route is not None and sample.route in shot.immediate_routes):
        sample = sample.with_estimates(*shot.immediate_estimates)
    if metric_id in SHOT_ANALYSIS_METRICS and "zone" in filters["bins"] and (
        sample.numerator_ids is not None or sample.reason == OUTCOME_DEPENDENT_CONFIRMATION
    ):
        sample = replace(sample, geometry_ids=shot.geometry_ids)
    if practical and sample.numerator_ids is not None:
        assert reading is not None
        sources = (
            *_ledger_bin_sources(shot, filters, reading),
            *practical_contact_sources(shot, reading),
        )
        return replace(sample, practical_sources=(*sample.practical_sources, *sources))
    if refs := _shot_population_gt(shot, metric_id, filters):
        return with_outcome_gt(sample, (*sample.outcome_gt, *refs), used=True)
    return sample


_LANDING_AXES = {
    "landing_lane": FactKind.LANDING_LANE,
    "landing_depth": FactKind.LANDING_DEPTH,
    "landing_course": FactKind.LANDING_COURSE,
}


def _ledger_landing_bins(shot: Contact, reading: StatisticsReading) -> dict[str, str]:
    bins = {axis: key for axis, key in _shot_bins(shot).items() if axis not in _LANDING_AXES}
    for axis, kind in _LANDING_AXES.items():
        if axis in shot.bin_reasons:
            continue
        value = only_known(
            reading.value(kind, "shot_geometry_features", row_id) for row_id in shot.geometry_ids
        )
        if value is not None:
            bins[axis] = value
    return bins


def _ledger_bin_sources(
    shot: Contact, filters: dict[str, Any], reading: StatisticsReading,
) -> tuple[PracticalSource, ...]:
    bins = filters.get("bins", {})
    sources = set(practical_zone(shot, reading)[1]) if "zone" in bins else set()
    for axis, kind in _LANDING_AXES.items():
        if axis in bins:
            for row_id in shot.geometry_ids:
                admitted = reading.admission(kind, "shot_geometry_features", row_id)
                if admitted is not None:
                    sources.update(practical_sources(admitted))
    return tuple(sorted(sources))


def _ledger_shot_result(
    metric_id: str, shot: Contact, filters: dict[str, Any], sample: Sample,
    reading: StatisticsReading,
) -> Sample:
    if metric_id in _LANDING_CALL_METRICS:
        if (
            metric_id == "conditional.landing_out_rate"
            and shot.landing_call is not None
            and sample.numerator_ids is not None
            and sample.geometry_line_call is None
        ):
            return sample
        if (call := practical_landing(shot, reading)) is not None:
            requested = filters.get("landing_result")
            return resolved_unit(
                shot.id, call.result in OUT_CAUSES if requested is None else call.result == requested,
                practical_sources=call.sources,
            )
        return unknown_unit(shot.id, "landing_result_not_admitted")
    if metric_id in ("conditional.shot_error_rate", "shot.terminal_error_rate") and shot.role != "serve":
        if sample.route == ConfirmationRoute.ESTIMATED_SHOT_FAILURE:
            return sample
        # A tie-break between two out subtypes is specific to miss analysis.
        # Keep the prior admission requirements for these binary error rates.
        if (outcome := practical_shot_outcome(shot, reading, include_reviewed_subtype=False)) is not None:
            return resolved_unit(shot.id, outcome.result in SHOT_FAILURES, practical_sources=outcome.sources)
        return unknown_unit(shot.id, "shot_outcome_not_admitted")
    return sample


def _shot_measurement(
    shot: Contact, metric_id: str, *, reading: StatisticsReading | None = None,
) -> Sample:
    row = shot.geometry
    if row is None:
        return unknown_unit(shot.id, "shot_geometry_missing")
    quality = row["quality_json"]
    speed = metric_id == "shot.mean_speed"
    column = "outgoing_speed_mps" if speed else "contact_height_m"
    if reading is not None:
        kind = FactKind.OUTGOING_SPEED if speed else FactKind.CONTACT_HEIGHT
        admitted = reading.admission(kind, "shot_geometry_features", row["id"])
        if admitted is None:
            return unknown_unit(shot.id, f"{column}_not_admitted")
        measurement = float(admitted.value) * 3.6 if speed else float(admitted.value)
        return resolved_unit(shot.id, True, measurement=measurement, practical_sources=practical_sources(admitted))
    value = row.get(column)
    if value is None or not isfinite(value):
        reason = "outgoing_speed_missing" if speed else "contact_height_missing"
        return unknown_unit(shot.id, reason)
    source = (
        quality.get("speed_source_kind", {}).get("outgoing") if speed else
        quality.get("contact", {}).get("position_source_kind")
    )
    return resolved_unit(
        shot.id, True, measurement=value * 3.6 if speed else value,
        estimated_measurement=source != "observed", geometry_ids=(row["id"],),
    ).with_estimates(*shot.geometry_inputs.get(column, ()))


def _shot_miss_sample(
    shot: Contact, metric_id: str, reading: StatisticsReading | None = None,
) -> Sample:
    if reading is not None:
        record = reading.fact(FactKind.SHOT_OUTCOME, "ball_events", shot.id)
        if record is not None:
            metadata = record.metadata or {}
            route = ConfirmationRoute(metadata["confirmation_route"])
            admitted = reading.adopted.get(record.id)
            if admitted is not None:
                result = admitted.value
                requested = SHOT_MISS_RESULTS[metric_id]
                geometry = tuple(metadata["evidence_geometry_ids"])
                return resolved_unit(
                    shot.id, result in SHOT_FAILURES if requested is None else result == requested,
                    route=route, shots=shot.evidence_ids,
                    geometry_line_call=GeometryLineCall(
                        "in" if result == "legal" else result, geometry,
                    ) if geometry else None,
                )
            if record.hold_reason == OUTCOME_DEPENDENT_CONFIRMATION:
                return replace(
                    excluded_unit(shot.id, OUTCOME_DEPENDENT_CONFIRMATION),
                    route=route, shots=shot.evidence_ids,
                )
            return unknown_unit(shot.id, record.hold_reason or "immediate_result_unknown")
    outcome = shot_analysis_outcome(shot)
    if reading is not None and not (outcome.geometry_line_call and shot.geometry_inputs.get("line")):
        return geometry_unresolved(shot.id, outcome.hold_reason or "immediate_result_unknown")
    if outcome.result is None:
        assert outcome.hold_reason is not None
        return geometry_unresolved(shot.id, outcome.hold_reason)
    requested = SHOT_MISS_RESULTS[metric_id]
    return resolved_unit(
        shot.id,
        outcome.result in SHOT_FAILURES if requested is None else outcome.result == requested,
        route=outcome.source, shots=shot.evidence_ids,
        geometry_line_call=outcome.geometry_line_call,
    )


def _geometry_call_sample(shot: Contact, filters: dict[str, Any]) -> Sample:
    if not shot.geometry_line_call_allowed:
        return unknown_unit(shot.id, "geometry_line_call_source_not_selected")
    """S4's line call as a candidate. It is never a confirmed line call."""
    landing = shot.landing_geometry
    if landing is None:
        return unknown_unit(shot.id, "geometry_missing")
    call = landing["landing_result"]
    if call == "uncertain":
        return unknown_unit(shot.id, "geometry_line_call_uncertain")
    if call not in ("in", *OUT_CAUSES):
        return unknown_unit(shot.id, "geometry_line_call_unavailable")
    requested = filters.get("landing_result")
    return resolved_unit(
        shot.id, call in OUT_CAUSES if requested is None else call == requested
    ).with_estimates(*shot.geometry_inputs.get("geometry_line", ()))


def _shot_result(
    metric_id: str,
    shot: Contact,
    filters: dict[str, Any],
    attempts: tuple[int, ...],
    policy: ConfirmationPolicy,
) -> Sample:
    if metric_id == "conditional.landing_geometry_out_rate":
        return _geometry_call_sample(shot, filters)
    geometry = shot.reference_line_call if shot.reference_line_hold is None else None
    geometry_route = ConfirmationRoute.GEOMETRY_LINE_CALL if geometry is not None else None
    if metric_id == "conditional.landing_out_rate":
        requested = filters.get("landing_result")
        if shot.estimated_line is not None:
            call = shot.estimated_line
            return resolved_unit(
                shot.id, call.result != "in" if requested is None else call.result == requested,
                route=ConfirmationRoute.GEOMETRY_LINE_CALL, geometry_line_call=call,
                estimates=shot.line_estimates,
            )
        if geometry is not None and policy.choose((shot.landing_route, geometry_route)) == geometry_route:
            return resolved_unit(
                shot.id, geometry.result != "in" if requested is None else geometry.result == requested,
                route=geometry_route, geometry_line_call=geometry,
            )
        line = shot.landing_call
        if line not in ("in", *OUT_CAUSES):
            return unknown_unit(shot.id, shot.estimated_line_hold or shot.reference_line_hold or "landing_line_call_unknown")
        return resolved_unit(
            shot.id,
            line in OUT_CAUSES if requested is None else line == requested,
            route=shot.landing_route,
            shots=shot.evidence_ids,
            attempts=attempts,
        )
    immediate = shot.immediate
    if shot.role == "serve":
        decisions = [serve_number_evidence(attempt) for attempt in shot.attempts]
        if not decisions and any(view.number_estimates for view in shot.views):
            basis = common_number_basis(
                item.rule for view in shot.views for item in view.number_estimates if item.field == "serve_number"
            )
            if immediate in ("in", "fault"):
                return resolved_unit(
                    shot.id, immediate == "fault",
                    route=ConfirmationRoute.ESTIMATED_REPLY
                    if shot.disputed_landing else ConfirmationRoute.RULE_SERVE,
                    number_basis=basis,
                )
            return replace(unknown_unit(shot.id, "serve_result_unresolved"), number_basis=basis)
        basis = common_number_basis(basis for basis, _ in decisions)
        holds = {hold for _, hold in decisions if hold is not None}
        route = None
        if not decisions:
            sample = unknown_unit(shot.id, "serve_number_unknown")
        elif all(hold is not None for _, hold in decisions):
            hold_reason = only_known(holds) or "serve_number_or_result_unknown"
            sample = (
                excluded_unit(shot.id, hold_reason)
                if hold_reason == NUMBER_DEPENDS_ON_RESULT
                else unknown_unit(shot.id, hold_reason)
            )
            if hold_reason == NUMBER_DEPENDS_ON_RESULT:
                route = ConfirmationRoute.OWN_FAULT_NUMBERING
        else:
            numbered = tuple(
                (attempt, basis) for attempt, (basis, hold) in zip(shot.attempts, decisions, strict=True)
                if hold is None
            )
            routes = (
                tuple(serve_outcome_route(attempt) for attempt, _ in numbered)
                if immediate in ("in", "fault") else ()
            )
            if shot.disputed_landing:
                route = ConfirmationRoute.ESTIMATED_REPLY
            else:
                route = policy.choose((*routes, geometry_route if len(shot.attempts) == 1 else None))
            if geometry is not None and route == ConfirmationRoute.GEOMETRY_LINE_CALL:
                return trace_geometry_numbering(resolved_unit(
                    shot.id, geometry.result != "in", route=route, number_basis=basis,
                    attempts=tuple(attempt["id"] for attempt, _ in numbered), geometry_line_call=geometry,
                ), numbered)
            sample = (
                resolved_unit(shot.id, immediate == "fault") if immediate in ("in", "fault")
                else geometry_unresolved(shot.id, shot.reference_line_hold or "serve_result_unknown")
            )
            route = route or sample.route
        return replace(
            sample,
            number_basis=basis,
            attempts=attempts,
            shots=shot.evidence_ids,
            route=route,
        )
    if geometry is not None and len({
        view.immediate for view in shot.views if view.immediate is not None and view.excluded is None
    }) > 1:
        return unknown_unit(shot.id, "overlapping_shot_outcome_conflict")
    route = policy.choose((*shot.immediate_routes, geometry_route))
    if geometry is not None and route == ConfirmationRoute.GEOMETRY_LINE_CALL:
        return resolved_unit(
            shot.id, geometry.result != "in", route=route, geometry_line_call=geometry,
        )
    if immediate not in ("legal", *SHOT_FAILURES):
        return geometry_unresolved(shot.id, shot.reference_line_hold or "immediate_result_unknown")
    return resolved_unit(
        shot.id,
        immediate in SHOT_FAILURES,
        route=route,
        shots=shot.evidence_ids,
    )


def shot_point_sample(
    metric_id: str, subject: Subject, point: CanonicalPoint, filters: dict[str, Any],
    *, reading: StatisticsReading | None = None,
) -> Sample | None:
    if point.sequence_point_ids and point.id is None:
        assert point.reason is not None
        return unknown_unit(None, point.reason)
    conditional = metric_id.startswith("conditional.")
    if not point.shots:
        if not conditional or point.reason == "score_not_point":
            return None
        reason = point.contact_coverage_reason
        return unknown_unit(point.id, reason) if reason else _outside_condition(point, "no_qualifying_shot")
    eligible = []
    holds = []
    for shot in point.shots:
        hold = _shot_population(shot, subject, metric_id, filters, reading=reading)
        if hold is None:
            eligible.append(shot)
        else:
            holds.append(hold)
    decisions = tuple(item for hold in holds for item in hold.estimates)
    if not eligible:
        reasons = sorted(
            {sample.reason for sample in holds if sample.reason and not sample.excluded}
        )
        if reasons:
            if len(reasons) > 1 and point.selected is not None and (last := last_contact(point)) is not None:
                last_hold: Sample = holds[point.shots.index(last)]
                assert point.id is not None
                return replace(last_hold, id=point.id, shots=(last.id,)).with_estimates(
                    *_shot_inputs(last, metric_id, filters), *last.attribution_inputs(subject.kind),
                    EstimatedInput("points", point.id, "selected_shot_id", "multiple_unresolved_shots",
                                   "last_annotated_contact", last.id),
                )
            return unknown_unit(
                point.id,
                reasons[0] if len(reasons) == 1 else "multiple_unresolved_shots",
            ).with_estimates(*decisions, *(
                item for shot, hold in zip(point.shots, holds, strict=True)
                if not hold.excluded for item in _shot_inputs(shot, metric_id, filters)
            ))
        if conditional and (reason := point.contact_coverage_reason) is not None:
            return unknown_unit(point.id, reason).with_estimates(*decisions)
        excluded = sorted({sample.reason for sample in holds if sample.reason})
        reason = excluded[0] if len(excluded) == 1 else "no_qualifying_shot"
        excluded_sample = _outside_condition(point, reason) if conditional else excluded_unit(point.id, reason)
        return excluded_sample.with_estimates(*decisions)
    assert point.id is not None
    estimated = tuple(
        item for shot in eligible
        for item in (*_shot_inputs(shot, metric_id, filters), *shot.attribution_inputs(subject.kind))
    ) + decisions
    refs = tuple(
        ref for shot in eligible for ref in _shot_population_gt(shot, metric_id, filters)
    )
    if metric_id == "shot.unreturned_point_count":
        if only_known(view.double_fault for view in point.local) is True:
            return excluded_unit(point.id, "double_fault")
        if not point.unreturned or point.unreturned_shot_id is None:
            return unknown_unit(point.id, "unreturned_shot_unknown").with_estimates(*estimated)
        credit = next(
            shot for shot in point.shots if shot.id == point.unreturned_shot_id
        )
        actor, _ = _shot_owner(credit, subject)
        if actor is None or credit.eligibility_reason is not None:
            return unknown_unit(point.id, "unreturned_attribution_unknown").with_estimates(*estimated)
        estimated += credit.attribution_inputs(subject.kind)
        player_inputs = credit.attribution_inputs("player")
        pair_inputs: tuple[EstimatedInput, ...] = credit.attribution_inputs("pair") if subject.kind == "pair" else ()
        if player_inputs or pair_inputs:
            # A held player can require both a hitter and a track lookup.
            # With an observed player, only the borrowed pair supplied credit.
            source = player_inputs[0] if player_inputs else pair_inputs[-1]
            estimated += (EstimatedInput(
                "ball_events", credit.id, f"unreturned/{subject.kind}", "unreturned_attribution_unknown",
                source.rule, actor,
            ),)
        refs = (*refs, *_shot_population_gt(credit, metric_id, filters))
        if point.terminal_from_gt:
            refs = (*refs, *point.outcome_gt)
        return with_legal_serve_gt(
            resolved_unit(
                point.id,
                actor == subject.id,
                estimates=estimated,
                shots=tuple(sorted({credit.id, *(shot.id for shot in eligible)})),
            ),
            refs,
            (legal_serve_gt_ref(view.attempt) for view in credit.views if view.excluded is None and view.context_hold is None),
        )
    def side(shot: Contact) -> Side | None:
        if point.sequence is not None and subject.kind != "team":
            pair = only_known(
                view.attribution.pair for view in shot.views if view.excluded is None
            )
            return point.pairs.get(pair) if pair is not None else None
        return _shot_owner(shot, subject)[1]

    sides = {side(shot) for shot in eligible} - {None}
    if len(sides) != 1:
        reason = "winner_unknown" if point.winner is None else "shot_scoring_team_unknown"
        return unknown_unit(point.id, reason).with_estimates(*estimated)
    credited = next(iter(sides))
    for shot in eligible:
        team_inputs = shot.attribution_inputs("team")
        if point.sequence is not None and subject.kind != "team":
            team_inputs = (*shot.attribution_inputs("pair"), *point.pair_team_inputs)
        if team_inputs and side(shot) == credited:
            estimated += team_inputs
            if any(item.reason == "no_confirmed_scoring_anchor" for item in team_inputs):
                estimated += (EstimatedInput(
                    "ball_events", shot.id, "shot_scoring_team", "shot_scoring_team_unknown",
                    "first_serving_pair_is_a", credited,
                ),)
    if point.winner is None:
        if point.sequence is not None:
            return Sample(
                point.id, shots=tuple(shot.id for shot in eligible), estimates=estimated,
                route=ConfirmationRoute.RULE_WINNER,
                excluded=True, reason=OUTCOME_DEPENDENT_CONFIRMATION,
            )
        return unknown_unit(point.id, "winner_unknown").with_estimates(*estimated)
    sources = tuple(
        sorted({
            source for shot in eligible if side(shot) == credited
            for source in _ledger_bin_sources(shot, filters, reading)
        })
    ) if reading is not None and reading.practical else ()
    return with_outcome_gt(
        resolved_unit(
            point.id,
            point.winner == credited,
            estimates=estimated,
            shots=tuple(
                shot.id for shot in eligible if side(shot) == credited
            ),
            route=ConfirmationRoute.RULE_WINNER if point.inferred else None,
            practical_sources=sources,
        ),
        refs,
        used=bool(refs),
    )


def _outside_condition(point: CanonicalPoint, reason: str) -> Sample:
    # An independently covered view already proves absence in an overlapping clip.
    covered = [view for view in point.local if view.contact_coverage_reason is None]
    inputs = min((view.coverage_estimates for view in covered), key=len, default=())
    return excluded_unit(point.id, reason).with_estimates(*inputs, *point.path_estimates("bounds"))


def metric_filters(
    definition: MetricDefinition, contacts: tuple[Contact, ...]
) -> Iterable[dict[str, Any]]:
    metric_id = definition.metric_id
    if metric_id in SERVE_METRIC_AXES:
        yield from ({"bins": bins} for bins in serve_metric_bins(metric_id))
    elif metric_id in SHOT_ANALYSIS_METRICS:
        yield from ({"bins": bins} for bins in shot_conditions())
    elif metric_id == "point.terminal_cause_count":
        yield from ({"terminal_cause": cause} for cause in CAUSES)
    elif metric_id == "shot.type_share":
        yield from ({"shot_subtype": subtype} for subtype in SHOT_SUBTYPES)
    elif definition.bin_axes:
        bins: dict[str, set[str]] = defaultdict(set)
        bins.update(
            {
                "shot_role": set(SHOT_ROLES),
                "shot_subtype": set(SHOT_SUBTYPES),
                "landing_lane": set(LANES),
                "landing_depth": set(DEPTH_BINS),
            }
        )
        for shot in contacts:
            actual = _shot_bins(shot)
            if metric_id.startswith("conditional.landing_"):
                actual = shot.nominal_landing_bins | actual
                if shot.landing_geometry is not None:
                    for axis, key in shot.landing_geometry["bins_json"].items():
                        if axis in _LANDING_AXES:
                            bins[axis].add(key)
            for axis, key in actual.items():
                bins[axis].add(key)
            if shot.geometry:
                bins["contact_height"].update(
                    shot.geometry["quality_json"].get(
                        "contact_height_bin_candidates", ()
                    )
                )
        for axis in definition.bin_axes:
            for bin_id in sorted(bins.get(axis, ())):
                condition = {"bins": {axis: bin_id}}
                if metric_id == "conditional.shot_error_rate":
                    for role in (*SHOT_ROLES, "non_serve"):
                        yield {**condition, "shot_role": role}
                elif metric_id in _LANDING_CALL_METRICS:
                    yield condition
                    for result in OUT_CAUSES:
                        yield {**condition, "landing_result": result}
                else:
                    yield condition
    else:
        yield {}


SHOT_POINT_METRICS = {
    "conditional.point_win_rate",
    "conditional.landing_point_win_rate",
    "shot.unreturned_point_count",
}
