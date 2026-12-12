"""Fill open play facts from the ordered annotations in a selected point."""

from __future__ import annotations

from dataclasses import replace

from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    contact_estimates,
)
from src.tennis_scene.analytics.statistics_line_calls import geometry_line_evidence
from src.tennis_scene.analytics.statistics_outcomes import (
    SHOT_ERRORS,
    PointFacts,
    ShotFacts,
)


def _serve(shot: ShotFacts, ordinal: int, geometry: dict[int, Row]) -> ShotFacts:
    attempt = shot.attempt
    if (attempt is None or attempt["serve_number"] is None) and ordinal <= 2:
        number = EstimatedInput(
            "serve_attempts" if attempt is not None else "ball_events",
            attempt["id"] if attempt is not None else shot.id, "serve_number", "serve_number_unknown",
            "clip_serve_order", ordinal,
        )
        if attempt is not None:
            attempt = {**attempt, "serve_number": ordinal}
        shot = replace(shot, attempt=attempt, number_estimates=(number,))
    if shot.immediate is not None:
        return shot
    call, _ = geometry_line_evidence([shot], geometry)
    if call is None:
        return shot
    result = "in" if call.result == "in" else "fault"
    estimate = EstimatedInput(
        "serve_attempts" if attempt is not None else "ball_events",
        attempt["id"] if attempt is not None else shot.id, "result", "serve_result_unresolved",
        "service_box_geometry", result,
    )
    return replace(
        shot, attempt={**attempt, "result": result} if attempt is not None else None, immediate=result,
        immediate_route=ConfirmationRoute.RULE_SERVE, immediate_source="geometry",
        immediate_estimates=(estimate,),
    )


def _nonserve(
    shot: ShotFacts, previous: ShotFacts | None, following: ShotFacts | None, geometry: dict[int, Row],
) -> ShotFacts:
    if shot.role is None:
        role = "return" if previous is not None and previous.role == "serve" else "rally"
        support = contact_estimates(previous.event) if previous is not None else ()
        shot = replace(shot, role=role, role_estimates=(*support, EstimatedInput(
            "ball_events", shot.id, "role", "shot_role_unknown", "point_contact_order", role,
        )))
    if shot.immediate is not None:
        return shot
    if following is not None and following.role != "serve":
        result = "legal"
        rule = "next_annotated_contact"
        route = ConfirmationRoute.CONTINUED_PLAY
        support = contact_estimates(following.event)
        evidence: tuple[int, ...] = (following.id,)
    else:
        call, _ = geometry_line_evidence([shot], geometry)
        if call is None:
            return shot
        result = "legal" if call.result == "in" else call.result
        rule = "opponent_half_geometry"
        route = ConfirmationRoute.GEOMETRY_LINE_CALL
        support = ()
        evidence = ()
    return replace(
        shot, immediate=result, immediate_route=route, evidence_event_ids=evidence,
        immediate_source="geometry" if route == ConfirmationRoute.GEOMETRY_LINE_CALL else "derived_annotation_score",
        immediate_estimates=(*support, EstimatedInput(
            "ball_events", shot.id, "immediate_result", "immediate_result_unknown", rule, result,
        )),
    )


def estimate_play(point: PointFacts, geometry: dict[int, Row]) -> PointFacts:
    """Keep confirmed decisions and all excluded rows, including service lets."""
    active = [shot for shot in point.shots if shot.excluded is None and shot.context_hold is None]
    if not active:
        return point
    shots: list[ShotFacts] = []
    serves: list[ShotFacts] = []
    for index, shot in enumerate(active):
        if shot.role == "serve":
            shot = _serve(shot, len(serves) + 1, geometry)
            serves.append(shot)
        else:
            following = active[index + 1] if index + 1 < len(active) else None
            shot = _nonserve(shot, shots[-1] if shots else None, following, geometry)
        shots.append(shot)
    by_id = {shot.id: shot for shot in shots}
    attempts = {shot.attempt["id"]: shot.attempt for shot in serves if shot.attempt is not None}
    inputs: dict[str, tuple[EstimatedInput, ...]] = {}
    point = replace(
        point, shots=tuple(by_id.get(shot.id, shot) for shot in point.shots),
        attempts=tuple(attempts.get(row["id"], row) for row in point.attempts), play_inputs=inputs,
    )
    last = shots[-1]
    if point.unreturned_shot_id is None and point.double_fault is not True:
        inputs["unreturned"] = (*contact_estimates(last.event), EstimatedInput(
            "points", point.id, "unreturned_shot_id", "unreturned_shot_unknown",
            "last_annotated_contact", last.id,
        ))
        point = replace(point, unreturned=True, unreturned_shot_id=last.id)
    if not serves:
        return point
    final = serves[-1]
    if point.double_fault is None and final.attempt is not None and (
        final.immediate == "in" or (final.immediate == "fault" and final.attempt["serve_number"] == 2)
    ):
        double_fault = final.immediate == "fault"
        inputs["double_fault"] = (
            *contact_estimates(final.event), *final.number_estimates, *final.immediate_estimates,
            EstimatedInput("points", point.id, "double_fault", "double_fault_status_unknown",
                           "last_serve_result", double_fault),
        )
        point = replace(point, double_fault=double_fault, double_fault_route=ConfirmationRoute.RULE_SERVE)
    if point.double_fault is True:
        inputs.pop("unreturned", None)
        return replace(
            point, ace=False, ace_route=ConfirmationRoute.DF_RULES_OUT_ACE,
            unreturned=False, unreturned_shot_id=None, rally_contact_ids=(), rally_completed_ids=(),
        )
    legal = [shot for shot in serves if shot.immediate == "in"]
    opening = legal[0] if len(legal) == 1 else final
    if len(legal) != 1 and opening.attempt is not None:
        # This estimate selects the return opportunity. It must not overwrite
        # an unresolved service-box result used by the first-serve metrics.
        inputs["legal"] = (EstimatedInput(
            "points", point.id, "legal_serve_attempt_id", "legal_serve_unknown",
            "last_annotated_serve", opening.attempt["id"],
        ),)
        point = replace(point, estimated_legal_serve=opening.attempt["id"])
    start = next(i for i, shot in enumerate(shots) if shot.id == opening.id)
    rally = [opening, *(shot for shot in shots[start + 1:] if shot.role != "serve")]
    ids = tuple(shot.id for shot in rally)
    support = (*contact_estimates(opening.event), *opening.immediate_estimates, *inputs.get("legal", ()))
    if point.ace is None:
        ace = len(rally) == 1
        inputs["ace"] = (
            *support, *(contact_estimates(rally[1].event) if not ace else ()),
            EstimatedInput("points", point.id, "ace", "ace_status_unknown", "no_return_contact", ace),
        )
        point = replace(point, ace=ace, ace_route=ConfirmationRoute.RULE_SERVE)
    if point.return_in_play is None:
        returned = len(rally) > 2
        inputs["return"] = (
            *support, *(item for shot in rally[1:3] for item in contact_estimates(shot.event)),
            EstimatedInput("points", point.id, "return_in_play", "return_result_unknown",
                           "contact_after_return", returned),
        )
        point = replace(
            point, return_in_play=returned, return_route=ConfirmationRoute.RULE_SERVE,
            return_evidence_ids=ids[:3],
        )
    if point.rally_contact_ids is None:
        inputs["rally.contact_count"] = (*support, EstimatedInput(
            "points", point.id, "rally_contact_ids", "rally_boundaries_or_contacts_unknown",
            "count_annotated_contacts", list(ids),
        ))
        point = replace(point, rally_contact_ids=ids)
    if point.rally_completed_ids is None:
        completed = ids[:-1] if rally[-1].immediate in SHOT_ERRORS else ids
        inputs["rally.completed_shot_count"] = (*support, *rally[-1].immediate_estimates, EstimatedInput(
            "points", point.id, "rally_completed_ids", "rally_boundaries_or_contacts_unknown",
            "count_annotated_contacts", list(completed),
        ))
        point = replace(point, rally_completed_ids=completed)
    return point
