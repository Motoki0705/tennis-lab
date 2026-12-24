"""Fill open play facts from the ordered annotations in a selected point."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import pairwise

from src.tennis_scene.analytics.geometry import (
    analysis_xyz,
    diagonal_service_box,
    landing_line_call,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.analytics.shot_outcomes import GEOMETRY_OUTCOME_CONFLICT
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    contact_estimates,
    inactive_support,
)
from src.tennis_scene.analytics.statistics_geometry import (
    GeometryInputs,
    estimate_geometry,
)
from src.tennis_scene.analytics.statistics_line_calls import (
    GeometryLineCall,
    geometry_line_evidence,
)
from src.tennis_scene.analytics.statistics_outcomes import (
    OUT_CAUSES,
    SHOT_FAILURES,
    PointFacts,
    ShotFacts,
    opposite_sides,
)
from src.tennis_scene.analytics.statistics_serves import (
    SECOND_SERVE_AFTER_FAULT,
    legal_serve_gt_ref,
    serve_number_evidence,
)


def _reply_call(shot: ShotFacts) -> EstimatedInput:
    return EstimatedInput(
        "ball_events", shot.id, "landing_call", GEOMETRY_OUTCOME_CONFLICT,
        "prefer_opponent_reply", "in",
    )


@dataclass
class PlayGeometry:
    """Use the same active landings for point decisions and individual contacts."""

    rows: dict[int, Row] = field(default_factory=dict)
    inputs: dict[int, GeometryInputs] = field(default_factory=dict)
    recovered: set[int] = field(default_factory=set)
    excluded_bounces: set[int] = field(default_factory=set)

    @classmethod
    def bind(
        cls, events: Sequence[Row], clips: dict[int, Row], geometry: dict[int, Row],
        profiles: dict[int, CourtNetProfile],
    ) -> PlayGeometry:
        result = cls()
        for event in events:
            key = event["id"]
            if key not in geometry:
                continue
            original = geometry[key]
            row, inputs = estimate_geometry(
                original, profiles.get(original.get("profile_id")), outside_play=clips[event["clip_id"]]["outside_play"],
            )
            result.rows[key], result.inputs[key] = row, inputs
            if original["landing_missing_reason"] == "bounce_outside_point" or (
                original["quality_json"].get("estimation_support", {}).get("after_gap") == "bounce_outside_point"
            ):
                result.excluded_bounces.add(key)
            if row["landing_source_kind"] == "estimated" and "landing" in inputs:
                result.recovered.add(row["id"])
        return result

    def line(self, shot: ShotFacts) -> GeometryLineCall | None:
        return geometry_line_evidence([shot], self.rows, recovered=self.recovered)[0]

    def support(self, shot: ShotFacts, field_name: str) -> tuple[EstimatedInput, ...]:
        evidence: tuple[EstimatedInput, ...] = self.inputs.get(shot.id, {}).get(field_name, ())
        return evidence

    def prefer_reply(self, group: list[ShotFacts]) -> list[ShotFacts]:
        """An opposing reply resolves a disputed result but cannot locate the landing."""
        active = [view for view in group if view.excluded is None and view.context_hold is None]
        replies = {
            view.id for view in active if view.opponent_reply
            and view.immediate_route == ConfirmationRoute.CONTINUED_PLAY and view.immediate == "legal"
        }
        if not replies or any(view.immediate not in (None, "legal") for view in active):
            return group
        call, _ = geometry_line_evidence(active, self.rows, recovered=self.recovered)
        if call is None or call.result not in OUT_CAUSES:
            return group
        support = tuple(
            item for view in active
            if view.id in self.rows and self.rows[view.id]["id"] in call.shot_geometry_ids
            for item in self.support(view, "line")
        )
        result = []
        for view in group:
            if view.id in replies:
                view = replace(
                    view, immediate_route=ConfirmationRoute.ESTIMATED_REPLY,
                    immediate_estimates=(*view.immediate_estimates, *support, _reply_call(view)),
                )
            result.append(view)
        return result


def _adopted_bounce(
    shot: ShotFacts, point: PointFacts, events: Sequence[Row], row: Row, profiles: dict[int, CourtNetProfile],
) -> tuple[Row, Row, str] | None:
    """Read the first live bounce after an excluded one, within this serve's flight."""
    quality = row["quality_json"]
    profile = profiles.get(row.get("profile_id"))
    side = quality.get("contact_x_side")
    if profile is None or side not in (-1, 1) or quality.get("landing_region") != "service_box":
        return None
    for event in events:
        if event["frame"] <= shot.event["frame"]:
            continue
        if not event["adopted"]:
            continue
        if event["kind"] in ("shot", "unknown") or event["subtype"] in ("service_let", "net_fault"):
            break
        if event["kind"] != "bounce":
            continue
        if event["point_id"] != point.id or not event["in_point"] or not event["statistical_eligible"]:
            break
        positions = point.clip["metadata_json"].get("adopted_bounce_positions")
        if positions is None:
            raise ValueError("Reingest the annotated sequence to read adopted bounce positions")
        sample = positions.get(event["source_event_id"])
        if sample is None:
            break
        if sample["frame"] != event["frame"]:
            raise ValueError("Adopted bounce sample disagrees with its release frame")
        x, y, z = sample["xyz_m"]
        normalized = analysis_xyz((x, y, z), shot.event["court_side"])
        if normalized is None:
            break
        _, result = landing_line_call(
            normalized[0], normalized[1], *diagonal_service_box(profile, side),
            profile.service_line_m, profile.ball_radius_m,
        )
        return event, sample, result
    return None


def _number_serve(shot: ShotFacts, serves: list[ShotFacts], point: PointFacts) -> ShotFacts:
    review = point.reviewed_play
    ordinal = len(serves) + 1
    previous = serves[-1] if serves else None
    attempt = shot.attempt
    if ordinal > 2 or (review is not None and not review.allows_number(shot, ordinal, previous)):
        return shot
    reason = "serve_number_unknown"
    if attempt is not None and attempt["serve_number"] is not None:
        # A GT result without a number can leave the observed second serve
        # without an independent basis. Keep all independently known numbers.
        if (
            review is None or ordinal != 2 or attempt["serve_number"] != 2
            or serve_number_evidence(attempt)[1] != "serve_number_independence_unresolved"
        ):
            return shot
        reason = "serve_number_independence_unresolved"
    table, key = ("serve_attempts", attempt["id"]) if attempt is not None else ("ball_events", shot.id)
    prior: tuple[EstimatedInput, ...] = ()
    if review is not None and previous is not None:
        confirmed = review.sequence["facts"]["server_player"]["confirmed"]
        if (
            point.server_player_hold == "reviewed_server_player_conflict"
            or confirmed not in (None, shot.attribution.player)
        ):
            if attempt is None:
                return shot
            return replace(shot, attempt={**attempt, "number_hold": "reviewed_server_player_conflict"})
        if point.server_player not in (None, shot.attribution.player) or any(
            delivery.attribution.team not in (None, point.server) for delivery in (previous, shot)
        ):
            return shot
        number = EstimatedInput(table, key, "serve_number", reason, SECOND_SERVE_AFTER_FAULT, {
            "number": 2, "server": shot.attribution.player, "point_id": point.id,
            "previous_event_id": previous.id,
            "previous_attempt_id": previous.attempt["id"] if previous.attempt is not None else None,
            "previous_result": previous.immediate, "previous_source": previous.immediate_source,
        })
        prior = (
            *contact_estimates(previous.event), *previous.immediate_estimates,
            *previous.attribution.player_estimates, *shot.attribution.player_estimates,
            *previous.attribution.team_estimates, *shot.attribution.team_estimates,
        )
        if attempt is not None:
            attempt = {**attempt, "serve_number": 2, "number_estimate": asdict(number)}
    else:
        number = EstimatedInput(table, key, "serve_number", reason, "clip_serve_order", ordinal)
        if attempt is not None:
            attempt = {**attempt, "serve_number": ordinal}
    omitted = review.numbering_support(shot) if review is not None else ()
    return replace(shot, attempt=attempt, number_estimates=(number, *prior, *omitted))


def _serve(
    shot: ShotFacts, following: ShotFacts | None, serves: list[ShotFacts], geometry: PlayGeometry,
    point: PointFacts, events: Sequence[Row], profiles: dict[int, CourtNetProfile],
    later_serve: ShotFacts | None,
) -> ShotFacts:
    review = point.reviewed_play
    if review is not None and review.after_decision(shot):
        return shot
    shot = _number_serve(shot, serves, point)
    attempt = shot.attempt
    if shot.immediate is not None and (review is None or shot.id not in geometry.excluded_bounces):
        return shot
    call = geometry.line(shot)
    evidence: tuple[int, ...] = ()
    support = geometry.support(shot, "line")
    rule = "service_box_geometry"
    adopted = None
    if call is not None:
        if shot.immediate is not None:
            return shot
        line = call.result
    else:
        row = geometry.rows.get(shot.id)
        if row is None or shot.id not in geometry.excluded_bounces:
            return shot
        alternative = _adopted_bounce(shot, point, events, row, profiles)
        if alternative is None:
            return shot
        bounce, sample, line = alternative
        evidence = (bounce["id"],)
        x, y, _ = sample["xyz_m"]
        adopted = (x, y)
        support = (
            *geometry.support(shot, "landing"), *geometry.support(shot, "contact_x_side"),
            *inactive_support(point.clip, shot.event["frame"], bounce["frame"]),
            EstimatedInput(
                "clips", point.clip["id"], f"adopted_bounce_positions/{bounce['source_event_id']}",
                "bounce_outside_point", "first_adopted_bounce", sample,
            ),
        )
        rule = "first_adopted_bounce_geometry"
    result = "in" if line == "in" else "fault"
    route = ConfirmationRoute.RULE_SERVE
    if review is not None:
        if not review.allows_serve(shot, result, later_serve is not None):
            return shot
        if shot.immediate is not None:
            if result != shot.immediate:
                return shot
            return replace(shot, adopted_bounce_xy=adopted, bounce_estimates=support)
        if later_serve is not None:
            rule = "out_call_followed_by_serve"
            evidence = (*evidence, later_serve.id)
            support = (*support, *contact_estimates(later_serve.event))
    elif (
        line in OUT_CAUSES and following is not None and following.role != "serve"
        and opposite_sides(shot, following)
    ):
        # Decide before deriving first-in rates and double faults. The original
        # call still explains why the landing cannot be used for course.
        result = "in"
        route = ConfirmationRoute.ESTIMATED_REPLY
        reply = _reply_call(shot)
        rule = reply.rule
        evidence = (*evidence, following.id)
        support = (
            *support, *contact_estimates(following.event),
            *inactive_support(point.clip, shot.event["frame"], following.event["frame"]), reply,
        )
        if shot.event["court_side"] not in (-1, 1) or following.event["court_side"] not in (-1, 1):
            support = (*support, *shot.attribution.team_estimates, *following.attribution.team_estimates)
    estimate = EstimatedInput(
        "serve_attempts" if attempt is not None else "ball_events",
        attempt["id"] if attempt is not None else shot.id, "result", "serve_result_unresolved",
        rule, result,
    )
    return replace(
        shot, attempt={**attempt, "result": result} if attempt is not None else None, immediate=result,
        immediate_route=route,
        immediate_source="derived_annotation_score" if route == ConfirmationRoute.ESTIMATED_REPLY else "geometry",
        immediate_estimates=(estimate, *support), evidence_event_ids=evidence,
        adopted_bounce_xy=adopted,
    )


def _role(shot: ShotFacts, previous: ShotFacts | None, point: PointFacts) -> ShotFacts:
    if shot.role is not None:
        return shot
    review = point.reviewed_play
    if review is not None and (previous is None or review.after_decision(shot)):
        return shot
    role = "rally"
    support = contact_estimates(previous.event) if previous is not None else ()
    if previous is not None and previous.role == "serve":
        role = "return"
        if review is not None:
            if previous.immediate != "in":
                return shot
            support = (*support, *previous.immediate_estimates)
            shot = replace(shot, role_outcome_gt=legal_serve_gt_ref(previous.attempt))
    return replace(shot, role=role, role_estimates=(*support, EstimatedInput(
        "ball_events", shot.id, "role", "shot_role_unknown", "point_contact_order", role,
    )))


def _nonserve(
    shot: ShotFacts, previous: ShotFacts | None, following: ShotFacts | None, geometry: PlayGeometry,
    point: PointFacts, deciding_active: bool,
) -> ShotFacts:
    review = point.reviewed_play
    shot = _role(shot, previous, point)
    if shot.immediate is not None:
        return shot
    row = geometry.rows.get(shot.id)
    failure = row["landing_missing_reason"] if row is not None else None
    failed = failure in ("net_stopped", "self_court_bounce")
    # A ball that S4 saw fail on the hitter's side needs more than a contact on that same side
    # to have stayed in play: one across the net, or a review that names a later losing shot.
    went_on = following is not None and (
        not failed or opposite_sides(shot, following) or (review is not None and review.deciding_id is not None)
    )
    opponent = False
    if following is not None and following.role != "serve" and went_on:
        result = "legal"
        rule = "next_annotated_contact"
        route = ConfirmationRoute.CONTINUED_PLAY
        support = contact_estimates(following.event)
        opponent = opposite_sides(shot, following)
        if opponent and (shot.event["court_side"] not in (-1, 1) or following.event["court_side"] not in (-1, 1)):
            support = (*support, *shot.attribution.team_estimates, *following.attribution.team_estimates)
        evidence: tuple[int, ...] = (following.id,)
    elif failed:
        stopped = failure == "net_stopped"
        result = "net_error" if stopped else "other"
        rule = "net_stop_failure" if stopped else "own_court_bounce_failure"
        route = ConfirmationRoute.ESTIMATED_SHOT_FAILURE
        support = geometry.support(shot, "landing")
        evidence = ()
    else:
        call = geometry.line(shot)
        if call is None:
            return shot
        result = "legal" if call.result == "in" else call.result
        rule = "opponent_half_geometry"
        route = ConfirmationRoute.GEOMETRY_LINE_CALL
        support = geometry.support(shot, "line")
        evidence = ()
    if review is not None:
        if not review.allows_result(shot, result, last=following is None, deciding_active=deciding_active):
            return shot
        if following is None:
            if point.cause != review.gt.label["terminal_cause"]:
                return shot
            if cause_inputs := point.play_inputs.get("terminal_cause"):
                rule = "terminal_result_matches_sequence_cause"
                support = (*support, *cause_inputs)
            elif point.outcome_gt is None:
                return shot
    return replace(
        shot, immediate=result, immediate_route=route, evidence_event_ids=evidence,
        opponent_reply=opponent and review is None,
        immediate_source="derived_annotation_score" if route == ConfirmationRoute.CONTINUED_PLAY else "geometry",
        immediate_estimates=(*support, EstimatedInput(
            "ball_events", shot.id, "immediate_result", "immediate_result_unknown", rule, result,
        )),
    )


def _last_legal_contact(
    point: PointFacts, shots: list[ShotFacts], inputs: dict[str, tuple[EstimatedInput, ...]],
) -> PointFacts:
    """A final error leaves the preceding successful contact unanswered."""
    if point.winner is None or point.cause is None:
        return point
    last = shots[-1]
    credit = shots[-2] if last.immediate in SHOT_FAILURES and len(shots) >= 2 else last
    if credit.immediate not in ("in", "legal") or credit.attribution.team != point.winner:
        return point
    inputs["unreturned"] = (
        *contact_estimates(credit.event), *credit.attribution.team_estimates, *credit.immediate_estimates,
        *contact_estimates(last.event), *last.immediate_estimates,
        EstimatedInput("points", point.id, "unreturned_shot_id", "unreturned_shot_unknown",
                       "last_legal_contact", credit.id),
    )
    return replace(point, unreturned=True, unreturned_shot_id=credit.id)


def estimate_play(
    point: PointFacts, events: Sequence[Row], geometry: PlayGeometry, profiles: dict[int, CourtNetProfile],
) -> PointFacts:
    """Keep confirmed decisions and all excluded rows, including service lets."""
    active = [shot for shot in point.shots if shot.excluded is None and shot.context_hold is None]
    if not active:
        return point
    review = point.reviewed_play
    if review is not None and review.serve_ace and any(shot.role != "serve" for shot in active):
        # A reviewed ace ends at the serve even when no deciding ID was recorded.
        # Keep the contradictory observations for audit without extending play.
        return point
    deciding_active = review is None or review.deciding_id is None or any(
        shot.id == review.deciding_id for shot in active
    )
    shots: list[ShotFacts] = []
    serves: list[ShotFacts] = []
    ordered = [shot for shot in point.shots if shot.excluded is None] if review is not None else active
    # A let consumes no number, but proves an earlier delivery did not start play.
    deliveries = (s for s in point.shots if s.role == "serve" and s.excluded in (None, "service_let"))
    later_serves = {first.id: second for first, second in pairwise(deliveries)}
    for index, shot in enumerate(ordered):
        # An unresolved serve still prevents a preceding delivery from being in.
        # It cannot establish a subsequent second attempt or a return.
        if shot.context_hold is not None:
            if shot.role == "serve":
                serves.append(shot)
            shots.append(shot)
            continue
        following = ordered[index + 1] if index + 1 < len(ordered) else None
        if shot.role == "serve":
            shot = _serve(shot, following, serves, geometry, point, events, profiles, later_serves.get(shot.id))
            serves.append(shot)
        else:
            shot = _nonserve(shot, shots[-1] if shots else None, following, geometry, point, deciding_active)
        shots.append(shot)
    by_id = {shot.id: shot for shot in shots}
    attempts = {shot.attempt["id"]: shot.attempt for shot in serves if shot.attempt is not None}
    inputs = dict(point.play_inputs)
    point = replace(
        point, shots=tuple(by_id.get(shot.id, shot) for shot in point.shots),
        attempts=tuple(attempts.get(row["id"], row) for row in point.attempts), play_inputs=inputs,
    )
    last = shots[-1]
    if review is not None:
        if (
            len(ordered) != len(active) or not deciding_active or review.after_decision(last)
            or review.gt.label["terminal_cause"] == "double_fault" or point.double_fault is True
        ):
            return point
        if point.unreturned_shot_id is None:
            point = _last_legal_contact(point, shots, inputs)
    elif point.unreturned_shot_id is None and point.double_fault is not True:
        inputs["unreturned"] = (*contact_estimates(last.event), EstimatedInput(
            "points", point.id, "unreturned_shot_id", "unreturned_shot_unknown",
            "last_annotated_contact", last.id,
        ))
        point = replace(point, unreturned=True, unreturned_shot_id=last.id)
    if not serves:
        return point
    final = serves[-1]
    if review is None and point.double_fault is None and final.attempt is not None and (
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
    if review is not None and (final.immediate != "in" or len(legal) != 1):
        return point
    if opening.attempt is not None and (len(legal) != 1 or (review is not None and opening.immediate_estimates)):
        # Selecting the return opportunity never supplies a service-box decision.
        selection = opening.immediate_estimates if review is not None else ()
        inputs["legal"] = (*selection, EstimatedInput(
            "points", point.id, "legal_serve_attempt_id", "legal_serve_unknown",
            "last_annotated_serve", opening.attempt["id"],
        ),)
        point = replace(point, estimated_legal_serve=opening.attempt["id"])
    start = next(i for i, shot in enumerate(shots) if shot.id == opening.id)
    rally = [opening, *(shot for shot in shots[start + 1:] if shot.role != "serve")]
    ids = tuple(shot.id for shot in rally)
    support = (*contact_estimates(opening.event), *opening.immediate_estimates, *inputs.get("legal", ()))
    if review is None and point.ace is None:
        ace = len(rally) == 1
        inputs["ace"] = (
            *support, *(contact_estimates(rally[1].event) if not ace else ()),
            EstimatedInput("points", point.id, "ace", "ace_status_unknown", "no_return_contact", ace),
        )
        point = replace(point, ace=ace, ace_route=ConfirmationRoute.RULE_SERVE)
    if point.rally_contact_ids is None:
        inputs["rally.contact_count"] = (*support, EstimatedInput(
            "points", point.id, "rally_contact_ids", "rally_boundaries_or_contacts_unknown",
            "count_annotated_contacts", list(ids),
        ))
        point = replace(point, rally_contact_ids=ids, rally_start_gt=legal_serve_gt_ref(opening.attempt))
    return point


def finish_rally(point: PointFacts) -> PointFacts:
    """Use terminal evidence only after local outcome hypotheses have been resolved."""
    ids = point.rally_contact_ids
    if not ids or (point.rally_completed_ids is not None and point.return_in_play is not None):
        return point
    by_id = {shot.id: shot for shot in point.shots}
    opening, last = by_id[ids[0]], by_id[ids[-1]]
    inputs = dict(point.play_inputs)
    support = (*contact_estimates(opening.event), *opening.immediate_estimates, *inputs.get("legal", ()))
    if point.reviewed_play is not None:
        review = point.reviewed_play
        if (
            opening.immediate != "in" or review.deciding_id not in (None, last.id)
            or (review.serve_ace and len(ids) > 1)
            or review.gt.label["terminal_cause"] == "double_fault"
        ):
            return point
        support = (*support, *inputs.get("rally.contact_count", ()))
        if point.return_in_play is None and len(ids) >= 2:
            reply = by_id[ids[1]]
            if reply.role == "return" and reply.immediate in ("legal", *SHOT_FAILURES):
                returned = reply.immediate == "legal"
                inputs["return"] = (
                    *support, *contact_estimates(reply.event), *reply.role_estimates, *reply.immediate_estimates,
                    EstimatedInput("points", point.id, "return_in_play", "return_result_unknown",
                                   "terminal_return_result" if len(ids) == 2 else "contact_after_return", returned),
                )
                point = replace(point, return_in_play=returned, return_route=ConfirmationRoute.RULE_SERVE,
                                return_evidence_ids=ids[:3])
        if any(by_id[key].immediate != "legal" for key in ids[1:-1]):
            return replace(point, play_inputs=inputs)
        support = (*support, *(item for key in ids[1:-1] for item in by_id[key].immediate_estimates))
    terminal = last.immediate
    evidence = last.immediate_estimates
    if terminal is None:
        # The identity of the last hitter alone cannot establish a successful shot.
        cause_inputs = inputs.get("terminal_cause", ())
        if any(item.rule == "winner_consistent_local_hypothesis" for item in cause_inputs):
            terminal = "legal" if point.cause == "unreturned" else point.cause
            evidence = cause_inputs
    if point.reviewed_play is None and point.return_in_play is None and (
        len(ids) != 2 or terminal in ("legal", *SHOT_FAILURES)
    ):
        returned = len(ids) > 2 or (len(ids) == 2 and terminal == "legal")
        inputs["return"] = (
            *support, *(item for key in ids[1:3] for item in contact_estimates(by_id[key].event)),
            *(evidence if len(ids) == 2 else ()),
            EstimatedInput("points", point.id, "return_in_play", "return_result_unknown",
                           "terminal_return_result" if len(ids) == 2 else "contact_after_return", returned),
        )
        point = replace(
            point, return_in_play=returned, return_route=ConfirmationRoute.RULE_SERVE,
            return_evidence_ids=ids[:3],
        )
    if point.rally_completed_ids is None and terminal in ("in", "legal", *SHOT_FAILURES):
        completed = ids[:-1] if terminal in SHOT_FAILURES else ids
        inputs["rally.completed_shot_count"] = (*support, *evidence, EstimatedInput(
            "points", point.id, "rally_completed_ids", "rally_boundaries_or_contacts_unknown",
            "count_annotated_contacts", list(completed),
        ))
        point = replace(point, rally_completed_ids=completed)
    return replace(point, play_inputs=inputs)
