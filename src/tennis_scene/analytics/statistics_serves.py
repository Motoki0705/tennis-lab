"""Read S3's attempt evidence and determine how a number can be used."""

from __future__ import annotations

from collections import defaultdict

from src.tennis_scene.analytics.metrics import MATCH_SEQUENCE_SOURCE, POINT_RULE_SOURCE
from src.tennis_scene.analytics.outcome_gt.vocabulary import ServeEvidenceBasis
from src.tennis_scene.analytics.statistics_attribution import Row, Tables
from src.tennis_scene.analytics.statistics_confirmation import (
    NUMBER_DEPENDS_ON_RESULT,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_outcome_gt import (
    OUTCOME_GT_ATTEMPT_SOURCE,
    SERVE_GT_CONFLICT,
    GtRef,
    attempt_gt_ref,
)

OUTCOME_GT_NUMBERING = "outcome_gt_reviewed_sequence"
SECOND_SERVE_AFTER_FAULT = "second_serve_after_fault"
# Reviewed attempts state their own context, so S3's context holds do not apply.
REVIEWED_ATTEMPT_SOURCES = ("manual_confirmed", OUTCOME_GT_ATTEMPT_SOURCE)
_CONTEXT_HOLDS = {
    "serve_after_live_play",
    "contradictory_serve_sequence",
    "serve_conflicts_with_confirmed_point",
    "serve_restart_interrupted",
}


def serve_context_hold(attempt: Row) -> str | None:
    evidence = attempt["evidence_json"]
    if attempt["source_kind"] in REVIEWED_ATTEMPT_SOURCES:
        return None
    if "outcome_gt_conflict" in evidence:
        conflict: str = SERVE_GT_CONFLICT
        return conflict
    if "source_time" in evidence.get("overlapping_conflicts", ()):
        return "ambiguous_serve_time_match"
    for key in ("point_context_reason", "result_reason"):
        reason = evidence.get(key)
        if reason in _CONTEXT_HOLDS:
            return str(reason)
    return None


def gt_released_context_hold(attempt: Row) -> str | None:
    """The S3 context hold that an admitted GT attempt replaced, else None."""
    if attempt["source_kind"] != OUTCOME_GT_ATTEMPT_SOURCE:
        return None
    observed = attempt["evidence_json"]["s3_observation"]["source_kind"]
    return serve_context_hold({**attempt, "source_kind": observed})


def legal_serve_gt_ref(attempt: Row | None) -> GtRef | None:
    """Return the label that supplied a legal serve unavailable from S3 alone."""
    if attempt is None or attempt["result"] != "in":
        return None
    ref = attempt_gt_ref(attempt)
    if ref is not None and (
        attempt["evidence_json"]["s3_observation"]["result"] != "in"
        or gt_released_context_hold(attempt) is not None
    ):
        return ref
    return None


def serve_outcome_route(attempt: Row) -> ConfirmationRoute:
    if attempt["source_kind"] == "manual_confirmed":
        return ConfirmationRoute.REVIEWED_SERVE
    if attempt["source_kind"] == OUTCOME_GT_ATTEMPT_SOURCE:
        basis = attempt["evidence_json"]["outcome_gt"]["result_basis"]
        if basis == ServeEvidenceBasis.REVIEWED:
            return ConfirmationRoute.REVIEWED_SERVE
        if basis == ServeEvidenceBasis.VISUAL:
            return (
                ConfirmationRoute.GT_SERVE_NET_FAULT
                if attempt["fault_cause"] == "net_fault"
                else ConfirmationRoute.GT_SERVE_VISUAL
            )
        return {
            ServeEvidenceBasis.RETURNED: ConfirmationRoute.GT_SERVE_RETURN,
            ServeEvidenceBasis.ACE: ConfirmationRoute.GT_SERVE_ACE,
        }[basis]
    if attempt["source_kind"] in (POINT_RULE_SOURCE, MATCH_SEQUENCE_SOURCE):
        return ConfirmationRoute.RULE_SERVE
    if attempt["evidence_json"].get("result_reason") == "certain_in_point_return":
        return ConfirmationRoute.SERVE_BY_RETURN
    if attempt["result"] == "fault" and attempt["fault_cause"] in (
        "net",
        "net_error",
        "net_fault",
    ):
        return ConfirmationRoute.NET_SERVE_FAULT
    return ConfirmationRoute.OTHER_DERIVED_SERVE


def serve_views(
    tables: Tables,
) -> tuple[dict[int, list[Row]], dict[int, Row]]:
    """Associate one persisted attempt with its S3-listed contact observations."""
    points = {row["id"]: row for row in tables["points"]}
    events = {row["id"]: row for row in tables["ball_events"]}
    by_point: dict[int, dict[int, Row]] = defaultdict(dict)
    by_event: dict[int, Row] = {}
    for attempt in tables["serve_attempts"]:
        point = points[attempt["point_id"]]
        evidence = attempt["evidence_json"]
        observations = [attempt]
        if "source_time" not in evidence.get("overlapping_conflicts", ()):
            observations.extend(evidence.get("overlapping_observations", ()))
        for observation in observations:
            local = points[observation["point_id"]]
            clip_id = observation["clip_id"]
            if (
                local["clip_id"] != clip_id
                or local["match_context_id"] != point["match_context_id"]
                or (
                    local["id"] != point["id"]
                    and (
                        point["match_point_key"] is None
                        or local["match_point_key"] != point["match_point_key"]
                    )
                )
            ):
                raise ValueError("S3 serve observation is outside the attempt's point")
            event_id = observation["ball_event_id"]
            if event_id is not None:
                event = events[event_id]
                if (
                    event["clip_id"] != clip_id
                    or event["point_id"] != local["id"]
                    or event["kind"] != "shot"
                ):
                    raise ValueError(
                        "S3 serve observation does not reference its local shot"
                    )
                if event_id in by_event and by_event[event_id]["id"] != attempt["id"]:
                    raise ValueError(
                        f"Multiple persisted serve attempts for ball event {event_id}"
                    )
                by_event[event_id] = attempt
            elif observation is not attempt:
                continue
            by_point[local["id"]][attempt["id"]] = attempt
    return (
        {
            key: sorted(rows.values(), key=lambda row: row["id"])
            for key, rows in by_point.items()
        },
        by_event,
    )


def serve_number_evidence(attempt: Row) -> tuple[str, str | None]:
    """Return the S3 basis and any restriction on using the attempt's result."""
    evidence = attempt["evidence_json"]
    basis = str(evidence.get("number_reason") or "numbering_basis_unavailable")
    if (hold := serve_context_hold(attempt)) is not None:
        return basis, hold
    if (hold := attempt.get("number_hold")) is not None:
        return basis, hold
    number = attempt["serve_number"]
    if number is None:
        return basis, "serve_number_unknown"
    if number == 2 and attempt.get("number_estimate") is not None:
        return SECOND_SERVE_AFTER_FAULT, None
    if attempt["source_kind"] == MATCH_SEQUENCE_SOURCE:
        return MATCH_SEQUENCE_SOURCE, NUMBER_DEPENDS_ON_RESULT
    if attempt["source_kind"] == "manual_confirmed":
        return "manual_confirmed", None
    if (
        attempt["source_kind"] == OUTCOME_GT_ATTEMPT_SOURCE
        and evidence["outcome_gt"]["numbered"]
    ):
        return OUTCOME_GT_NUMBERING, None
    if attempt["source_kind"] == POINT_RULE_SOURCE:
        # The state machine numbers an attempt from the point opening and the
        # earlier attempts, never from that attempt's own result.
        return basis, None
    if basis == "confirmed_start_and_transitions" or (
        basis == "manual_serve_transition"
        and evidence.get("start_frame_confirmed") is not None
    ):
        return basis, None
    if (
        basis in ("observed_fault_transition", "manual_serve_transition")
        and number == 2
    ):
        return basis, None
    if (
        basis == "observed_fault_transition"
        and number == 1
        and attempt["result"] == "fault"
    ):
        return basis, NUMBER_DEPENDS_ON_RESULT
    return basis, "serve_number_independence_unresolved"
