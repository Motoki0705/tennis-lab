"""Bind confirmed outcomes to annotated contacts inside their point context."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES
from src.tennis_scene.analytics.metrics import (
    MATCH_SEQUENCE_SOURCE,
    POINT_RULE_SOURCE,
    ErrorAssessment,
    TerminalCause,
    counted_error_assessment,
    counted_terminal_cause,
)
from src.tennis_scene.analytics.sequence_outcomes import SEQUENCE_BINDING
from src.tennis_scene.analytics.statistics_attribution import (
    Attribution,
    AttributionReader,
    Row,
    only_known,
)
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    contact_estimates,
    inactive_support,
)
from src.tennis_scene.analytics.statistics_outcome_gt import (
    CAUSE_SOURCES_CONFLICT,
    OUTCOME_GT_CAUSE_SOURCE,
    GtRef,
    PointOutcomeGt,
    attempt_gt_ref,
)
from src.tennis_scene.analytics.statistics_reviewed import ReviewedPlay
from src.tennis_scene.analytics.statistics_serves import (
    legal_serve_gt_ref,
    serve_context_hold,
    serve_outcome_route,
)
from src.utils.tennis_scoring import Side, other_side

OUT_CAUSES = ("out_long", "out_wide", "out_both")
SHOT_ERRORS = ("net_error", *OUT_CAUSES)
SHOT_FAILURES = (*SHOT_ERRORS, "other")


@dataclass(frozen=True)
class ShotFacts:
    event: Row
    attribution: Attribution
    role: str | None = None
    immediate: str | None = None
    excluded: str | None = None
    evidence_event_ids: tuple[int, ...] = ()
    attempt: Row | None = None
    context_hold: str | None = None
    immediate_route: ConfirmationRoute | None = None
    immediate_source: str | None = None
    outcome_gt: GtRef | None = None
    role_outcome_gt: GtRef | None = None
    role_estimates: tuple[EstimatedInput, ...] = ()
    immediate_estimates: tuple[EstimatedInput, ...] = ()
    number_estimates: tuple[EstimatedInput, ...] = ()
    adopted_bounce_xy: tuple[float, float] | None = None
    bounce_estimates: tuple[EstimatedInput, ...] = ()
    opponent_reply: bool = False
    disputed_reply: GtRef | None = None
    """The review that names this contact as the losing shot, although a contact follows it."""

    @property
    def id(self) -> int:
        return int(self.event["id"])


@dataclass(frozen=True)
class PointFacts:
    row: Row
    clip: Row
    shots: tuple[ShotFacts, ...]
    attempts: tuple[Row, ...]
    pairs: dict[str, Side | None]
    pair_assignment_ids: dict[str, tuple[int, ...]]
    confirmed_outcome: bool = False
    contact_coverage_reason: str | None = None
    winner: Side | None = None
    server: Side | None = None
    cause: TerminalCause | None = None
    cause_source: str | None = None
    cause_route: ConfirmationRoute | None = None
    cause_unknown_reason: str | None = None
    outcome_gt: GtRef | None = None
    outcome_gt_hold: str | None = None
    assessment: ErrorAssessment | None = None
    terminal_shot_id: int | None = None
    terminal_serve_attempt_id: int | None = None
    terminal_event_ids: tuple[int, ...] = ()
    terminal_attempt_ids: tuple[int, ...] = ()
    terminal_reason: str | None = None
    server_player: str | None = None
    server_player_hold: str | None = None
    server_contact_id: int | None = None
    server_pair_assignment_ids: tuple[int, ...] = ()
    receiver_player: str | None = None
    double_fault: bool | None = None
    double_fault_route: ConfirmationRoute | None = None
    ace: bool | None = None
    ace_route: ConfirmationRoute | None = None
    return_in_play: bool | None = None
    return_route: ConfirmationRoute | None = None
    return_evidence_ids: tuple[int, ...] = ()
    unreturned: bool | None = None
    unreturned_shot_id: int | None = None
    rally_contact_ids: tuple[int, ...] | None = None
    rally_completed_ids: tuple[int, ...] | None = None
    rally_start_gt: GtRef | None = None
    diagnostics: tuple[dict[str, Any], ...] = ()
    coverage_estimates: tuple[EstimatedInput, ...] = ()
    rally_estimates: tuple[EstimatedInput, ...] = ()
    ace_estimates: tuple[EstimatedInput, ...] = ()
    estimated_legal_serve: int | None = None
    play_inputs: dict[str, tuple[EstimatedInput, ...]] = field(default_factory=dict)
    reviewed_play: ReviewedPlay | None = None
    pair_estimates: tuple[EstimatedInput, ...] = ()
    team_estimates: tuple[EstimatedInput, ...] = ()
    server_estimates: tuple[EstimatedInput, ...] = ()
    receiver_estimates: tuple[EstimatedInput, ...] = ()

    @property
    def id(self) -> int:
        return int(self.row["id"])


def _bounds(event: Row) -> tuple[int, int]:
    width = event["frame_uncertainty"] or 0
    return event["frame"] - width, event["frame"] + width


def _certain(event: Row) -> bool:
    return bool(
        statistically_eligible(event) and event["in_point"] and event["status"] == "certain"
    )


def _clear_coverage(clip: Row, start: int, end: int) -> bool:
    intervals = clip["metadata_json"].get("unlabelable_intervals")
    inactive = clip.get("outside_play", ())
    return (
        isinstance(intervals, list)
        and 0 <= start <= end < clip["num_frames"]
        and not any(
            interval["start"] <= end and start <= interval["end"]
            and not any(
                item.value[0] <= max(start, interval["start"]) and min(end, interval["end"]) < item.value[1]
                for item in inactive
            )
            for interval in intervals
        )
    )


def _certain_sequence(
    clip: Row, events: Sequence[Row], *, end_frame: int | None = None
) -> bool:
    if not events or not all(_certain(event) for event in events):
        return False
    if any(event["kind"] == "unknown" for event in events):
        return False
    start = _bounds(events[0])[0]
    stop = _bounds(events[-1])[1]
    if end_frame is not None and stop > end_frame:
        return False
    return _clear_coverage(
        clip, start, stop if end_frame is None else end_frame
    ) and all(
        _bounds(first)[1] < _bounds(second)[0]
        for first, second in zip(events, events[1:], strict=False)
    )


def annotated_return_orders(clip: Row, events: Sequence[Row]) -> dict[int, str]:
    """Classify opponent replies from the adopted event sequence alone."""
    shots = [
        index for index, event in enumerate(events)
        if event["kind"] == "shot" and event["adopted"] and event["in_point"]
    ]
    orders = {}
    for start, end in zip(shots, shots[1:], strict=False):
        shot, reply = events[start], events[end]
        if reply["subtype"] in SERVE_SUBTYPES:
            continue
        side, reply_side = shot["court_side"], reply["court_side"]
        known_sides = side in (-1, 1) and reply_side in (-1, 1)
        if known_sides and side == reply_side:
            continue
        path = events[start : end + 1]
        if not known_sides or not _certain_sequence(clip, path):
            orders[shot["id"]] = "order_unknown"
            continue
        bounces = sum(event["kind"] == "bounce" for event in path)
        if bounces > 1 or any(event["subtype"] in ("net_fault", "service_let") for event in path):
            continue
        orders[shot["id"]] = "after_bounce" if bounces == 1 else "before_bounce"
    return orders


def _point_contact_coverage(
    point: Row, clip: Row, events: Sequence[Row], *, best_estimate: bool,
) -> tuple[str | None, tuple[EstimatedInput, ...]]:
    if point["completeness"] in ("truncated_start", "truncated_end", "truncated_both"):
        return "point_contact_coverage_truncated", ()
    start, end = point["start_frame"], point["end_frame"]
    if start is None or end is None:
        return "point_contact_bounds_unconfirmed", ()
    estimates = list(inactive_support(clip, start, end))
    if not _clear_coverage(clip, start, end):
        gaps = clip["metadata_json"].get("unlabelable_intervals")
        if not best_estimate or not isinstance(gaps, list) or not 0 <= start <= end < clip["num_frames"]:
            return "point_contact_coverage_gap", ()
        estimates.extend(
            EstimatedInput("clips", clip["id"], f"unlabelable_intervals/{index}",
                           "point_contact_coverage_gap", "ignore_annotation_gap", [span["start"], span["end"]])
            for index, span in enumerate(gaps)
            if span["start"] <= end and start <= span["end"]
            and not _clear_coverage(clip, max(start, span["start"]), min(end, span["end"]))
        )
    for event in events:
        if not statistically_eligible(event) or not event["in_point"]:
            continue
        status = event.get("estimated_from_status", event["status"])
        if event["kind"] == "unknown":
            return "point_contact_annotation_uncertain", ()
        if status != "certain":
            if not best_estimate or status not in ("probable", "uncertain") or event["adopted"] is not True:
                return "point_contact_annotation_uncertain", ()
            estimates.append(EstimatedInput(
                "ball_events", event["id"], "point_contact_coverage",
                "point_contact_annotation_uncertain", "count_annotated_contact", event["kind"],
            ))
    return None, tuple(estimates)


def opposite_sides(first: ShotFacts, second: ShotFacts) -> bool:
    left, right = first.event["court_side"], second.event["court_side"]
    if left in (-1, 1) and right in (-1, 1):
        return bool(left != right)
    return (
        first.attribution.team is not None
        and second.attribution.team is not None
        and first.attribution.team != second.attribution.team
    )


def _initial_shot(
    event: Row, attribution: Attribution, attempt: Row | None
) -> ShotFacts:
    role = "serve" if attempt or event["subtype"] in SERVE_SUBTYPES else None
    exclusion = (
        "excluded_by_annotation"
        if event["adopted"] is False
        else event["provenance_json"].get("outside_point_reason") or "outside_point"
    )
    predicted = event.get("event_source", "annotation") != "annotation"
    if not statistically_eligible(event) or (not event["in_point"] and not predicted):
        if predicted:
            exclusion = event["excluded_reason"] or "event_not_statistically_eligible"
        return ShotFacts(event, attribution, excluded=exclusion)
    if attempt is not None:
        if (hold := serve_context_hold(attempt)) is not None:
            return ShotFacts(
                event, attribution, role, attempt=attempt, context_hold=hold
            )
        if attempt["result"] == "let":
            return ShotFacts(
                event, attribution, role, "let", "service_let", attempt=attempt
            )
    result = attempt["result"] if attempt and attempt["result"] != "unknown" else None
    gt_ref = attempt_gt_ref(attempt) if attempt is not None else None
    return ShotFacts(
        event,
        attribution,
        role,
        immediate=result,
        immediate_source=(
            gt_ref.source_kind if gt_ref else attempt["source_kind"]
        ) if attempt is not None and result is not None else None,
        attempt=attempt,
        immediate_route=serve_outcome_route(attempt)
        if attempt and result in ("in", "fault")
        else None,
    )


def unassigned_shot(event: Row, attribution: Attribution) -> ShotFacts:
    return _initial_shot(event, attribution, None)


def _sequence_shots(
    clip: Row,
    events: Sequence[Row],
    by_event: dict[int, Row],
    reader: AttributionReader,
    reviewed_teams: dict[str, Side] | None = None,
) -> tuple[list[ShotFacts], list[tuple[int, int]]]:
    shots: list[ShotFacts] = []
    locations: list[int] = []
    links: list[tuple[int, int]] = []
    for position, event in enumerate(events):
        if event["kind"] != "shot":
            continue
        shot = _initial_shot(event, reader.shot(event, reviewed_teams), by_event.get(event["id"]))
        if shot.excluded is None and shot.role == "serve":
            # The linked S3/manual attempt takes precedence. A certain annotated let
            # can exclude a replay even before attempt reconstruction runs.
            next_event = events[position + 1 : position + 2]
            if (
                shot.immediate is None
                and shot.context_hold is None
                and next_event
                and next_event[0]["subtype"] == "service_let"
                and _certain_sequence(clip, [event, *next_event])
            ):
                shot = replace(
                    shot,
                    immediate="let",
                    excluded="service_let",
                    evidence_event_ids=(next_event[0]["id"],),
                )
        elif shots and shot.excluded is None:
            previous = shots[-1]
            path = events[locations[-1] : position + 1]
            if (
                previous.excluded is None
                and previous.context_hold is None
                and shot.context_hold is None
                and opposite_sides(previous, shot)
                and _certain_sequence(clip, path)
                and not any(
                    event["subtype"] in ("service_let", "net_fault") for event in path
                )
                and sum(event["kind"] == "bounce" for event in path) <= 1
            ):
                support = inactive_support(clip, _bounds(path[0])[0], _bounds(path[-1])[1])
                if previous.event["court_side"] not in (-1, 1) or event["court_side"] not in (-1, 1):
                    support = (*support, *previous.attribution.team_estimates, *shot.attribution.team_estimates)
                role_inputs = (*contact_estimates(previous.event), *support)
                if previous.role != "serve":
                    shot = replace(shot, role="rally", role_estimates=role_inputs)
                    shots[-1] = replace(
                        previous,
                        immediate="legal",
                        immediate_route=ConfirmationRoute.CONTINUED_PLAY,
                        opponent_reply=True,
                        immediate_source="derived_annotation_score",
                        immediate_estimates=(*contact_estimates(event), *support),
                        evidence_event_ids=tuple(event["id"] for event in path[1:]),
                    )
                    links.append((previous.id, shot.id))
                elif previous.immediate == "in":
                    shot = replace(shot, role="return", role_estimates=role_inputs,
                                   role_outcome_gt=legal_serve_gt_ref(previous.attempt))
                    links.append((previous.id, shot.id))
        shots.append(shot)
        locations.append(position)
    return shots, links


def _terminal_contact(
    point: Row,
    clip: Row,
    shots: Sequence[ShotFacts],
    events: Sequence[Row],
    cause: TerminalCause | None,
    server: Side | None,
    winner: Side | None,
    legal_shot: ShotFacts | None,
    outcome_gt: PointOutcomeGt | None = None,
) -> tuple[int | None, int | None, str | None]:
    """Return a terminal contact and the frame through which evidence is required."""
    if cause not in (*SHOT_ERRORS, "unreturned"):
        return None, point["end_frame"], "terminal_cause_unavailable"
    if winner is None or not shots:
        return None, None, "terminal_contact_unresolved"
    if outcome_gt is not None:
        return _gt_terminal_contact(
            point, shots, events, cause, server, winner, legal_shot, outcome_gt
        )

    end_frame = point["end_frame"]
    if point["completeness"] in ("truncated_end", "truncated_both"):
        return None, None, "point_truncated"
    evidence = clip["metadata_json"].get("terminal_annotation_evidence") or {}
    event_ids = evidence.get("source_event_ids", ())
    if (
        cause == "net_error"
        and evidence.get("cause") == cause
        and evidence.get("clip_id") == clip["clip_id"]
        and len(event_ids) >= 2
    ):
        found = {event["source_event_id"]: event for event in events}
        annotated_shot, stop = (found.get(source_id) for source_id in event_ids[-2:])
        if annotated_shot and stop and stop["subtype"] == "net_fault":
            path = [
                event
                for event in events
                if annotated_shot["frame"] <= event["frame"] <= stop["frame"]
            ]
            matching = next(
                (item for item in shots if item.id == annotated_shot["id"]), None
            )
            if (
                matching
                and matching.excluded is None
                and matching.role != "serve"
                and matching.context_hold is None
                and matching.attribution.team in (None, other_side(winner))
                and _certain_sequence(clip, path)
                and not any(
                    item.excluded is None
                    and item.event["frame"] > annotated_shot["frame"]
                    for item in shots
                )
            ):
                return matching.id, _bounds(stop)[1], None

    if end_frame is None:
        return None, None, "point_end_unresolved"

    inferred = point["outcome_prediction_id"] is not None
    if inferred:
        # The state machine names its deciding contact. Detected contacts are
        # probable, so the certain tail below cannot apply to them.
        deciding = point["evidence_json"].get("deciding_contact_ball_event_id")
        shot = next((item for item in shots if item.id == deciding), None)
        if shot is None:
            return None, end_frame, "terminal_contact_unresolved"
    else:
        shot = shots[-1]
    if shot.excluded is not None or shot.context_hold is not None:
        return None, end_frame, "terminal_contact_unresolved"
    expected = winner if cause == "unreturned" else other_side(winner)
    team = shot.attribution.team
    if shot.role == "serve":
        if cause != "unreturned" or legal_shot is None or shot.id != legal_shot.id:
            return None, end_frame, "terminal_contact_is_serve"
        # The point score identifies the winner of an explicitly reviewed
        # unreturned serve even when S3 could not attribute the contact.
        compatible = server == expected and team in (None, server)
    else:
        compatible = team == expected
    if not compatible:
        return (
            None,
            end_frame,
            "terminal_contact_team_unresolved"
            if team is None
            else "terminal_contact_team_conflict",
        )
    tail = [event for event in events if event["frame"] >= shot.event["frame"]]
    if not inferred and not _certain_sequence(clip, tail, end_frame=end_frame):
        return None, end_frame, "terminal_contact_coverage_gap"
    return shot.id, end_frame, None


def _gt_terminal_contact(
    point: Row,
    shots: Sequence[ShotFacts],
    events: Sequence[Row],
    cause: TerminalCause,
    server: Side | None,
    winner: Side,
    legal_shot: ShotFacts | None,
    outcome_gt: PointOutcomeGt,
) -> tuple[int | None, int | None, str | None]:
    """Bind the GT's deciding contact, which the review identified in the video.

    Evidence runs through the GT terminal event's frame window, the bound the
    derived path also uses. A reviewed frame without an event bounds it
    exactly, else the point end does. Without any of them, the GT label alone
    supports the result and no later event is used.
    """
    label = outcome_gt.label
    terminal = next(
        (event for event in events if event["id"] == label["terminal_event_id"]),
        None,
    )
    if label["terminal_event_id"] is not None and terminal is None:
        return None, None, "terminal_gt_event_outside_point"
    end: int | None
    if terminal is not None:
        end = _bounds(terminal)[1]
    elif label["terminal_frame"] is not None:
        end = label["terminal_frame"]
    else:
        end = point["end_frame"]
    contact_id = label["deciding_contact_event_id"]
    shot = next((item for item in shots if item.id == contact_id), None)
    if contact_id is None or shot is None:
        return None, end, "terminal_gt_contact_unbound"
    if end is None:
        end = shot.event["frame"]
    if shot.excluded is not None or shot.context_hold is not None:
        return None, end, "terminal_contact_unresolved"
    expected = winner if cause == "unreturned" else other_side(winner)
    team = shot.attribution.team
    if shot.role == "serve":
        if cause != "unreturned" or legal_shot is None or shot.id != legal_shot.id:
            return None, end, "terminal_contact_is_serve"
        compatible = server == expected and team in (None, server)
    else:
        compatible = team in (None, expected)
    if not compatible:
        return None, end, "terminal_contact_team_conflict"
    if any(
        item.excluded is None and item.event["frame"] > shot.event["frame"]
        for item in shots
    ):
        return None, end, "terminal_gt_contact_followed_by_contact"
    return shot.id, end, None


def _landing_diagnostic(shot: ShotFacts, geometry: Row | None) -> dict[str, Any] | None:
    if geometry is None or geometry["landing_source_kind"] is None:
        return None
    line = geometry["landing_result"]
    agrees: tuple[str, ...] = ()
    stopped_at_net = shot.immediate == "net_error"
    if shot.immediate in OUT_CAUSES:
        agrees = (shot.immediate,)
    elif shot.immediate in ("legal", "in"):
        agrees = ("in",)
    elif shot.immediate == "fault" and shot.attempt is not None:
        fault = shot.attempt["fault_cause"]
        stopped_at_net = fault in ("net", "net_error", "net_fault")
        if fault in OUT_CAUSES:
            agrees = (fault,)
    if line not in ("in", *OUT_CAUSES):
        return None
    if (agrees and line not in agrees) or stopped_at_net:
        return {
            "reason": "geometry_outcome_conflict",
            "ball_event_id": shot.id,
            "shot_geometry_id": geometry["id"],
            "linked_outcome": shot.immediate,
            "geometry_call": line,
        }
    return None


def _rally(
    point: Row,
    clip: Row,
    start: ShotFacts | None,
    end_frame: int | None,
    events: Sequence[Row],
    shots: Sequence[ShotFacts],
    terminal_id: int | None,
    cause: TerminalCause | None,
    double_fault: bool | None,
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    if double_fault is True:
        return (), ()
    if (
        start is None
        or end_frame is None
        or point["completeness"] in ("truncated_end", "truncated_both")
    ):
        return None, None
    start_frame = start.event["frame"]
    rally_events = [
        event for event in events if start_frame <= event["frame"] <= end_frame
    ]
    if not _certain_sequence(clip, rally_events, end_frame=end_frame):
        return None, None
    contacts = [
        shot for shot in shots if start_frame <= shot.event["frame"] <= end_frame
    ]
    if any(
        shot.excluded or shot.context_hold or shot.role is None or shot.role == "serve"
        for shot in contacts[1:]
    ):
        return None, None
    ids = tuple(shot.id for shot in contacts)
    if cause in SHOT_ERRORS and terminal_id is not None:
        return ids, tuple(shot_id for shot_id in ids if shot_id != terminal_id)
    if cause == "unreturned" and terminal_id is not None:
        return ids, ids
    return ids, None


def _cause_route(
    cause: TerminalCause | None, source: str | None
) -> ConfirmationRoute | None:
    if cause is None:
        return None
    if source == "manual_confirmed":
        return ConfirmationRoute.REVIEWED_TERMINAL
    if source == "manual_serve_attempts_and_score":
        return ConfirmationRoute.REVIEWED_DF
    if source == "derived_annotation_score":
        return (
            ConfirmationRoute.NET_DOUBLE_FAULT
            if cause == "double_fault"
            else ConfirmationRoute.NET_STOP
        )
    if source == OUTCOME_GT_CAUSE_SOURCE:
        return ConfirmationRoute.GT_TERMINAL
    if source in (POINT_RULE_SOURCE, MATCH_SEQUENCE_SOURCE):
        return ConfirmationRoute.RULE_TERMINAL
    raise ValueError(f"Unknown confirmed terminal source {source!r}")


def _covered_service_point(
    point: Row, clip: Row, events: Sequence[Row], serve: ShotFacts
) -> bool:
    end = point["end_frame"]
    if end is None or point["completeness"] in ("truncated_end", "truncated_both"):
        return False
    tail = [event for event in events if serve.event["frame"] <= event["frame"] <= end]
    return _certain_sequence(clip, tail, end_frame=end)


def _service_routes(
    point: Row,
    clip: Row,
    events: Sequence[Row],
    shots: Sequence[ShotFacts],
    legal_shot: ShotFacts | None,
    cause_route: ConfirmationRoute | None,
    df: bool | None,
    ace: bool | None,
    return_result: bool | None,
    return_evidence: tuple[int, ...],
    *,
    has_recorded_end: bool,
) -> tuple[ConfirmationRoute | None, ConfirmationRoute | None]:
    if cause_route == ConfirmationRoute.RULE_TERMINAL:
        # One two-sided classification of the point ending decides both.
        return (
            cause_route if ace is not None else None,
            cause_route if return_result is not None else None,
        )
    if df is True:
        return ConfirmationRoute.DF_RULES_OUT_ACE, None
    if legal_shot is None or (ace is None and return_result is None):
        return None, None
    if legal_shot.immediate_route != ConfirmationRoute.REVIEWED_SERVE:
        route = legal_shot.immediate_route
        return (
            route if ace is not None else None,
            route if return_result is not None else None,
        )
    returned = next(
        (
            shot
            for shot in shots
            if len(return_evidence) > 1 and shot.id == return_evidence[1]
        ),
        None,
    )
    return_route = (
        (returned.immediate_route if returned is not None else cause_route)
        if return_result is not None
        else None
    )
    if ace is None:
        return None, return_route
    if has_recorded_end and (ace or returned is not None) and _covered_service_point(
        point, clip, events, legal_shot
    ):
        return ConfirmationRoute.COVERED_SERVICE_POINT, return_route
    return (
        ConfirmationRoute.RETURN_SEEN
        if returned is not None
        else ConfirmationRoute.RECEIVER_WON,
        return_route,
    )


def bind_point(
    point: Row,
    clip: Row,
    events: Sequence[Row],
    attempts: Sequence[Row],
    attempts_by_event: dict[int, Row],
    reader: AttributionReader,
    geometry: dict[int, Row],
    outcome_gt: PointOutcomeGt | None = None,
    *,
    confirmed_outcome: bool = False,
    best_estimate: bool = False,
    sequence: Row | None = None,
    reviewed_pairs: Mapping[str, tuple[Side, int]] | None = None,
    reviewed_play: ReviewedPlay | None = None,
) -> PointFacts:
    confirmed = confirmed_outcome or point["score_status"] == "confirmed"
    reviewed = SEQUENCE_BINDING in point.get("evidence_json", {})
    sequence_facts = sequence["facts"] if sequence is not None and not reviewed else None
    # A state-machine point carries its own winner, cause and attempts.
    # Error assessment still requires a review.
    adjudicated = confirmed or point["outcome_prediction_id"] is not None or sequence_facts is not None
    winner: Side | None = point["winner_team"] if adjudicated else None
    server: Side | None = point["server_team"] if adjudicated else None
    cause = (
        counted_terminal_cause(point["terminal_cause"], point["terminal_cause_source"])
        if adjudicated
        else None
    )
    assessment = (
        counted_error_assessment(
            point["error_assessment"], point["error_assessment_source"]
        )
        if confirmed
        else None
    )
    roles = (
        reader.reviewed_point(point, sequence, events, reviewed_pairs or {})
        if reviewed and confirmed and sequence is not None else None
    )
    attempts = tuple(attempts) if adjudicated else ()
    shots, links = _sequence_shots(
        clip, events, attempts_by_event if adjudicated else {}, reader,
        roles.teams if roles is not None else None,
    )
    if roles is None:
        pair_teams, pair_ids = reader.point_pairs(
            point, [shot.event["frame"] for shot in shots if shot.excluded is None],
            include_unlabelled=sequence_facts is not None or best_estimate,
        )
    else:
        pair_teams, pair_ids = dict(roles.teams), roles.pair_ids
    usable_attempts = [
        attempt for attempt in attempts if serve_context_hold(attempt) is None
    ]
    legal_attempts = [
        attempt for attempt in usable_attempts if attempt["result"] == "in"
    ]
    legal = legal_attempts[0] if len(legal_attempts) == 1 else None
    legal_shot = next(
        (
            shot
            for shot in shots
            if legal and shot.attempt == legal and shot.excluded is None
        ),
        None,
    )
    faults = [
        attempt
        for attempt in usable_attempts
        if attempt["serve_number"] == 2 and attempt["result"] == "fault"
    ]
    reviewed_faults = tuple(
        attempt["id"]
        for attempt in usable_attempts
        if attempt["source_kind"] == "manual_confirmed"
        and attempt["serve_number"] in (1, 2)
        and attempt["result"] == "fault"
    )
    reviewed_df = (
        any(attempt["id"] in reviewed_faults for attempt in faults)
        and winner is not None
        and server is not None
        and winner != server
        and not legal_attempts
    )
    cause_source = point["terminal_cause_source"] if cause is not None else None
    diagnostics: list[dict[str, Any]] = []
    cause, cause_source, cause_unknown_reason = _gt_cause(
        cause, cause_source, outcome_gt if confirmed else None, diagnostics
    )
    play_inputs: dict[str, tuple[EstimatedInput, ...]] = {}
    if reviewed_play is not None and cause is None and not reviewed_df:
        estimate = reviewed_play.estimate_cause(cause_unknown_reason)
        if estimate is not None:
            cause, cause_source, cause_unknown_reason = estimate.value, MATCH_SEQUENCE_SOURCE, None
            play_inputs["terminal_cause"] = (estimate,)
    if sequence_facts is not None and cause is None:
        cause_unknown_reason = sequence_facts["terminal_cause"]["hold_reason"]
    if reviewed_df and cause != "double_fault":
        if cause is not None:
            diagnostics.append(
                {
                    "reason": "manual_terminal_cause_conflicts_with_double_fault"
                    if cause_source == "manual_confirmed"
                    else "derived_terminal_cause_conflicts_with_double_fault",
                    "confirmed_cause": cause,
                    "serve_attempt_ids": reviewed_faults,
                }
            )
        if cause_source != "manual_confirmed":
            cause, cause_source = "double_fault", "manual_serve_attempts_and_score"
    cause_route = _cause_route(cause, cause_source)
    df: bool | None = None
    if (
        cause == "double_fault"
        and (sequence_facts is not None or (winner is not None and server is not None and winner != server))
        and not legal_attempts
    ):
        df = True
    elif cause not in (None, "double_fault") or (legal is not None and cause is None):
        df = False
    double_fault_route = None
    if df is not None:
        if cause_route == ConfirmationRoute.REVIEWED_DF:
            double_fault_route = ConfirmationRoute.REVIEWED_SERVE
        elif cause_route is not None:
            double_fault_route = cause_route
        elif legal is not None:
            # This in call only rules out a double fault. Keep its own serve
            # evidence route so the rate policy can exclude dependent calls.
            double_fault_route = serve_outcome_route(legal)

    terminal_reason: str | None
    if "terminal_cause" in play_inputs:
        # A projected cause does not identify the shot. Require the independent
        # landing/stop and the original label before assigning its result.
        terminal_id, end, terminal_reason = None, point["end_frame"], "terminal_contact_unresolved"
        point_server, point_winner = server, winner
    elif sequence_facts is None:
        terminal_id, end, terminal_reason = _terminal_contact(
            point, clip, shots, events, cause, server, winner, legal_shot,
            outcome_gt if cause_source == OUTCOME_GT_CAUSE_SOURCE else None,
        )
        point_server, point_winner = server, winner
    else:
        end = point["end_frame"]
        terminal_event = point["evidence_json"].get("terminal_ball_event_id")
        contact = next(
            (event for event in events if event["id"] == terminal_event and event["frame"] == end),
            None,
        )
        # The sequence score stores the nominal frame. Coverage checks use the
        # full time interval of the same confirmed terminal observation.
        if contact is not None:
            end = _bounds(contact)[1]
        deciding = point["evidence_json"].get("deciding_contact_ball_event_id")
        terminal = next(
            (shot for shot in shots if shot.id == deciding and shot.excluded is None and shot.context_hold is None),
            None,
        )
        terminal_id = (
            terminal.id if terminal is not None and end is not None and cause in (*SHOT_ERRORS, "unreturned")
            else None
        )
        terminal_reason = None if terminal_id is not None else "terminal_contact_unresolved"
        # These local labels compare the two physical ends during this point.
        ends: dict[int, Side] = {-1: "A", 1: "B"}
        point_server = ends.get(sequence_facts["server_side"]["confirmed"])
        point_winner = ends.get(sequence_facts["winner_side"]["confirmed"])
    if terminal_id is not None:
        assert cause is not None and end is not None
        index = next(
            index for index, shot in enumerate(shots) if shot.id == terminal_id
        )
        shot = shots[index]
        if shot.role != "serve":
            shots[index] = replace(
                shot,
                immediate="legal" if cause == "unreturned" else cause,
                immediate_estimates=(
                    *inactive_support(clip, _bounds(shot.event)[0], end),
                    *(shot.attribution.team_estimates if sequence_facts is None else ()),
                ),
                immediate_route=cause_route,
                immediate_source=(outcome_gt.ref.source_kind if outcome_gt is not None
                                  and cause_source == OUTCOME_GT_CAUSE_SOURCE else cause_source),
                outcome_gt=outcome_gt.ref
                if outcome_gt is not None and cause_source == OUTCOME_GT_CAUSE_SOURCE
                else None,
                evidence_event_ids=tuple(
                    event["id"]
                    for event in events
                    if shot.event["frame"] < event["frame"] <= end
                ),
            )
    if outcome_gt is not None and outcome_gt.names_failed_shot:
        failed = outcome_gt.label["deciding_contact_event_id"]
        shots = [
            replace(shot, disputed_reply=outcome_gt.ref)
            if shot.id == failed and shot.immediate == "legal" else shot
            for shot in shots
        ]
    terminal_attempt = faults[0] if df is True and len(faults) == 1 else None
    if df is True:
        terminal_reason = (
            None if terminal_attempt else "second_serve_attempt_unresolved"
        )
        terminal_id = next(
            (
                shot.id
                for shot in shots
                if terminal_attempt and shot.attempt == terminal_attempt
            ),
            None,
        )
    ace, return_result, return_evidence = _return_result(
        shots, links, legal_shot, terminal_id, cause, df, point_server, point_winner
    )
    if cause_route == ConfirmationRoute.RULE_TERMINAL and ace is None:
        # The state machine classifies every ending, and only an unreturned
        # serve is an ace. A named serve that S2 contradicts stays unknown.
        deciding = point["evidence_json"].get("deciding_contact_ball_event_id")
        if cause != "unreturned" or (
            reviewed_play is None and (sequence_facts is None or terminal_id is not None)
            and not any(shot.id == deciding and shot.role == "serve" for shot in shots)
        ):
            ace = False
    ace_route, return_route = _service_routes(
        point,
        clip,
        events,
        shots,
        legal_shot,
        cause_route,
        df,
        ace,
        return_result,
        return_evidence,
        has_recorded_end=reviewed_play is None or reviewed_play.has_recorded_end,
    )
    gt_ace = (
        outcome_gt.ace
        if outcome_gt is not None and cause_source == OUTCOME_GT_CAUSE_SOURCE
        else None
    )
    if gt_ace is not None and df is not True:
        assert outcome_gt is not None
        # The GT reviews the whole point, so it settles aces the contacts leave open.
        if ace is not None and ace != gt_ace:
            diagnostics.append(
                {
                    "reason": "outcome_gt_ace_conflict",
                    "label_id": outcome_gt.label["id"],
                    "derived_ace": ace,
                }
            )
            ace, ace_route = None, None
        else:
            ace, ace_route = gt_ace, ConfirmationRoute.GT_TERMINAL
    unreturned, unreturned_id = _unreturned(shots, links, terminal_id, cause, df)
    contacts, completed = _rally(
        point, clip, legal_shot, end, events, shots, terminal_id, cause, df
    )
    serving_players = {
        shot.attribution.player
        for shot in shots
        if shot.role == "serve"
        and shot.context_hold is None
        and shot.attribution.team == server
        and shot.attribution.player is not None
    }
    receiving_team = other_side(server) if server else None
    designated = only_known(
        attempt["evidence_json"].get("designated_receiver_global_id")
        for attempt in attempts
    )
    serve_frame = next(
        (shot.event["frame"] for shot in shots if shot.role == "serve"),
        point["start_frame"],
    )
    if designated is None and serve_frame is not None:
        designated = reader.singles_receiver(
            point["clip_id"], serve_frame, receiving_team
        )
    diagnostics.extend(
        conflict
        for shot in shots
        if (conflict := _landing_diagnostic(shot, geometry.get(shot.id))) is not None
    )
    terminal_events = {
        event_id
        for shot in shots
        if shot.id == terminal_id
        for event_id in (shot.id, *shot.evidence_event_ids)
    }
    terminal_attempt_ids = set(reviewed_faults if df is True and reviewed_df else ())
    if terminal_attempt is not None:
        terminal_attempt_ids.add(terminal_attempt["id"])
        terminal_events.update(
            terminal_attempt["evidence_json"].get("evidence_ball_event_ids", ())
        )
    coverage, coverage_estimates = _point_contact_coverage(
        {**point, "end_frame": end} if sequence_facts is not None else point,
        clip, events, best_estimate=best_estimate,
    )
    ace_estimates = tuple(item for shot in shots if shot.id in return_evidence for item in shot.role_estimates)
    if ace_route == ConfirmationRoute.COVERED_SERVICE_POINT and legal_shot is not None:
        ace_estimates += inactive_support(clip, _bounds(legal_shot.event)[0], point["end_frame"])
    server_estimates: tuple[EstimatedInput, ...] = ()
    if roles is not None and roles.server is not None:
        opening = next(event for event in events if event["id"] == roles.server_contact_id)
        server_estimates = (
            *roles.server.player_estimates, *roles.server.pair_estimates, *contact_estimates(opening),
        )
    return PointFacts(
        row=point,
        clip=clip,
        shots=tuple(shots),
        attempts=attempts,
        pairs=pair_teams,
        pair_assignment_ids=pair_ids,
        confirmed_outcome=confirmed,
        reviewed_play=reviewed_play,
        play_inputs=play_inputs,
        contact_coverage_reason=coverage,
        coverage_estimates=coverage_estimates,
        rally_estimates=inactive_support(clip, _bounds(legal_shot.event)[0], end)
        if contacts and legal_shot is not None and end is not None else (),
        ace_estimates=ace_estimates,
        winner=winner,
        server=server,
        cause=cause,
        cause_source=cause_source,
        cause_route=cause_route,
        cause_unknown_reason=cause_unknown_reason,
        outcome_gt=outcome_gt.ref
        if outcome_gt is not None and outcome_gt.hold is None
        else None,
        outcome_gt_hold=outcome_gt.hold if outcome_gt is not None else None,
        assessment=assessment,
        terminal_shot_id=terminal_id,
        terminal_serve_attempt_id=terminal_attempt["id"] if terminal_attempt else None,
        terminal_event_ids=tuple(sorted(terminal_events)),
        terminal_attempt_ids=tuple(sorted(terminal_attempt_ids)),
        terminal_reason=terminal_reason,
        server_player=(roles.server.player if roles.server is not None else None)
        if roles is not None else (
            sequence_facts["server_player"]["confirmed"]
            if sequence_facts is not None else only_known(serving_players)
        ),
        server_player_hold=roles.server_hold if roles is not None else None,
        server_estimates=server_estimates,
        server_contact_id=roles.server_contact_id if roles is not None else None,
        server_pair_assignment_ids=roles.server.pair_ids if roles is not None and roles.server is not None else (),
        receiver_player=(
            sequence_facts["receiver_player"]["confirmed"] if sequence_facts is not None else designated
        ),
        double_fault=df,
        double_fault_route=double_fault_route,
        ace=ace,
        ace_route=ace_route,
        return_in_play=return_result,
        return_route=return_route,
        return_evidence_ids=return_evidence,
        unreturned=unreturned,
        unreturned_shot_id=unreturned_id,
        rally_contact_ids=contacts,
        rally_completed_ids=completed,
        rally_start_gt=legal_serve_gt_ref(legal) if contacts else None,
        diagnostics=tuple(diagnostics),
    )


def _gt_cause(
    cause: TerminalCause | None,
    source: str | None,
    outcome_gt: PointOutcomeGt | None,
    diagnostics: list[dict[str, Any]],
) -> tuple[TerminalCause | None, str | None, str | None]:
    """Combine the store's cause with an admitted GT cause without overriding manual review."""
    if outcome_gt is None:
        return cause, source, None
    gt_cause = outcome_gt.cause
    if gt_cause is None:
        return cause, source, None if cause is not None else outcome_gt.unknown_reason
    if cause is None or (source != "manual_confirmed" and cause == gt_cause):
        return gt_cause, OUTCOME_GT_CAUSE_SOURCE, None
    if cause == gt_cause:
        return cause, source, None
    record = {
        "label_id": outcome_gt.label["id"],
        "gt_cause": gt_cause,
        "confirmed_cause": cause,
        "confirmed_source": source,
    }
    if source == "manual_confirmed":
        diagnostics.append(
            {"reason": "terminal_gt_conflicts_with_manual_cause", **record}
        )
        return cause, source, None
    diagnostics.append({"reason": CAUSE_SOURCES_CONFLICT, **record})
    return None, None, CAUSE_SOURCES_CONFLICT


def _return_result(
    shots: Sequence[ShotFacts],
    links: list[tuple[int, int]],
    legal_shot: ShotFacts | None,
    terminal_id: int | None,
    cause: TerminalCause | None,
    df: bool | None,
    server: Side | None,
    winner: Side | None,
) -> tuple[bool | None, bool | None, tuple[int, ...]]:
    if df is True:
        return False, None, ()
    if legal_shot is None:
        return None, None, ()
    target = next((second for first, second in links if first == legal_shot.id), None)
    returned = next((shot for shot in shots if shot.id == target), None)
    evidence = (legal_shot.id,)
    if returned is not None and returned.role == "return":
        result = None
        if returned.immediate == "legal":
            result = True
        elif returned.immediate in SHOT_ERRORS:
            result = False
        return False, result, (*evidence, returned.id)
    if cause == "unreturned" and terminal_id == legal_shot.id and winner == server:
        return True, False, evidence
    if winner is not None and server is not None and winner != server:
        return False, None, evidence
    return None, None, evidence


def _unreturned(
    shots: Sequence[ShotFacts],
    links: Sequence[tuple[int, int]],
    terminal_id: int | None,
    cause: TerminalCause | None,
    df: bool | None,
) -> tuple[bool | None, int | None]:
    if df is True:
        return False, None
    if terminal_id is None:
        return None, None
    if cause == "unreturned":
        return True, terminal_id
    if cause in SHOT_ERRORS:
        previous = next(
            (first for first, second in links if second == terminal_id), None
        )
        if previous is not None and any(
            shot.id == previous and shot.immediate in ("legal", "in") for shot in shots
        ):
            return True, previous
    return None, None
