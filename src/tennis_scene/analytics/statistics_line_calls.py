"""Bind decisive S4 observations and compare them with reviewed line evidence."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.outcome_gt.vocabulary import GT_SOURCE_KINDS
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_confirmation import (
    GEOMETRY_LANDING_MISSING,
    ConfirmationRoute,
)
from src.tennis_scene.analytics.statistics_outcome_gt import attempt_gt_ref
from src.tennis_scene.analytics.statistics_outcomes import OUT_CAUSES, ShotFacts

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_inputs import Contact


GEOMETRY_FIRST_SERVE_CONFLICT = "geometry_first_serve_conflicts_with_confirmed_second"
OVERLAPPING_LINE_CONFLICT = "overlapping_geometry_line_call_conflict"


@dataclass(frozen=True)
class GeometryLineCall:
    result: str
    shot_geometry_ids: tuple[int, ...]


def landing_region_matches(view: ShotFacts, row: Row) -> bool:
    serve = view.event["subtype"] in SERVE_SUBTYPES
    expected = "service_box" if serve else "opponent_half"
    region: str | None = row["quality_json"].get("landing_region")
    return region == expected and (view.role == "serve") == serve


def geometry_line_evidence(
    views: Iterable[ShotFacts], geometry: Mapping[int, Row], *, recovered: Set[int] = frozenset(),
) -> tuple[GeometryLineCall | None, str | None]:
    call, hold, _ = geometry_line_decision(views, geometry, recovered=recovered)
    return call, hold


def geometry_line_decision(
    views: Iterable[ShotFacts], geometry: Mapping[int, Row], *, recovered: Set[int],
) -> tuple[GeometryLineCall | None, str | None, tuple[int, ...]]:
    """Keep the contributing rows even when their calls cannot be reconciled."""
    calls: dict[str, set[int]] = {}
    holds = set()
    observed = False
    for view in views:
        if view.excluded is not None or view.context_hold is not None or view.event["status"] != "certain":
            continue
        row = geometry.get(view.id)
        if row is None or (row["landing_source_kind"] != "observed" and row["id"] not in recovered):
            continue
        observed = True
        if not landing_region_matches(view, row):
            holds.add("geometry_line_call_region_unverified")
            continue
        call = row["landing_result"]
        if call == "uncertain":
            holds.add("geometry_line_call_uncertain")
        elif call in ("in", *OUT_CAUSES):
            calls.setdefault(call, set()).add(row["id"])
    ids = tuple(sorted(key for rows in calls.values() for key in rows))
    if len(calls) > 1:
        return None, OVERLAPPING_LINE_CONFLICT, ids
    if calls:
        return GeometryLineCall(next(iter(calls)), ids), None, ids
    if not observed:
        return None, GEOMETRY_LANDING_MISSING, ()
    reason = next(iter(holds)) if len(holds) == 1 else "geometry_line_call_unavailable"
    return None, reason, ()


def annotated_landing_call(shot: ShotFacts) -> tuple[str, ConfirmationRoute] | None:
    """Map a bound annotation outcome onto the landing decision it supports."""
    route = shot.immediate_route
    # A result supplied by S4 must take the same line-call path for in and out.
    if route == ConfirmationRoute.ESTIMATED_REPLY or (
        route == ConfirmationRoute.RULE_SERVE and shot.immediate_source == "geometry" and shot.immediate_estimates
    ):
        return None
    if shot.immediate in OUT_CAUSES:
        assert shot.immediate is not None and route is not None
        return shot.immediate, ConfirmationRoute.REVIEWED_LINE if route == ConfirmationRoute.REVIEWED_TERMINAL else route
    if shot.immediate == "fault" and shot.attempt is not None:
        fault = shot.attempt["fault_cause"]
        if fault in OUT_CAUSES:
            assert route is not None
            return fault, ConfirmationRoute.REVIEWED_LINE if route == ConfirmationRoute.REVIEWED_SERVE else route
    if shot.immediate in ("in", "legal"):
        assert route is not None
        return "in", {
            ConfirmationRoute.REVIEWED_SERVE: ConfirmationRoute.REVIEWED_LINE,
            ConfirmationRoute.REVIEWED_TERMINAL: ConfirmationRoute.TERMINAL_WIN_IMPLIES_IN,
        }.get(route, route)
    return None


def _comparison_references(
    contact: Contact, clips: Mapping[int, Row], line_sources: tuple[str, ...]
) -> dict[str, list[Row]]:
    groups: dict[str, list[Row]] = {}
    for shot in contact.views:
        source = shot.immediate_source
        if source is None or source not in line_sources or shot.excluded is not None or shot.context_hold is not None:
            continue
        if source != "manual_confirmed" and source not in GT_SOURCE_KINDS:
            continue
        reference = annotated_landing_call(shot)
        if reference is None:
            continue
        result, route = reference
        ref = shot.outcome_gt or (attempt_gt_ref(shot.attempt) if shot.attempt is not None else None)
        kind = "manual_confirmed" if source == "manual_confirmed" else "outcome_gt"
        groups.setdefault(kind, []).append({
            "clip_id": clips[shot.event["clip_id"]]["clip_id"],
            "frame": shot.event["frame"],
            "ball_event_id": shot.id,
            "source_event_id": shot.event["source_event_id"],
            "reference_result": result,
            "reference_route": route.value,
            "reference_source": source,
            "outcome_gt_label_id": ref.label_id if ref is not None else None,
            "outcome_gt_confidence": ref.confidence if ref is not None else None,
            "serve_attempt_id": shot.attempt["id"] if shot.attempt is not None else None,
        })
    for second in contact.reference_second_serves:
        ref = attempt_gt_ref(second)
        source = ref.source_kind if ref is not None else second["source_kind"]
        kind = (
            "outcome_gt" if ref is not None else
            "manual_confirmed" if source == "manual_confirmed" else "confirmed_serve_sequence"
        )
        first = contact.views[0]
        groups.setdefault(kind, []).append({
            "clip_id": clips[first.event["clip_id"]]["clip_id"],
            "frame": first.event["frame"],
            "ball_event_id": first.id,
            "source_event_id": first.event["source_event_id"],
            "reference_result": "fault",
            "reference_route": ConfirmationRoute.SECOND_OPPORTUNITY.value,
            "reference_source": source,
            "outcome_gt_label_id": ref.label_id if ref is not None else None,
            "outcome_gt_confidence": ref.confidence if ref is not None else None,
            "second_serve_attempt_id": second["id"],
        })
    return groups


def compare_geometry_line_calls(
    contacts: Iterable[Contact], clips: Mapping[int, Row], line_sources: tuple[str, ...]
) -> Row:
    """Count each physical contact once per reference source category."""
    zero = dict(agreement=0, disagreement=0, in_out_disagreement=0, label_conflict=0)
    counts = {kind: zero.copy() for kind in ("outcome_gt", "manual_confirmed")}
    disagreements = []
    label_conflicts = []
    serve_sequence_conflicts = []
    for contact in contacts:
        geometry = contact.reference_line_call
        if geometry is None or contact.eligibility_reason is not None:
            continue
        details = {
            "canonical_ball_event_id": contact.id,
            "shot_geometry_ids": list(geometry.shot_geometry_ids),
            "geometry_result": geometry.result,
        }
        if contact.reference_second_serves:
            serve_sequence_conflicts.append({
                **details, "reason": GEOMETRY_FIRST_SERVE_CONFLICT,
                "second_serve_attempt_ids": [row["id"] for row in contact.reference_second_serves],
            })
        for kind, refs in _comparison_references(contact, clips, line_sources).items():
            counter = counts.setdefault(kind, zero.copy())
            results = {ref["reference_result"] for ref in refs}
            # A confirmed second serve establishes a fault without an out subtype.
            if results.intersection(OUT_CAUSES):
                results.discard("fault")
            evidence = {**details, "reference_kind": kind, "references": refs}
            if len(results) > 1:
                counter["label_conflict"] += 1
                label_conflicts.append(evidence)
                continue
            result = next(iter(results))
            if result == geometry.result:
                counter["agreement"] += 1
                continue
            counter["disagreement"] += 1
            if (result == "in") != (geometry.result == "in"):
                counter["in_out_disagreement"] += 1
            first_ref = next(ref for ref in refs if ref["reference_result"] == result)
            disagreements.append({**first_ref, **evidence})
    return {
        "by_source": counts,
        "disagreements": disagreements,
        "label_conflicts": label_conflicts,
        "serve_sequence_conflicts": serve_sequence_conflicts,
    }
