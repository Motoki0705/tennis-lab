"""Bind decisive S4 observations and compare them with reviewed line evidence."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.tennis_scene.analytics.geometry import SERVE_SUBTYPES
from src.tennis_scene.analytics.outcome_gt.vocabulary import GT_SOURCE_KINDS
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.tennis_scene.analytics.statistics_outcome_gt import attempt_gt_ref
from src.tennis_scene.analytics.statistics_outcomes import OUT_CAUSES, ShotFacts

if TYPE_CHECKING:
    from src.tennis_scene.analytics.statistics_inputs import Contact


@dataclass(frozen=True)
class GeometryLineCall:
    result: str
    shot_geometry_ids: tuple[int, ...]


def geometry_line_evidence(
    views: Iterable[ShotFacts], geometry: Mapping[int, Row]
) -> tuple[GeometryLineCall | None, str | None]:
    calls: dict[str, set[int]] = {}
    holds = set()
    for view in views:
        if view.excluded is not None or view.context_hold is not None or view.event["status"] != "certain":
            continue
        row = geometry.get(view.id)
        if row is None or row["landing_source_kind"] != "observed":
            continue
        serve_region = view.event["subtype"] in SERVE_SUBTYPES
        expected = "service_box" if serve_region else "opponent_half"
        if row["quality_json"].get("landing_region") != expected or (view.role == "serve") != serve_region:
            holds.add("geometry_line_call_region_unverified")
            continue
        call = row["landing_result"]
        if call == "uncertain":
            holds.add("geometry_line_call_uncertain")
        elif call in ("in", *OUT_CAUSES):
            calls.setdefault(call, set()).add(row["id"])
    if len(calls) > 1:
        return None, "overlapping_geometry_line_call_conflict"
    if calls:
        result, ids = next(iter(calls.items()))
        return GeometryLineCall(result, tuple(sorted(ids))), None
    return None, next(iter(holds)) if len(holds) == 1 else "geometry_line_call_unavailable"


def annotated_landing_call(shot: ShotFacts) -> tuple[str, ConfirmationRoute] | None:
    """Map a bound annotation outcome onto the landing decision it supports."""
    route = shot.immediate_route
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


def compare_geometry_line_calls(
    contacts: Iterable[Contact], clips: Mapping[int, Row], line_sources: tuple[str, ...]
) -> Row:
    """Compare eligible physical contacts with their selected GT or review evidence."""
    counts = {
        kind: dict(agreement=0, disagreement=0, in_out_disagreement=0)
        for kind in ("outcome_gt", "manual_confirmed")
    }
    disagreements = []
    for contact in contacts:
        geometry = contact.reference_line_call
        if geometry is None or contact.eligibility_reason is not None:
            continue
        seen: set[tuple[str, int | None, str]] = set()
        for shot in contact.views:
            source = shot.immediate_source
            if source is None or source not in line_sources or shot.excluded is not None or shot.context_hold is not None:
                continue
            reference = annotated_landing_call(shot)
            if reference is None or (source != "manual_confirmed" and source not in GT_SOURCE_KINDS):
                continue
            result, route = reference
            ref = shot.outcome_gt or (attempt_gt_ref(shot.attempt) if shot.attempt is not None else None)
            label_id = ref.label_id if ref is not None else None
            key = (source, label_id, result)
            if key in seen:
                continue
            seen.add(key)
            kind = "manual_confirmed" if source == "manual_confirmed" else "outcome_gt"
            if result == geometry.result:
                counts[kind]["agreement"] += 1
                continue
            counts[kind]["disagreement"] += 1
            if (result == "in") != (geometry.result == "in"):
                counts[kind]["in_out_disagreement"] += 1
            disagreements.append({
                "clip_id": clips[shot.event["clip_id"]]["clip_id"],
                "frame": shot.event["frame"],
                "ball_event_id": shot.id,
                "source_event_id": shot.event["source_event_id"],
                "canonical_ball_event_id": contact.id,
                "shot_geometry_ids": list(geometry.shot_geometry_ids),
                "geometry_result": geometry.result,
                "reference_result": result,
                "reference_route": route.value,
                "reference_source": source,
                "outcome_gt_label_id": label_id,
                "outcome_gt_confidence": ref.confidence if ref is not None else None,
                "serve_attempt_id": shot.attempt["id"] if shot.attempt is not None else None,
            })
    return {"by_source": counts, "disagreements": disagreements}
