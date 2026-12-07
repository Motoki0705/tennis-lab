"""Attach the held-fact explanation after decisions and predictions have been set."""

from __future__ import annotations

from dataclasses import replace
from graphlib import TopologicalSorter

from src.tennis_scene.analytics.events import REFINED_SOURCE
from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import (
    Decision,
    FactKind,
    FactRecord,
    PredictionSelection,
)
from src.tennis_scene.analytics.facts.observation_origins import (
    missing_trajectory_timing,
    observation_origin,
)
from src.tennis_scene.analytics.facts.point_origins import PointOrigins


def _prediction(fact: FactRecord, observations: Record) -> PredictionSelection | None:
    candidate = fact.prediction
    if candidate is None:
        return None
    if fact.kind == FactKind.SHOT_HITTER:
        margin = observations.get("margin_to_second")
        return PredictionSelection(
            "highest_saved_hitter_score", margin == 0 if margin is not None else False
        )
    if fact.kind in (FactKind.CONTACT_KIND, FactKind.CONTACT_SUBTYPE):
        return PredictionSelection("saved_contact_label", False)
    if (fact.metadata or {}).get("service_box_prediction") is not None:
        return PredictionSelection("unique_service_court_line_call", False)
    if fact.kind == FactKind.SHOT_OUTCOME:
        return PredictionSelection("observed_reply", False)
    method = {
        "quality_json/line_call_nominal": "nominal_line_call",
        "quality_json/landing_analysis_xyz_m": "nominal_landing_position",
        "contact_y_m": "nominal_contact_position",
        "evidence_json/anchors": "unanimous_anchor_vote",
    }.get(candidate.source.field)
    if method is None and candidate.source.kind == "geometry_estimated":
        method = "stored_estimated_value"
    if method is None:
        method = "unique_saved_value"
    return PredictionSelection(method, False)


def attach_hold_origins(projection: Projection, point_origins: PointOrigins) -> None:
    records = projection.records
    by_table: dict[str, dict[int, Record]] = {}
    profiles = {
        row["id"]: row for row in projection.tables.get("court_net_profiles", ())
    }
    reviews = {
        row["id"]: row for row in projection.tables.get("point_outcome_gt_labels", ())
    }
    refinement_windows = {
        (stream["id"], window["source_event_id"]): window
        for stream in projection.tables.get("event_streams", ())
        if stream["producer"] == REFINED_SOURCE
        for window in stream["provenance_json"]["unconfirmed_refinement"]
    }
    # Complete blockers before deriving a dependent record's upstream causes.
    order = TopologicalSorter(
        {fact.id: fact.blocking_dependencies for fact in records.values()}
    ).static_order()
    for fact_id in order:
        fact = records[fact_id]
        if fact.decision != Decision.HELD:
            continue
        assert fact.hold_reason is not None
        table = fact.source.table
        if table not in by_table:
            by_table[table] = {
                row["id"]: row for row in projection.tables.get(table, ())
            }
        row = by_table[table].get(fact.source.row_id)
        if row is not None and missing_trajectory_timing(fact, row):
            records[fact_id] = replace(
                fact,
                hold_origin_missing_reason="trajectory_timing_comparison_unavailable",
            )
            continue
        origin = point_origins.for_fact(fact, fact.hold_reason)
        if origin is None and row is not None:
            origin = observation_origin(
                fact,
                row,
                projection.clips[fact.subject.clip_db_id],
                profiles,
                fact.hold_reason,
            )
        if origin is None:
            records[fact_id] = replace(
                fact,
                hold_origin_missing_reason=(
                    "source_evidence_unavailable"
                    if row is None
                    else "unsupported_hold_source"
                ),
            )
            continue
        if origin.stage == "human_serve_review" and row is not None:
            label = reviews.get(row.get("label_id"))
            if label is not None:
                origin.observations["review"] = {
                    "label_id": label["id"],
                    "confidence": label["confidence"],
                    "label_source_kind": label["label_source_kind"],
                }
        if table == "ball_events" and row is not None and (
            window := refinement_windows.get(
                (row.get("event_stream_id"), row["source_event_id"])
            )
        ) is not None:
            origin.observations["unconfirmed_contact_refinement"] = window
        causes = set(origin.upstream_reason_codes)
        for blocker in fact.blocking_dependencies:
            upstream = records[blocker]
            if upstream.hold_origin is not None:
                causes.update(upstream.hold_origin.upstream_reason_codes)
            elif upstream.hold_reason is not None:
                causes.add(upstream.hold_reason)
        records[fact_id] = replace(
            fact,
            hold_origin=replace(
                origin,
                upstream_reason_codes=tuple(sorted(causes)),
                prediction_selection=origin.prediction_selection
                or _prediction(fact, origin.observations),
            ),
            hold_origin_missing_reason=None,
        )
