"""Bind audit point references before reading their answers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.sequence_outcomes import (
    SEQUENCE_BINDING,
    bind_sequence_point,
)
from src.tennis_scene.analytics.statistics_attribution import group_rows
from src.utils.tennis_scoring import Side


@dataclass(frozen=True)
class PointReference:
    point_id: int | None
    label: Record | None
    score: Record | None
    hold_reason: str | None
    first_server: Side | None = None
    score_hold_reason: str | None = None


def _score_row(points: Sequence[Record], label: Record | None) -> Record | None:
    binding = (
        label["evidence_json"].get(SEQUENCE_BINDING) if label is not None else None
    )
    if binding is not None and binding.get("score") and not binding.get("hold_reason"):
        assert label is not None
        return {
            "table": "point_outcome_gt_labels",
            "row_id": label["id"],
            **binding["score"],
        }

    key = label["match_point_key"] if label is not None else None
    scores = [
        point
        for point in points
        if point["score_status"] == "confirmed"
        and point["score_source"] == "projects_json"
        and (key is None or point["match_point_key"] == key)
    ]
    if len(scores) != 1:
        return None
    [point] = scores
    return {
        "table": "points",
        "row_id": point["id"],
        "match_point_key": point["match_point_key"],
        "winner_team": point["winner_team"],
        "server_team": point["server_team"],
        "score_before": point["score_before_json"],
        "score_after": point["score_after_json"],
    }


def _opening_contacts(tables: Tables, labels: Mapping[int, Record]) -> dict[int, str]:
    events = {row["id"]: row["source_event_id"] for row in tables["ball_events"]}
    attempts = group_rows(tables["point_outcome_gt_serve_attempts"], "label_id")
    result = {}
    for clip, label in labels.items():
        if rows := attempts.get(label["id"]):
            first = min(rows, key=lambda row: row["attempt_index"])
            if (source := events.get(first["ball_event_id"])) is not None:
                result[clip] = source
    return result


def point_references(
    target: Tables,
    truth: Tables,
    labels: Mapping[int, Record],
) -> dict[int, PointReference]:
    """Bind by persisted point identity, sequence opening contact or oracle boundaries."""
    ref_clips = {row["clip_id"]: row for row in truth["clips"]}
    target_points = group_rows(target["points"], "clip_id")
    truth_points = group_rows(truth["points"], "clip_id")
    projections = group_rows(target.get("match_sequence_points", ()), "clip_id")
    runs = {
        row["match_context_id"]: row["settings"]
        for row in target.get("match_sequence_runs", ())
    }
    event_sources = {row["id"]: row["source_event_id"] for row in target["ball_events"]}
    ref_openings = _opening_contacts(truth, labels)
    first_servers = {
        row["id"]: row["first_server"] for row in truth.get("match_contexts", ())
    }
    [ingest] = target["ingest_runs"]
    mode = ingest["summary_json"].get("input_mode", "gt")
    oracle = (
        mode == "auto" and ingest["summary_json"].get("oracle_clip_boundaries") is True
    )
    result = {}
    for target_clip in target["clips"]:
        clip_id = target_clip["id"]
        ref_clip = ref_clips[target_clip["clip_id"]]
        ref_id = ref_clip["id"]
        label = labels.get(ref_id)
        score = _score_row(truth_points.get(ref_id, ()), label)
        if label is None and score is None:
            continue

        first_server: Side | None = None
        score_hold = None
        if mode == "annotated_sequence":
            settings = runs.get(target_clip["match_context_id"], {})
            opening = settings.get("opening_evidence", {})
            link = bind_sequence_point(
                list(projections.get(clip_id, ())),
                event_sources,
                ref_openings.get(ref_id),
                opening_verified=settings.get("opening") == "first_server_a"
                and opening.get("end") in (-1, 1)
                and opening.get("source_event_id") is not None,
            )
            point_id, hold = link.point_id, link.hold_reason
            if score is not None and score["table"] == "points":
                first_server = first_servers.get(ref_clip["match_context_id"])
                if first_server not in ("A", "B"):
                    score_hold = "reference_first_server_unresolved"
        else:
            points = target_points.get(clip_id, ())
            key = (
                label["match_point_key"]
                if label is not None
                else (score or {}).get("match_point_key")
            )
            matches = (
                list(points)
                if oracle
                else [
                    point
                    for point in points
                    if key is not None and point["match_point_key"] == key
                ]
            )
            point_id = matches[0]["id"] if len(matches) == 1 else None
            hold = (
                None
                if point_id is not None
                else (
                    "reference_point_ambiguous"
                    if matches
                    else "reference_point_unmatched"
                )
            )
        result[clip_id] = PointReference(
            point_id, label, score, hold, first_server, score_hold
        )
    return result
