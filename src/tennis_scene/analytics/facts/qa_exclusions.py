"""Apply the DB-QA generator's eligibility rules to comparable ledger facts."""

from __future__ import annotations

from src.tasks.event_vlm.db_qa.generator import (
    contact_exclusions,
    gt_serve_result_exclusions,
    gt_terminal_cause_exclusions,
    is_shot_event,
    landing_line_call_exclusions,
    shot_course_exclusions,
)
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import FactKind, FactLedger

_CONTACT_FACTS = frozenset((FactKind.CONTACT_KIND, FactKind.CONTACT_SUBTYPE))


def qa_exclusion_reasons(
    ledger: FactLedger,
    tables: Tables,
    gt_release_id: int | None,
) -> dict[str, tuple[str, ...]]:
    events = {row["id"]: row for row in tables["ball_events"]}
    geometry = {row["id"]: row for row in tables["shot_geometry_features"]}
    clips = {row["id"]: row for row in tables["clips"]}
    labels = {
        row["id"]: row
        for row in tables["point_outcome_gt_labels"]
        if row["release_id"] == gt_release_id
    }
    attempts = {
        row["id"]: row
        for row in tables["point_outcome_gt_serve_attempts"]
        if row["label_id"] in labels
    }
    result = {}
    for row in ledger.records:
        source = row.source
        event = (
            events.get(row.subject.event_id)
            if row.subject.event_id is not None
            else None
        )
        reasons: tuple[str, ...] = ()
        if row.kind in _CONTACT_FACTS and event is not None:
            reasons = contact_exclusions(event)
        elif (
            row.kind in (FactKind.LANDING_RESULT, FactKind.LANDING_COURSE)
            and event is not None
            and is_shot_event(event)
            and not contact_exclusions(event)
        ):
            shot = geometry[source.row_id]
            reasons = (
                landing_line_call_exclusions(
                    shot,
                    shot["first_bounce_frame"],
                    clips[row.subject.clip_db_id]["num_frames"],
                )
                if row.kind == FactKind.LANDING_RESULT
                else shot_course_exclusions(shot)
            )
        elif (
            row.kind == FactKind.SERVE_RESULT
            and source.table == "point_outcome_gt_serve_attempts"
            and (attempt := attempts.get(source.row_id)) is not None
        ):
            reasons = gt_serve_result_exclusions(attempt, events)
        elif (
            row.kind == FactKind.TERMINAL_CAUSE
            and source.table == "point_outcome_gt_labels"
            and (label := labels.get(source.row_id)) is not None
        ):
            reasons = gt_terminal_cause_exclusions(label)
        if reasons:
            result[row.id] = reasons
    return result
