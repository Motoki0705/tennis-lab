"""Evaluate the documented DB-QA evidence exclusions on ledger records."""

from __future__ import annotations

from collections.abc import Iterator

from src.tasks.event_vlm.db_qa.generator import (
    FIXED_BOUNCE_BOUNDARY_MARGIN_S,
    FIXED_BOUNCE_WINDOW_AFTER_S,
)
from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import FactKind, FactLedger, FactRecord

_LANDING_FACTS = frozenset(
    (
        FactKind.LANDING_RESULT,
        FactKind.LANDING_COURSE,
        FactKind.LANDING_LANE,
        FactKind.LANDING_DEPTH,
    )
)
_CONTACT_FACTS = frozenset((FactKind.CONTACT_KIND, FactKind.CONTACT_SUBTYPE))


def _landing_exclusions(
    row: FactRecord,
    geometry: Record,
    event: Record,
    clip: Record,
) -> Iterator[str]:
    if geometry["landing_source_kind"] != "observed":
        yield "landing_not_observed"
        return
    if row.kind != FactKind.LANDING_RESULT:
        return
    if geometry["landing_result"] == "uncertain":
        yield "landing_result_uncertain"
    if geometry["landing_result"] == "out_both":
        yield "landing_result_not_in_qa_vocabulary"
    frame = event["frame"]
    fps = clip["fps"]
    stop = min(clip["num_frames"], frame + round(FIXED_BOUNCE_WINDOW_AFTER_S * fps) + 1)
    actual_end = (stop - 1 - frame) / fps
    bounce = geometry["first_bounce_time_s"]
    contact = geometry["contact_time_s"]
    if (
        geometry["first_bounce_frame"] is not None
        and bounce is not None
        and abs(bounce - (event["time_s"] if contact is None else contact) - actual_end)
        <= FIXED_BOUNCE_BOUNDARY_MARGIN_S
    ):
        yield "bounce_near_fixed_window_boundary"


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
        reasons: list[str] = []
        if row.kind in _CONTACT_FACTS and event is not None:
            if event["adopted_in_v4"] is not True:
                reasons.append("contact_not_adopted_in_v4")
            if not event["in_point"]:
                reasons.append("contact_outside_point")
            if event["status"] not in ("certain", "probable", "uncertain") or (
                event["kind"] is None or event["subtype"] is None
            ):
                reasons.append("contact_label_missing")
        elif (
            row.kind in _LANDING_FACTS
            and event is not None
            and (event["adopted_in_v4"] is True and event["in_point"])
        ):
            reasons.extend(
                _landing_exclusions(
                    row, geometry[source.row_id], event, clips[row.subject.clip_db_id]
                )
            )
        elif (
            row.kind == FactKind.SERVE_RESULT
            and source.table == "point_outcome_gt_serve_attempts"
        ):
            if (attempt := attempts.get(source.row_id)) is not None:
                if (
                    attempt["result"] not in ("in", "fault", "let")
                    or attempt["result_basis"] == "unknown"
                ):
                    reasons.append("gt_serve_result_unknown")
                elif event is None:
                    reasons.append("gt_serve_event_unbound")
        elif (
            row.kind == FactKind.TERMINAL_CAUSE
            and source.table == "point_outcome_gt_labels"
        ):
            if (label := labels.get(source.row_id)) is not None:
                if (
                    label["winner_consistency"] == "conflict"
                    or label["undetermined_reason"]
                ):
                    reasons.append("gt_terminal_cause_held")
                if label["terminal_cause"] in ("unknown", "other"):
                    reasons.append("gt_terminal_cause_unknown_or_other")
                elif label["terminal_cause"] not in (
                    "net_error",
                    "out_long",
                    "out_wide",
                    "unreturned",
                    "double_fault",
                ):
                    reasons.append("gt_terminal_cause_not_in_qa_vocabulary")
        if reasons:
            result[row.id] = tuple(reasons)
    return result
