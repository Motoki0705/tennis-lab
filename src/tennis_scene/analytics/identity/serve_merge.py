"""Merge observations of physical serve attempts within a confirmed MatchPointId."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

Record = dict[str, Any]


@dataclass(frozen=True)
class ServeView:
    row: Record
    source_time_s: float | None
    clip_start_s: float
    clip_end_s: float
    fps: float

    @property
    def manual(self) -> bool:
        return bool(self.row["source_kind"] == "manual_confirmed")


def _same_attempt(left: ServeView, right: ServeView) -> bool:
    if left.row["clip_id"] == right.row["clip_id"]:
        return bool(left.row["ball_event_id"] == right.row["ball_event_id"])
    if left.source_time_s is None or right.source_time_s is None:
        return False
    start = max(left.clip_start_s, right.clip_start_s)
    end = min(left.clip_end_s, right.clip_end_s)
    tolerance = 0.5 / left.fps + 0.5 / right.fps + 1e-9
    return (
        start < end
        and start - 0.5 / left.fps <= left.source_time_s < end + 0.5 / left.fps
        and start - 0.5 / right.fps <= right.source_time_s < end + 0.5 / right.fps
        and abs(left.source_time_s - right.source_time_s) <= tolerance
    )


def _values(group: list[ServeView], field: str, missing: Any) -> set[Any]:
    return {view.row[field] for view in group if view.row[field] != missing}


def _evidence(view: ServeView) -> Record:
    row = view.row
    evidence = row["evidence_json"]
    return {
        "clip_id": row["clip_id"],
        "point_id": row["point_id"],
        "ball_event_id": row["ball_event_id"],
        "source_time_s": view.source_time_s,
        "source_kind": row["source_kind"],
        "source_event_id": evidence.get("source_event_id"),
        "serve_number": row["serve_number"],
        "replay_index": row["replay_index"],
        "result": row["result"],
        "evidence_ball_event_ids": []
        if view.manual
        else evidence.get("evidence_ball_event_ids", []),
        "result_reason": None if view.manual else evidence.get("result_reason"),
    }


def _coalesce(group: list[ServeView]) -> Record:
    # A transitive time match that is inconsistent between two views is
    # insufficient to distinguish the physical attempts.
    ambiguous = any(
        not _same_attempt(a, b)
        for a, b in combinations(
            (view for view in group if view.source_time_s is not None),
            2,
        )
    )
    merged: Record = {}
    conflicts = []
    for field, missing in (
        ("serve_number", None),
        ("replay_index", None),
        ("result", "unknown"),
    ):
        candidates = _values(group, field, missing)
        if len(candidates) > 1:
            conflicts.append(field)
        merged[field] = (
            next(iter(candidates))
            if len(candidates) == 1 and not ambiguous
            else missing
        )
    manual = next((view for view in group if view.manual), None)
    chosen = manual or max(
        group,
        key=lambda view: (
            view.row["result"] != "unknown" and view.row["result"] == merged["result"],
            view.row["serve_number"] is not None,
            len(view.row["evidence_json"].get("evidence_ball_event_ids", ())),
        ),
    )
    row = dict(chosen.row)
    evidence = dict(row["evidence_json"])
    if manual is not None:
        for key in (
            "overlapping_observations",
            "overlapping_conflicts",
            "evidence_ball_event_ids",
        ):
            evidence.pop(key, None)
    if manual is None:
        row.update(merged)
        row["fault_cause"] = row["fault_cause"] if row["result"] == "fault" else None
        for field, reason in (
            ("serve_number", "number_reason"),
            ("replay_index", "replay_reason"),
            ("result", "result_reason"),
        ):
            if ambiguous or field in conflicts:
                evidence[reason] = (
                    "ambiguous_serve_time_match"
                    if ambiguous
                    else "overlapping_serve_evidence_conflict"
                )
            elif row[field] != chosen.row[field]:
                source = next(view for view in group if view.row[field] == row[field])
                evidence[reason] = source.row["evidence_json"][reason]
    if manual is not None:
        evidence.setdefault("manual_attempt_index", row["attempt_index"])
    if len(group) > 1:
        observations = [_evidence(view) for view in group]
        evidence["overlapping_observations"] = observations
        evidence["evidence_ball_event_ids"] = list(
            dict.fromkeys(
                event_id
                for observation in observations
                for event_id in (
                    observation["ball_event_id"],
                    *observation["evidence_ball_event_ids"],
                )
                if event_id is not None
            )
        )
    if conflicts or ambiguous:
        evidence["overlapping_conflicts"] = ["source_time"] if ambiguous else conflicts
    row["evidence_json"] = evidence
    return row


def merge_serve_views(views: list[ServeView]) -> tuple[list[Record], set[int]]:
    """Return one row per observed attempt and any holds for unlinked reviews."""
    timed = sorted(
        (view for view in views if view.source_time_s is not None),
        key=lambda view: (view.source_time_s, view.row["clip_id"], view.manual),
    )
    groups: list[list[ServeView]] = []
    for view in timed:
        matches = [
            group
            for group in groups
            if any(_same_attempt(view, other) for other in group)
        ]
        for group in matches:
            groups.remove(group)
        groups.append([*(other for group in matches for other in group), view])

    holds: set[int] = set()
    suppressed: set[int] = set()
    for manual in (view for view in views if view.source_time_s is None):
        # Unlinked reviews can use a uniquely supported number and replay.
        # Wider matches leave the review intact and hold possible duplicates.
        possible = [
            i
            for i, group in enumerate(groups)
            if all(
                manual.row[field] is None
                or not (values := _values(group, field, None))
                or manual.row[field] in values
                for field in ("serve_number", "replay_index")
            )
        ]
        exact = [
            i
            for i in possible
            if manual.row["serve_number"] is not None
            and _values(groups[i], "serve_number", None) == {manual.row["serve_number"]}
        ]
        if len(possible) == len(exact) == 1 and not any(
            view.manual for view in groups[exact[0]]
        ):
            groups[exact[0]].append(manual)
        else:
            suppressed.update(
                i for i in possible if not any(view.manual for view in groups[i])
            )
            holds.update(view.row["point_id"] for i in possible for view in groups[i])
            groups.append([manual])

    indexed = [
        (i, group, _coalesce(group))
        for i, group in enumerate(groups)
        if i not in suppressed
    ]
    indexed.sort(
        key=lambda item: (
            min(
                (
                    view.source_time_s
                    for view in item[1]
                    if view.source_time_s is not None
                ),
                default=float("inf"),
            ),
            item[0],
        )
    )
    prior_conflict = False
    for i, (_, group, row) in enumerate(indexed):
        evidence = row["evidence_json"]
        evidence["canonical_attempt_index"] = (
            i if any(view.source_time_s is not None for view in group) else None
        )
        if row["source_kind"] == "manual_confirmed":
            continue
        if prior_conflict:
            row.update(serve_number=None, replay_index=None)
            evidence.update(
                number_reason="conflicting_prior_serve_evidence",
                replay_reason="conflicting_prior_serve_evidence",
            )
        prior_conflict |= bool(evidence.get("overlapping_conflicts"))
    return [row for _, _, row in indexed], holds
