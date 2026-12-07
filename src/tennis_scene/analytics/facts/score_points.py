"""Stable point references and saved score states for the fact and scene exports."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.auto_path import (
    auto_point_order,
    auto_transition_value,
)
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import FactRecord
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE

SEQUENCE_POINTS = "match_sequence_points"
SCORE_CHAIN_INTERRUPTED = "score_chain_interrupted"
_SCORE_FIELDS = {
    "score_before": "score_before_json",
    "score_after": "score_after_json",
    "winner_team": "winner_team",
}


class ScorePoints:
    def __init__(self, tables: Tables) -> None:
        self.sequence = {row["id"]: row for row in tables.get(SEQUENCE_POINTS, ())}
        by_point: dict[int, list[int]] = defaultdict(list)
        for row in self.sequence.values():
            if row["point_id"] is not None:
                by_point[row["point_id"]].append(row["id"])
        self.by_point = dict(by_point)
        self.auto = {
            row["id"]: row
            for row in tables.get("points", ())
            if SCORE_EVIDENCE in row["evidence_json"]
        }
        self.empty_auto_clips = {
            clip["id"]: clip
            for clip in tables.get("clips", ())
            if SCORE_EVIDENCE in clip.get("metadata_json", {})
        }
        self.single_point_runs = {
            row["id"]
            for row in tables.get("match_sequence_runs", ())
            if row["settings"].get("sequence_rules") == "bounded_single_point"
        }

    def key(self, fact: FactRecord) -> tuple[str, int] | None:
        point_id = fact.subject.point_id
        seq_id = (fact.metadata or {}).get("sequence_point_id")
        if fact.source.table == SEQUENCE_POINTS:
            seq_id = fact.source.row_id
        if seq_id is not None:
            return SEQUENCE_POINTS, seq_id
        if point_id is None:
            return None
        choices = self.by_point.get(point_id, ())
        if len(choices) == 1:
            return SEQUENCE_POINTS, choices[0]
        if len(choices) > 1 and fact.subject.source_event_id is not None:
            matches = [
                index
                for index in choices
                if fact.subject.source_event_id
                in self.sequence[index]["evidence"].get("member_source_event_ids", ())
            ]
            if len(matches) == 1:
                return SEQUENCE_POINTS, matches[0]
        return ("points", point_id) if point_id in self.auto else None

    def _auto_timeline(
        self, clips: dict[int, Record]
    ) -> Iterable[tuple[str, Record, Record]]:
        rows = [
            ("points", point, clips[point["clip_id"]]) for point in self.auto.values()
        ]
        rows.extend(("clips", clip, clip) for clip in self.empty_auto_clips.values())
        return sorted(
            rows,
            key=lambda item: auto_point_order(
                item[2],
                {
                    **item[1],
                    "start_frame": item[1].get("start_frame"),
                },
            ),
        )

    def auto_stops(self, clips: dict[int, Record]) -> dict[int, Record]:
        """Use the saved first stop in each score prefix, including empty clips."""
        stops: dict[int, Record] = {}
        interrupted = {}
        for table, row, clip in self._auto_timeline(clips):
            reason = _auto_score_evidence(table, row).get("hold_reason")
            match = clip["match_context_id"]
            if (
                reason == SCORE_CHAIN_INTERRUPTED
                and table == "points"
                and match in stops
            ):
                interrupted[row["id"]] = stops[match]
            elif reason and reason != SCORE_CHAIN_INTERRUPTED:
                stops.setdefault(
                    match, {"point_ref": f"{table}/{row['id']}", "hold_reason": reason}
                )
        return interrupted

    def scenes(self, clips: dict[int, Record]) -> dict[str, Record]:
        groups: dict[tuple[str, int], list[tuple[str, Record, Record]]] = defaultdict(
            list
        )
        for row in self.sequence.values():
            groups[SEQUENCE_POINTS, row["sequence_run_id"]].append(
                (SEQUENCE_POINTS, row, clips[row["clip_id"]])
            )
        for table, row, clip in self._auto_timeline(clips):
            groups["auto", clip["match_context_id"]].append((table, row, clip))

        result = {}
        for (series, group), rows in groups.items():
            sequence = series == SEQUENCE_POINTS
            if sequence:
                rows.sort(
                    key=lambda item: auto_point_order(
                        item[2],
                        {**item[1], "start_frame": item[1]["anchor_frame"]},
                    )
                )
            slots: list[list[str]] = []
            slot_by_clip: dict[int, list[str]] = {}
            for table, row, clip in rows:
                key = f"{table}/{row['id']}"
                frame = row.get("anchor_frame") if sequence else row.get("start_frame")
                if sequence and group in self.single_point_runs:
                    if clip["id"] not in slot_by_clip:
                        slots.append(slot_by_clip.setdefault(clip["id"], []))
                    slots_for_point = slot_by_clip[clip["id"]]
                else:
                    slots_for_point = []
                    slots.append(slots_for_point)
                slots_for_point.append(key)
                result[key] = {
                    "clip_id": clip["clip_id"],
                    "split": clip["split"],
                    "frame": frame,
                    "match_context_id": clip["match_context_id"],
                    "sequence_run_id": group if sequence else None,
                    **_score_state(table, row),
                }
                if table == "clips":
                    result[key].update(
                        entry_kind="missing_point",
                        point_inference=clip["metadata_json"].get("point_inference"),
                        score_hold_reason=_auto_score_evidence(table, row).get(
                            "hold_reason"
                        ),
                    )
            for index, slot in enumerate(slots):
                previous = slots[index - 1] if index else []
                following = slots[index + 1] if index + 1 < len(slots) else []
                for key in slot:
                    result[key].update(
                        previous_point_id=previous[0] if len(previous) == 1 else None,
                        next_point_id=following[0] if len(following) == 1 else None,
                        previous_point_ids=previous,
                        next_point_ids=following,
                        alternative_point_ids=[
                            alternative for alternative in slot if alternative != key
                        ],
                    )
        return result


def _auto_score_evidence(table: str, row: Record) -> Record:
    return row["metadata_json" if table == "clips" else "evidence_json"][SCORE_EVIDENCE]


def _score_state(table: str, row: Record) -> Record:
    if table == SEQUENCE_POINTS:
        return {
            field: {
                "confirmed": row["facts"].get(field, {}).get("confirmed"),
                "candidates": row["facts"].get(field, {}).get("candidates", []),
                "hold_reason": row["facts"].get(field, {}).get("hold_reason"),
            }
            for field in _SCORE_FIELDS
        }
    score = _auto_score_evidence(table, row)
    state = {}
    for field, column in _SCORE_FIELDS.items():
        candidates = []
        for edge in score.get("transitions", ()):
            value = auto_transition_value(edge, field)
            if value is not None and value not in candidates:
                candidates.append(value)
        confirmed = row[column] if table == "points" else None
        state[field] = {
            "confirmed": confirmed,
            "candidates": candidates,
            "hold_reason": score.get("hold_reason") if confirmed is None else None,
        }
    return state
