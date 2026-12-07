"""Stable point references and saved score states for the fact and scene exports."""

from __future__ import annotations

from collections import defaultdict

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.auto_path import (
    auto_point_order,
    auto_transition_value,
)
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import FactRecord
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE

SEQUENCE_POINTS = "match_sequence_points"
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

    def scenes(self, clips: dict[int, Record]) -> dict[str, Record]:
        groups: dict[tuple[str, int], list[tuple[str, Record]]] = defaultdict(list)
        for table, points in (
            (SEQUENCE_POINTS, self.sequence.values()),
            ("points", self.auto.values()),
        ):
            for row in points:
                clip = clips[row["clip_id"]]
                group = (
                    row["sequence_run_id"]
                    if table == SEQUENCE_POINTS
                    else clip["match_context_id"]
                )
                groups[table, group].append((f"{table}/{row['id']}", row))

        result = {}
        for (table, group), rows in groups.items():
            anchor = "anchor_frame" if table == SEQUENCE_POINTS else "start_frame"
            rows.sort(
                key=lambda item: auto_point_order(
                    clips[item[1]["clip_id"]],
                    {**item[1], "start_frame": item[1][anchor]},
                )
            )
            for index, (key, row) in enumerate(rows):
                clip = clips[row["clip_id"]]
                result[key] = {
                    "clip_id": clip["clip_id"],
                    "split": clip["split"],
                    "frame": row[anchor],
                    "match_context_id": clip["match_context_id"],
                    "sequence_run_id": group if table == SEQUENCE_POINTS else None,
                    "previous_point_id": rows[index - 1][0] if index else None,
                    "next_point_id": rows[index + 1][0]
                    if index + 1 < len(rows)
                    else None,
                    **_score_state(table, row),
                }
        return result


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
    score = row["evidence_json"][SCORE_EVIDENCE]
    state = {}
    for field, column in _SCORE_FIELDS.items():
        candidates = []
        for edge in score.get("transitions", ()):
            value = auto_transition_value(edge, field)
            if value is not None and value not in candidates:
                candidates.append(value)
        confirmed = row[column]
        state[field] = {
            "confirmed": confirmed,
            "candidates": candidates,
            "hold_reason": score.get("hold_reason") if confirmed is None else None,
        }
    return state
