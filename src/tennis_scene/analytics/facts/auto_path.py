"""Read the selected Auto score path from its persisted, ordered edges."""

from __future__ import annotations

from dataclasses import dataclass

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import Candidate, FactSource, SourceKind
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    ScoreCandidate,
    ScoreTransition,
    select_score_transition,
)

_FIELDS = {
    "server_team": ("server",),
    "winner_team": ("winner",),
    "score_before": ("before", "count"),
    "score_after": ("after", "count"),
}


@dataclass(frozen=True)
class SelectedAutoPoint:
    point_id: int
    index: int
    transition: Record

    def candidate(self, field: str) -> Candidate | None:
        path = _FIELDS.get(field)
        if path is None:
            return None
        value = self.transition
        for key in path:
            value = value[key]
        source = FactSource(
            "points",
            self.point_id,
            SourceKind.AUTO_SCORE,
            f"evidence_json/{SCORE_EVIDENCE}/transitions/{self.index}/{'/'.join(path)}",
        )
        return Candidate(value, source)

    def evidence(self) -> Record:
        return {"method": "persisted_order", "transition_index": self.index}


def selected_auto_points(projection: Projection) -> dict[int, SelectedAutoPoint]:
    def order(point: Record) -> tuple[int, float, float, str, int, int]:
        clip = projection.clips[point["clip_id"]]
        return (
            clip["match_context_id"],
            clip["global_start_sec"],
            clip["global_end_sec"],
            clip["clip_id"],
            point["start_frame"] or 0,
            point["id"],
        )

    auto = [
        point
        for point in projection.points.values()
        if SCORE_EVIDENCE in point["evidence_json"]
    ]
    picked: dict[int, SelectedAutoPoint] = {}
    states: dict[int, ScoreCandidate] = {}
    stopped = set()
    for point in sorted(auto, key=order):
        match = projection.clips[point["clip_id"]]["match_context_id"]
        stored = point["evidence_json"][SCORE_EVIDENCE].get("transitions", ())
        if not stored:
            stopped.add(match)
            continue
        if match in stopped:
            raise ValueError("Candidate score transitions resume after a hold")
        edges = tuple(ScoreTransition.from_record(row) for row in stored)
        index, edge = select_score_transition(edges, states.get(match))
        states[match] = edge.after
        picked[point["id"]] = SelectedAutoPoint(point["id"], index, stored[index])
    return picked
