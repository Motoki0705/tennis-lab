"""Read the supported Auto score paths from persisted transitions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import getitem
from typing import Any

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Projection
from src.tennis_scene.analytics.facts.contracts import Candidate, FactSource, SourceKind
from src.tennis_scene.analytics.point_outcome.auto_score import SCORE_EVIDENCE
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    ScoreCandidate,
    ScoreTransition,
    ranked_score_transitions,
)

_FIELDS = {
    "server_team": ("server",),
    "winner_team": ("winner",),
    "score_before": ("before", "count"),
    "score_after": ("after", "count"),
}


def auto_transition_value(transition: Record, field: str) -> Any:
    path = _FIELDS.get(field)
    return reduce(getitem, path, transition) if path is not None else None


def auto_point_order(clip: Record, point: Record) -> tuple[int, float, float, str, int, int]:
    return (
        clip["match_context_id"],
        clip["global_start_sec"],
        clip["global_end_sec"],
        clip["clip_id"],
        point["start_frame"] or 0,
        point["id"],
    )


@dataclass(frozen=True)
class SelectedAutoPoint:
    point_id: int
    transitions: tuple[tuple[int, Record], ...]
    observation_weighted: bool
    tied: bool

    def candidate(self, field: str) -> Candidate | None:
        path = _FIELDS.get(field)
        if path is None:
            return None
        index = self.transitions[0][0]
        values = [auto_transition_value(row, field) for _, row in self.transitions]
        if any(value != values[0] for value in values[1:]):
            return None
        source = FactSource(
            "points",
            self.point_id,
            SourceKind.AUTO_SCORE,
            f"evidence_json/{SCORE_EVIDENCE}/transitions/{index}/{'/'.join(path)}",
        )
        return Candidate(values[0], source)

    def evidence(self) -> Record:
        if not self.observation_weighted and len(self.transitions) == 1:
            return {"method": "persisted_order", "transition_index": self.transitions[0][0]}
        return {
            "method": "observation_weighted",
            "transition_indices": [index for index, _ in self.transitions],
        }


def selected_auto_points(projection: Projection) -> dict[int, SelectedAutoPoint]:
    auto = [
        point
        for point in projection.points.values()
        if SCORE_EVIDENCE in point["evidence_json"]
    ]
    picked: dict[int, SelectedAutoPoint] = {}
    states: dict[int, set[ScoreCandidate]] = {}
    stopped = set()
    for point in sorted(auto, key=lambda row: auto_point_order(projection.clips[row["clip_id"]], row)):
        match = projection.clips[point["clip_id"]]["match_context_id"]
        evidence = point["evidence_json"][SCORE_EVIDENCE]
        stored = evidence.get("transitions", ())
        if not stored:
            stopped.add(match)
            continue
        if match in stopped:
            raise ValueError("Candidate score transitions resume after a hold")
        edges = tuple(ScoreTransition.from_record(row) for row in stored)
        weights = None if projection.frozen_policy else evidence.get("transition_weights")
        previous = states.get(match)
        selected = ranked_score_transitions(edges, previous, weights)
        states[match] = {edge.after for _, edge in selected}
        picked[point["id"]] = SelectedAutoPoint(
            point["id"],
            tuple((index, stored[index]) for index, _ in selected),
            weights is not None,
            len(selected) > 1 if weights is not None else sum(
                previous is None or edge.before in previous for edge in edges
            ) > 1,
        )
    return picked
