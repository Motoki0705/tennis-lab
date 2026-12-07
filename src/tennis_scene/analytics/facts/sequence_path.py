"""Bind held sequence facts to the practical path and its saved evidence."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.auto_path import SelectedAutoPoint
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import Candidate, FactSource, SourceKind
from src.tennis_scene.analytics.point_outcome.sequence.selection import (
    PLAYER_WEIGHT,
    REPAIR_WEIGHT,
    most_likely_transitions,
)


@dataclass(frozen=True)
class SelectedPoint:
    transition: Record
    option: Record

    def candidate(self, field: str, event: str | None = None) -> Candidate | None:
        if event is None:
            value = self.transition["facts"].get(field)
            source = FactSource(
                "match_sequence_transitions",
                self.transition["id"],
                SourceKind.MATCH_SEQUENCE,
                f"facts/{field}",
            )
            return Candidate(value, source) if value is not None else None
        for index, delivery in enumerate(self.option["evidence"]["serves"]):
            attempt = delivery["attempt"]
            if attempt["source_event_id"] == event and attempt[field] not in (
                None,
                "unknown",
            ):
                source = FactSource(
                    "match_sequence_options",
                    self.option["id"],
                    SourceKind.MATCH_SEQUENCE,
                    f"evidence/serves/{index}/attempt/{field}",
                )
                return Candidate(attempt[field], source)
        return None

    def evidence(self) -> Record:
        return {
            "method": "most_likely_path",
            "sequence_run_id": self.option["sequence_run_id"],
            "option_id": self.option["id"],
            "transition_id": self.transition["id"],
            "cost": self.transition["evidence"]["cost"],
            "weights": {"players": PLAYER_WEIGHT, "repairs": REPAIR_WEIGHT},
        }


def selected_points(tables: Tables, *, frozen_policy: bool = False) -> dict[int, SelectedPoint]:
    by_run: dict[int, list[Record]] = defaultdict(list)
    for edge in tables.get("match_sequence_transitions", ()):
        by_run[edge["sequence_run_id"]].append(edge)
    options = {row["id"]: row for row in tables.get("match_sequence_options", ())}
    choices = {}
    for run, transitions in by_run.items():
        for edge in most_likely_transitions(transitions, frozen_policy=frozen_policy):
            option = options[edge["option_id"]]
            choices[run, option["option_index"]] = SelectedPoint(edge, option)
    result = {}
    for point in tables.get("match_sequence_points", ()):
        picks = [
            choices[key]
            for index in point["evidence"].get("option_indices", ())
            if (key := (point["sequence_run_id"], index)) in choices
        ]
        if len(picks) == 1:
            result[point["id"]] = picks[0]
    return result


def select_candidate(
    path: SelectedPoint | SelectedAutoPoint | None,
    candidates: Sequence[Candidate],
    field: str,
    *,
    event: str | None = None,
) -> tuple[Candidate | None, tuple[Candidate, ...], Record]:
    if len(candidates) == 1:
        return candidates[0], tuple(candidates), {}
    if path is not None and len(candidates) > 1:
        pick = path.candidate(field) if isinstance(path, SelectedAutoPoint) else path.candidate(field, event)
        if pick is not None and any(
            pick.value == candidate.value for candidate in candidates
        ):
            # Preserve the stored alternative order and replace only its provenance.
            return (
                pick,
                tuple(pick if c.value == pick.value else c for c in candidates),
                {
                    "prediction_path": path.evidence(),
                },
            )
    return None, tuple(candidates), {}
