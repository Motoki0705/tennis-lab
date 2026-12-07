"""Project scoring teams only where a reviewed opening links a pair to the ledger."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.context import Projection, Tables
from src.tennis_scene.analytics.facts.contracts import FactKind
from src.tennis_scene.analytics.facts.readings import AdoptedFact
from src.tennis_scene.analytics.sequence_outcomes import (
    SEQUENCE_BINDING,
    point_contains_event,
)
from src.tennis_scene.analytics.statistics_attribution import opening_pair_assignments
from src.utils.tennis_scoring import Side


@dataclass(frozen=True)
class ReviewedTeam:
    team: Side
    point_id: int
    label_id: int
    opening_event_id: int
    opening_frame: int
    opening_assignment_id: int
    start_frame: int
    stop_frame: int

    def evidence(self) -> Record:
        return asdict(self)


def bound_reviewed_labels(
    tables: Tables, *, gt_sha256: str | None = None,
) -> list[Record]:
    """Select the reviewed binding attached to this scope, optionally by release pin."""
    projection_ids = {row["id"] for row in tables.get("match_sequence_points", ())}
    candidates = [
        row for row in tables.get("point_outcome_gt_labels", ())
        if "projection_id" in (binding := row["evidence_json"].get(SEQUENCE_BINDING, {}))
        and (binding["projection_id"] is None or binding["projection_id"] in projection_ids)
    ]
    if gt_sha256 is not None:
        release_ids = {
            row["id"] for row in tables.get("point_outcome_gt_releases", ())
            if row["gt_sha256"] == gt_sha256
        }
        candidates = [row for row in candidates if row["release_id"] in release_ids]
    if len({row["clip_id"] for row in candidates}) != len(candidates):
        raise ValueError("Select one reviewed outcome release to read scoring teams")
    return candidates


def reviewed_team_spans(
    projection: Projection, labels: Iterable[Record],
) -> dict[tuple[int, str], list[ReviewedTeam]]:
    assignments: dict[int, list[Record]] = defaultdict(list)
    for row in projection.tables.get("team_pair_assignments", ()):
        assignments[row["clip_id"]].append(row)
    sequences = {
        row["id"]: row for row in projection.tables.get("match_sequence_points", ())
    }
    spans: dict[tuple[int, str], list[ReviewedTeam]] = defaultdict(list)
    for label in labels:
        binding = label["evidence_json"][SEQUENCE_BINDING]
        if binding.get("hold_reason") or not binding.get("score"):
            continue
        point = projection.points[label["point_id"]]
        sequence = sequences[binding["projection_id"]]
        anchor = projection.events.get(sequence["anchor_event_id"])
        if anchor is None or not point_contains_event(anchor, point, 1):
            continue
        frame = anchor["frame"]
        start, end = point["start_frame"], point["end_frame"]
        pairs = opening_pair_assignments(
            sequence, anchor, binding["score"]["server_team"], assignments[label["clip_id"]],
        )
        for pair, (team, row_id) in pairs.items():
            spans[label["clip_id"], pair].append(ReviewedTeam(
                team, point["id"], label["id"], anchor["id"], frame, row_id,
                start if start is not None else frame,
                end + 1 if end is not None else frame + 1,
            ))
    return dict(spans)


def team_segments(
    row: Record, spans: Sequence[ReviewedTeam],
) -> Iterable[tuple[int, int, ReviewedTeam | None]]:
    """Partition one stored interval, keeping its original evidence outside the binding."""
    start, stop = row["start_frame"], row["end_frame"]
    compatible = [
        span for span in spans
        if span.start_frame < stop and span.stop_frame > start
        and row["scoring_team"] in (None, span.team)
    ]
    boundaries = sorted({
        start, stop,
        *(max(start, span.start_frame) for span in compatible),
        *(min(stop, span.stop_frame) for span in compatible),
    })
    for left, right in zip(boundaries, boundaries[1:], strict=False):
        matches = [span for span in compatible if span.start_frame <= left < span.stop_frame]
        yield left, right, matches[0] if len(matches) == 1 else None


def opening_team_reading(reading: Iterable[AdoptedFact]) -> dict[int, dict[str, tuple[Side, int]]]:
    assignments: dict[int, dict[str, tuple[Side, int]]] = defaultdict(dict)
    for row in reading:
        original = row.original
        metadata = original.metadata or {}
        if original.kind != FactKind.SCORING_TEAM or "reviewed_opening" not in metadata:
            continue
        binding = metadata["reviewed_opening"]
        subject = original.subject
        if (
            original.source.row_id == binding["opening_assignment_id"]
            and subject.frame is not None and subject.end_frame is not None
            and subject.frame <= binding["opening_frame"] < subject.end_frame
        ):
            assignments[binding["point_id"]][metadata["pair_key"]] = (
                row.value, original.source.row_id,
            )
    return dict(assignments)
