"""Chronological contact spans and the reviewed toss-release file contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import AwareDatetime, Field, StringConstraints

from src.tasks.base.annotation.contracts import Document
from src.tennis_scene.analytics.ingest.annotation import AnnotatedEvent

from .inputs import Arrays

Text = Annotated[str, StringConstraints(pattern=r"\S")]
Frame = Annotated[int, Field(ge=0)]


class Release(Document):
    clip: Text
    serve_id: Text
    serve_frame: Frame
    release_frame: Frame
    provenance: Literal["ai_proposed", "human_reviewed", "human_corrected"]
    ai_proposal: Frame
    confidence: Annotated[float, Field(ge=0, le=1)]
    evidence: Text
    reviewer: Text | None
    timestamp: AwareDatetime


class Releases(Document):
    schema_version: Literal[1]
    version: Text
    created_by: Text
    test_only: bool
    items: Annotated[list[Release], Field(min_length=1)]


def is_serve(event: AnnotatedEvent) -> bool:
    return (
        event.kind == "shot"
        and event.subtype is not None
        and event.subtype.startswith("serve_")
    )


@dataclass(frozen=True)
class Run:
    first: AnnotatedEvent
    end: int

    def require_serve(self, clip: str) -> None:
        if not is_serve(self.first):
            raise ValueError(
                f"{clip}: in_point run starts without serve at "
                f"{self.first.source_event_id} f{self.first.frame} ({self.first.kind})"
            )


def audit_spans(events: tuple[AnnotatedEvent, ...]) -> list[Run]:
    """Keep every True span visible to the audit, including malformed starts."""
    runs: list[Run] = []
    start = None
    previous = -1
    for event in events:
        if event.frame < previous:
            raise ValueError("Contacts must be in presentation order")
        if start is not None and (not event.in_point or is_serve(event)):
            runs.append(Run(start, previous))
            start = None
        if event.in_point and start is None:
            start = event
        previous = event.frame
    if start is not None:
        runs.append(Run(start, previous))
    if not runs:
        raise ValueError("No in_point contacts")
    return runs


def contact_runs(clip: str, events: tuple[AnnotatedEvent, ...]) -> list[Run]:
    runs = audit_spans(events)
    for run in runs:
        run.require_serve(clip)
    return runs


def validate_releases(
    document: Releases,
    by_clip: dict[str, list[Run]],
    *,
    allow_unreviewed_release: bool,
    test_only: bool,
) -> dict[str, NDArray[np.int32]]:
    if document.test_only != test_only:
        raise ValueError("Test-only and dataset releases must stay separate")
    records = {(r.clip, r.serve_id): r for r in document.items}
    if len(records) != len(document.items):
        raise ValueError("Duplicate release")
    intervals = {}
    for name, runs in by_clip.items():
        spans = []
        previous = 0
        for run in runs:
            run.require_serve(name)
            key = name, run.first.source_event_id
            if key not in records:
                raise ValueError(f"Missing release {key}")
            item = records.pop(key)
            if (
                item.serve_frame != run.first.frame
                or not previous <= item.release_frame <= item.serve_frame
                or not previous <= item.ai_proposal <= item.serve_frame
            ):
                raise ValueError(f"{key}: invalid serve or release frame")
            unreviewed = item.provenance == "ai_proposed"
            corrected = item.provenance == "human_corrected"
            if unreviewed != (item.reviewer is None) or corrected != (
                item.release_frame != item.ai_proposal
            ):
                raise ValueError(f"{key}: inconsistent review provenance")
            if unreviewed and not allow_unreviewed_release:
                raise ValueError(f"{key}: unreviewed release")
            spans.append((item.release_frame, run.end))
            previous = run.end
        intervals[name] = np.array(spans, dtype=np.int32)
    if records:
        raise ValueError(f"Unexpected releases: {sorted(records)}")
    return intervals


def contact_arrays(
    events: tuple[AnnotatedEvent, ...],
    intervals: NDArray[np.int32],
    frame: NDArray[np.int32],
) -> Arrays:
    start, end = intervals.T
    inside = ((frame[:, None] >= start) & (frame[:, None] <= end)).any(axis=1)
    return dict(
        ball_weight=inside.astype(np.float32),
        ball_intervals=intervals,
        event_id=np.array([e.source_event_id for e in events]),
        event_frame=np.array([e.frame for e in events], np.int32),
        event_kind=np.array([e.kind for e in events]),
        event_subtype=np.array(
            [e.subtype if e.subtype is not None else "" for e in events]
        ),
        event_in_point=np.array([e.in_point for e in events], np.bool_),
    )
