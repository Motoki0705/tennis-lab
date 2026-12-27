"""Chronological contact spans, explicit exclusions and reviewed toss releases."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import AwareDatetime, BeforeValidator, Field, StringConstraints

from src.tasks.base.annotation.contracts import Document
from src.tennis_scene.analytics.ingest.annotation import AnnotatedEvent
from src.tennis_scene.analytics.ingest.input_files import json_object

from .inputs import Arrays

Text = Annotated[str, StringConstraints(pattern=r"\S")]
Frame = Annotated[int, Field(ge=0)]
OVERRIDES = "contact_overrides.json"


def _iso_timestamp(value: object) -> object:
    # AwareDatetime alone also accepts Unix timestamps encoded as strings.
    if isinstance(value, str):
        if "T" not in value:
            raise ValueError("Expected an ISO 8601 timestamp with UTC offset")
        return datetime.fromisoformat(value)
    return value


Timestamp = Annotated[AwareDatetime, BeforeValidator(_iso_timestamp)]


class ContactOverride(Document):
    clip: Text
    event_id: Text
    frame: Frame
    action: Literal["ignore_for_runs"]
    reason: Text
    decided_by: Text
    timestamp: Timestamp


class ContactOverrides(Document):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    version: Text
    created_by: Text
    items: tuple[ContactOverride, ...]

    def model_post_init(self, context: object) -> None:
        if len({(i.clip, i.event_id) for i in self.items}) != len(self.items):
            raise ValueError("Duplicate contact override")

    def ignored_for(
        self, clip: str, events: tuple[AnnotatedEvent, ...]
    ) -> frozenset[str]:
        contacts = {e.source_event_id: e for e in events}
        if len(contacts) != len(events):
            raise ValueError(f"{clip}: duplicate contact ID")
        ignored = set()
        for item in self.items:
            if item.clip != clip:
                continue
            event = contacts.get(item.event_id)
            if event is None:
                raise ValueError(f"{clip}: unknown contact {item.event_id}")
            if event.frame != item.frame:
                raise ValueError(f"{clip}/{item.event_id}: contact frame mismatch")
            if event.in_point:
                raise ValueError(
                    f"{clip}/{item.event_id}: cannot ignore in_point contact"
                )
            ignored.add(item.event_id)
        return frozenset(ignored)


def read_overrides(
    dataset: Path, selected: Collection[str]
) -> tuple[ContactOverrides, dict[str, str]]:
    path = dataset / OVERRIDES
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected local contact overrides file {path}")
    raw = path.read_bytes()
    json_object(raw, OVERRIDES)  # Reject duplicate keys, including within items.
    document = ContactOverrides.model_validate_json(raw)
    unknown = {i.clip for i in document.items} - set(selected)
    if unknown:
        raise ValueError(f"Unselected clips in contact overrides: {sorted(unknown)}")
    return document, dict(
        contact_overrides_version=document.version,
        contact_overrides_sha256=sha256(raw).hexdigest(),
    )


HumanProvenance = Literal["human_reviewed", "human_corrected", "human_annotated"]


def human_provenance(frame: int, proposal: int | None) -> HumanProvenance:
    if proposal is None:
        return "human_annotated"
    return "human_reviewed" if frame == proposal else "human_corrected"


class Release(Document):
    clip: Text
    serve_id: Text
    serve_frame: Frame
    release_frame: Frame
    release_before_clip: bool
    provenance: Literal["ai_proposed"] | HumanProvenance
    ai_proposal: Frame | None
    confidence: Annotated[float, Field(ge=0, le=1)]
    evidence: Text
    reviewer: Text | None
    timestamp: Timestamp


class Releases(Document):
    schema_version: Annotated[int, Field(ge=2, le=2)]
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


def audit_spans(
    events: tuple[AnnotatedEvent, ...], ignored: frozenset[str] = frozenset()
) -> list[Run]:
    """Keep every True span visible to the audit, including malformed starts."""
    runs: list[Run] = []
    start = None
    previous = end = -1
    for event in events:
        if event.frame < previous:
            raise ValueError("Contacts must be in presentation order")
        previous = event.frame
        if event.source_event_id in ignored:
            continue
        if start is not None and (not event.in_point or is_serve(event)):
            runs.append(Run(start, end))
            start = None
        if event.in_point and start is None:
            start = event
        end = event.frame
    if start is not None:
        runs.append(Run(start, end))
    if not runs:
        raise ValueError("No in_point contacts")
    return runs


def contact_runs(
    clip: str, events: tuple[AnnotatedEvent, ...], ignored: frozenset[str] = frozenset()
) -> list[Run]:
    runs = audit_spans(events, ignored)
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
        for index, run in enumerate(runs):
            run.require_serve(name)
            key = name, run.first.source_event_id
            if key not in records:
                raise ValueError(f"Missing release {key}")
            item = records.pop(key)
            if item.release_before_clip and (index != 0 or item.release_frame != 0):
                raise ValueError(
                    f"{key}: before_clip requires frame 0 of the first run"
                )
            proposal = item.ai_proposal
            if (
                item.serve_frame != run.first.frame
                or not previous <= item.release_frame <= item.serve_frame
                or (
                    proposal is not None
                    and not previous <= proposal <= item.serve_frame
                )
            ):
                raise ValueError(f"{key}: invalid serve or release frame")
            unreviewed = item.provenance == "ai_proposed"
            if item.reviewer is None:
                consistent = unreviewed and proposal == item.release_frame
            else:
                consistent = item.provenance == human_provenance(
                    item.release_frame, proposal
                )
            if not consistent:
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
    ignored: frozenset[str] = frozenset(),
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
        event_ignored_for_runs=np.array(
            [e.source_event_id in ignored for e in events], np.bool_
        ),
    )
