"""Contact streams shared by annotation, rule and model producers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

import numpy as np

from src.tennis_scene.analytics.geometry import BoolArray, GeometryEvent
from src.tennis_scene.analytics.ingest.input_files import sha256_value

STREAM_KINDS = ("annotation", "rule", "model")
STREAM_STATUSES = ("complete", "partial", "unavailable")
REFINED_SOURCE = "analytics.rule_contact_refinement.v2"


def validate_contact_refinement_scope(editions: Iterable[tuple[object, object]]) -> None:
    selected = set(editions)
    if len(selected) > 1 and any(producer == REFINED_SOURCE for producer, _ in selected):
        raise ValueError("An Auto ingest cannot mix contact refinement producers or versions")


@dataclass(frozen=True, slots=True)
class StreamEvent:
    contact: GeometryEvent
    statistical_eligible: bool
    adopted_in_v4: bool | None = None
    confidence: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EventStream:
    """One producer's clip-local contact timeline and observation coverage."""

    source_kind: str
    producer: str
    producer_version: str
    input_sha256: str
    frames: int
    coverage: tuple[tuple[int, int], ...]
    events: tuple[StreamEvent, ...]
    confidence: float | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_kind not in STREAM_KINDS:
            raise ValueError("Unknown event stream source")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.producer, self.producer_version)
        ):
            raise ValueError("An event stream requires a producer and version")
        sha256_value(self.input_sha256, "event stream input")
        if type(self.frames) is not int or self.frames <= 0:
            raise ValueError("An event stream requires a positive clip length")
        validate_coverage(self.coverage, self.frames)
        ids = set()
        validate_confidence(self.confidence)
        for event in self.events:
            contact = event.contact
            if contact.frame >= self.frames or contact.source_event_id in ids:
                raise ValueError("Event ID or frame disagrees with its stream")
            ids.add(contact.source_event_id)
            if type(event.statistical_eligible) is not bool or (
                (self.source_kind == "annotation")
                != (type(event.adopted_in_v4) is bool)
            ):
                raise ValueError("V4 adoption belongs to annotation streams")
            if self.source_kind != "annotation" and event.adopted_in_v4 is not None:
                raise ValueError("Predicted events cannot have a V4 adoption flag")
            if self.source_kind != "annotation" and contact.status is None:
                raise ValueError("Predicted contacts require a status")
            # A V4 completeness gap can still contain individually annotated events.
            if (
                self.source_kind != "annotation"
                and event.statistical_eligible
                and not frame_in_coverage(contact.frame, self.coverage)
            ):
                raise ValueError(f"Eligible event {contact.source_event_id} is outside stream coverage")
            if not isinstance(event.evidence, dict):
                raise ValueError("Event evidence must be an object")
            validate_confidence(event.confidence)

    @property
    def status(self) -> str:
        return coverage_status(self.coverage, self.frames)


def validate_confidence(confidence: float | None) -> None:
    if confidence is not None and (
        type(confidence) not in (int, float)
        or not isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("Event confidence must be null or a finite value in [0, 1]")


def statistically_eligible(event: Mapping[str, Any]) -> bool:
    value = event.get("statistical_eligible")
    if type(value) is not bool:
        raise ValueError("Event has no statistical eligibility. Reingest the pinned release.")
    return value


def frame_in_coverage(frame: int, coverage: Sequence[Sequence[int]]) -> bool:
    return any(start <= frame < end for start, end in coverage)


def interval_in_coverage(
    start: int, stop: int, coverage: Sequence[Sequence[int]]
) -> bool:
    """Check a nonempty half-open interval against ordered coverage ranges."""
    for lo, hi in coverage:
        if hi <= start:
            continue
        if lo > start:
            return False
        if hi >= stop:
            return True
        start = hi
    return False


def validate_coverage(coverage: Sequence[Sequence[int]], frames: int) -> None:
    previous_end = 0
    for start, end in coverage:
        if (
            type(start) is not int or type(end) is not int
            or not previous_end <= start < end <= frames
        ):
            raise ValueError("Event stream coverage must be ordered half-open intervals")
        previous_end = end


def coverage_status(coverage: Sequence[Sequence[int]], frames: int) -> str:
    covered = sum(end - start for start, end in coverage)
    if covered == frames:
        return "complete"
    return "partial" if covered else "unavailable"


def stream_coverage(stream: EventStream) -> BoolArray:
    """Decode a stream's half-open coverage intervals as a frame mask."""
    coverage: BoolArray = np.zeros(stream.frames, dtype=np.bool_)
    for start, end in stream.coverage:
        coverage[start:end] = True
    return coverage


def coverage_intervals(mask: BoolArray) -> tuple[tuple[int, int], ...]:
    """Encode a frame mask as half-open intervals."""
    endpoints = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return tuple(
        (int(start), int(end))
        for start, end in zip(endpoints[::2], endpoints[1::2], strict=True)
    )
