"""Match-local event evidence as recorded on the shared Meiji clip axis."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from src.tasks.ball_detection.data.datasets.contracts import (
    EXACT_INTEGER,
    Index,
    Indices,
    PositiveFloat,
    Seconds,
)
from src.tasks.base.annotation.contracts import (
    Digest,
    Document,
    Identifier,
    PositiveInt,
)
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)

EventKind = Literal["shot", "bounce", "net", "unknown"]
Sides = Annotated[Literal[-1, 1], EXACT_INTEGER]
Window = Annotated[tuple[Index, Index], Field(strict=False)]
CameraIds = Annotated[tuple[Identifier, ...], Field(strict=False)]


class EventEvidence(Document):
    id: Identifier
    frame: Index
    source_event_id: Identifier
    old_kind: EventKind
    old_subtype: str | None
    old_in_point: bool | None = None
    frame_window_checked: Window | None = None


class AdoptedEvent(EventEvidence):
    kind: EventKind
    subtype: str
    frame_uncertainty: Annotated[int, Field(ge=0, le=255)]
    status: Literal["certain", "probable", "uncertain"]
    cameras: CameraIds
    evidence: str
    player_hint: Literal["near", "far"] | None = None
    review_source: str
    confidence: Literal["high", "medium", "low"] | None = None
    ambiguous: bool | None = None
    recheck_notes: str | None = None

    def model_post_init(self, context: Any) -> None:
        allowed = EVENT_SUBTYPES_BY_KIND_V4[EVENT_CLASSES_V4.index(self.kind)]
        if self.subtype not in {EVENT_SUBTYPES_V4[index] for index in allowed}:
            raise ValueError("Incompatible event kind and subtype")
        if self.player_hint is not None and self.kind != "shot":
            raise ValueError("Only shot events may specify a player hint")


class ExcludedEvent(EventEvidence):
    reason: str
    cameras_checked: CameraIds | None = None


class UnlabelableInterval(Document):
    start: Index
    end: Index
    reason: str


class ServeObservation(Document):
    source_event_id: Identifier
    result: Literal["in", "fault", "let", "unknown"]
    fault_cause: Literal["net", "long", "wide", "long_wide", "other"] | None


class ServeAttempt(ServeObservation):
    serve_number: Annotated[Literal[1, 2], EXACT_INTEGER] | None
    replay_index: Index | None


class PointEvidence(Document):
    cameras: CameraIds
    frames: Indices


class PointOutcome(Document):
    created_by: str
    terminal_cause: str
    serve_attempts: tuple[ServeAttempt, ...] = Field(strict=False)
    serve_observations: tuple[ServeObservation, ...] = Field(strict=False)
    protocol: str
    point_key: str
    match_point_key: str
    cause_detail: str | None
    undetermined_reason: str | None
    deciding_contact_event_id: Identifier | None
    deciding_contact_side: Sides | None
    winner_side: Sides
    winner_team: str
    terminal_event_id: Identifier | None
    terminal_frame: Index | None
    terminal_time_s: Seconds | None
    confidence: str
    rationale: str
    evidence: PointEvidence
    winner_consistency: Literal["consistent", "conflict"]


class ClipEvents(Document):
    clip_id: str
    created_by: str
    fps: PositiveFloat
    num_frames: PositiveInt
    media_sha256: dict[Identifier, Digest]
    player_hint_camera: Identifier | None
    events: tuple[AdoptedEvent, ...] = Field(strict=False)
    excluded_events: tuple[ExcludedEvent, ...] = Field(strict=False)
    unlabelable: tuple[UnlabelableInterval, ...] = Field(strict=False)
    notes: str
    point_outcome: PointOutcome

    def model_post_init(self, context: Any) -> None:
        contacts = (*self.events, *self.excluded_events)
        if len({event.id for event in contacts}) != len(contacts):
            raise ValueError("Duplicate event ID")
        if len({(event.frame, event.kind) for event in self.events}) != len(
            self.events
        ):
            raise ValueError("Duplicate event kind at a frame")
        for event in contacts:
            bounds = event.frame_window_checked
            if event.frame >= self.num_frames or (
                bounds is not None
                and not bounds[0] <= event.frame <= bounds[1] < self.num_frames
            ):
                raise ValueError("Event evidence outside clip frames")
        if any(
            not interval.start <= interval.end < self.num_frames
            for interval in self.unlabelable
        ):
            raise ValueError("Unlabelable interval outside clip frames")
        point = self.point_outcome
        if (
            point.terminal_frame is not None and point.terminal_frame >= self.num_frames
        ) or any(frame >= self.num_frames for frame in point.evidence.frames):
            raise ValueError("Point evidence outside clip frames")
        cameras = {camera for event in self.events for camera in event.cameras}
        cameras.update(
            camera
            for event in self.excluded_events
            if event.cameras_checked is not None
            for camera in event.cameras_checked
        )
        cameras.update(point.evidence.cameras)
        if self.player_hint_camera is not None:
            cameras.add(self.player_hint_camera)
        elif any(event.player_hint is not None for event in self.events):
            raise ValueError("Event player hint requires a reference camera")
        if not cameras <= self.media_sha256.keys():
            raise ValueError("Event evidence references unknown cameras")
