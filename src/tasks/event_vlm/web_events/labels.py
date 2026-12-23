"""Web event labels on the V4 vocabulary and the prepared clip's PTS axis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Any, Literal, TypedDict

from pydantic import Field

from src.tasks.annotation.prepared.contracts import Digest, StrictModel
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_STATUS,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)

from .inventory import InputClip

LABEL_SCHEMA = "web_event_labels.v1"
GUIDE_VERSION = "tennis-v4-guide.v1"
RARE_SUBTYPES = (
    "volley_center",
    "net_in",
    "service_let",
    "smash",
    "serve_underhand",
    "volley_backhand",
)
_SUBTYPES = {
    kind: {EVENT_SUBTYPES_V4[index] for index in codes}
    for kind, codes in zip(EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True)
}
Kind = Annotated[str, Field(json_schema_extra={"enum": list(EVENT_CLASSES_V4)})]
Subtype = Annotated[str, Field(json_schema_extra={"enum": list(EVENT_SUBTYPES_V4)})]
Status = Annotated[str, Field(json_schema_extra={"enum": list(EVENT_STATUS)})]
Frame = Annotated[int, Field(ge=0)]
FrameWindow = Annotated[list[Frame], Field(min_length=2, max_length=2)]


class ObservedEvent(StrictModel):
    kind: Kind
    subtype: Subtype
    frame: Frame
    frame_uncertainty: int = Field(ge=0, le=255)
    status: Status
    confidence: Literal["high", "medium", "low"]
    ambiguous: bool
    player_hint: Literal["near", "far"] | None
    evidence: str
    frame_window_checked: FrameWindow


class ExcludedContact(StrictModel):
    frame: Frame
    reason: str
    frame_window_checked: FrameWindow


class Unlabelable(StrictModel):
    start: Frame
    end: Frame
    reason: str


class Review(StrictModel):
    clip_id: str
    events: list[ObservedEvent]
    excluded_events: list[ExcludedContact]
    unlabelable: list[Unlabelable]
    notes: str


class Adjudication(StrictModel):
    review: Review
    rationale: str


class _TimecodedContact(StrictModel):
    id: str
    source_event_id: None
    sport: Literal["tennis"]
    clip_pts: Frame
    source_frame: Frame
    source_pts: int
    time_seconds: float = Field(ge=0)
    # No previous contact-event annotation exists for the Web clips.
    old_kind: None
    old_subtype: None
    old_in_point: None


class EventLabel(ObservedEvent, _TimecodedContact):
    cameras: list[Literal["cam0"]] = Field(min_length=1, max_length=1)
    review_source: Literal["codex_visual_review"]
    recheck_notes: str | None


class ExcludedLabel(ExcludedContact, _TimecodedContact):
    cameras_checked: list[Literal["cam0"]] = Field(min_length=1, max_length=1)


class ClipLabels(StrictModel):
    schema_id: Literal["web_event_labels.v1"] = Field(alias="schema")
    benchmark: Literal["chat_annotation_web"]
    clip_id: str
    fps: float = Field(gt=0)
    frames: int = Field(gt=0)
    time_base: str
    youtube_id: str
    split: Literal["train", "val", "test"]
    guide_version: Literal["tennis-v4-guide.v1"]
    source_v1_annotation_sha256: None
    source_ball_annotation_sha256: Digest
    labeler: str
    independence: str
    events: list[EventLabel]
    excluded_events: list[ExcludedLabel]
    unlabelable: list[Unlabelable]
    notes: str


def _required_text(value: str) -> None:
    if not value.strip():
        raise ValueError("visual evidence or reason must be nonblank")


def _validate_window(frame: int, window: FrameWindow, frames: int) -> None:
    start, end = window
    if not 0 <= start <= frame <= end < frames:
        raise ValueError("review window must include the event and be inside the clip")


def validate_review(review: Review, clip_id: str, frames: int) -> None:
    if review.clip_id != clip_id:
        raise ValueError(f"review clip ID differs from input: {review.clip_id}")
    intervals = sorted(review.unlabelable, key=lambda row: row.start)
    previous_end = -1
    for row in intervals:
        if not previous_end < row.start <= row.end < frames:
            raise ValueError(
                "unlabelable intervals must be disjoint and inside the clip"
            )
        _required_text(row.reason)
        previous_end = row.end
    if len({(row.frame, row.kind) for row in review.events}) != len(review.events):
        raise ValueError("duplicate adopted contact of the same kind and frame")
    excluded_frames = {row.frame for row in review.excluded_events}
    if len(excluded_frames) != len(review.excluded_events):
        raise ValueError("duplicate excluded contact")
    for event in review.events:
        if (
            event.subtype not in _SUBTYPES.get(event.kind, ())
            or event.status not in EVENT_STATUS
        ):
            raise ValueError(
                f"invalid V4 kind, subtype or status at frame {event.frame}"
            )
        if event.kind != "shot" and event.player_hint is not None:
            raise ValueError("player_hint is defined only for shots")
        _required_text(event.evidence)
        _validate_window(event.frame, event.frame_window_checked, frames)
        if event.frame in excluded_frames or any(
            row.start <= event.frame <= row.end for row in intervals
        ):
            raise ValueError(
                f"frame {event.frame} has conflicting adoption or coverage"
            )
    for excluded in review.excluded_events:
        _required_text(excluded.reason)
        _validate_window(excluded.frame, excluded.frame_window_checked, frames)


def to_labels(
    clip: InputClip, review: Review, *, model: str, adjudicated: bool
) -> ClipLabels:
    timeline = clip.manifest.frames
    validate_review(review, clip.clip_id, len(timeline))
    events: list[EventLabel] = []
    excluded: list[ExcludedLabel] = []
    contacts: list[ObservedEvent | ExcludedContact] = [
        *review.events,
        *review.excluded_events,
    ]
    for number, row in enumerate(sorted(contacts, key=lambda row: row.frame), 1):
        mapped = timeline[row.frame]
        timed = {
            "id": f"e{number:03d}",
            "source_event_id": None,
            "sport": "tennis",
            "clip_pts": mapped.clip_pts,
            "source_frame": mapped.source_frame_index,
            "source_pts": mapped.source_pts,
            "time_seconds": float(mapped.clip_pts * clip.time_base),
            "old_kind": None,
            "old_subtype": None,
            "old_in_point": None,
        }
        if isinstance(row, ObservedEvent):
            events.append(
                EventLabel.model_validate(
                    {
                        **row.model_dump(),
                        **timed,
                        "cameras": ["cam0"],
                        "review_source": "codex_visual_review",
                        "recheck_notes": "Clip adjudicated after blind audit"
                        if adjudicated
                        else None,
                    }
                )
            )
        else:
            excluded.append(
                ExcludedLabel.model_validate(
                    {
                        **row.model_dump(),
                        **timed,
                        "cameras_checked": ["cam0"],
                    }
                )
            )
    labels: ClipLabels = ClipLabels.model_validate(
        {
            "schema": LABEL_SCHEMA,
            "benchmark": "chat_annotation_web",
            "clip_id": clip.clip_id,
            "fps": float(Fraction(clip.manifest.nominal_fps)),
            "frames": len(timeline),
            "time_base": clip.manifest.time_base,
            "youtube_id": clip.youtube_id,
            "split": clip.split,
            "guide_version": GUIDE_VERSION,
            "source_v1_annotation_sha256": None,
            "source_ball_annotation_sha256": clip.ball_sha256,
            "labeler": model,
            "independence": "Separate Codex sessions reviewed identical visual inputs.",
            "events": events,
            "excluded_events": excluded,
            "unlabelable": review.unlabelable,
            "notes": review.notes,
        }
    )
    return labels


def labels_as_review(labels: ClipLabels) -> Review:
    review: Review = Review.model_validate(
        {
            "clip_id": labels.clip_id,
            "events": [
                event.model_dump(include=set(ObservedEvent.model_fields))
                for event in labels.events
            ],
            "excluded_events": [
                event.model_dump(include=set(ExcludedContact.model_fields))
                for event in labels.excluded_events
            ],
            "unlabelable": labels.unlabelable,
            "notes": labels.notes,
        }
    )
    return review


def read_labels(value: Any, clip: InputClip) -> ClipLabels:
    """Validate serialized output against the authoritative clip timeline."""
    labels: ClipLabels = ClipLabels.model_validate(value)
    validate_review(labels_as_review(labels), clip.clip_id, len(clip.manifest.frames))
    if (
        labels.frames != len(clip.manifest.frames)
        or labels.fps != float(Fraction(clip.manifest.nominal_fps))
        or labels.time_base != clip.manifest.time_base
        or labels.youtube_id != clip.youtube_id
        or labels.split != clip.split
        or labels.source_ball_annotation_sha256 != clip.ball_sha256
    ):
        raise ValueError("published label identity differs from clip")
    contacts: list[EventLabel | ExcludedLabel] = [
        *labels.events,
        *labels.excluded_events,
    ]
    if len({item.id for item in contacts}) != len(contacts):
        raise ValueError("duplicate published event ID")
    for event in contacts:
        frame = clip.manifest.frames[event.frame]
        if (
            event.clip_pts,
            event.source_frame,
            event.source_pts,
            event.time_seconds,
        ) != (
            frame.clip_pts,
            frame.source_frame_index,
            frame.source_pts,
            float(frame.clip_pts * clip.time_base),
        ):
            raise ValueError("published event time differs from clip source PTS")
    return labels


class MatchedEvents(TypedDict):
    primary_frame: int
    audit_frame: int
    delta_seconds: float
    differences: list[str]


@dataclass(frozen=True)
class Agreement:
    matched: list[MatchedEvents]
    primary_only: list[int]
    audit_only: list[int]
    excluded_boundary_disagreement: bool
    coverage_disagreement: bool

    @property
    def needs_adjudication(self) -> bool:
        return bool(
            self.primary_only
            or self.audit_only
            or self.excluded_boundary_disagreement
            or self.coverage_disagreement
            or any(row["differences"] for row in self.matched)
        )


def compare_reviews(
    primary: Review,
    audit: Review,
    timestamps: Sequence[Fraction],
    *,
    tolerance: Fraction = Fraction(1, 10),
) -> Agreement:
    """Align contacts in order, maximizing matches within the PTS tolerance."""
    a = sorted(primary.events, key=lambda row: row.frame)
    b = sorted(audit.events, key=lambda row: row.frame)
    # Per suffix pair, best count, same-kind count and negative summed time error.
    # Kind breaks close alignment ties without treating a relabel as a missing event.
    scores = [
        [(0, 0, Fraction(0)) for _ in range(len(b) + 1)] for _ in range(len(a) + 1)
    ]
    edges = [["" for _ in range(len(b))] for _ in range(len(a))]
    for i in reversed(range(len(a))):
        for j in reversed(range(len(b))):
            options = [(scores[i + 1][j], "primary"), (scores[i][j + 1], "audit")]
            delta = abs(timestamps[a[i].frame] - timestamps[b[j].frame])
            if delta <= tolerance:
                count, kinds, timing = scores[i + 1][j + 1]
                options.insert(
                    0,
                    (
                        (
                            count + 1,
                            kinds + int(a[i].kind == b[j].kind),
                            timing - delta,
                        ),
                        "match",
                    ),
                )
            scores[i][j], edges[i][j] = max(options, key=lambda item: item[0])

    matches: list[MatchedEvents] = []
    primary_only = []
    audit_only = []
    i = j = 0
    while i < len(a) and j < len(b):
        edge = edges[i][j]
        if edge == "primary":
            primary_only.append(a[i].frame)
            i += 1
        elif edge == "audit":
            audit_only.append(b[j].frame)
            j += 1
        else:
            keys = ("frame", "kind", "subtype", "status", "frame_uncertainty")
            matches.append(
                {
                    "primary_frame": a[i].frame,
                    "audit_frame": b[j].frame,
                    "delta_seconds": float(
                        timestamps[b[j].frame] - timestamps[a[i].frame]
                    ),
                    "differences": [
                        key for key in keys if getattr(a[i], key) != getattr(b[j], key)
                    ],
                }
            )
            i += 1
            j += 1
    primary_only.extend(row.frame for row in a[i:])
    audit_only.extend(row.frame for row in b[j:])
    return Agreement(
        matches,
        primary_only,
        audit_only,
        {row.frame for row in primary.excluded_events}
        != {row.frame for row in audit.excluded_events},
        {(row.start, row.end) for row in primary.unlabelable}
        != {(row.start, row.end) for row in audit.unlabelable},
    )
