"""Versioned records for the candidate, the saved media, and its interpretation."""

from __future__ import annotations

from datetime import datetime
from fractions import Fraction
from itertools import pairwise
from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from src.tasks.ball_refiner_3d.post_training.labels import MATCH_TOLERANCE
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_STATUS,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)

Split = Literal["train", "val", "test"]
Source = Literal["oracle_gt", "upstream_pred", "web_annotation"]
Outcome = Literal["tp", "misclassified", "fp", "duplicate", "timing_shift", "unscored"]
IgnoredReason = Literal["outside_coverage", "near_uncertain", "excluded_v4_contact"]
ScoreClipOutcome = Literal["tp", "fp", "outside_coverage", "near_uncertain"]
ContactStatus = Literal["resolved", "unresolved", "no_event"]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
Ratio = tuple[PositiveInt, PositiveInt]
Score = Annotated[float, Field(ge=0, le=1)]
Size = tuple[PositiveInt, PositiveInt]
DIAGNOSTIC_TOLERANCE = 5

_SUBTYPES = {
    kind: frozenset(EVENT_SUBTYPES_V4[index] for index in indices)
    for kind, indices in zip(EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True)
}


def check_contact(kind: str, subtype: str) -> None:
    if subtype not in _SUBTYPES.get(kind, ()):
        raise ValueError(f"Illegal contact kind/subtype: {kind}/{subtype}")


def require_training_split(split: Split) -> None:
    if split != "train":
        raise ValueError(f"Training input requires the train split, received {split}")


class Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


class Asset(Record):
    path: Nonempty
    sha256: Sha256

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            path.is_absolute()
            or not path.parts
            or ".." in path.parts
            or "\\" in value
            or path.as_posix() != value
        ):
            raise ValueError("An asset needs a normalized relative POSIX path")
        return value


class FrameClock(Record):
    """Integer PTS in the stream's time base for a constant-rate frame grid."""

    time_base: Ratio
    first_pts: int
    pts_step: PositiveInt

    def pts(self, frame: int) -> int:
        return self.first_pts + frame * self.pts_step

    @property
    def period(self) -> Fraction:
        return self.pts_step * Fraction(*self.time_base)


class PresentationClock(Record):
    """A clip or window's exact presentation-order ticks and final duration."""

    time_base: Ratio
    frame_pts: Annotated[tuple[int, ...], Field(min_length=1)]
    last_duration: PositiveInt

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if any(left >= right for left, right in pairwise(self.frame_pts)):
            raise ValueError("Presentation timestamps must be strictly increasing")
        return self

    @property
    def first_pts(self) -> int:
        return self.frame_pts[0]

    def pts(self, frame: int) -> int:
        if not 0 <= frame < len(self.frame_pts):
            raise ValueError("Frame is outside the presentation clock")
        return self.frame_pts[frame]

    def duration(self, frame: int) -> int:
        start = self.pts(frame)
        if frame == len(self.frame_pts) - 1:
            return self.last_duration
        return self.frame_pts[frame + 1] - start

    def window(self, start: int, stop: int) -> PresentationClock:
        if not 0 <= start < stop <= len(self.frame_pts):
            raise ValueError("Window is outside the presentation clock")
        origin = self.frame_pts[start]
        return PresentationClock(
            time_base=self.time_base,
            frame_pts=tuple(pts - origin for pts in self.frame_pts[start:stop]),
            last_duration=self.duration(stop - 1),
        )

    def same_timing(self, other: PresentationClock) -> bool:
        scale = Fraction(*self.time_base) / Fraction(*other.time_base)
        return (
            len(self.frame_pts) == len(other.frame_pts)
            and self.last_duration * scale == other.last_duration
            and all(
                a * scale == b
                for a, b in zip(self.frame_pts, other.frame_pts, strict=True)
            )
        )


SourceClock = FrameClock | PresentationClock


class TargetView(Record):
    camera_id: Nonempty
    pts: int
    time_base: Ratio


class GroundTruth(Record):
    event_id: Nonempty
    original_frame: NonNegativeInt
    kind: Nonempty
    subtype: Nonempty
    annotation_status: Nonempty
    source_event_id: Nonempty | None = None
    old_in_point: bool | None = None

    @model_validator(mode="after")
    def check_label(self) -> Self:
        check_contact(self.kind, self.subtype)
        if self.annotation_status not in EVENT_STATUS:
            raise ValueError(f"Illegal annotation status: {self.annotation_status}")
        return self


class UpstreamPeak(Record):
    kind: Nonempty
    score: Score | None = None
    coverage: bool | None = None

    @field_validator("kind")
    @classmethod
    def detector_class(cls, kind: str) -> str:
        if kind not in _SUBTYPES or kind == "unknown":
            raise ValueError(f"Illegal three-class detector kind: {kind}")
        return kind


class ExcludedContact(Record):
    event_id: Nonempty
    original_frame: NonNegativeInt
    old_kind: Nonempty

    @field_validator("old_kind")
    @classmethod
    def source_class(cls, kind: str) -> str:
        if kind not in _SUBTYPES:
            raise ValueError(f"Illegal excluded contact kind: {kind}")
        return kind


class Candidate(Record):
    schema_version: Literal["event_vlm.candidate.v1"] = "event_vlm.candidate.v1"
    clip_id: Nonempty
    candidate_id: Nonempty
    split: Split
    source: Source
    original_frame: NonNegativeInt
    original_fps: Ratio
    camera_views: Annotated[tuple[TargetView, ...], Field(min_length=1)]
    annotation_coverage: bool | None = None
    upstream: UpstreamPeak | None = None
    ground_truth: GroundTruth | None = None
    match: Outcome | None = None
    score_clip_outcome: ScoreClipOutcome | None = None
    ignored_reason: IgnoredReason | None = None
    excluded_event_id: Nonempty | None = None
    nearby_gt_event_ids: tuple[Nonempty, ...] = ()
    nearby_excluded_contacts: tuple[ExcludedContact, ...] = ()

    @model_validator(mode="after")
    def check_source(self) -> Self:
        if len({view.camera_id for view in self.camera_views}) != len(
            self.camera_views
        ):
            raise ValueError("A candidate needs distinct camera views")
        truth = self.ground_truth
        if self.source != "upstream_pred":
            if (
                self.upstream is not None
                or self.match is not None
                or self.score_clip_outcome is not None
                or self.nearby_gt_event_ids
                or self.nearby_excluded_contacts
                or truth is None
                or truth.original_frame != self.original_frame
            ):
                raise ValueError(
                    "Annotation candidates require a label on the target frame"
                )
        else:
            if self.upstream is None or self.match is None:
                raise ValueError(
                    "An upstream candidate needs a detector peak and match outcome"
                )
            if (truth is not None) != (
                self.match in ("tp", "duplicate", "misclassified", "timing_shift")
            ):
                raise ValueError("Match outcome and associated GT disagree")
            if truth is not None and (
                truth.annotation_status == "uncertain"
                or truth.kind == "unknown"
                or (truth.kind == self.upstream.kind) == (self.match == "misclassified")
            ):
                raise ValueError(
                    "Match outcome is incompatible with the associated label"
                )
            if truth is not None:
                distance = abs(truth.original_frame - self.original_frame)
                if self.match == "timing_shift":
                    allowed = MATCH_TOLERANCE < distance <= DIAGNOSTIC_TOLERANCE
                else:
                    allowed = distance <= MATCH_TOLERANCE
                if not allowed:
                    raise ValueError(
                        "Match outcome disagrees with the GT frame distance"
                    )
            if self.annotation_coverage is False and self.match not in (
                "tp",
                "unscored",
            ):
                raise ValueError("Unmatched peaks outside coverage are unscored")
        if (self.ignored_reason is not None) != (self.match == "unscored"):
            raise ValueError("An unscored prediction must carry its exclusion reason")
        if (self.excluded_event_id is not None) != (
            self.ignored_reason == "excluded_v4_contact"
        ):
            raise ValueError("An excluded contact must reference its annotation ID")
        if self.score_clip_outcome is not None and self.upstream is not None:
            self._check_score_clip_outcome(self.upstream.kind)
        return self

    def _check_score_clip_outcome(self, kind: str) -> None:
        if self.match == "tp":
            expected = "tp"
        elif self.ignored_reason in ("outside_coverage", "near_uncertain"):
            expected = self.ignored_reason
        else:
            expected = "fp"
        if self.score_clip_outcome != expected:
            raise ValueError("V4 disposition disagrees with the score_clip outcome")
        if self.excluded_event_id is not None and not any(
            e.event_id == self.excluded_event_id and e.old_kind == kind
            for e in self.nearby_excluded_contacts
        ):
            raise ValueError("V4 exclusion requires a nearby contact of the same kind")
        if any(
            abs(e.original_frame - self.original_frame) > MATCH_TOLERANCE
            for e in self.nearby_excluded_contacts
        ):
            raise ValueError("Excluded contact falls outside the nearby frame range")


class WindowView(Record):
    camera_id: Nonempty
    source: Asset
    video: Asset
    source_clock: SourceClock
    window_clock: SourceClock
    size: Size


class Window(Record):
    schema_version: Literal["event_vlm.window.v1"] = "event_vlm.window.v1"
    candidate_id: Nonempty
    clip_id: Nonempty
    split: Split
    original_fps: Ratio
    clip_frames: PositiveInt
    source_start: NonNegativeInt
    source_stop: PositiveInt
    target_frame: NonNegativeInt
    camera_views: Annotated[tuple[WindowView, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if (
            not self.source_start
            <= self.target_frame
            < self.source_stop
            <= self.clip_frames
        ):
            raise ValueError(
                "The window must contain its target frame within the source clip"
            )
        if len({view.camera_id for view in self.camera_views}) != len(
            self.camera_views
        ):
            raise ValueError("A window needs distinct camera views")
        period = 1 / Fraction(*self.original_fps)
        for view in self.camera_views:
            source, saved = view.source_clock, view.window_clock
            if isinstance(source, PresentationClock):
                if (
                    len(self.camera_views) != 1
                    or len(source.frame_pts) != self.clip_frames
                    or not isinstance(saved, PresentationClock)
                    or not source.window(
                        self.source_start, self.source_stop
                    ).same_timing(saved)
                ):
                    raise ValueError(
                        "A presentation-order window must preserve its single source view's PTS and duration"
                    )
            elif (
                not isinstance(saved, FrameClock)
                or source.period != period
                or saved.period != period
                or saved.first_pts != 0
            ):
                raise ValueError(
                    "Source and window PTS must reproduce the original FPS"
                )
        return self

    @property
    def frames(self) -> int:
        return self.source_stop - self.source_start

    def require_candidate(self, candidate: Candidate) -> None:
        if (
            self.candidate_id,
            self.clip_id,
            self.split,
            self.original_fps,
            self.target_frame,
        ) != (
            candidate.candidate_id,
            candidate.clip_id,
            candidate.split,
            candidate.original_fps,
            candidate.original_frame,
        ) or tuple(
            TargetView(
                camera_id=view.camera_id,
                pts=view.source_clock.pts(self.target_frame),
                time_base=view.source_clock.time_base,
            )
            for view in self.camera_views
        ) != candidate.camera_views:
            raise ValueError("Window and candidate identity, views or PTS disagree")


class ContactLabel(Record):
    status: ContactStatus
    kind: Nonempty | None = None
    subtype: Nonempty | None = None

    @model_validator(mode="after")
    def check_status(self) -> Self:
        if self.status == "resolved":
            if self.kind is None or self.subtype is None:
                raise ValueError("A resolved contact requires kind and subtype")
            check_contact(self.kind, self.subtype)
        elif self.kind is not None or self.subtype is not None:
            raise ValueError("Only resolved contacts carry a kind and subtype")
        return self


class ContactDecision(ContactLabel):
    rationale: Nonempty


class Observation(Record):
    observation_id: Nonempty
    relative_frame: int
    relative_time_s: float
    camera_id: Nonempty
    text: Nonempty
    context: Literal["shared", "teacher_only"] = "shared"


class Teacher(ContactDecision):
    schema_version: Literal["event_vlm.teacher.v1"] = "event_vlm.teacher.v1"
    candidate_id: Nonempty
    split: Split
    observations: tuple[Observation, ...]
    temporal_order: tuple[Nonempty, ...]
    evidence: tuple[Nonempty, ...]
    teacher_model: Nonempty
    teacher_model_version: Nonempty
    prompt_sha256: Sha256
    input_sha256: Sha256
    teacher_context_sha256: Sha256 | None = None
    generated_at: Annotated[datetime, AwareDatetime]
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    elapsed_s: Annotated[float, Field(ge=0)]
    label_source: Nonempty
    label_conditioned: bool
    audit_status: Literal["pending", "accepted", "rejected"]
    audit_reason: Nonempty | None = None
    revision_of_sha256: Sha256 | None = None

    @model_validator(mode="after")
    def check_observations(self) -> Self:
        by_id = {
            observation.observation_id: observation for observation in self.observations
        }
        if len(by_id) != len(self.observations) or sorted(by_id) != sorted(
            self.temporal_order
        ):
            raise ValueError("Temporal order must list each observation once")
        ordered_frames = [by_id[key].relative_frame for key in self.temporal_order]
        if ordered_frames != sorted(ordered_frames):
            raise ValueError("Temporal order must follow relative frame time")
        if (
            len(set(self.evidence)) != len(self.evidence)
            or not set(self.evidence) <= by_id.keys()
            or (self.status in ("resolved", "no_event") and not self.evidence)
        ):
            raise ValueError("Evidence must reference distinct observations")
        if self.teacher_context_sha256 is None and any(
            observation.context == "teacher_only" for observation in self.observations
        ):
            raise ValueError(
                "Teacher-only observations require a teacher-only input hash"
            )
        if self.audit_status != "pending" and self.audit_reason is None:
            raise ValueError("A completed audit needs its adoption or exclusion reason")
        return self


class Prediction(ContactDecision):
    schema_version: Literal["event_vlm.prediction.v1"] = "event_vlm.prediction.v1"
    candidate_id: Nonempty
    target_frame: NonNegativeInt
    input_sha256: Sha256

    def require_candidate(self, candidate: Candidate) -> None:
        if (self.candidate_id, self.target_frame) != (
            candidate.candidate_id,
            candidate.original_frame,
        ):
            raise ValueError(
                "A prediction must retain its candidate identity and frame"
            )

    def stream_event(self, candidate: Candidate) -> dict[str, object] | None:
        """Produce one event for ball_event_predictions.v1 from a resolved candidate."""
        self.require_candidate(candidate)
        if self.status != "resolved":
            return None
        return {
            "kind": self.kind,
            "frame": self.target_frame,
            "time_s": float(self.target_frame / Fraction(*candidate.original_fps)),
            "score": None,
            "features": {
                "candidate_id": self.candidate_id,
                "subtype": self.subtype,
                "rationale": self.rationale,
                "input_sha256": self.input_sha256,
            },
            "flags": [],
        }
