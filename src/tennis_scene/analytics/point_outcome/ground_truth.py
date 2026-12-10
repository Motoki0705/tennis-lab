"""Validate the separately frozen point outcome reference after inference."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from math import isclose, isfinite
from typing import Any, Protocol, cast, get_args

from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES, AnnotatedClip
from src.tennis_scene.analytics.ingest.score_adapter import (
    POINT_KEY,
    ScoredClip,
)
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_CONFIDENCES,
    GT_SERVE_RESULTS,
    GT_SOURCE_KINDS,
    GT_VERSION,
    GroundTruthConfidence,
    GroundTruthSource,
    GtFaultCause,
    ServeResult,
)
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.point_outcomes import (
    MatchPointOutcomes,
    apply_point_reviews,
    point_sha256,
    read_match_point_outcomes,
    verify_outcome_media,
)
from src.utils.tennis_rules import STANDARD_SERVICE_ATTEMPTS
from src.utils.tennis_scoring import CourtEnd
from src.utils.tennis_service import AdjudicatedServiceCall, ServiceState

UNRETURNED_DETAILS = ("serve_ace", "rally_untouched")


class TimelineEvent(Protocol):
    """The annotated fields that a reference row may cite."""

    @property
    def source_event_id(self) -> str: ...

    @property
    def frame(self) -> int: ...

    @property
    def kind(self) -> str: ...

    @property
    def subtype(self) -> str | None: ...

    @property
    def in_point(self) -> bool: ...

    @property
    def court_side(self) -> int | None: ...


@dataclass(frozen=True, slots=True)
class ClipTimeline:
    """One clip's confirmed score and adopted annotations, from files or the store."""

    clip_id: str
    num_frames: int
    fps: float
    camera_ids: frozenset[str]
    match_point_key: str | None
    confirmed_winner: str | None
    adopted_events: tuple[TimelineEvent, ...]
    excluded_contacts: tuple[TimelineEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class GroundTruthAttempt:
    serve_number: int | None
    replay_index: int | None
    result: ServeResult
    fault_cause: GtFaultCause | None
    source_event_id: str | None


@dataclass(frozen=True, slots=True)
class GroundTruthPoint:
    terminal_cause: TerminalCause
    cause_detail: str | None
    winner_side: CourtEnd | None
    deciding_contact_event_id: str | None
    terminal_event_id: str | None
    terminal_frame: int | None
    terminal_time_s: float | None
    confidence: GroundTruthConfidence
    provenance: GroundTruthSource
    winner_consistency: str
    undetermined_reason: str | None
    point_key: str = POINT_KEY
    match_point_key: str | None = None
    winner_team: str | None = None
    deciding_contact_side: CourtEnd | None = None
    serve_attempts: tuple[GroundTruthAttempt, ...] = ()
    reviewer: str = ""
    rationale: str = ""
    evidence_cameras: tuple[str, ...] = ()
    evidence_frames: tuple[int, ...] = ()
    reviewed_serves: dict[str, tuple[str, str | None] | None] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GroundTruth:
    sha256: str
    protocol: str
    points: dict[str, GroundTruthPoint]
    version: int = GT_VERSION
    review_conflicts: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MatchGroundTruth:
    reference: GroundTruth
    serve_observations: dict[str, dict[str, tuple[str, str | None]]]
    serve_observations_sha256: str


def load_match_ground_truth(
    layout: MatchLayout,
    clips: Iterable[ClipTimeline],
    *,
    release_dataset_id: str,
    check_score_binding: bool = True,
    through_review: int | None = None,
) -> MatchGroundTruth:
    """Compose the point labels and bind them to the selected reconstruction timeline."""
    if release_dataset_id != layout.match_id:
        raise ValueError("The reconstruction and point references must belong to the same match")
    return compose_match_ground_truth(
        layout, read_match_point_outcomes(layout), clips,
        check_score_binding=check_score_binding, through_review=through_review,
    )


def compose_match_ground_truth(
    layout: MatchLayout,
    outcome: MatchPointOutcomes,
    clips: Iterable[ClipTimeline],
    *,
    check_score_binding: bool,
    through_review: int | None = None,
) -> MatchGroundTruth:
    """Validate composed labels against the reconstruction before storing them."""
    rows = outcome.points
    version = 2
    if through_review is not None:
        if not 0 <= through_review <= len(outcome.review.rounds):
            raise ValueError("Point review count is outside the saved history")
        rows = apply_point_reviews(
            outcome.drafts, outcome.review.model_copy(update={"rounds": outcome.review.rounds[:through_review]}),
            outcome.annotation_digests(),
        )
        version = 1
    observations = outcome.serve_observations()
    reviewed_serves = outcome.reviewed_service_changes(through_review)
    published_observations = {}
    points = {}
    conflicts = {}
    checked = set()
    for timeline in clips:
        clip_id = timeline.clip_id
        layout.clip_name(clip_id)
        annotation = outcome.annotations[clip_id]
        if (annotation.num_frames, annotation.fps, set(annotation.media_sha256)) != (
            timeline.num_frames, timeline.fps, set(timeline.camera_ids),
        ):
            raise ValueError(f"Point estimates disagree with the clip grid: {clip_id}")
        verify_outcome_media(layout, annotation)
        contacts = {
            event.model_extra.get("source_event_id", event.id) if event.model_extra else event.id:
            (event.frame, event.kind, event.subtype) for event in annotation.events
        }
        if len(contacts) != len(annotation.events) or contacts != {
            event.source_event_id: (event.frame, event.kind, event.subtype)
            for event in timeline.adopted_events
        }:
            raise ValueError(f"Point estimates and ingested contacts differ: {clip_id}")
        if clip_id in checked:
            raise ValueError(f"Duplicate outcome timeline: {clip_id}")
        checked.add(clip_id)
        row = rows[clip_id]
        try:
            point = _read_point(row, timeline, allow_human_corrected_contact=version == 2, check_score_binding=check_score_binding)
            if (conflict := row.get("review_conflict")) is not None:
                if (
                    point.terminal_cause != "unknown" or point.provenance != "human_reviewed"
                    or not isinstance(conflict, dict) or conflict.get("status") != "pending_human_review"
                ):
                    raise ValueError("Review conflict requires an unresolved human review")
                conflicts[clip_id] = _text(conflict.get("reason"), "review conflict reason")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid match point {clip_id}: {error}") from error
        points[clip_id] = replace(point, reviewed_serves=reviewed_serves.get(clip_id, {}))
        if clip_id in observations:
            if not observations[clip_id].keys() <= contacts.keys():
                raise ValueError(f"Serve observations cite an unknown contact: {clip_id}")
            published_observations[clip_id] = observations[clip_id]
    if checked != rows.keys():
        raise ValueError("Require exactly one point estimate per ingested clip")
    digest = outcome.digest(rows, reviewed_serves)
    return MatchGroundTruth(
        GroundTruth(digest, outcome.protocol, points, version, conflicts),
        published_observations, point_sha256(observations),
    )


def scored_clip_timeline(clip: ScoredClip) -> ClipTimeline:
    return annotated_clip_timeline(
        clip.annotated_clip,
        match_point_key=clip.match_point_key,
        confirmed_winner=clip.confirmed.winner if clip.confirmed is not None else None,
    )


def annotated_clip_timeline(
    clip: AnnotatedClip,
    *,
    match_point_key: str | None = None,
    confirmed_winner: str | None = None,
) -> ClipTimeline:
    return ClipTimeline(
        clip.clip_id,
        clip.clip.num_frames,
        clip.clip.fps,
        frozenset(clip.clip.camera_ids),
        match_point_key,
        confirmed_winner,
        tuple(event for event in clip.events if event.adopted),
        tuple(event for event in clip.events if not event.adopted and event.kind == "shot"),
    )


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} requires nonempty text")
    return value


def _event(
    events: Mapping[str, TimelineEvent], value: object, *, kind: str | None = None
) -> TimelineEvent | None:
    if value is None:
        return None
    event = events.get(_text(value, "event_id"))
    if event is None or (kind is not None and event.kind != kind):
        raise ValueError(f"Unknown or incompatible annotated event ID: {value}")
    return event


def _read_attempts(
    raw: object, events: Mapping[str, TimelineEvent]
) -> tuple[GroundTruthAttempt, ...]:
    if not isinstance(raw, list):
        raise ValueError("serve_attempts must be a list")
    used: set[str] = set()
    previous = -1
    # An excerpt can start on either serve, with an unknown earlier replay count.
    positions = {
        (ServiceState(number), False)
        for number in range(1, STANDARD_SERVICE_ATTEMPTS + 1)
    }
    attempts = []
    for attempt in raw:
        number, replay = attempt["serve_number"], attempt["replay_index"]
        result: ServeResult = attempt["result"]
        fault = attempt["fault_cause"]
        if not (
            (number is None and replay is None)
            or (
                type(number) is int
                and 1 <= number <= STANDARD_SERVICE_ATTEMPTS
                and type(replay) is int
                and replay >= 0
            )
        ):
            raise ValueError("Invalid serve number or replay index")
        if result not in GT_SERVE_RESULTS or (
            fault is not None
            and (result != "fault" or fault not in get_args(GtFaultCause))
        ):
            raise ValueError("Invalid serve result or fault cause")
        if number is not None and replay is not None:
            positions = {
                (ServiceState(number, replay), True)
                for position, exact in positions
                if number == position.number
                and replay >= position.replay_index
                and (not exact or replay == position.replay_index)
            }
        if not positions:
            raise ValueError(
                "Serve attempts disagree with the previous attempt result or numbering"
            )
        calls: tuple[AdjudicatedServiceCall, ...] = (
            ("let", "fault") if result == "unknown" else (result,)
        )
        positions = {
            (following, exact or following.number != position.number)
            for position, exact in positions
            for call in calls
            if (following := position.next_attempt(call)) is not None
        }
        event = _event(events, attempt["source_event_id"], kind="shot")
        if event is not None:
            if (
                event.subtype not in SERVE_SUBTYPES
                or not event.in_point
                or event.source_event_id in used
                or event.frame <= previous
            ):
                raise ValueError("Serve evidence must identify consecutive annotated serves")
            used.add(event.source_event_id)
            previous = event.frame
        attempts.append(
            GroundTruthAttempt(
                number,
                replay,
                result,
                fault,
                event.source_event_id if event is not None else None,
            )
        )
    return tuple(attempts)


def _read_point(
    row: dict[str, Any], clip: ClipTimeline, *, allow_human_corrected_contact: bool,
    check_score_binding: bool,
) -> GroundTruthPoint:
    winner_team = row["winner_team"]
    if (
        row["point_key"] != POINT_KEY
        or winner_team not in (None, "A", "B")
        or (check_score_binding and (
            row["match_point_key"] != clip.match_point_key
            or winner_team != clip.confirmed_winner
        ))
    ):
        raise ValueError("Point identity or winner disagrees with confirmed scores")
    winner_side = row["winner_side"]
    contact_side = row["deciding_contact_side"]
    if (
        (winner_side is not None and (type(winner_side) is not int or winner_side not in (-1, 1)))
        or (
            contact_side is not None
            and (type(contact_side) is not int or contact_side not in (-1, 1))
        )
    ):
        raise ValueError("Invalid winner or contact court side")

    cause = row["terminal_cause"]
    detail, reason = row["cause_detail"], row["undetermined_reason"]
    if cause not in get_args(TerminalCause):
        raise ValueError("Invalid terminal cause")
    if cause == "unreturned":
        if detail not in UNRETURNED_DETAILS:
            raise ValueError("Unreturned points require the serve or rally detail")
    elif cause == "other":
        if re.fullmatch(r"[a-z][a-z0-9_]*", _text(detail, "cause_detail")) is None:
            raise ValueError("Other causes require a protocol detail code")
    elif detail is not None:
        raise ValueError("Cause detail is reserved for unreturned and other")
    if cause == "unknown":
        _text(reason, "undetermined_reason")
    elif reason is not None:
        raise ValueError("Undetermined reason is reserved for unknown causes")

    adopted = {event.source_event_id: event for event in clip.adopted_events}
    contact_id = row["deciding_contact_event_id"]
    reviewed_contact = None
    if allow_human_corrected_contact and row["provenance"] == "human_corrected":
        # C1 accepts a reviewed contact from the annotation timeline, including excluded shots.
        reviewed_contact = next(
            (event for event in clip.excluded_contacts if event.source_event_id == contact_id),
            None,
        )
    contact = reviewed_contact or _event(adopted, contact_id, kind="shot")
    terminal = _event(adopted, row["terminal_event_id"])
    frame, time_s = row["terminal_frame"], row["terminal_time_s"]
    frames, fps = clip.num_frames, clip.fps
    if frame is None:
        if time_s is not None or terminal is not None:
            raise ValueError("Terminal event and time require a terminal frame")
    elif (
        type(frame) is not int
        or not 0 <= frame < frames
        or type(time_s) not in (int, float)
        or not isfinite(time_s)
        or not isclose(time_s, frame / fps, rel_tol=0.0, abs_tol=1e-6)
        or (terminal is not None and terminal.frame != frame)
        or (contact is not None and contact.frame > frame)
    ):
        raise ValueError("Terminal frame/time disagrees with the annotation timeline")
    if contact is not None and (
        (not contact.in_point and reviewed_contact is None)
        or (cause == "double_fault" and contact.subtype not in SERVE_SUBTYPES)
    ):
        raise ValueError("Invalid deciding contact for this point")
    attempts = _read_attempts(row["serve_attempts"], adopted)

    confidence = row["confidence"]
    provenance = row["provenance"]
    consistency = row["winner_consistency"]
    reviewer = _text(row["reviewer"], "reviewer")
    if (
        provenance not in GT_SOURCE_KINDS
        or not reviewer.startswith("ai:" if provenance == "ai_draft" else "human:")
        or confidence not in GT_CONFIDENCES
        or consistency not in ("consistent", "conflict")
    ):
        raise ValueError("Invalid review provenance")
    rationale = _text(row["rationale"], "rationale")
    evidence = row["evidence"]
    if not isinstance(evidence, dict) or evidence.keys() != {"cameras", "frames"}:
        raise ValueError("Review evidence requires cameras and frames")
    cameras, evidence_frames = evidence["cameras"], evidence["frames"]
    if (
        not isinstance(cameras, list)
        or any(camera not in clip.camera_ids for camera in cameras)
        or not isinstance(evidence_frames, list)
        or any(
            type(index) is not int or not 0 <= index < frames
            for index in evidence_frames
        )
    ):
        raise ValueError("Review evidence lies outside the annotated clip")
    return GroundTruthPoint(
        terminal_cause=cast(TerminalCause, cause),
        cause_detail=detail,
        winner_side=cast(CourtEnd | None, winner_side),
        deciding_contact_event_id=contact.source_event_id
        if contact is not None
        else None,
        terminal_event_id=terminal.source_event_id if terminal is not None else None,
        terminal_frame=frame,
        terminal_time_s=time_s,
        confidence=confidence,
        provenance=provenance,
        winner_consistency=consistency,
        undetermined_reason=reason,
        point_key=row["point_key"],
        match_point_key=row["match_point_key"],
        winner_team=winner_team,
        deciding_contact_side=cast(CourtEnd | None, contact_side),
        serve_attempts=attempts,
        reviewer=reviewer,
        rationale=rationale,
        evidence_cameras=tuple(cameras),
        evidence_frames=tuple(evidence_frames),
    )
