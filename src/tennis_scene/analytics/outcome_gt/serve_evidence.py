"""Recover the serve-result evidence of the v1 draft without relabelling it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    ServeEvidenceBasis,
)

if TYPE_CHECKING:
    from src.tennis_scene.analytics.point_outcome.ground_truth import (
        ClipTimeline,
        GroundTruthPoint,
        TimelineEvent,
    )

ServeObservation = tuple[str, str | None]
ServeObservations = dict[str, dict[str, ServeObservation]]


@dataclass(frozen=True)
class ServeEvidence:
    basis: ServeEvidenceBasis
    event_ids: tuple[str, ...] = ()
    reason: str | None = None


def _returned_after_bounce(
    serve: TimelineEvent, events: Sequence[TimelineEvent], num_frames: int
) -> tuple[str, ...]:
    if serve.court_side not in (-1, 1):
        return ()
    side = serve.court_side
    end = next(
        (
            event.frame
            for event in events
            if event.frame > serve.frame and event.subtype in SERVE_SUBTYPES
        ),
        num_frames,
    )
    following = [event for event in events if serve.frame < event.frame < end]
    bounce = next((event for event in following if event.kind == "bounce"), None)
    if bounce is None:
        return ()
    reply = next(
        (
            event
            for event in following
            if event.kind == "shot"
            and event.court_side == -side
            and event.frame > bounce.frame
        ),
        None,
    )
    return (bounce.source_event_id, reply.source_event_id) if reply is not None else ()


def classify_serve_attempts(
    point: GroundTruthPoint,
    clip: ClipTimeline,
    observed: Mapping[str, ServeObservation] | None,
) -> tuple[ServeEvidence, ...]:
    """Apply build_draft.py's visual overrides, then its annotated return/ace rule."""
    if observed is None and not point.reviewed_serves:
        return tuple(
            ServeEvidence(
                ServeEvidenceBasis.UNKNOWN,
                reason="terminal_gt_serve_observations_missing",
            )
            for _ in point.serve_attempts
        )
    visual_observations = {key: value for key, value in (observed or {}).items() if key not in point.reviewed_serves}
    if not visual_observations.keys() <= {
        attempt.source_event_id for attempt in point.serve_attempts
    }:
        raise ValueError(
            f"{clip.clip_id}: a visual observation has no GT serve attempt"
        )
    events = tuple(event for event in clip.adopted_events if event.in_point)
    by_event = {event.source_event_id: event for event in events}
    evidence = []
    for attempt in point.serve_attempts:
        event_id = attempt.source_event_id
        if event_id is not None and event_id in point.reviewed_serves:
            if point.reviewed_serves[event_id] != (attempt.result, attempt.fault_cause):
                raise ValueError(f"{clip.clip_id}/{event_id}: human observation and GT differ")
            if attempt.result == "unknown":
                evidence.append(ServeEvidence(ServeEvidenceBasis.UNKNOWN, reason="reviewed_serve_result_unknown"))
            else:
                evidence.append(ServeEvidence(ServeEvidenceBasis.REVIEWED))
            continue
        visual = visual_observations.get(event_id) if event_id is not None else None
        if visual is not None and visual != (attempt.result, attempt.fault_cause):
            raise ValueError(
                f"{clip.clip_id}/{event_id}: visual observation and GT differ"
            )
        if visual is not None and attempt.result != "unknown":
            evidence.append(ServeEvidence(ServeEvidenceBasis.VISUAL))
            continue
        reason = "terminal_gt_serve_evidence_unresolved"
        if visual is not None:
            reason = "terminal_gt_visual_serve_result_unknown"
        elif event_id is None:
            reason = "terminal_gt_serve_contact_missing"
        elif attempt.result == "in":
            returned = _returned_after_bounce(
                by_event[event_id], events, clip.num_frames
            )
            ace = (
                point.cause_detail == "serve_ace"
                and point.deciding_contact_event_id == event_id
            )
            if returned and not ace:
                evidence.append(ServeEvidence(ServeEvidenceBasis.RETURNED, returned))
                continue
            if ace and not returned:
                evidence.append(ServeEvidence(ServeEvidenceBasis.ACE))
                continue
            if ace and returned:
                reason = "terminal_gt_serve_evidence_conflict"
        evidence.append(ServeEvidence(ServeEvidenceBasis.UNKNOWN, reason=reason))
    return tuple(evidence)
