"""Recover the serve-result evidence of the v1 draft without relabelling it."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from src.tennis_scene.analytics.ingest.input_files import sha256_value
from src.tennis_scene.analytics.ingest.v4_reader import SERVE_SUBTYPES
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_FAULT_CAUSES,
    GT_SERVE_RESULTS,
    MEIJI_SERVE_OBSERVATIONS_SHA256,
    TERMINAL_GT_SHA256,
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


def read_serve_observations(
    path: Path | None, expected_sha256: str | None, *, gt_sha256: str, video_id: str
) -> tuple[ServeObservations | None, str | None]:
    """Read the explicit visual overrides that accompanied the v1 protocol."""
    if path is None:
        if expected_sha256 is not None:
            raise ValueError("Specify --serve-observations with its SHA-256")
        return None, None
    if gt_sha256 == TERMINAL_GT_SHA256:
        if expected_sha256 not in (None, MEIJI_SERVE_OBSERVATIONS_SHA256):
            raise ValueError("Serve observations pin differs from the frozen Meiji pin")
        pin = MEIJI_SERVE_OBSERVATIONS_SHA256
    else:
        pin = sha256_value(expected_sha256, "serve-observations-sha256")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Serve observations SHA-256 differs from the expected pin")

    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t")
    if reader.fieldnames != ["clip", "event", "result", "fault_cause"]:
        raise ValueError("Invalid serve observations TSV header")
    observed: ServeObservations = {}
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Invalid serve observation on line {reader.line_num}")
        clip, event, result, fault = (row[key] for key in reader.fieldnames)
        if (
            re.fullmatch(r"[0-9]+", clip) is None
            or re.fullmatch(r"[0-9]+", event) is None
            or result not in GT_SERVE_RESULTS
            or (fault != "-" and (result != "fault" or fault not in GT_FAULT_CAUSES))
        ):
            raise ValueError(f"Invalid serve observation on line {reader.line_num}")
        by_event = observed.setdefault(f"{video_id}/clip_{clip}", {})
        event_id = f"e{event}"
        if event_id in by_event:
            raise ValueError(f"Duplicate serve observation on line {reader.line_num}")
        by_event[event_id] = (result, None if fault == "-" else fault)
    return observed, pin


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
    """Apply build_draft.py's visual overrides, then its V4 return/ace rule."""
    if observed is None:
        return tuple(
            ServeEvidence(
                ServeEvidenceBasis.UNKNOWN,
                reason="terminal_gt_serve_observations_missing",
            )
            for _ in point.serve_attempts
        )
    if not observed.keys() <= {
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
        visual = observed.get(event_id) if event_id is not None else None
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
