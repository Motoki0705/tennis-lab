"""Validate the separately frozen point outcome reference after inference."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from typing import Any, Literal, cast, get_args

from src.tennis_scene.analytics.ingest.input_files import json_object, sha256_value
from src.tennis_scene.analytics.ingest.score_adapter import (
    POINT_KEY,
    ScoredClip,
    ScoredVideo,
)
from src.tennis_scene.analytics.ingest.v4_reader import SERVE_SUBTYPES, V4Event
from src.tennis_scene.analytics.metrics import TerminalCause
from src.tennis_scene.analytics.point_outcome.rules import (
    AttemptResult,
    CourtSide,
    FaultCause,
)

GT_SCHEMA = "tennis_point_outcome_gt"
TERMINAL_GT_SHA256 = "6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02"


@dataclass(frozen=True, slots=True)
class GroundTruthAttempt:
    serve_number: int | None
    replay_index: int | None
    result: AttemptResult
    fault_cause: FaultCause | None
    source_event_id: str | None


@dataclass(frozen=True, slots=True)
class GroundTruthPoint:
    terminal_cause: TerminalCause
    cause_detail: str | None
    winner_side: CourtSide
    deciding_contact_event_id: str | None
    terminal_event_id: str | None
    terminal_frame: int | None
    terminal_time_s: float | None
    confidence: Literal["high", "low"]
    provenance: str
    winner_consistency: str
    undetermined_reason: str | None
    serve_attempts: tuple[GroundTruthAttempt, ...] = ()


@dataclass(frozen=True, slots=True)
class GroundTruth:
    sha256: str
    protocol: str
    points: dict[str, GroundTruthPoint]


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} requires nonempty text")
    return value


def _event(
    events: dict[str, V4Event], value: object, *, kind: str | None = None
) -> V4Event | None:
    if value is None:
        return None
    event = events.get(_text(value, "event_id"))
    if event is None or (kind is not None and event.kind != kind):
        raise ValueError(f"Unknown or incompatible V4 event ID: {value}")
    return event


def _validate_attempts(
    raw: object, events: dict[str, V4Event]
) -> tuple[GroundTruthAttempt, ...]:
    if not isinstance(raw, list):
        raise ValueError("serve_attempts must be a list")
    attempts = []
    used: set[str] = set()
    previous = -1
    previous_attempt: tuple[int, int, str] | None = None
    for attempt in raw:
        number, replay = attempt["serve_number"], attempt["replay_index"]
        result, fault = attempt["result"], attempt["fault_cause"]
        if not (
            (number is None and replay is None)
            or (
                type(number) is int
                and number in (1, 2)
                and type(replay) is int
                and replay >= 0
            )
        ):
            raise ValueError("Invalid serve number or replay index")
        if result not in ("in", "fault", "let", "unknown") or (
            fault is not None
            and (result != "fault" or fault not in get_args(FaultCause))
        ):
            raise ValueError("Invalid serve result or fault cause")
        if previous_attempt is not None and number is not None:
            old_number, old_replay, old_result = previous_attempt
            if (
                (
                    old_result == "let"
                    and (number, replay) != (old_number, old_replay + 1)
                )
                or (old_result == "fault" and (number, replay) != (old_number + 1, 0))
                or old_result == "in"
            ):
                raise ValueError(
                    "Serve attempts disagree with the previous attempt result"
                )
        previous_attempt = (
            (number, replay, result)
            if number is not None and replay is not None
            else None
        )
        event = _event(events, attempt["source_event_id"], kind="shot")
        if event is not None:
            if (
                event.subtype not in SERVE_SUBTYPES
                or not event.in_point
                or event.source_event_id in used
                or event.frame <= previous
            ):
                raise ValueError("Serve evidence must identify consecutive V4 serves")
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


def _read_point(row: dict[str, Any], clip: ScoredClip) -> GroundTruthPoint:
    score = clip.confirmed
    if (
        row["point_key"] != POINT_KEY
        or row["match_point_key"] != clip.match_point_key
        or score is None
        or row["winner_team"] != score.winner
    ):
        raise ValueError("Point identity or winner disagrees with confirmed scores")
    winner_side = row["winner_side"]
    contact_side = row["deciding_contact_side"]
    if (
        type(winner_side) is not int
        or winner_side not in (-1, 1)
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
        if detail not in ("serve_ace", "rally_untouched"):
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

    adopted = {
        event.source_event_id: event for event in clip.v4.events if event.adopted_in_v4
    }
    contact = _event(adopted, row["deciding_contact_event_id"], kind="shot")
    terminal = _event(adopted, row["terminal_event_id"])
    frame, time_s = row["terminal_frame"], row["terminal_time_s"]
    frames, fps = clip.v4.clip.num_frames, clip.v4.clip.fps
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
        raise ValueError("Terminal frame/time disagrees with the V4 timeline")
    if contact is not None and (
        not contact.in_point
        or (cause == "double_fault" and contact.subtype not in SERVE_SUBTYPES)
    ):
        raise ValueError("Invalid deciding contact for this point")
    attempts = _validate_attempts(row["serve_attempts"], adopted)

    confidence = row["confidence"]
    provenance = row["provenance"]
    consistency = row["winner_consistency"]
    if (
        provenance not in ("ai_draft", "human_reviewed", "human_corrected")
        or not _text(row["reviewer"], "reviewer").startswith(
            "ai:" if provenance == "ai_draft" else "human:"
        )
        or confidence not in ("high", "low")
        or consistency not in ("consistent", "conflict")
    ):
        raise ValueError("Invalid review provenance")
    _text(row["rationale"], "rationale")
    evidence = row["evidence"]
    cameras, evidence_frames = evidence["cameras"], evidence["frames"]
    if (
        not isinstance(cameras, list)
        or any(camera not in clip.v4.clip.camera_ids for camera in cameras)
        or not isinstance(evidence_frames, list)
        or any(
            type(index) is not int or not 0 <= index < frames
            for index in evidence_frames
        )
    ):
        raise ValueError("Review evidence lies outside the V4 clip")
    return GroundTruthPoint(
        terminal_cause=cast(TerminalCause, cause),
        cause_detail=detail,
        winner_side=cast(CourtSide, winner_side),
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
        serve_attempts=attempts,
    )


def load_ground_truth(
    path: Path, video: ScoredVideo, *, expected_sha256: str = TERMINAL_GT_SHA256
) -> GroundTruth:
    """Read exactly one frozen v1 row for every clip and validate against V4."""
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != sha256_value(expected_sha256, "terminal GT SHA-256"):
        raise ValueError("Terminal GT SHA-256 mismatch")
    data = json_object(raw, str(path))
    if (
        data.get("schema") != GT_SCHEMA
        or type(data.get("version")) is not int
        or data["version"] != 1
        or data.get("dataset_id") != video.release.dataset_id
        or data.get("video_id") != video.release.video_id
        or data.get("inputs")
        != {
            "v4_manifest_sha256": video.release.manifest_sha256,
            "projects_sha256": video.projects_sha256,
        }
        or not isinstance(data.get("points"), list)
    ):
        raise ValueError("Terminal GT schema, version, or input pins differ")
    protocol = _text(data.get("protocol"), "protocol")
    clips = {clip.v4.clip_id: clip for clip in video.clips}
    points: dict[str, GroundTruthPoint] = {}
    for row in data["points"]:
        clip_id = "<invalid>"
        try:
            clip_id = _text(row["clip_id"], "clip_id")
            if clip_id in points:
                raise ValueError("Duplicate GT point")
            points[clip_id] = _read_point(row, clips[clip_id])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid terminal GT row {clip_id}: {error}") from error
    if points.keys() != clips.keys():
        raise ValueError("Require exactly one terminal GT row per clip")
    return GroundTruth(digest, protocol, points)
