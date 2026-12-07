"""Build a v1 point outcome GT document over an ingest fixture's scored clips."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.tennis_scene.analytics.ingest.input_files import json_object, sha256_value
from src.tennis_scene.analytics.ingest.published_clip import (
    annotation_digest_for_review,
)
from src.tennis_scene.analytics.ingest.score_adapter import ScoredVideo
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    GT_SCHEMA,
    GT_VERSION,
    TERMINAL_GT_SHA256,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    ClipTimeline,
    GroundTruth,
    GroundTruthPoint,
    _read_point,
    _text,
    scored_clip_timeline,
)


def outcome_gt_document(video: ScoredVideo) -> dict[str, Any]:
    """One reviewed row per clip: a net error with two serves, then unknowns."""
    rows = []
    for clip in video.clips:
        score = clip.confirmed
        assert score is not None
        rows.append(
            {
                "clip_id": clip.v4.clip_id,
                "point_key": "point",
                "match_point_key": clip.match_point_key,
                "terminal_cause": "unknown",
                "cause_detail": None,
                "undetermined_reason": "clip_truncated",
                "deciding_contact_event_id": None,
                "deciding_contact_side": None,
                "winner_side": -1,
                "winner_team": score.winner,
                "terminal_event_id": None,
                "terminal_frame": None,
                "terminal_time_s": None,
                "serve_attempts": [],
                "confidence": "low",
                "rationale": "Point leaves view.",
                "evidence": {"cameras": ["cam0"], "frames": [0]},
                "provenance": "human_reviewed",
                "reviewer": "human:fixture",
                "winner_consistency": "consistent",
            }
        )
    rows[0].update(
        terminal_cause="net_error",
        undetermined_reason=None,
        deciding_contact_event_id="e006",
        deciding_contact_side=1,
        terminal_event_id="e007",
        terminal_frame=26,
        terminal_time_s=26 / 30,
        serve_attempts=[
            {
                "serve_number": 1,
                "replay_index": 0,
                "result": "let",
                "fault_cause": None,
                "source_event_id": "e001",
            },
            {
                "serve_number": 1,
                "replay_index": 1,
                "result": "in",
                "fault_cause": None,
                "source_event_id": "e004",
            },
        ],
    )
    return {
        "schema": "tennis_point_outcome_gt",
        "version": 1,
        "dataset_id": video.release.dataset_id,
        "video_id": video.release.video_id,
        "inputs": {
            "v4_manifest_sha256": video.release.manifest_sha256,
            "projects_sha256": video.projects_sha256,
        },
        "protocol": "knowledge/runs/fixture/README.md",
        "points": rows,
    }


@dataclass(frozen=True, slots=True)
class GroundTruthFile:
    """A parsed reference whose input pins are checked by the caller's release rule."""

    reference: GroundTruth
    dataset_id: str
    video_id: str
    annotation_manifest_sha256: str
    projects_sha256: str


def parse_ground_truth(
    raw: bytes, label: str, clips: Iterable[ClipTimeline], *,
    accepted_versions: tuple[int, ...] = (GT_VERSION,),
    check_score_binding: bool = True,
) -> GroundTruthFile:
    """Validate a reference against clip timelines, leaving input pins to the caller."""
    digest = sha256(raw).hexdigest()
    data = json_object(raw, label)
    inputs = data.get("inputs")
    if (
        data.get("schema") != GT_SCHEMA
        or type(data.get("version")) is not int
        or data["version"] not in accepted_versions
        or not isinstance(inputs, dict)
        or inputs.keys() != {"v4_manifest_sha256", "projects_sha256"}
        or not isinstance(data.get("points"), list)
    ):
        raise ValueError("Terminal GT schema, version, or input pins differ")
    protocol = _text(data.get("protocol"), "protocol")
    timelines = {clip.clip_id: clip for clip in clips}
    points: dict[str, GroundTruthPoint] = {}
    review_conflicts: dict[str, str] = {}
    for row in data["points"]:
        clip_id = "<invalid>"
        try:
            clip_id = _text(row["clip_id"], "clip_id")
            if clip_id in points:
                raise ValueError("Duplicate GT point")
            point = _read_point(
                row, timelines[clip_id], reviewed_v2=data["version"] == 2,
                check_score_binding=check_score_binding,
            )
            if (conflict := row.get("review_conflict")) is not None:
                if (
                    data["version"] != 2
                    or point.terminal_cause != "unknown"
                    or point.provenance != "human_reviewed"
                    or not isinstance(conflict, dict)
                    or conflict.get("status") != "pending_human_review"
                ):
                    raise ValueError("Review conflict requires an unresolved v2 label")
                review_conflicts[clip_id] = _text(conflict.get("reason"), "review conflict reason")
            points[clip_id] = point
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid terminal GT row {clip_id}: {error}") from error
    if points.keys() != timelines.keys():
        raise ValueError("Require exactly one terminal GT row per clip")
    return GroundTruthFile(
        GroundTruth(digest, protocol, points, data["version"], review_conflicts),
        _text(data.get("dataset_id"), "dataset_id"),
        _text(data.get("video_id"), "video_id"),
        sha256_value(inputs["v4_manifest_sha256"], "inputs.v4_manifest_sha256"),
        sha256_value(inputs["projects_sha256"], "inputs.projects_sha256"),
    )


def load_ground_truth(
    path: Path, video: ScoredVideo, *, expected_sha256: str = TERMINAL_GT_SHA256,
    accepted_versions: tuple[int, ...] = (GT_VERSION,),
) -> GroundTruth:
    """Read a pinned reference with one row for every clip and validate against V4."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != sha256_value(expected_sha256, "terminal GT SHA-256"):
        raise ValueError("Terminal GT SHA-256 mismatch")
    parsed = parse_ground_truth(
        raw, str(path), (scored_clip_timeline(clip) for clip in video.clips),
        accepted_versions=accepted_versions,
    )
    if (
        parsed.dataset_id != video.release.dataset_id
        or parsed.video_id != video.release.video_id
        or parsed.annotation_manifest_sha256 != video.release.manifest_sha256
        or annotation_digest_for_review(parsed.dataset_id, parsed.video_id, parsed.projects_sha256) != video.projects_sha256
    ):
        raise ValueError("Terminal GT schema, version, or input pins differ")
    return parsed.reference
