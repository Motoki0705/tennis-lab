"""Detailed annotation evidence used by match analytics."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.ball_event_labels import EVENT_CLASSES_V4
from src.tennis_scene.generate_dataset.manifest import ClipManifest

SPLITS = ("train", "val", "test")
SERVE_SUBTYPES = ("serve_overhead", "serve_underhand")


@dataclass(frozen=True)
class AnnotatedEvent:
    source_event_id: str
    frame: int
    kind: str
    subtype: str | None
    status: str | None
    frame_uncertainty: int | None
    court_side: int | None
    adopted: bool
    in_point: bool
    excluded_reason: str | None
    evidence: dict[str, Any]
    outside_point_reason: str | None = None


@dataclass(frozen=True)
class AnnotatedClip:
    clip: ClipManifest
    split: str
    global_start_sec: float
    global_end_sec: float
    events: tuple[AnnotatedEvent, ...]
    coverage: NDArray[np.bool_]
    provenance: dict[str, Any]

    @property
    def clip_id(self) -> str:
        clip_id: str = self.clip.clip_id
        return clip_id


@dataclass(frozen=True)
class AnnotatedMatch:
    benchmark_id: str
    dataset_id: str
    video_id: str
    manifest_sha256: str
    sha256sums_sha256: str
    verified_files: int
    listed_files: int
    clips: tuple[AnnotatedClip, ...]
    scene_schema_version: int = 4


def _decoded_events(
    arrays: dict[str, NDArray[Any]], labels: dict[str, Any]
) -> dict[tuple[int, str], tuple[str, str, int, int]]:
    events = {}
    for frame, kind, subtype, status, uncertainty, side in zip(
        arrays["ball_event_frame"],
        arrays["ball_event_kind"],
        arrays["ball_event_subtype"],
        arrays["ball_event_status"],
        arrays["ball_event_frame_uncertainty"],
        arrays["ball_event_side"],
        strict=True,
    ):
        events[(int(frame), labels["classes"][kind])] = (
            labels["subtypes"][subtype],
            labels["statuses"][status],
            int(uncertainty),
            int(side),
        )
    return events


def _event_rows(
    evidence: dict[str, Any],
    events: dict[tuple[int, str], tuple[str, str, int, int]],
    num_frames: int,
) -> tuple[AnnotatedEvent, ...]:
    rows: list[AnnotatedEvent] = []
    seen: set[str] = set()
    hint_sides = evidence["player_hint_reference"]

    def identity(item: dict[str, Any]) -> tuple[str, int]:
        source_id, frame = item["source_event_id"], item["frame"]
        if not isinstance(source_id, str) or not source_id.strip() or source_id in seen:
            raise ValueError(f"Missing or duplicate original event ID: {source_id!r}")
        if type(frame) is not int or not 0 <= frame < num_frames:
            raise ValueError(f"Invalid frame for {source_id}: {frame!r}")
        if type(item["old_in_point"]) is not bool:
            raise ValueError(f"Missing original point eligibility for {source_id}")
        seen.add(source_id)
        return source_id, frame

    for item in evidence["events"]:
        source_id, frame = identity(item)
        kind = item["kind"]
        key = (frame, kind)
        hint = item.get("player_hint") if kind == "shot" else None
        side = hint_sides[hint] if hint is not None else 0
        label = (item["subtype"], item["status"], item["frame_uncertainty"], side)
        if events.pop(key, None) != label:
            raise ValueError(f"Component evidence and NPZ disagree for {source_id}")
        rows.append(
            AnnotatedEvent(
                source_id,
                frame,
                kind,
                *label,
                True,
                item["old_in_point"],
                None,
                item,
                None if item["old_in_point"] else "outside_original_point",
            )
        )
    if events:
        raise ValueError(
            "An adopted NPZ event has no original event ID in the component"
        )

    for item in evidence["excluded_events"]:
        source_id, frame = identity(item)
        reason, kind = item["reason"], item["old_kind"]
        if (
            not isinstance(reason, str)
            or not reason.strip()
            or kind not in EVENT_CLASSES_V4
        ):
            raise ValueError(f"Invalid annotation exclusion evidence for {source_id}")
        rows.append(
            AnnotatedEvent(
                source_id,
                frame,
                kind,
                None,
                None,
                None,
                None,
                False,
                False,
                reason,
                item,
                "excluded_by_annotation",
            )
        )

    # An adopted bounce after a service let is still a dead-ball observation.
    result = []
    after_let = False
    for event in sorted(rows, key=lambda row: (row.frame, row.source_event_id)):
        if event.adopted:
            if event.in_point and event.subtype in SERVE_SUBTYPES:
                after_let = False
            elif event.in_point and event.subtype == "service_let":
                after_let = True
            elif after_let and event.subtype == "bounce":
                event = replace(
                    event,
                    in_point=False,
                    outside_point_reason="post_service_let_bounce",
                )
        result.append(event)
    return tuple(result)


def decode_annotation_events(
    arrays: dict[str, NDArray[Any]],
    labels: dict[str, Any],
    evidence: dict[str, Any],
    num_frames: int,
) -> tuple[AnnotatedEvent, ...]:
    """Join the detailed event columns to their original annotation IDs."""
    return _event_rows(evidence, _decoded_events(arrays, labels), num_frames)


def validate_annotation_coverage(
    coverage: NDArray[np.bool_], intervals: list[dict[str, Any]]
) -> None:
    expected: NDArray[np.bool_] = np.ones(len(coverage), dtype=np.bool_)
    for interval in intervals:
        start, end = interval["start"], interval["end"]
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start <= end < len(coverage)
        ):
            raise ValueError("Invalid annotation unlabelable frame interval")
        expected[start : end + 1] = False
    if not np.array_equal(coverage, expected):
        raise ValueError("Component unlabelable intervals disagree with NPZ coverage")
