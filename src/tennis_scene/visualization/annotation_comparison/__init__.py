"""Compare match-local ball positions and event annotations on one media grid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

from src.tennis_scene.ball_events.annotation import (
    AnnotatedEvent,
    BallEventAnnotation,
    read_event_annotation,
)
from src.tennis_scene.ball_positions import (
    BallPositionObservations,
    LoadedBallPositions,
    load_ball_positions,
)
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.utils.checksum import dual_sha256
from src.utils.physics.ball.events import match_event_pairs

EVENT_TOLERANCE_SECONDS = 0.15


@dataclass(frozen=True)
class ClipAnnotation:
    name: str
    positions: LoadedBallPositions
    events: BallEventAnnotation


def load_annotations(
    clip: ClipManifest,
    sources: Sequence[tuple[str, MatchLayout]],
) -> tuple[ClipAnnotation, ...]:
    """Load every source against the registered clip and media."""
    media_sha256 = {
        camera: dual_sha256(clip.media_path(camera)) for camera in clip.camera_ids
    }
    result = []
    for name, layout in sources:
        positions_path = layout.ball_positions_json(clip.clip_name)
        events_path = layout.ball_events_json(clip.clip_name)
        try:
            layout.relative(positions_path)
            layout.relative(events_path)
            positions = load_ball_positions(
                positions_path, clip, media_sha256=media_sha256
            )
            events = read_event_annotation(events_path)
            if (events.clip_id, events.fps, events.num_frames) != (
                clip.clip_id,
                clip.fps,
                clip.num_frames,
            ):
                raise ValueError("Ball events disagree with the clip ID or frame grid")
            if events.media_sha256 != media_sha256:
                raise ValueError("Ball events disagree with the clip media SHA-256")
        except (OSError, ValueError) as error:
            raise ValueError(f"{clip.clip_name} / {name}: {error}") from error
        result.append(ClipAnnotation(name, positions, events))
    return tuple(result)


def group_events(events: Sequence[AnnotatedEvent]) -> dict[int, list[AnnotatedEvent]]:
    groups: dict[int, list[AnnotatedEvent]] = {}
    for event in sorted(events, key=lambda row: (row.frame, row.kind)):
        groups.setdefault(event.frame, []).append(event)
    return groups


def _clip_event_pairs(
    left: BallEventAnnotation,
    right: BallEventAnnotation,
    tolerance: int,
) -> list[dict[str, Any]]:
    left_groups, right_groups = group_events(left.events), group_events(right.events)
    matched = dict(
        match_event_pairs(
            np.array(list(left_groups), dtype=np.int64),
            np.array(list(right_groups), dtype=np.int64),
            tolerance,
        ).tolist()
    )

    def event_rows(events: list[AnnotatedEvent]) -> list[dict[str, Any]]:
        return [
            {"kind": event.kind, "subtype": event.subtype, "frame": event.frame}
            for event in events
        ]

    rows = [
        {
            "left": event_rows(events),
            "right": event_rows(right_groups.get(matched.get(frame, -1), [])),
            "frame_delta": matched[frame] - frame if frame in matched else None,
        }
        for frame, events in left_groups.items()
    ]
    rows.extend(
        {"left": [], "right": event_rows(events), "frame_delta": None}
        for frame, events in right_groups.items()
        if frame not in matched.values()
    )
    return sorted(rows, key=lambda row: (row["left"] or row["right"])[0]["frame"])


def _position_pair(
    left: BallPositionObservations,
    right: BallPositionObservations,
    camera_index: int,
) -> dict[str, int | float | None]:
    left_ok, right_ok = left.usable[camera_index], right.usable[camera_index]
    both = left_ok & right_ok
    distance = np.linalg.norm(
        left.uv_px[camera_index, both] - right.uv_px[camera_index, both],
        axis=1,
    )
    left_only = int(np.count_nonzero(left_ok & ~right_ok))
    right_only = int(np.count_nonzero(right_ok & ~left_ok))
    return {
        "both": int(distance.size),
        "left_only": left_only,
        "right_only": right_only,
        "one_sided": left_only + right_only,
        "median_px": float(np.median(distance)) if distance.size else None,
        "p95_px": float(np.percentile(distance, 95)) if distance.size else None,
        "fraction_over_10_px": float(np.mean(distance > 10)) if distance.size else None,
    }


def clip_report(
    clip: ClipManifest,
    sources: Sequence[ClipAnnotation],
    cameras: Sequence[str],
) -> dict[str, Any]:
    tolerance = round(EVENT_TOLERANCE_SECONDS * clip.fps)
    pairs = list(combinations(sources, 2))
    return {
        "num_frames": clip.num_frames,
        "fps": clip.fps,
        "image_size": [clip.width, clip.height],
        "sources": {
            source.name: {
                "ball_positions_sha256": source.positions.observations.sha256,
                "event_annotation_canonical_sha256": source.events.sha256,
                "point_outcome": source.events.point_outcome.model_dump(
                    mode="json",
                    include={
                        "terminal_cause",
                        "cause_detail",
                        "terminal_frame",
                        "winner_side",
                    },
                ),
            }
            for source in sources
        },
        "event_match_tolerance_frames": tolerance,
        "event_pairs": [
            {
                "sources": [left.name, right.name],
                "events": _clip_event_pairs(left.events, right.events, tolerance),
            }
            for left, right in pairs
        ],
        "cameras": {
            camera: {
                "position_pairs": [
                    {
                        "sources": [left.name, right.name],
                        **_position_pair(
                            left.positions.observations,
                            right.positions.observations,
                            clip.camera_index(camera),
                        ),
                    }
                    for left, right in pairs
                ],
            }
            for camera in cameras
        },
    }
