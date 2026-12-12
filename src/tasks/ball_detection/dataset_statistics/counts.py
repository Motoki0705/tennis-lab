"""Streaming camera-clip, frame and instance totals for the UI and audits."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from src.tasks.ball_detection.data.datasets.contracts import SPLITS, ClipMetadata
from src.tasks.ball_detection.data.datasets.observations import (
    POINT_KIND_NAMES,
    is_unknown,
    scored,
)
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip


def review_frame(clip: CameraClip, index: int) -> dict[str, Any]:
    frame = clip[index]
    kinds = {point.kind for point in frame.balls}
    state = "unreviewed"
    if frame.annotated:
        state = "reference"
        if scored(frame, unknown=is_unknown(clip, index)):
            state = "scored_positive" if "observed" in kinds else "scored_negative"
    return {
        "supervision": state,
        "point_kinds": [name for name in POINT_KIND_NAMES if name in kinds],
        "context": not frame.is_target,
        "segment_break": frame.break_before,
        "event": frame.event,
        "time_seconds": float(frame.pts * frame.time_base),
    }


REVIEW_FILTERS = (
    "scored_positive",
    "scored_negative",
    "reference",
    "unreviewed",
    *POINT_KIND_NAMES,
    "context",
    "segment_break",
)


def review_positions(clip: CameraClip) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = {name: [] for name in REVIEW_FILTERS}
    for index in range(len(clip)):
        state = review_frame(clip, index)
        positions[state["supervision"]].append(index)
        for name in state["point_kinds"]:
            positions[name].append(index)
        for name in ("context", "segment_break"):
            if state[name]:
                positions[name].append(index)
    return positions


def counts(clip: CameraClip) -> dict[str, int]:
    return {
        "frames": len(clip),
        **{key: len(indices) for key, indices in review_positions(clip).items()},
    }


def summarize_dataset(
    dataset: BallDataset,
    clips: Iterable[ClipMetadata] | None = None,
    *,
    per_clip: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Visit all validated annotations without opening the JPEG payloads."""
    selected = dataset.clips if clips is None else tuple(clips)
    points: Counter[str] = Counter(dict.fromkeys(POINT_KIND_NAMES, 0))
    frames: Counter[str] = Counter()
    groups: dict[str, set[str]] = {split: set() for split in SPLITS}
    splits = {split: dict(clips=0, frames=0, groups=0) for split in SPLITS}
    for meta in selected:
        clip = dataset.read_clip(meta.clip_id)
        summary = counts(clip)
        if per_clip is not None:
            per_clip[meta.clip_id] = summary
        frames.update(summary)
        points.update(point.kind for sample in clip for point in sample.balls)
        group = (
            meta.clip_id.rsplit("/", 1)[0]
            if meta.dataset == "meiji" and meta.recording_kind == "4cam"
            else meta.recording_id
        )
        groups[clip.split].add(group)
        split = splits[clip.split]
        split["clips"] += 1
        split["frames"] += len(clip)
        split["groups"] = len(groups[clip.split])
    return dict(
        dataset=dataset.dataset,
        digest=dataset.digest,
        clips=len(selected),
        counts=dict(frames),
        point_counts=dict(points),
        splits=splits,
    )
