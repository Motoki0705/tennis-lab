"""Streaming camera-clip, frame and instance totals for the UI and audits."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from src.tasks.ball_detection.data.datasets.contracts import SPLITS, ClipMetadata
from src.tasks.ball_detection.data.datasets.observations import (
    POINT_KIND_NAMES,
    scored,
)
from src.tasks.ball_detection.data.datasets.reader import (
    BallDataset,
    BallSample,
    CameraClip,
)


def _supervision(frame: BallSample, kinds: set[str]) -> str:
    if not frame.annotated:
        return "unreviewed"
    if not scored(frame):
        return "reference"
    return "scored_positive" if "observed" in kinds else "scored_negative"


def review_frame(clip: CameraClip, index: int) -> dict[str, Any]:
    frame = clip[index]
    kinds: set[str] = {point.kind for point in frame.balls}
    state = _supervision(frame, kinds)
    return {
        **({"note": frame.notes} if frame.notes else {}),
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
    "short_gap",
    "empty_target",
    "multiple",
)


@dataclass(frozen=True)
class ClipTotals:
    frames: dict[str, int]
    instances: dict[str, int]


def clip_totals(
    clip: CameraClip, positions: dict[str, list[int]] | None = None
) -> ClipTotals:
    """Count frame flags and instances together. Only the open clip needs jump lists."""
    frames = dict.fromkeys(REVIEW_FILTERS, 0)
    instances: Counter[str] = Counter()

    def mark(key: str, index: int) -> None:
        frames[key] += 1
        if positions is not None:
            positions[key].append(index)

    anchor: tuple[int, str] | None = None
    previous_pts: int | None = None
    # PTS are integral. Compare exactly to 1.5 nominal frame periods.
    max_delta = 3 // (2 * clip.fps * clip.time_base)
    for i, frame in enumerate(clip):
        kinds: set[str] = set()
        for ball in frame.balls:
            instances[ball.kind] += 1
            kinds.add(ball.kind)
        mark(_supervision(frame, kinds), i)
        for kind in kinds:
            mark(kind, i)
        if not frame.is_target:
            mark("context", i)
        elif not frame.balls:
            mark("empty_target", i)
        if len(frame.balls) > 1:
            mark("multiple", i)
        if frame.break_before:
            mark("segment_break", i)

        # A short unresolved run must be bracketed by the same observed track.
        if frame.break_before or (
            previous_pts is not None and frame.pts - previous_pts > max_delta
        ):
            anchor = None
        previous_pts = frame.pts
        if not frame.is_target or len(frame.balls) != 1:
            anchor = None
        elif frame.balls[0].kind == "observed":
            track = frame.balls[0].track_id
            if anchor and track == anchor[1] and 2 <= i - anchor[0] <= 4:
                for j in range(anchor[0] + 1, i):
                    mark("short_gap", j)
            anchor = (i, track) if track is not None else None
        elif frame.balls[0].kind != "unresolved":
            anchor = None
    return ClipTotals({"frames": len(clip), **frames}, dict(instances))


def review_positions(clip: CameraClip) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = {name: [] for name in REVIEW_FILTERS}
    clip_totals(clip, positions)
    return positions


def counts(clip: CameraClip) -> dict[str, int]:
    return clip_totals(clip).frames


def summarize_dataset(
    dataset: BallDataset,
    clips: Iterable[ClipMetadata] | None = None,
    *,
    per_clip: dict[str, dict[str, int]] | None = None,
    totals_for: Callable[[str], ClipTotals] | None = None,
) -> dict[str, Any]:
    """Visit all validated annotations without opening the JPEG payloads."""
    selected = dataset.clips if clips is None else tuple(clips)
    points: Counter[str] = Counter(dict.fromkeys(POINT_KIND_NAMES, 0))
    frames: Counter[str] = Counter()
    groups: dict[str, set[str]] = {split: set() for split in SPLITS}
    splits = {split: dict(clips=0, frames=0, groups=0) for split in SPLITS}
    for meta in selected:
        totals = (
            totals_for(meta.clip_id)
            if totals_for
            else clip_totals(dataset.read_clip(meta.clip_id))
        )
        if per_clip is not None:
            per_clip[meta.clip_id] = totals.frames
        frames.update(totals.frames)
        points.update(totals.instances)
        split_name = dataset.split_of(meta.clip_id)
        group = (
            meta.clip_id.rsplit("/", 1)[0]
            if meta.dataset == "meiji" and meta.recording_kind == "4cam"
            else meta.recording_id
        )
        groups[split_name].add(group)
        split = splits[split_name]
        split["clips"] += 1
        split["frames"] += meta.frame_count
        split["groups"] = len(groups[split_name])
    return dict(
        dataset=dataset.dataset,
        digest=dataset.digest,
        clips=len(selected),
        counts=dict(frames),
        point_counts=dict(points),
        splits=splits,
    )
