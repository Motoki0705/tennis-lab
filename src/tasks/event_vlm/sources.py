"""Pinned V4 annotations and an adapter for the Meiji-v2-shaped Web labels."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_refiner_3d.post_training.dataset import MeijiBenchmark
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    FrameClock,
    GroundTruth,
    Ratio,
    Size,
    Source,
    Split,
    TargetView,
)
from src.tennis_scene.ball_events.meiji_benchmark import V4_MANIFEST_SHA256
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.paths import PROJECT_ROOT

V4_ROOT = (
    PROJECT_ROOT
    / "data"
    / "tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4"
)
V4_FPS = (60_000, 1_001)
V4_SIZE = (1920, 1080)
V4_CAMERAS = ("cam0", "cam1", "cam2", "cam3")


@dataclass(frozen=True, slots=True)
class SourceView:
    camera_id: str
    video: Asset
    clock: FrameClock
    size: Size


def annotation_candidates(
    clip_id: str,
    split: Split,
    source: Source,
    fps: Ratio,
    views: tuple[SourceView, ...],
    labels: tuple[GroundTruth, ...],
    coverage: NDArray[np.bool_],
) -> tuple[Candidate, ...]:
    return tuple(
        Candidate(
            clip_id=clip_id,
            candidate_id=f"{clip_id}/{source}/{label.event_id}",
            split=split,
            source=source,
            original_frame=label.original_frame,
            original_fps=fps,
            camera_views=target_views(views, label.original_frame),
            annotation_coverage=bool(coverage[label.original_frame]),
            ground_truth=label,
        )
        for label in labels
    )


def target_views(views: tuple[SourceView, ...], frame: int) -> tuple[TargetView, ...]:
    return tuple(
        TargetView(
            camera_id=view.camera_id,
            pts=view.clock.pts(frame),
            time_base=view.clock.time_base,
        )
        for view in views
    )


def _label(item: Mapping[str, Any]) -> GroundTruth:
    return GroundTruth(
        event_id=item["id"],
        original_frame=item["frame"],
        kind=item["kind"],
        subtype=item["subtype"],
        annotation_status=item["status"],
        source_event_id=item.get("source_event_id"),
        old_in_point=item.get("old_in_point"),
    )


def _labels(
    document: Mapping[str, Any], frames: int, camera_ids: tuple[str, ...]
) -> tuple[tuple[GroundTruth, ...], NDArray[np.bool_]]:
    events = document["events"]
    labels = tuple(
        sorted(map(_label, events), key=lambda e: (e.original_frame, e.event_id))
    )
    if (
        len({e.event_id for e in labels}) != len(labels)
        or any(e.original_frame >= frames for e in labels)
        or any(not set(e["cameras"]) <= set(camera_ids) for e in events)
    ):
        raise ValueError(
            "Annotation event IDs, frames or evidence cameras disagree with the clip"
        )
    coverage: NDArray[np.bool_] = np.ones(frames, dtype=np.bool_)
    for interval in document["unlabelable"]:
        start, end = interval["start"], interval["end"]
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start <= end < frames
        ):
            raise ValueError("Invalid annotation coverage interval")
        coverage[start : end + 1] = False
    return labels, coverage


def from_web_annotation(
    document: Mapping[str, Any],
    *,
    clip_id: str,
    split: Split,
    fps: Ratio,
    frames: int,
    camera_views: tuple[SourceView, ...],
    label_schema: str = "meiji_event_labels.v2",
) -> tuple[Candidate, ...]:
    """Adapt an already audited Web document with the meiji_event_labels.v2 fields."""
    rate = fps[0] / fps[1]
    if (
        document["schema"] != label_schema
        or (document["clip_id"], document["fps"], document["frames"])
        != (clip_id, rate, frames)
        or frames <= 0
        or not camera_views
        or any(view.clock.period * fps[0] != fps[1] for view in camera_views)
    ):
        raise ValueError("Web annotation does not agree with the pinned source grid")
    labels, coverage = _labels(
        document, frames, tuple(view.camera_id for view in camera_views)
    )
    return annotation_candidates(
        clip_id, split, "web_annotation", fps, camera_views, labels, coverage
    )


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """Half-open physical source frames in a single recording/camera."""

    recording: str
    clip_id: str
    split: Split
    start: int
    stop: int


def require_disjoint_splits(spans: Iterable[SourceSpan]) -> None:
    by_source: dict[str, list[SourceSpan]] = defaultdict(list)
    clip_splits: dict[str, Split] = {}
    for span in spans:
        if not 0 <= span.start < span.stop:
            raise ValueError(f"Invalid source range for {span.clip_id}")
        if clip_splits.setdefault(span.clip_id, span.split) != span.split:
            raise ValueError(f"Camera views disagree on split for {span.clip_id}")
        by_source[span.recording].append(span)
    for rows in by_source.values():
        ends: dict[Split, int] = {}
        for row in sorted(rows, key=lambda span: (span.start, span.stop, span.clip_id)):
            if any(
                row.start < end for split, end in ends.items() if split != row.split
            ):
                raise ValueError(
                    f"Physical source frames overlap across splits at {row.clip_id}"
                )
            ends[row.split] = max(row.stop, ends.get(row.split, 0))


@dataclass(frozen=True, slots=True)
class V4Clip:
    clip_id: str
    split: Split
    frames: int
    assets: tuple[tuple[str, Asset], ...]
    clips_asset: Asset
    scene_asset: Asset
    event_asset: Asset
    events: tuple[GroundTruth, ...]
    coverage: NDArray[np.bool_]
    evidence: dict[str, Any]
    source_spans: tuple[SourceSpan, ...]


def within(root: Path, path: str) -> Path:
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Asset escapes its pinned root: {path}")
    return resolved


def _read_v4_clip(root: Path, row: Mapping[str, Any], split: Split) -> V4Clip:
    clip_id = row["clip_id"]
    clip_asset = Asset(**row["clip_json"])
    clip = read_pinned_json(within(root, clip_asset.path), clip_asset.sha256)
    scene_asset = Asset(path=row["scene"]["path"], sha256=row["scene"]["sha256"])
    scene_path = within(root, scene_asset.path)
    scene = read_pinned_json(scene_path, scene_asset.sha256)
    ref = scene["artifacts"]["event_detection"]
    if ref != row["ball_events"]["component"]:
        raise ValueError(
            f"Manifest and adopted V4 event pointer disagree for {clip_id}"
        )
    event_asset = Asset(
        path=(Path(scene_asset.path).parent / ref["path"]).as_posix(),
        sha256=ref["sha256"],
    )
    component = read_component_descriptor(
        scene_path.parent,
        ref,
        node="event_detection",
        source_sha256=scene["source_sha256"],
    )
    payload = component["payload"]
    cams = tuple(row["cameras"])
    frames = row["frames"]
    fps = V4_FPS[0] / V4_FPS[1]
    if (
        ref["version"] != 4
        or payload["num_frames"] != frames
        or payload["fps"] != fps
        or (clip["width"], clip["height"]) != V4_SIZE
        or (payload["width"], payload["height"]) != V4_SIZE
        or tuple(clip["camera_ids"]) != V4_CAMERAS
        or tuple(cam["camera_id"] for cam in cams) != V4_CAMERAS
        or tuple(cam["camera_id"] for cam in clip["cameras"]) != V4_CAMERAS
        or any((cam["num_frames"], cam["fps"]) != (frames, fps) for cam in cams)
    ):
        raise ValueError(f"V4 source geometry or frame grid changed at {clip_id}")
    assets = tuple(
        (cam["camera_id"], Asset(path=cam["path"], sha256=cam["sha256"]))
        for cam in cams
    )
    for (_, asset), media in zip(assets, clip["video_paths"], strict=True):
        if (Path(clip_asset.path).parent / media).as_posix() != asset.path:
            raise ValueError(f"V4 media paths disagree at {clip_id}")
    spans = tuple(
        SourceSpan(
            f"{clip['video_id']}/{cam['camera_id']}",
            clip_id,
            split,
            cam["source_frame_start"],
            cam["source_frame_end"] + 1,
        )
        for cam in clip["cameras"]
    )
    evidence = payload["event_evidence"]
    events, coverage = _labels(evidence, frames, V4_CAMERAS)
    excluded = evidence["excluded_events"]
    if (
        len(events) != row["ball_events"]["events"]
        or len(excluded) != row["ball_events"]["excluded_events"]
        or len({e["id"] for e in excluded}) != len(excluded)
        or any(
            type(e["frame"]) is not int or not 0 <= e["frame"] < frames
            for e in excluded
        )
        or frames - int(coverage.sum()) != row["ball_events"]["unlabelable_frames"]
    ):
        raise ValueError(
            f"V4 labels, exclusions or coverage differ from the manifest for {clip_id}"
        )
    return V4Clip(
        clip_id,
        split,
        frames,
        assets,
        clip_asset,
        scene_asset,
        event_asset,
        events,
        coverage,
        evidence,
        spans,
    )


def read_v4(
    root: Path, *, split: Split | None = None
) -> tuple[MeijiBenchmark, tuple[V4Clip, ...]]:
    benchmark = MeijiBenchmark.load(root.resolve(), V4_MANIFEST_SHA256)
    splits: dict[str, Split] = {
        clip_id: role for role in get_args(Split) for clip_id in benchmark.splits[role]
    }
    clips = tuple(
        _read_v4_clip(benchmark.root, row, splits[clip_id])
        for clip_id, row in sorted(benchmark.clips.items())
        if split is None or splits[clip_id] == split
    )
    require_disjoint_splits(span for clip in clips for span in clip.source_spans)
    if split is None and sum(len(clip.events) for clip in clips) != 620:
        raise ValueError("V4 must supply all 620 adopted events")
    return benchmark, clips
