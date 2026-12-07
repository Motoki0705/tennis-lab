"""Read event VLM examples from match annotations or Web annotations."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    GroundTruth,
    PresentationClock,
    Ratio,
    Size,
    Source,
    SourceClock,
    Split,
    TargetView,
)
from src.tasks.event_vlm.web_events import (
    PARTIAL_DATASET_SCHEMA,
    SPLIT_DIRECTORIES,
    SPLIT_SCHEMA,
    SPLIT_USES,
)
from src.tasks.event_vlm.web_events.labels import LABEL_SCHEMA
from src.tennis_scene.ball_events.annotation import read_event_annotation
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_layout import MatchLayout
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.paths import PROJECT_ROOT

MATCH_ROOT = MatchLayout.under(PROJECT_ROOT / "data", "match_001").root
MEIJI_FPS = (60_000, 1_001)
MEIJI_SIZE = (1920, 1080)
MEIJI_CAMERAS = ("cam0", "cam1", "cam2", "cam3")


@dataclass(frozen=True, slots=True)
class SourceView:
    camera_id: str
    video: Asset
    clock: SourceClock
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


def published_web_partition(
    dataset: Path, manifest_sha256: str, split: Split
) -> tuple[Path, list[dict[str, Any]]]:
    """Read a fixed Web partition and check the role of every clip."""
    manifest = read_pinned_json(within(dataset, "manifest.json"), manifest_sha256)
    if (
        manifest["schema"] != PARTIAL_DATASET_SCHEMA
        or manifest["partial"] is not True
        or manifest["labels_schema"] != LABEL_SCHEMA
        or split not in SPLIT_USES
    ):
        raise ValueError("Web annotation requires a published split and manifest")
    spec = manifest["splits"][split]
    use = SPLIT_USES[split]
    path = f"{SPLIT_DIRECTORIES[split]}/manifest.json"
    if (spec["path"], spec["use"]) != (path, use):
        raise ValueError(f"Web dataset manifest path or use disagrees with {split}")
    partition_path = within(dataset, path)
    partition = read_pinned_json(partition_path, spec["sha256"])
    if (
        partition["schema"] != SPLIT_SCHEMA
        or partition["partial"] is not True
        or partition["labels_schema"] != LABEL_SCHEMA
        or (partition["split"], partition["use"], partition["version"])
        != (split, use, manifest["version"])
        or any(row["split"] != split for row in partition["clips"])
    ):
        raise ValueError(f"Web split manifest use or row split disagrees with {split}")
    rows: list[dict[str, Any]] = partition["clips"]
    return partition_path.parent, rows


def _published_web_label(
    dataset: Path, manifest_sha256: str, clip_id: str, split: Split
) -> dict[str, Any]:
    root, records = published_web_partition(dataset, manifest_sha256, split)
    rows = [row for row in records if row["clip_id"] == clip_id]
    if len(rows) != 1:
        raise ValueError(f"Web clip must appear once in the {split} split: {clip_id}")
    row = rows[0]
    labels = Asset(**row["labels"])
    document: dict[str, Any] = read_pinned_json(
        within(root, labels.path), labels.sha256
    )
    if (
        document["clip_id"],
        document["split"],
        document["youtube_id"],
        document["schema"],
    ) != (clip_id, split, row["youtube_id"], LABEL_SCHEMA):
        raise ValueError(
            f"Web label identity or split disagrees with the {split} row: {clip_id}"
        )
    return document


def from_web_annotation(
    dataset: Path,
    *,
    manifest_sha256: str,
    clip_id: str,
    split: Split,
    fps: Ratio,
    frames: int,
    camera_views: tuple[SourceView, ...],
) -> tuple[Candidate, ...]:
    """Read a pinned Web split and bind its contacts to the native clip PTS."""
    document = _published_web_label(dataset, manifest_sha256, clip_id, split)
    if len(camera_views) != 1 or camera_views[0].camera_id != "cam0":
        raise ValueError("Web annotation needs its single cam0 source view")
    clock = camera_views[0].clock
    if (
        not isinstance(clock, PresentationClock)
        or clock.first_pts != 0
        or (document["fps"], document["frames"], len(clock.frame_pts))
        != (fps[0] / fps[1], frames, frames)
    ):
        raise ValueError("Web annotation needs the clip's declared presentation clock")
    label_base = Fraction(document["time_base"])
    source_base = Fraction(*clock.time_base)
    for event in (*document["events"], *document["excluded_events"]):
        frame, pts = event["frame"], event["clip_pts"]
        if (
            type(frame) is not int
            or type(pts) is not int
            or pts * label_base != clock.pts(frame) * source_base
            or event["time_seconds"] != float(pts * label_base)
        ):
            raise ValueError(
                f"Web label PTS disagrees with source frame {frame}: {clip_id}"
            )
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
class MatchEventClip:
    clip_id: str
    split: Split
    frames: int
    assets: tuple[tuple[str, Asset], ...]
    clips_asset: Asset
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


@dataclass(frozen=True, slots=True)
class MatchEvents:
    root: Path
    split_asset: Asset
    splits: dict[str, list[str]]


def _read_match_clip(layout: MatchLayout, name: str, split: Split) -> MatchEventClip:
    clip_path = layout.clip_json(name)
    clip_relative = layout.relative(clip_path)
    clip_raw = clip_path.read_bytes()
    clip_asset = Asset(path=clip_relative, sha256=sha256(clip_raw).hexdigest())
    clip = ClipManifest.from_dict(json.loads(clip_raw), clip_dir=clip_path.parent)
    clip_id = layout.clip_id(name)
    annotation_path = layout.ball_events_json(name)
    annotation_relative = layout.relative(annotation_path)
    event_asset = Asset(path=annotation_relative, sha256=dual_sha256(annotation_path))
    annotation = read_event_annotation(annotation_path, expected_sha256=event_asset.sha256)
    fps = MEIJI_FPS[0] / MEIJI_FPS[1]
    if (
        (annotation.clip_id, annotation.fps, annotation.num_frames) != (clip_id, clip.fps, clip.num_frames)
        or (clip.fps, (clip.width, clip.height), clip.camera_ids) != (fps, MEIJI_SIZE, MEIJI_CAMERAS)
        or annotation.media_sha256.keys() != set(clip.camera_ids)
    ):
        raise ValueError(f"Event annotations, media or frame grid disagree for {clip_id}")
    assets = tuple(
        (camera, Asset(path=media, sha256=annotation.media_sha256[camera]))
        for camera, media in zip(clip.camera_ids, clip.video_paths, strict=True)
    )
    spans = tuple(
        SourceSpan(
            f"{layout.match_id}/{camera['camera_id']}",
            clip_id, split, camera["source_frame_start"], camera["source_frame_end"] + 1,
        )
        for camera in clip.cameras
    )
    evidence = {
        "events": [event.model_dump(mode="json", exclude_unset=True) for event in annotation.events],
        "excluded_events": [event.model_dump(mode="json", exclude_unset=True) for event in annotation.excluded_events],
        "unlabelable": [interval.model_dump(mode="json") for interval in annotation.unlabelable],
        "notes": annotation.notes,
    }
    labels = tuple(
        sorted(map(_label, evidence["events"]), key=lambda event: (event.original_frame, event.event_id))
    )
    return MatchEventClip(
        clip_id, split, clip.num_frames, assets, clip_asset, event_asset,
        labels, annotation.coverage(), evidence, spans,
    )


def read_match_events(
    root: Path, *, split: Split | None = None,
) -> tuple[MatchEvents, tuple[MatchEventClip, ...]]:
    layout = MatchLayout(root.resolve())
    assignments, digest = read_match_splits(layout)
    splits = {
        role: [layout.clip_id(name) for name in names]
        for role, names in assignments.model_dump().items()
    }
    split_asset = Asset(path=layout.relative(layout.evaluation_splits_json), sha256=digest)
    clips = tuple(
        _read_match_clip(layout, name, role)
        for name, role in sorted(assignments.assignments().items())
        if split is None or split == role
    )
    require_disjoint_splits(span for clip in clips for span in clip.source_spans)
    return MatchEvents(layout.root, split_asset, splits), clips
