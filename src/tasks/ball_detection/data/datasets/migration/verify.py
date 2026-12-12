"""Full readback of the migration through the public dataset readers."""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.tasks.ball_detection.data.datasets.contracts import (
    SPLITS,
    MeijiClip,
    WebClip,
    inside,
)
from src.tasks.ball_detection.data.datasets.migration.legacy import (
    SOURCE_NAMES,
    legacy_frames,
    legacy_identity,
)
from src.tasks.ball_detection.data.datasets.migration.match import MatchInputs
from src.tasks.ball_detection.data.datasets.reader import BallDataset, decode_bgr
from src.tasks.ball_detection.data.store import (
    SCHEMA_VERSION,
    BallFrameStore,
    ClipRecord,
)
from src.tasks.ball_detection.generate_dataset.frame_store.sources.recording import (
    CAMERAS,
    NATIVE,
    STORED,
    camera_labels,
)
from src.tasks.base.annotation.contracts import content_digest


def _compare_camera_clip(
    old: BallFrameStore,
    dataset: BallDataset,
    clip: ClipRecord,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    new = dataset.read_clip(clip.clip_id)
    head = new.metadata
    if (
        head.recording_id,
        head.camera_id,
        head.native_size,
        head.image_size,
        len(new),
        new.split,
        new.time_base,
        new.fps,
        head.annotation_sha256,
        head.media_sha256,
    ) != (
        clip.group_id,
        clip.camera_id,
        (clip.source_width, clip.source_height),
        (clip.width, clip.height),
        clip.frame_count,
        clip.split,
        Fraction(clip.time_base),
        Fraction(clip.fps),
        clip.annotation_sha256,
        clip.media_sha256,
    ):
        raise ValueError(f"{clip.clip_id}: old/new camera-clip metadata differs")
    original = old.image_path(clip)
    counts: Counter[str] = Counter()
    shard_digest = hashlib.sha256()
    # Keep a single legacy shard open per worker. The old store's random
    # access cache retains one mmap descriptor for each clip it has read.
    with original.open("rb") as old_images:
        if not os.path.samestat(
            os.fstat(old_images.fileno()), new[0].image.path.stat()
        ):
            raise ValueError(f"{clip.clip_id}: expected a shared shard inode")
        for row, before, after in zip(
            old.clip_rows(clip), legacy_frames(old, clip), new, strict=True
        ):
            offset = int(old.frames["offset"][row])
            length = int(old.frames["length"][row])
            fields = {
                "frame_index": (before.frame_index, after.frame_index),
                "pts": (before.pts, after.pts),
                "annotated": (before.annotated, after.annotated),
                "is_target": (before.is_target, after.is_target),
                "break_before": (before.break_before, after.break_before),
                "event": (before.event, after.event),
                "points": (
                    before.points,
                    tuple(
                        (p.track_id, p.kind, p.xy_image, p.occluded)
                        for p in after.balls
                    ),
                ),
                "byte_range": (
                    (offset, length),
                    (after.image.offset, after.image.length),
                ),
            }
            for name, (expected, actual) in fields.items():
                if expected != actual:
                    raise ValueError(
                        f"{clip.clip_id} frame {before.frame_index}: {name} differs ({expected!r}, {actual!r})"
                    )
            jpeg = after.image.read_jpeg()
            old_images.seek(offset)
            old_jpeg = old_images.read(length)
            if old_jpeg != jpeg:
                raise ValueError(
                    f"{clip.clip_id} frame {before.frame_index}: JPEG bytes differ"
                )
            if not np.array_equal(
                decode_bgr(old_jpeg, after.image_size),
                decode_bgr(jpeg, after.image_size),
            ):
                raise ValueError(
                    f"{clip.clip_id} frame {before.frame_index}: BGR pixels differ"
                )
            shard_digest.update(jpeg)
            counts["frames"] += 1
            counts["native_points"] += sum(
                ball.xy_native is not None for ball in after.balls
            )
            counts["points_with_support"] += sum(
                bool(ball.support_frames) for ball in after.balls
            )
            counts["frames_with_source_pts"] += after.source_pts is not None
            counts["frames_with_nonempty_notes"] += bool(after.notes)
            if (
                isinstance(head, WebClip)
                and after.annotated
                and after.is_target
                and not after.balls
            ):
                counts[
                    "target_reviewed_empty_with_notes"
                    if after.notes and after.notes.strip()
                    else "target_reviewed_empty_without_notes"
                ] += 1
    if shard_digest.hexdigest() != evidence["old_shard_sha256"]:
        raise ValueError(
            f"{clip.clip_id}: readback shard SHA-256 differs from conversion"
        )
    return {"counts": counts, "origins": evidence["verified_origins"]}


def compare_legacy(
    old: BallFrameStore,
    dataset: BallDataset,
    report: dict[str, Any],
    *,
    workers: int,
) -> dict[str, object]:
    if old.metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Readback expects the legacy JPEG store with v1 frame tables")
    if (
        legacy_identity(old) != report["legacy_sha256"]
        or dataset.digest != report["dataset_digest"]
    ):
        raise ValueError(
            "Legacy or converted dataset identity differs from the migration receipt"
        )
    legacy = [
        clip for clip in old.clips if clip.source == SOURCE_NAMES[dataset.dataset]
    ]
    selected = [
        clip.clip_id
        for clip in dataset.clips
        if not isinstance(clip, MeijiClip) or clip.recording_kind == "3cam"
    ]
    evidence = {item["clip_id"]: item for item in report["legacy_clips"]}
    if [clip.clip_id for clip in legacy] != selected or evidence.keys() != set(
        selected
    ):
        raise ValueError(
            "Dataset legacy clip IDs, order or receipt differ from the old store"
        )
    cv2.setNumThreads(1)
    counts: Counter[str] = Counter()
    by_origin: dict[str, Counter[str]] = {}
    origins: Counter[str] = Counter()
    missing = []
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def compare(clip: ClipRecord) -> dict[str, Any]:
            return _compare_camera_clip(old, dataset, clip, evidence[clip.clip_id])

        for index, item in enumerate(pool.map(compare, legacy), 1):
            counts.update(item["counts"])
            for origin in item["origins"]:
                origins[origin] += 1
                by_origin.setdefault(origin, Counter()).update(item["counts"])
            if not item["origins"]:
                missing.append(
                    {
                        "clip_id": legacy[index - 1].clip_id,
                        "frames": item["counts"]["frames"],
                    }
                )
            if index % 50 == 0:
                print(
                    f"{dataset.dataset}: compared pixels and annotations for {index}/{len(legacy)} camera-clips",
                    flush=True,
                )
    return {
        "clips": len(legacy),
        "shared_inodes": len(legacy),
        "differences": 0,
        "matched_original_annotations": dict(origins),
        "missing_original_annotations": missing,
        "compared_and_added_facts": dict(counts),
        "counts_by_original_source": by_origin,
    }


def compare_match(
    root: Path,
    dataset: BallDataset,
    report: dict[str, Any],
) -> dict[str, object]:
    inputs = MatchInputs(root)
    evidence = {item["clip_id"]: item for item in report["meiji_4cam_cameras"]}
    matching_ids = {
        clip.clip_id
        for clip in dataset.clips
        if isinstance(clip, MeijiClip) and clip.recording_kind == "4cam"
    }
    if evidence.keys() != matching_ids:
        raise ValueError("Meiji 4cam migration receipt has different camera-clip IDs")
    kinds: Counter[str] = Counter()
    outside: Counter[str] = Counter()
    events: Counter[str] = Counter()
    reported_out = 0
    seen = set()
    clip_counts: Counter[str] = Counter()
    frame_counts: Counter[str] = Counter()
    for clip in inputs.clips():
        frames = 0
        for camera in CAMERAS:
            clip_id = f"meiji/{clip.info.clip_id}/{camera}"
            seen.add(clip_id)
            new = dataset.read_clip(clip_id)
            measured = evidence[clip_id]
            labels = camera_labels(clip, camera)
            if (
                new.info != clip.info
                or new.events != clip.events
                or new.split != clip.split
                or new.metadata.image_size != STORED
                or new.metadata.native_size != NATIVE
                or len(new) != len(labels)
                or len(new) != measured["decoded_frames"]
                or len(new) != measured["stream_frames"]
                or new.metadata.annotation_sha256 != clip.positions_sha256
                or new.metadata.media_sha256 != measured["mp4_sha256"]
                or str(new.time_base) != measured["time_base"]
            ):
                raise ValueError(
                    f"{clip_id}: camera metadata, events, split or decode receipt differs"
                )
            timestamps = []
            for original, sample in zip(labels, new, strict=True):
                (point,) = sample.balls
                support = original["support_frames"]
                if (
                    point.xy_native != tuple(original["xy"])
                    or point.kind != original["state"]
                    or point.occluded != original["occlusion"]
                    or point.confidence != original["confidence"]
                    or point.support_frames
                    != (None if support is None else tuple(support))
                    or point.reported_visibility != original["reported_visibility"]
                    or type(point.reported_visibility)
                    is not type(original["reported_visibility"])
                    or (
                        sample.frame_index,
                        sample.annotation_pts,
                        sample.annotation_time_seconds,
                        sample.break_before,
                        sample.notes,
                    )
                    != (
                        original["frame"],
                        original["pts"],
                        original["time_seconds"],
                        original["break_before"],
                        original["notes"],
                    )
                ):
                    raise ValueError(
                        f"{clip_id} frame {sample.frame_index}: original Meiji 4cam facts differ"
                    )
                kinds[point.kind] += 1
                if point.xy_native is not None and not inside(
                    point.xy_native, NATIVE, pixel_centers=True
                ):
                    outside[point.kind] += 1
                reported_out += point.reported_visibility == "out_of_frame"
                timestamps.append(sample.pts)
            if content_digest(timestamps) != measured["pts_sha256"]:
                raise ValueError(f"{clip_id}: actual PTS differ from the MP4 decode")
            # The writer validates the size of every input pixel array. Read back a
            # JPEG per shard as well, through the public image accessor.
            new[0].image.read_bgr()
            frames += len(new)
        events.update(
            {
                "adopted": len(clip.events.events),
                "excluded": len(clip.events.excluded_events),
                "unlabelable": len(clip.events.unlabelable),
            }
        )
        clip_counts[clip.split] += 1
        frame_counts[clip.split] += frames
    if seen != matching_ids:
        raise ValueError("Dataset and match manifest have different 4cam coverage")
    return {
        "clips": sum(clip_counts.values()),
        "camera_clips": len(seen),
        "camera_frames": sum(kinds.values()),
        "kinds": dict(kinds),
        "outside_native_pixel_centers": dict(outside),
        "reported_out_of_frame": reported_out,
        "events": dict(events),
        "splits": {
            split: {"clips": clip_counts[split], "camera_frames": frame_counts[split]}
            for split in SPLITS
        },
        "differences": 0,
    }
