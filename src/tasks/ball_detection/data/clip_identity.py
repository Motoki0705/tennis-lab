"""Semantic identity of a clip independent of its position in a frame store."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np

from src.tasks.ball_detection.data.store import BallFrameStore, ClipRecord


def clip_semantic_digest(store: BallFrameStore, clip: ClipRecord) -> str:
    """Ignore store-global offsets; retain every input/GT/time/split contract."""
    digest = hashlib.sha256()
    descriptor = asdict(clip)
    descriptor.pop("index")
    descriptor["track_ids"] = sorted(clip.track_ids)
    digest.update(json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode())
    if clip.clip_id in store.video_frames:
        digest.update(b"video_jpeg_bytes.v1")
        digest.update(store.video_frames[clip.clip_id].model_dump_json().encode())
    if clip.clip_id in store.video_annotations:
        digest.update(b"active_ball_original_v3_uniform_weights.v1")
        digest.update(store.video_annotations[clip.clip_id].canonical_bytes())
    rows = store.clip_rows(clip)
    for name in ("frame_index", "pts", "annotated", "is_target", "segment_break", "event", "inst_count"):
        digest.update(name.encode())
        digest.update(store.frames[name][rows].tobytes())
    if store.teacher_masks is not None and store.teacher_masks.explicit[rows].any():
        digest.update(b"adopted_teacher_masks.v1")
        digest.update(store.teacher_masks.heatmap[rows].tobytes())
        digest.update(store.teacher_masks.coordinate[rows].tobytes())
    first = int(store.frames["inst_start"][rows[0]])
    last = first + int(store.frames["inst_count"][rows].sum())
    tracks = [clip.track_ids[int(i)] for i in store.instances["track_index"][first:last]]
    digest.update(json.dumps(tracks, separators=(",", ":")).encode())
    for name in ("point_kind", "occluded", "xy"):
        values = store.instances[name][first:last].copy()
        if name == "xy":
            values[np.isnan(values)] = np.nan
            values[values == 0] = 0  # +0 and -0 denote the same position.
        digest.update(name.encode())
        digest.update(values.tobytes())
    return digest.hexdigest()
