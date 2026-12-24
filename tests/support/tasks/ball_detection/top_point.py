"""A tiny match_001 with the file layout and digests of the pinned inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.ball_detection.data.datasets.contracts import (
    MeijiClip,
    resize_by_endpoints,
)
from src.tasks.ball_detection.evaluation.top_point.cases import Pins
from src.tasks.base.annotation.contracts import content_digest

NATIVE, STORED = (1920, 1080), (1280, 720)
FRAMES = 10
TABLE_FRAMES = np.array([0, 2, 4, 7, 9], np.int32)  # turns odd like the real axis
CENTRE = np.array([384.5 / 0.4 - 0.5, 224.5 * 1080 / 448 - 0.5])  # table (384, 224) in source px
VIEWS = (("clip_000", "cam0", "train"), ("clip_002", "cam0", "val"), ("clip_002", "cam2", "val"))
TEST_VIEW = ("clip_009", "cam0", "test")


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return digest(path)


def annotation(kinds: list[str], xy: np.ndarray) -> str:
    lines = []
    for index, (kind, native) in enumerate(zip(kinds, xy.tolist(), strict=True)):
        point = dict(
            track_id=None, kind=kind, xy_image=resize_by_endpoints(tuple(native), NATIVE, STORED),
            xy_native=native, occluded=None, reported_visibility=None, support_frames=None, confidence=None,
        )
        lines.append(json.dumps(dict(
            frame_index=index, pts=1001 * index, point=point, annotation_pts=None, time_seconds=None,
            notes=None, break_before=None, segment_id=None, coordinate_source=None, normalized_xy=None,
            review_decision=None, image_score=None, occlusion_estimation=None,
        )))
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class SmallMatch:
    dataset: Path
    timeline: Path
    teacher: Path
    audit: Path
    pins: Pins


def small_match(root: Path) -> SmallMatch:
    """Observed at source frames 0, 1, 4 and 9; estimated elsewhere."""
    dataset = root / "ball_detection/meiji"
    kinds = ["observed" if i in (0, 1, 4, 9) else "estimated" for i in range(FRAMES)]
    clips, files = [], {}
    for clip, camera, _ in (*VIEWS, TEST_VIEW):
        clip_id = f"meiji/match_001/{clip}/{camera}"
        key = clip_id.replace("/", "+")
        folder = f"recordings/match_001/clips/{clip}"
        xy = CENTRE + np.stack([np.arange(FRAMES) * 50.0, np.zeros(FRAMES)], 1)
        # Opening the test view would fail: its annotation is not even JSON.
        text = "sealed test annotation" if clip == TEST_VIEW[0] else annotation(kinds, xy)
        files[f"{folder}/{camera}.jsonl"] = text
        clips.append(MeijiClip(
            clip_id=clip_id, recording_id="match_001", camera_id=camera, frame_count=FRAMES,
            image_size=STORED, native_size=NATIVE, fps="60000/1001", time_base="1/60000",
            shard=f"shards/{key}.bin", image_index=f"shards/{key}.npz",
            annotation=f"{folder}/{camera}.jsonl", annotation_sha256="0" * 64,
            media_sha256=sha256(key.encode()).hexdigest(), dataset="meiji", recording_kind="4cam",
            clip_info=f"{folder}/clip.json", events=f"{folder}/events.json", created_by="test",
            reviewed_at=None, review_sha256=None, annotation_notes=None, track_scope=None,
        ))
    files["clips.jsonl"] = "".join(clip.model_dump_json() + "\n" for clip in clips)
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for clip, camera, split in (*VIEWS, TEST_VIEW):
        splits[split].append(f"meiji/match_001/{clip}/{camera}")
    files["splits.json"] = json.dumps(splits)
    entries = []
    for name, text in sorted(files.items()):
        path = dataset / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        entries.append([name, path.stat().st_size, digest(path)])
    write_json(dataset / "hashes.json", dict(files=entries, digest=content_digest(entries)))

    timeline, teacher = root / "inputs", root / "teacher"
    tables, scenes = [], []
    n = len(TABLE_FRAMES)
    for directory in (timeline, teacher):
        directory.mkdir()
    for clip, camera, split in VIEWS:
        name = f"{clip}-{camera}.npz"
        row = dict(clip=clip, camera=camera, split=split, file=name, frames=n)
        np.savez(
            timeline / name, frame=TABLE_FRAMES, pts=TABLE_FRAMES.astype(np.int64) * 1001,
            num_frames=np.array(FRAMES, np.int32), R=np.eye(3), t=np.array([0.0, 0.0, 10.0]),
            K=np.array([[100.0, 0, 384], [0, 100, 224], [0, 0, 1]]),
        )
        tables.append(dict(row, sha256=digest(timeline / name)))
        ball: np.ndarray = np.zeros((n, 3), np.float32)
        ball[:, 1] = [-1, -1, 1, 1, 1]
        visible: np.ndarray = np.zeros((n, 1, 17), bool)
        visible[:4, 0, 9] = True  # one left wrist on the optical axis, hidden at the end
        np.savez(
            teacher / name, frame=TABLE_FRAMES, ball_3d=ball, ball_weight=np.array([1, 1, 1, 1, 0], np.float32),
            player_kp_3d=np.zeros((n, 1, 17, 3), np.float32), player_kp_3d_vis=visible,
        )
        scenes.append(dict(row, sha256=digest(teacher / name)))
    audit = root / "audit"
    media = {clip.clip_id: clip.media_sha256 for clip in clips}
    document = dict(
        identity=dict(video_sha256={c: media[f"meiji/match_001/clip_002/{c}"] for c in ("cam0", "cam2")}),
        rows=[
            dict(camera_id="cam0", frame_index=7, state="visible", center_px=[100.0, 200.0]),
            dict(camera_id="cam0", frame_index=8, state="visible", center_px=[1.0, 2.0]),
            dict(camera_id="cam2", frame_index=0, state="unknown", center_px=None),
        ],
    )
    reference = dict(path="video_000/clip_002.json", sha256=write_json(audit / "video_000/clip_002.json", document))
    pins = Pins(
        dataset_digest=content_digest(entries),
        timeline_sha256=write_json(timeline / "manifest.json", dict(examples=tables)),
        teacher_sha256=write_json(teacher / "manifest.json", dict(examples=scenes)),
        audit_sha256=write_json(
            audit / "audit-reference-manifest.json", dict(references={"video_000/clip_002": reference})
        ),
        views=(1, 2),
    )
    return SmallMatch(dataset, timeline, teacher, audit, pins)
