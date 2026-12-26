"""Read-only access to the 57 synchronized three-camera clips."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, decode_json

from .lens import Array

CAMERAS = ("cam0", "cam1", "cam2")
RECORDINGS = ("video_000", "video_001", "video_002")
CLIPS = 57
SIZE = (1920, 1080)
FPS = 60000 / 1001
HASHES_SHA = "e3864d151794306cd8354d6802862515484af67af9f5c31451232c82325160ef"
BALLS = Path("data/ball_detection/meiji")
VIDEOS = Path("archive/tennis-recordings/processed/meiji_3cam/dataset/videos")


@dataclass(frozen=True)
class Clip:
    name: str  # video_XXX/clip_XXX
    start: tuple[int, ...]  # frame of each raw video shown at clip frame 0
    uv: Array  # [camera, frame, 2] observed centres only; NaN is missing
    media: tuple[FileRef, ...]
    annotations: tuple[FileRef, ...]

    @property
    def recording(self) -> str:
        return self.name.split("/")[0]


def observed(lines: Iterable[bytes], count: int) -> Array:
    """Interpolated, estimated and unresolved positions stay missing."""
    uv: Array = np.full((count, 2), np.nan)
    frames = []
    for line in lines:
        row = json.loads(line)
        frames.append(row["frame_index"])
        point = row["point"]
        if point is not None and point["kind"] == "observed":
            uv[row["frame_index"]] = point["xy_native"]
    if frames != list(range(count)):
        raise ValueError("Ball annotation must cover every frame once")
    return uv


def load(root: Path, names: Iterable[str] | None = None) -> list[Clip]:
    """``root`` holds the data and archive trees. Every annotation is checked by hash."""
    balls = root / BALLS
    files = FileRef(balls / "hashes.json", HASHES_SHA).read_json()["files"]
    refs = {name: FileRef(balls / name, digest) for name, _, digest in files}
    index = refs["clips.jsonl"].verify()
    rows: dict[str, dict[str, dict[str, Any]]] = {}
    for line in index.read_text().splitlines():
        row = decode_json(line.encode(), "clips.jsonl")
        if row["recording_kind"] == "3cam":
            _, recording, clip, camera = row["clip_id"].split("/")
            rows.setdefault(f"{recording}/{clip}", {})[camera] = row
    if len(rows) != CLIPS or any(set(r) != set(CAMERAS) for r in rows.values()):
        raise ValueError("Expected 57 clips with three cameras")
    clips = []
    for name in sorted(rows if names is None else names):
        recording, clip = name.split("/")
        directory = root / VIDEOS / recording / "clips" / clip
        views = [rows[name][camera] for camera in CAMERAS]
        doc = refs[views[0]["clip_info"]].read_json()
        cameras = doc["cameras"]
        count = doc["frame_count"]
        if (
            [c["camera_id"] for c in cameras] != list(CAMERAS)
            or tuple(doc["native_size"]) != SIZE
            or any(
                c["source_frame_end"] - c["source_frame_start"] + 1 != count
                for c in cameras
            )
            or any(v["frame_count"] != count for v in views)
        ):
            raise ValueError(f"{name}: inconsistent clip description")
        annotations = tuple(refs[v["annotation"]] for v in views)
        clips.append(
            Clip(
                name,
                tuple(c["source_frame_start"] for c in cameras),
                np.stack(
                    [
                        observed(a.verify().read_bytes().splitlines(), count)
                        for a in annotations
                    ]
                ),
                tuple(
                    FileRef(directory / "media" / f"{c}.mp4", v["media_sha256"])
                    for c, v in zip(CAMERAS, views, strict=True)
                ),
                annotations,
            )
        )
    return clips
