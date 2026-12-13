"""Raw tracking artifacts stored alongside their corresponding pose decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.ball_detection.data.datasets.reader import CameraClip

from .images import check_timeline
from .storage import digest, read_json

RAW_FILES = ("tracks.npz", "input.json", "generation.json")


def contained(root: Path, name: str) -> Path:
    path = root / name
    if (
        Path(name).is_absolute()
        or ".." in Path(name).parts
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError(f"Artifact outside pose dataset: {name}")
    return path


def raw_directory(root: Path, clip_id: str) -> Path:
    return contained(root, "raw/" + clip_id.replace("/", "+"))


def review_sheets(frames: int) -> list[str]:
    return [
        f"frames-{i:06d}-{min(i + 20, frames):06d}.jpg" for i in range(0, frames, 20)
    ]


def read_raw(
    directory: Path, entry: dict[str, Any], clip: CameraClip
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = raw_directory(directory, clip.metadata.clip_id)
    path = contained(root, "generation.json")
    if digest(path) != entry["generation_sha256"]:
        raise ValueError("Raw generation checksum mismatch")
    generation = read_json(path)
    if (generation["status"], generation["clip_id"], generation["frame_count"]) != (
        "complete",
        clip.metadata.clip_id,
        len(clip),
    ):
        raise ValueError("Raw generation identity/status mismatch")
    files = generation["files"]
    for name in ("input.json", "tracks.npz"):
        if digest(contained(root, name)) != files[name]:
            raise ValueError(f"Raw artifact checksum mismatch: {name}")
    source = read_json(root / "input.json")
    if (source["clip_id"], source["shard_sha256"]) != (
        clip.metadata.clip_id,
        clip.shard_sha256,
    ):
        raise ValueError("Raw tracking was generated from different JPEG images")
    with np.load(root / "tracks.npz", allow_pickle=False) as archive:
        data = dict(archive)
    check_timeline(data, clip)
    ids = data["track_ids"]
    if ids.dtype != np.int64 or ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("Raw track IDs must be unique integers")
    shape = (len(ids), len(clip))
    if generation["raw_tracks"] != len(ids):
        raise ValueError("Raw track count differs from generation record")
    expected: dict[str, tuple[int, ...]] = {"boxes": (*shape, 4)}
    if entry["raw_kind"] == "keypoints":
        expected["keypoints"] = (*shape, 17, 3)
    elif entry["raw_kind"] != "boxes" or "keypoints" in data:
        raise ValueError("Raw keypoint presence differs from its declared kind")
    for name, dims in expected.items():
        if (
            name not in data
            or data[name].shape != dims
            or not np.isfinite(data[name]).all()
        ):
            raise ValueError(
                f"Raw observation axis mismatch or invalid coordinates: {name}"
            )
    rows = data["detection_rows"]
    if rows.dtype != np.int64 or rows.shape != shape or (rows < -1).any():
        raise ValueError("Invalid raw observation mask")
    if entry["raw_tracks_sha256"] != files["tracks.npz"]:
        raise ValueError("Review references a different raw tracking archive")
    return generation, data
