"""Raw tracking artifacts stored alongside their corresponding pose decisions."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np

from src.tasks.ball_detection.data.datasets.reader import CameraClip

from .images import check_timeline
from .storage import digest, read_json

RawKind = Literal["boxes", "keypoints"]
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


def _copy_checked(origin: Path, target: Path) -> str:
    """Commit complete files, retaining a byte-identical copy on resume."""
    target.parent.mkdir(parents=True, exist_ok=True)
    expected: str = digest(origin)
    if not target.exists():
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / target.name
            shutil.copyfile(origin, stage)
            if digest(stage) != expected:
                raise ValueError(f"Pose source changed during copy: {origin}")
            os.link(stage, target)
    elif digest(target) != expected:
        raise ValueError(f"Published pose artifact changed: {target}")
    return expected


def review_sheets(frames: int) -> list[str]:
    return [
        f"frames-{i:06d}-{min(i + 20, frames):06d}.jpg" for i in range(0, frames, 20)
    ]


def copy_raw(root: Path, source: Path, clip_id: str, kind: RawKind) -> dict[str, Any]:
    destination = raw_directory(root, clip_id)
    saved = {
        name: _copy_checked(contained(source, name), contained(destination, name))
        for name in RAW_FILES
    }
    return {
        "raw_kind": kind,
        "generation_sha256": saved["generation.json"],
        "raw_tracks_sha256": saved["tracks.npz"],
    }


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


def save_approved(
    directory: Path,
    clip: CameraClip,
    raw_root: Path,
    kind: RawKind,
    poses: Path,
    review: Path,
) -> dict[str, Any]:
    """Keep each approval independent of the working campaign and prior publications."""
    clip_id = clip.metadata.clip_id
    key = clip_id.replace("/", "+")
    raw = copy_raw(directory, raw_root, clip_id, kind)
    files = {"file": f"clips/{key}.npz", "review_file": f"reviews/{key}.json"}
    sheets = review_sheets(len(clip))
    decision = read_json(review)
    if (
        decision["status"],
        decision["clip_id"],
        decision["raw_tracks_sha256"],
        sorted(decision["reviewed_sheets"]),
    ) != ("approved", clip_id, raw["raw_tracks_sha256"], sheets):
        raise ValueError("Review identity or evidence differs from raw observations")
    destination = raw_directory(directory, clip_id)
    evidence = {
        name: _copy_checked(
            contained(raw_root, "evidence/" + name),
            contained(destination, "evidence/" + name),
        )
        for name in sheets
    }
    return {
        **raw,
        **files,
        "pose_status": "approved",
        "sha256": _copy_checked(poses, contained(directory, files["file"])),
        "review_sha256": _copy_checked(
            review, contained(directory, files["review_file"])
        ),
        "review_sheets": evidence,
    }
