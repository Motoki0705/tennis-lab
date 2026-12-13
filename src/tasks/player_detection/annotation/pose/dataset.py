"""Publish pose artifacts and maintain the manifest consumed by reader.py."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from src.tasks.ball_detection.data.datasets.reader import CameraClip

from .arrays import validate_observations
from .images import check_timeline
from .observations import RAW_FILES, contained, raw_directory, review_sheets
from .reader import PlayerPoseStore
from .storage import digest, lock, read_json, write_json

RawKind = Literal["boxes", "keypoints"]


def update_entry(directory: Path, index: int, **values: Any) -> None:
    with lock(directory / ".publish.lock"):
        path = directory / "manifest.json"
        manifest = read_json(path)
        entry = manifest["clips"][index]
        if (
            entry["pose_status"] == "approved"
            and values.get("pose_status", "approved") != "approved"
        ):
            raise ValueError("Cannot replace published poses with an incomplete stage")
        entry.update(values)
        manifest["status"] = (
            "complete"
            if all(
                c["pose_status"] in ("approved", "skipped") for c in manifest["clips"]
            )
            else "partial"
        )
        write_json(path, manifest)


def validate_pose_arrays(arrays: dict[str, Any], clip: CameraClip) -> None:
    check_timeline(arrays, clip)
    validate_observations(arrays, len(clip))


def _copy_checked(origin: Path, target: Path, *, expected: str | None = None) -> str:
    """Commit complete files, retaining a byte-identical copy on resume."""
    target.parent.mkdir(parents=True, exist_ok=True)
    actual = digest(origin)
    if expected is None:
        expected = actual
    elif expected != actual:
        raise ValueError(f"Review evidence changed: {origin}")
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


def save_approved(
    target: PlayerPoseStore,
    index: int,
    clip: CameraClip,
    raw_root: Path,
    kind: RawKind,
    poses: Path,
    review: Path,
    sheet_hashes: dict[str, str],
) -> dict[str, Any]:
    """Keep each approval independent of the working campaign and prior publications."""
    directory = target.directory
    clip_id = clip.metadata.clip_id
    entry = target.manifest["clips"][index]
    if entry["clip_id"] != clip_id:
        raise ValueError("Pose publication plan and manifest identify different clips")
    key = clip_id.replace("/", "+")
    raw = copy_raw(directory, raw_root, clip_id, kind)
    files = {"file": f"clips/{key}.npz", "review_file": f"reviews/{key}.json"}
    sheets = review_sheets(len(clip))
    if sorted(sheet_hashes) != sheets:
        raise ValueError("Review evidence does not cover every frame")
    destination = raw_directory(directory, clip_id)
    evidence = {
        name: _copy_checked(
            contained(raw_root, "evidence/" + name),
            contained(destination, "evidence/" + name),
            expected=sheet_hashes[name],
        )
        for name in sheets
    }
    saved = {
        **raw,
        **files,
        "pose_status": "approved",
        "sha256": _copy_checked(poses, contained(directory, files["file"])),
        "review_sha256": _copy_checked(
            review, contained(directory, files["review_file"])
        ),
        "review_sheets": evidence,
    }
    # Verify the files at their final paths before marking the clip as approved.
    result = target.read_approval(directory, {**entry, **saved}, clip)
    assert result.adopted is not None
    return {**saved, "players": len(result.adopted["player_ids"])}
