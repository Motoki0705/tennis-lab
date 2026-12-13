from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.ball_detection.data.store import BallFrameStore, ClipRecord

from .arrays import validate_observations
from .storage import digest, lock, read_json, write_json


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


class PlayerPoseStore:
    """Reviewed poses on stored-JPEG pixels, with raw scores and explicit missing masks."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.manifest: dict[str, Any] = read_json(directory / "manifest.json")
        if self.manifest["schema"] != "ball_detection_player_poses.v1":
            raise ValueError("Unsupported player-pose schema")
        store_path = Path(self.manifest["ball_store"]["directory"])
        for name, expected in self.manifest["ball_store"]["hashes"].items():
            if digest(store_path / name) != expected:
                raise ValueError("Pose dataset belongs to a different ball store")
        self.ball_store = BallFrameStore(store_path)
        self.clips = {c["clip_id"]: c for c in self.manifest["clips"]}
        if set(self.clips) != {c.clip_id for c in self.ball_store.clips}:
            raise ValueError("Pose manifest must account for every ball-store clip")

    def read_clip(self, clip_id: str) -> dict[str, Any] | None:
        entry = self.clips[clip_id]
        if entry["pose_status"] == "skipped":
            return None
        if entry["pose_status"] != "approved":
            raise RuntimeError(
                f"Player poses not approved: {clip_id} ({entry['pose_status']})"
            )
        path = self.directory / entry["file"]
        if (
            not path.resolve().is_relative_to(self.directory.resolve())
            or digest(path) != entry["sha256"]
        ):
            raise ValueError("Pose artifact path/checksum mismatch")
        review = self.directory / entry["review_file"]
        if (
            not review.resolve().is_relative_to(self.directory.resolve())
            or digest(review) != entry["review_sha256"]
        ):
            raise ValueError("Review artifact path/checksum mismatch")
        decision = read_json(review)
        if (
            decision["status"] != "approved"
            or decision["clip_id"] != clip_id
            or decision["raw_tracks_sha256"] != entry["raw_tracks_sha256"]
        ):
            raise ValueError("Published review identity/status mismatch")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        clip = self.ball_store.clip_by_id(clip_id)
        validate_pose_arrays(arrays, self.ball_store, clip)
        return arrays


def validate_pose_arrays(
    arrays: dict[str, Any], store: BallFrameStore, clip: ClipRecord
) -> None:
    rows = store.clip_rows(clip)
    if not np.array_equal(
        arrays["frame_index"], store.frames["frame_index"][rows]
    ) or not np.array_equal(arrays["pts"], store.frames["pts"][rows]):
        raise ValueError("Pose/frame time axes differ from ball images")
    validate_observations(arrays, clip.frame_count)
