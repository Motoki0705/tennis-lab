from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip

from .images import check_timeline, dataset_binding, open_images, verify_clip
from .observations import RAW_FILES, contained, raw_directory, read_raw, review_sheets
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


POSE_SCHEMA = "player_detection.poses"


@dataclass(frozen=True)
class Observations:
    clip: CameraClip
    generation: dict[str, Any]
    raw: dict[str, Any]
    review: dict[str, Any] | None
    adopted: dict[str, Any] | None


class PlayerPoseStore:
    """One source and its reviewed poses, with no dependency on a generation workspace."""

    @classmethod
    def open(cls, directory: Path, data_root: Path) -> PlayerPoseStore:
        if not directory.resolve().is_relative_to(data_root.resolve()):
            raise ValueError("Pose dataset outside data root")
        manifest = read_json(contained(directory, "manifest.json"))
        return cls(directory, open_images(data_root, manifest["ball_dataset"]))

    def __init__(self, directory: Path, dataset: BallDataset) -> None:
        self.directory = directory.resolve()
        self.path = contained(self.directory, "manifest.json")
        self.manifest: dict[str, Any] = read_json(self.path)
        if (self.manifest["schema"], self.manifest["coordinate_system"]) != (
            POSE_SCHEMA,
            "stored_jpeg_pixels",
        ):
            raise ValueError("Unsupported player pose schema/coordinate system")
        if self.manifest["ball_dataset"] != dataset_binding(dataset):
            raise ValueError("Pose dataset does not match selected images")
        self.dataset = dataset
        entries = self.manifest["clips"]
        self.clips = {entry["clip_id"]: entry for entry in entries}
        if len(self.clips) != len(entries) or self.clips.keys() - {
            c.clip_id for c in dataset.clips
        }:
            raise ValueError("Duplicate or unmatched pose clip ID")

    def paths(self, entry: dict[str, Any]) -> tuple[Path, ...]:
        root = raw_directory(self.directory, entry["clip_id"])
        files = [contained(root, name) for name in RAW_FILES]
        if entry["pose_status"] == "approved":
            files.extend(
                contained(self.directory, entry[key]) for key in ("file", "review_file")
            )
            files.extend(
                contained(root, "evidence/" + name)
                for name in review_sheets(entry["frame_count"])
            )
        return (self.path, *files)

    def observations(
        self, clip_id: str, *, camera: CameraClip | None = None
    ) -> Observations:
        clip = self.dataset.read_clip(clip_id) if camera is None else camera
        return self.read_approval(self.directory, self.clips[clip_id], clip)

    @staticmethod
    def read_approval(
        directory: Path, entry: dict[str, Any], clip: CameraClip
    ) -> Observations:
        from .reviews import validate_and_remap

        clip_id = clip.metadata.clip_id
        verify_clip(clip, entry)
        generation, raw = read_raw(directory, entry, clip)
        if entry["pose_status"] != "approved":
            return Observations(clip, generation, raw, None, None)
        path = contained(directory, entry["file"])
        if digest(path) != entry["sha256"]:
            raise ValueError("Pose artifact checksum mismatch")
        review_path = contained(directory, entry["review_file"])
        if digest(review_path) != entry["review_sha256"]:
            raise ValueError("Review artifact checksum mismatch")
        review = read_json(review_path)
        if (review["status"], review["clip_id"], review["raw_tracks_sha256"]) != (
            "approved",
            clip_id,
            entry["raw_tracks_sha256"],
        ):
            raise ValueError("Published review identity/status mismatch")
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        validate_pose_arrays(arrays, clip)
        sheets = review_sheets(len(clip))
        evidence = entry["review_sheets"]
        root = raw_directory(directory, clip_id)
        if sorted(evidence) != sheets or any(
            digest(contained(root, "evidence/" + name)) != evidence[name]
            for name in sheets
        ):
            raise ValueError("Review sheet checksum or coverage mismatch")
        selected = validate_and_remap(
            raw,
            review,
            clip_id=clip_id,
            raw_hash=entry["raw_tracks_sha256"],
            required_sheets=sheets,
        )
        if any(
            not np.array_equal(arrays[name], value) for name, value in selected.items()
        ):
            raise ValueError("Approved pose differs from saved raw ID intervals")
        return Observations(clip, generation, raw, review, arrays)

    def read_clip(self, clip_id: str) -> dict[str, Any] | None:
        status = self.clips[clip_id]["pose_status"]
        if status == "skipped":
            return None
        if status != "approved":
            raise RuntimeError(f"Player poses not approved: {clip_id} ({status})")
        return self.observations(clip_id).adopted


def validate_pose_arrays(arrays: dict[str, Any], clip: CameraClip) -> None:
    check_timeline(arrays, clip)
    frames, people = len(clip), len(arrays["player_ids"])
    if arrays["player_ids"].ndim != 1:
        raise ValueError("Player identities must have one axis")
    expected = {
        "boxes_xyxy": (frames, people, 4),
        "keypoints": (frames, people, 17, 3),
        "observed": (frames, people),
        "raw_track_ids": (frames, people),
        "detection_rows": (frames, people),
    }
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"Pose axis mismatch: {name}")
    if (
        not np.isfinite(arrays["keypoints"]).all()
        or not np.isfinite(arrays["boxes_xyxy"]).all()
    ):
        raise ValueError("Nonfinite pose coordinates")
    if (
        arrays["observed"].dtype != np.bool_
        or arrays["detection_rows"].dtype != np.int64
        or arrays["raw_track_ids"].dtype != np.int64
    ):
        raise ValueError("Pose observation masks and origins have invalid dtypes")
    if len(np.unique(arrays["player_ids"])) != people:
        raise ValueError("Player identities must be unique")
    absent = ~arrays["observed"]
    if (
        (arrays["keypoints"][absent] != 0).any()
        or (arrays["boxes_xyxy"][absent] != 0).any()
        or (arrays["raw_track_ids"][absent] != -1).any()
        or (arrays["detection_rows"][absent] != -1).any()
        or (arrays["detection_rows"][~absent] < 0).any()
        or (arrays["raw_track_ids"][~absent] < 1).any()
    ):
        raise ValueError("Missing pose observations must stay explicitly masked")
    seen = arrays["observed"]
    if len(np.unique(arrays["detection_rows"][seen])) != int(seen.sum()):
        raise ValueError("Real detection rows cannot be reused")
    boxes = arrays["boxes_xyxy"][seen]
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Observed player boxes must have positive area")
