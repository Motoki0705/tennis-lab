"""Read-only, clip-ID based join between a ball dataset and its pose annotations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.ball_detection.data.datasets.contracts import DATASETS
from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.utils.checksum import dual_sha256


class ApprovedPoses:
    @classmethod
    def open(cls, directory: Path, data_root: Path) -> ApprovedPoses:
        if not directory.resolve().is_relative_to(data_root.resolve()):
            raise ValueError("Pose dataset outside data root")
        path = directory / "manifest.json"
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Pose manifest outside its directory")
        binding = json.loads(path.read_bytes())["ball_dataset"]
        name = binding["name"]
        if name not in DATASETS:
            raise ValueError("Unknown pose image dataset")
        root = data_root / "ball_detection" / name
        if not root.resolve().is_relative_to(data_root.resolve()):
            raise ValueError("Pose images outside data root")
        return cls(
            directory, BallDataset(root, name, expected_digest=binding["digest"])
        )

    def __init__(self, directory: Path, dataset: BallDataset) -> None:
        self.directory = directory
        path = directory / "manifest.json"
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Pose manifest outside its directory")
        self.manifest = json.loads(path.read_bytes())
        if (self.manifest["schema"], self.manifest["coordinate_system"]) != (
            "player_detection.poses",
            "stored_jpeg_pixels",
        ):
            raise ValueError("Unsupported player pose schema or coordinates")
        if self.manifest["ball_dataset"] != {
            "name": dataset.dataset,
            "digest": dataset.digest,
        }:
            raise ValueError("Pose dataset does not match selected images")
        self.dataset = dataset
        entries = self.manifest["clips"]
        self.clips = {item["clip_id"]: item for item in entries}
        if len(self.clips) != len(entries) or self.clips.keys() - {
            c.clip_id for c in dataset.clips
        }:
            raise ValueError("Duplicate or unmatched pose clip")

    def read_clip(self, clip_id: str) -> dict[str, Any] | None:
        entry = self.clips[clip_id]
        if entry["pose_status"] == "skipped":
            return None
        if entry["pose_status"] != "approved":
            raise ValueError("Pose has not been approved")

        def checked(name: str, key: str) -> Path:
            path: Path = (self.directory / entry[name]).resolve()
            if (
                not path.is_relative_to(self.directory.resolve())
                or dual_sha256(path) != entry[key]
            ):
                raise ValueError("Pose artifact path/checksum mismatch")
            return path

        review = json.loads(checked("review_file", "review_sha256").read_bytes())
        if (review["status"], review["clip_id"], review["raw_tracks_sha256"]) != (
            "approved",
            clip_id,
            entry["raw_tracks_sha256"],
        ):
            raise ValueError("Published review identity/status mismatch")
        with np.load(checked("file", "sha256"), allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        clip = self.dataset.read_clip(clip_id)
        for name, expected_axis in (
            ("frame_index", np.arange(len(clip))),
            ("pts", [row.pts for row in clip.rows]),
        ):
            if arrays[name].dtype.kind not in "iu" or not np.array_equal(
                arrays[name], expected_axis
            ):
                raise ValueError(
                    f"Pose/frame time axes differ from ball images: {name}"
                )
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
        return arrays
