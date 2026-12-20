from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.person_tracking.review.sources import (
    PoseSource,
)
from src.tasks.player_detection.annotation.pose.images import (
    clip_identity,
    dataset_binding,
)
from src.tasks.player_detection.annotation.pose.observations import raw_directory
from src.tasks.player_detection.annotation.pose.reader import POSE_SCHEMA
from src.tasks.player_detection.annotation.pose.reviews import validate_and_remap
from src.utils.checksum import dual_sha256
from src.utils.configuration import PathResolver, RuntimePathRoots
from tests.support.tasks.player_detection.pose_images import web_images


def resolver(root: Path) -> PathResolver:
    return PathResolver(
        RuntimePathRoots(
            project_root=root,
            data_root=root / "data",
            artifact_root=root / "outputs",
            checkpoint_root=root / "outputs",
            output_root=root / "outputs",
            cache_root=root / "outputs",
            external_asset_root=root / "data",
        )
    )


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def campaign_fixture(tmp_path: Path) -> tuple[PoseSource, Path, Path]:
    """Only unit-test fixture data; never used as screenshot/review evidence."""
    images = web_images(tmp_path / "data/ball_detection/web")
    dataset = tmp_path / "data/player_detection/poses-web"
    clip = images.read_clip(images.clips[0].clip_id)
    raw_root = raw_directory(dataset, clip.metadata.clip_id)
    raw_root.mkdir(parents=True)
    observations = np.array(
        [[True, True, False, False], [False, False, False, True]], bool
    )
    raw = {
        "frame_index": np.arange(4, dtype=np.int32),
        "pts": np.arange(4, dtype=np.int64),
        "track_ids": np.array([3, 8], np.int64),
        "detection_rows": np.array([[0, 1, -1, -1], [-1, -1, -1, 2]], np.int64),
        "boxes": np.tile(np.array([2, 2, 15, 20], np.float32), (2, 4, 1)),
    }
    raw["boxes"][~observations] = 0
    np.savez(raw_root / "tracks.npz", **raw)
    write_json(
        raw_root / "input.json",
        {
            "clip_id": clip.metadata.clip_id,
            "shard_sha256": clip.shard_sha256,
        },
    )
    raw_hash = dual_sha256(raw_root / "tracks.npz")
    write_json(
        raw_root / "generation.json",
        {
            "status": "complete",
            "clip_id": clip.metadata.clip_id,
            "frame_count": 4,
            "raw_tracks": 2,
            "tracking_profile": {"method": "strongsort_pp_pose"},
            "source_track_ids": [[3], [8]],
            "link_candidates": [],
            "files": {
                "tracks.npz": raw_hash,
                "input.json": dual_sha256(raw_root / "input.json"),
            },
        },
    )
    review = {
        "clip_id": clip.metadata.clip_id,
        "raw_tracks_sha256": raw_hash,
        "status": "approved",
        "reviewed_sheets": ["frames-000000-000004.jpg"],
        "notes": "Unit-test interval assignments",
        "segments": [
            {
                "raw_track_id": track,
                "start_frame": start,
                "stop_frame": stop,
                "role": "player",
                "player_id": "player_1",
                "evidence_frames": [start],
                "reason": "Same person in a saved observation",
            }
            for track, start, stop in [(3, 0, 2), (8, 3, 4)]
        ],
    }
    remapped = validate_and_remap(
        raw,
        review,
        clip_id=clip.metadata.clip_id,
        raw_hash=raw_hash,
        required_sheets=review["reviewed_sheets"],
    )
    remapped["keypoints"] = np.zeros((4, 1, 17, 3), np.float32)
    remapped["keypoints"][remapped["observed"]] = [7, 19, 0.75]
    np.savez(dataset / "clip.npz", **remapped)
    write_json(dataset / "review.json", review)
    entries = [
        {
            **clip_identity(images.read_clip(item.clip_id)),
            "pose_status": "tracking_pending",
        }
        for item in images.clips
    ]
    sheet = raw_root / "evidence/frames-000000-000004.jpg"
    sheet.parent.mkdir()
    sheet.write_bytes(b"fixture sheet")
    entries[0].update(
        review_sheets={sheet.name: dual_sha256(sheet)},
        pose_status="approved",
        raw_kind="boxes",
        generation_sha256=dual_sha256(raw_root / "generation.json"),
        file="clip.npz",
        sha256=dual_sha256(dataset / "clip.npz"),
        review_file="review.json",
        review_sha256=dual_sha256(dataset / "review.json"),
        raw_tracks_sha256=raw_hash,
    )
    write_json(
        dataset / "manifest.json",
        {
            "schema": POSE_SCHEMA,
            "ball_dataset": dataset_binding(images),
            "coordinate_system": "stored_jpeg_pixels",
            "clips": entries,
        },
    )
    return PoseSource(dataset, resolver(tmp_path)), raw_root, dataset
