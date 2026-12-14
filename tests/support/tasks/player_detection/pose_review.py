"""Published poses with raw evidence for the overlay and statistics readers."""

from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.player_detection.annotation.pose.images import (
    clip_identity,
    dataset_binding,
)
from src.tasks.player_detection.annotation.pose.observations import raw_directory
from src.tasks.player_detection.annotation.pose.reader import POSE_SCHEMA
from src.tasks.player_detection.annotation.pose.storage import (
    digest,
    write_json,
    write_npz,
)
from tests.support.tasks.player_detection.pose_images import web_images


def write_review_poses(data: Path) -> Path:
    snapshot = data / "ball_detection/web"
    keys = ("approved", "held", "waiting", "unbuilt", "skipped", "boxes")
    images = web_images(snapshot, keys, count=6)
    poses = data / "player_detection/poses-web"
    entries = []
    for clip in images.clips:
        camera = images.read_clip(clip.clip_id)
        name = clip.clip_id.rsplit("__", 1)[1]
        entry: dict[str, Any] = {
            **clip_identity(camera),
            "pose_status": {
                "approved": "approved",
                "held": "needs_review",
                "waiting": "review_pending",
                "skipped": "skipped",
                "boxes": "approved",
                "unbuilt": "tracking_pending",
            }[name],
        }
        if name in {"approved", "held", "waiting", "boxes"}:
            root = raw_directory(poses, clip.clip_id)
            raw = dict(
                track_ids=np.array([7, 19]),
                frame_index=np.arange(6, dtype=np.int32),
                pts=np.arange(6, dtype=np.int64),
                boxes=np.tile([1.0, 2.0, 20.0, 30.0], (2, 6, 1)).astype(np.float32),
                keypoints=np.full((2, 6, 17, 3), 1.7, dtype=np.float32),
                detection_rows=np.tile(np.arange(6), (2, 1)),
            )
            raw["detection_rows"][0, 2] = -1
            raw["detection_rows"][1] += 6
            # Even a nonzero interpolated box/pose must not become an observation.
            write_npz(
                root / "tracks.npz",
                **{k: v for k, v in raw.items() if k != "keypoints" or name != "boxes"},
            )
            write_json(
                root / "input.json",
                {
                    "clip_id": clip.clip_id,
                    "shard_sha256": camera.shard_sha256,
                },
            )
            write_json(
                root / "generation.json",
                {
                    "status": "complete",
                    "clip_id": clip.clip_id,
                    "frame_count": 6,
                    "raw_tracks": 2,
                    "files": {
                        name: digest(root / name)
                        for name in ("tracks.npz", "input.json")
                    },
                },
            )
            entry.update(
                generation_sha256=digest(root / "generation.json"),
                raw_tracks_sha256=digest(root / "tracks.npz"),
                raw_kind="boxes" if name == "boxes" else "keypoints",
            )
            if name in {"approved", "boxes"}:
                stem = "a" if name == "approved" else "b"
                observed = raw["detection_rows"][:1].T >= 0
                pose = dict(
                    frame_index=raw["frame_index"],
                    pts=raw["pts"],
                    player_ids=np.array(["player_1"]),
                    boxes_xyxy=raw["boxes"][:1].transpose(1, 0, 2).copy(),
                    keypoints=raw["keypoints"][:1].transpose(1, 0, 2, 3).copy(),
                    observed=observed,
                    raw_track_ids=np.where(observed, 7, -1),
                    detection_rows=raw["detection_rows"][:1].T,
                )
                pose["boxes_xyxy"][~observed] = 0
                pose["keypoints"][~observed] = 0
                write_npz(poses / "clips" / f"{stem}.npz", **pose)
                raw_hash = digest(root / "tracks.npz")
                write_json(
                    poses / "reviews" / f"{stem}.json",
                    {
                        "status": "approved",
                        "clip_id": clip.clip_id,
                        "raw_tracks_sha256": raw_hash,
                        "notes": "",
                        "reviewed_sheets": ["frames-000000-000006.jpg"],
                        "segments": [
                            dict(
                                raw_track_id=t,
                                start_frame=0,
                                stop_frame=6,
                                role=role,
                                player_id=player,
                                evidence_frames=[0],
                                reason="fixture",
                            )
                            for t, role, player in [
                                (7, "player", "player_1"),
                                (19, "non_player", None),
                            ]
                        ],
                    },
                )
                sheet = root / "evidence/frames-000000-000006.jpg"
                sheet.parent.mkdir()
                sheet.write_bytes(b"fixture sheet")
                entry.update(
                    review_sheets={sheet.name: digest(sheet)},
                    file=f"clips/{stem}.npz",
                    sha256=digest(poses / f"clips/{stem}.npz"),
                    review_file=f"reviews/{stem}.json",
                    review_sha256=digest(poses / f"reviews/{stem}.json"),
                    raw_tracks_sha256=raw_hash,
                )
        entries.append(entry)
    write_json(
        poses / "manifest.json",
        {
            "schema": POSE_SCHEMA,
            "coordinate_system": "stored_jpeg_pixels",
            "ball_dataset": dataset_binding(images),
            "clips": entries,
        },
    )
    return poses
