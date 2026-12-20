from __future__ import annotations

import json
from pathlib import Path

from src.tasks.plcs.visualization.inference.service import (
    InferenceService,
)


def _write_dataset(
    data_root: Path,
    family: str,
    *,
    selector: str,
    objects: str,
    cameras: int,
    persons: int,
    scenes: int = 1,
    frames: int = 300,
    fps: float = 120.0,
) -> None:
    root = data_root / family
    (root / "scenes").mkdir(parents=True)
    (root / "meta.json").write_text(
        json.dumps(
            {
                "config": {
                    "court_keypoints": {"selector": selector},
                    "generation": {"mode": objects},
                    "camera": {"layout": "fixed"},
                }
            }
        ),
        encoding="utf-8",
    )
    ids = [f"scene_{index:06d}" for index in range(scenes)]
    (root / "val.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    (root / "train.txt").write_text("", encoding="utf-8")
    (root / "test.txt").write_text("", encoding="utf-8")
    for scene_id in ids:
        scene_dir = root / "scenes" / scene_id
        scene_dir.mkdir(parents=True)
        (scene_dir / "meta.json").write_text(
            json.dumps(
                {
                    "scene_id": scene_id,
                    "fps": fps,
                    "num_frames": frames,
                    "court_keypoint_views": [
                        {"camera_id": f"camera_{index}"} for index in range(cameras)
                    ],
                }
            ),
            encoding="utf-8",
        )
        (scene_dir / "scalars.json").write_text(
            json.dumps({"num_cameras": cameras, "num_persons": persons}),
            encoding="utf-8",
        )


def _make_service(tmp_path: Path) -> tuple[InferenceService, Path]:
    data_root = tmp_path / "data" / "plcs"
    checkpoint_root = tmp_path / "outputs" / "plcs"
    checkpoint_root.mkdir(parents=True)
    _write_dataset(
        data_root,
        "single_object",
        selector="physical_v1",
        objects="single_object",
        cameras=6,
        persons=1,
        scenes=3,
        frames=300,
    )
    service = InferenceService(
        data_root=data_root, checkpoint_root=checkpoint_root, device="cpu"
    )
    return service, checkpoint_root
