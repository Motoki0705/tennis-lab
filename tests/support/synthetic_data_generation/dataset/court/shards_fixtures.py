from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.synthetic_data_generation.dataset.court.contracts import (
    DatasetSplit,
    PlannedCourtSample,
)
from src.synthetic_data_generation.dataset.court.shards import (
    CourtRenderedSample,
)
from src.synthetic_data_generation.scene_contract import RigidTransform, SceneCamera


def _sample() -> PlannedCourtSample:
    camera = SceneCamera(
        camera_id="court-sample-000000",
        source_frame_index=0,
        width=4,
        height=3,
        intrinsics=(4.0, 0.0, 1.5, 0.0, 4.0, 1.0, 0.0, 0.0, 1.0),
        camera_to_scene=RigidTransform.identity(),
        image_path="generated/court-sample-000000.png",
    )
    return PlannedCourtSample(
        sample_index=0,
        sample_id=camera.camera_id,
        trajectory_group_id="group-a",
        trajectory_id="trajectory-a",
        view_id="view-a",
        trajectory_frame_index=0,
        split=DatasetSplit.TRAIN,
        shard_id="shard-000",
        camera_center_scene_m=(0.0, 0.0, 0.0),
        camera=camera,
    )


def _rendered(root: Path, sample: PlannedCourtSample) -> CourtRenderedSample:
    camera_root = root / sample.sample_id
    camera_root.mkdir(parents=True)
    np.save(camera_root / "rgb.npy", np.zeros((3, 4, 3), dtype=np.float32))
    np.save(camera_root / "alpha.npy", np.ones((3, 4, 1), dtype=np.float32))
    np.save(camera_root / "depth.npy", np.ones((3, 4, 1), dtype=np.float32))
    Image.new("RGB", (4, 3)).save(camera_root / "rgb.png")
    Image.new("L", (4, 3)).save(camera_root / "alpha.png")
    return CourtRenderedSample(
        sample=sample,
        rgb_path=camera_root / "rgb.npy",
        rgb_preview_path=camera_root / "rgb.png",
        alpha_path=camera_root / "alpha.npy",
        alpha_preview_path=camera_root / "alpha.png",
        depth_path=camera_root / "depth.npy",
    )
