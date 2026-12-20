from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.base.generate_dataset import (
    CourtKeypointArtifactMetadata,
    build_court_view_record,
    inject_court_keypoint_artifact_metadata,
    inject_scene_court_keypoint_metadata,
    resolve_court_keypoint_contract,
)
from src.tasks.base.visualization.review.court import court_keypoints
from src.tasks.blcs.generate_dataset.io.dataset_io import BLCS_DATASET_SCHEMA_ID
from src.utils.projection.camera_projector import make_look_at_camera, project_points
from src.utils.schema.court_normalization import (
    court_coordinate_normalization_metadata,
    normalize_court_position,
    normalize_court_velocity,
)


@pytest.fixture
def review_root(tmp_path: Path) -> Path:
    form = tmp_path / "blcs" / "single_object"
    scene = form / "scenes" / "scene_000000"
    scene.mkdir(parents=True)
    contract = resolve_court_keypoint_contract("physical_v1")
    header = CourtKeypointArtifactMetadata.from_contract(
        contract, dataset_schema_id=BLCS_DATASET_SCHEMA_ID
    )
    root_meta = inject_court_keypoint_artifact_metadata(
        {
            "config": {
                "generation": {"mode": "single_object"},
                "court_keypoints": {"selector": "physical_v1"},
            }
        },
        header,
        location="fixture root",
    )
    (form / "meta.json").write_text(json.dumps(root_meta), encoding="utf-8")
    camera = make_look_at_camera(
        (0.0, -20.0, 6.0),
        look_at=(0.0, 0.0, 0.0),
        image_size=(1280, 720),
        hfov_deg=60.0,
    )
    view = build_court_view_record(
        camera_id="cam_0", camera_center_court_m=camera.C.tolist(), contract=contract
    )
    meta: dict[str, object] = {
        "scene_id": "scene_000000",
        "num_frames": 4,
        "num_cameras": 1,
        "fps_out": 30,
        "court_coordinate_normalization": court_coordinate_normalization_metadata(),
        "court_config": {"net_post_offset_x": 0.492},
        "shots": [
            {
                "shot_index": 0,
                "t_start": 0,
                "t_net": -1,
                "t_bounce1": 1,
                "t_bounce2": 3,
                "t_bounce3": 8,
                "t_return": 2,
            },
            {
                "shot_index": 1,
                "t_start": 2,
                "t_net": -1,
                "t_bounce1": -1,
                "t_bounce2": -1,
                "t_bounce3": -1,
                "t_return": -1,
            },
        ],
    }
    meta = inject_scene_court_keypoint_metadata(
        meta, header, [view], location="fixture scene"
    )
    (scene / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    params = {
        "C": camera.C.tolist(),
        "R": camera.R.tolist(),
        "f": camera.f,
        "cx": camera.cx,
        "cy": camera.cy,
        "w": camera.w,
        "h": camera.h,
    }
    (scene / "scalars.json").write_text(
        json.dumps({"num_balls": 1, "num_cameras": 1, "cam_0_params": params}),
        encoding="utf-8",
    )
    position = np.asarray(
        [[0, 0, 1], [1, 2, 2], [30, 0, 1], [0, -40, 1]], dtype=np.float32
    )
    velocity = np.asarray([[8, 20, 3]] * 4, dtype=np.float32)
    for name, value in {
        "ball_pos_world": position,
        "ball_pos_norm": normalize_court_position(position),
        "ball_vel_world": velocity,
        "ball_vel_norm": normalize_court_velocity(velocity),
    }.items():
        np.save(scene / f"{name}.npy", value)
    for name, points in (("ball", position), ("court_kp", court_keypoints(0.492))):
        pixels, front = project_points(camera, torch.as_tensor(points))
        uv = pixels.numpy() / [camera.w, camera.h]
        vis = front.numpy() & (uv >= 0).all(axis=-1) & (uv <= 1).all(axis=-1)
        np.save(scene / f"cam_0_{name}_uv.npy", uv.astype(np.float32))
        np.save(scene / f"cam_0_{name}_vis.npy", vis)
    for split in ("train", "val", "test"):
        (form / f"{split}.txt").write_text(
            "scene_000000\n" if split == "train" else "", encoding="utf-8"
        )
    return tmp_path


def _scene(root: Path) -> Path:
    return root / "blcs" / "single_object" / "scenes" / "scene_000000"
