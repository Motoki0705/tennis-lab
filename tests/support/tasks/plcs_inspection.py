from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.base.generate_dataset import (
    build_court_view_record,
    resolve_court_keypoint_contract,
)
from src.tasks.base.visualization.review.court import court_keypoints
from src.tasks.plcs.generate_dataset.io.dataset_io import PLCSDatasetWriter
from src.tasks.plcs.generate_dataset.scene_generator import CameraData, SceneData
from src.tasks.plcs.visualization.review.dataset_service import PLCSDatasetReviewService
from src.utils.projection.camera_projector import (
    Camera,
    make_look_at_camera,
    project_points,
)
from src.utils.schema.court_normalization import normalize_court_position


def _project(camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    projected, front = project_points(camera, torch.from_numpy(points.reshape(-1, 3)))
    uv = projected.numpy().reshape(*points.shape[:-1], 2) / np.asarray(
        [camera.w, camera.h], dtype=np.float32
    )
    visible = front.numpy().reshape(points.shape[:-1]) & ((uv >= 0) & (uv <= 1)).all(
        axis=-1
    )
    return uv, visible


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, PLCSDatasetReviewService]:
    root = tmp_path / "plcs" / "single_object"
    contract = resolve_court_keypoint_contract("physical_v1")
    writer = PLCSDatasetWriter(root, court_keypoint_contract=contract)
    writer.save_meta_json(
        config={
            "generation": {"mode": "single_object"},
            "court_keypoints": {"selector": "physical_v1"},
        }
    )
    camera = make_look_at_camera(
        (0, -18, 5), look_at=(0, 0, 0), image_size=(1280, 720), hfov_deg=60
    )
    world: np.ndarray = np.zeros((2, 17, 3), dtype=np.float32)
    world[..., 2] = 1.0
    world[1, :, 0] = 100.0  # A genuine out-of-frame observation in the test input.
    uv, visible = _project(camera, world)
    court_uv, court_vis = _project(camera, court_keypoints(None))
    camera_data = CameraData(
        camera_params={
            "C": camera.C.tolist(),
            "R": camera.R.tolist(),
            "f": camera.f,
            "cx": camera.cx,
            "cy": camera.cy,
            "w": camera.w,
            "h": camera.h,
        },
        human_kp_uv=uv,
        human_kp_vis=visible,
        court_kp_uv=np.repeat(court_uv[None], 2, axis=0),
        court_kp_vis=np.repeat(court_vis[None], 2, axis=0),
        human_visibility_ratio=0.5,
        court_visibility_count=float(court_vis.sum()),
        court_view=build_court_view_record(
            camera_id="camera_0",
            camera_center_court_m=camera.C.tolist(),
            contract=contract,
        ),
    )
    scene = SceneData(
        meta={
            "scene_id": "scene_000000",
            "motion_source": "source-a.npz",
            "motion_category": "walking",
            "gender": "neutral",
            "fps": 30,
            "num_frames": 2,
            "initial_position": [1, 2],
            "initial_yaw": 0,
            "num_cameras_sampled": 1,
        },
        position=normalize_court_position(
            np.array([[1, 2, 1], [2, 3, 1]], dtype=np.float32)
        ),
        rotation=np.array([[1, 0], [0, 1]], dtype=np.float32),
        canonical_pose_3d=world,
        cameras=[camera_data],
        num_persons=1,
        human_kp_3d=world,
        court_keypoint_contract=contract,
    )
    writer.save_scene(scene)
    scene.meta["scene_id"] = "scene_000001"
    writer.save_scene(scene)
    writer.save_meta_json(
        config={
            "generation": {"mode": "single_object"},
            "court_keypoints": {"selector": "physical_v1"},
        }
    )
    (root / "train.txt").write_text("scene_000000\n", encoding="utf-8")
    (root / "val.txt").write_text("scene_000001\n", encoding="utf-8")
    (root / "test.txt").write_text("", encoding="utf-8")
    return root, PLCSDatasetReviewService(tmp_path)
