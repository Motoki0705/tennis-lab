from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tasks.base.generate_dataset import (
    apply_court_view_record,
    build_court_view_record,
    resolve_court_keypoint_contract,
)
from src.tasks.plcs.generate_dataset.io.dataset_io import PLCSDatasetWriter
from src.tasks.plcs.generate_dataset.scene_generator import CameraData, SceneData
from src.utils.schema.court_normalization import normalize_court_position


def _camera(camera_index: int, center_y: float, frames: int = 2) -> CameraData:
    contract = resolve_court_keypoint_contract("camera_view_v2")
    view = build_court_view_record(
        camera_id=f"camera_{camera_index}",
        camera_center_court_m=(2.0 + camera_index, center_y, 4.0),
        contract=contract,
    )
    physical_uv = np.stack(
        [
            np.linspace(0.01, 0.20, 20, dtype=np.float32),
            np.linspace(0.21, 0.40, 20, dtype=np.float32),
        ],
        axis=-1,
    )
    physical_vis = np.arange(20) % 3 != 0
    disk_uv = apply_court_view_record(physical_uv, view, keypoint_axis=0)
    disk_vis = apply_court_view_record(physical_vis, view, keypoint_axis=0)
    return CameraData(
        camera_params={
            "C": [2.0 + camera_index, center_y, 4.0],
            "R": np.eye(3, dtype=np.float32).tolist(),
            "f": 1.0,
            "cx": 0.5,
            "cy": 0.5,
            "w": 1,
            "h": 1,
            "image_size": [1, 1],
        },
        human_kp_uv=np.full((frames, 17, 2), 0.5, dtype=np.float32),
        court_kp_uv=np.repeat(disk_uv[None], frames, axis=0),
        human_kp_vis=np.ones((frames, 17), dtype=np.bool_),
        court_kp_vis=np.repeat(disk_vis[None], frames, axis=0),
        human_visibility_ratio=1.0,
        court_visibility_count=float(disk_vis.sum()),
        court_view=view,
    )


def make_camera_view_scene(scene_id: str = "scene_000000") -> SceneData:
    contract = resolve_court_keypoint_contract("camera_view_v2")
    frames = 2
    canonical: np.ndarray = np.zeros((frames, 17, 3), dtype=np.float32)
    canonical[..., 0] = 0.25
    world = canonical.copy()
    world[..., 0] += 1.0
    world[..., 1] += 2.0
    world[..., 2] += 0.5
    position = normalize_court_position(
        np.repeat(np.array([[1.0, 2.0, 0.5]], dtype=np.float32), frames, axis=0)
    )
    return SceneData(
        meta={
            "scene_id": scene_id,
            "motion_source": "fixture",
            "motion_category": "test",
            "gender": "neutral",
            "fps": 30,
            "num_frames": frames,
            "initial_position": [1.0, 2.0],
            "initial_yaw": 0.0,
            "num_cameras_sampled": 2,
        },
        position=np.asarray(position, dtype=np.float32),
        rotation=np.repeat(np.array([[1.0, 0.0]], dtype=np.float32), frames, axis=0),
        canonical_pose_3d=canonical,
        cameras=[_camera(0, -12.0), _camera(1, 12.0)],
        num_persons=1,
        human_kp_3d=world,
        court_keypoint_contract=contract,
    )


def _make_physical_scene(scene_id: str = "scene_000000") -> SceneData:
    scene = make_camera_view_scene(scene_id)
    contract = resolve_court_keypoint_contract("physical_v1")
    for camera_index, camera in enumerate(scene.cameras):
        assert camera.court_view is not None
        physical_indices = np.argsort(camera.court_view.semantic_to_physical)
        camera.court_kp_uv = np.take(camera.court_kp_uv, physical_indices, axis=1)
        camera.court_kp_vis = np.take(camera.court_kp_vis, physical_indices, axis=1)
        camera.court_view = build_court_view_record(
            camera_id=f"camera_{camera_index}",
            camera_center_court_m=camera.camera_params["C"],
            contract=contract,
        )
    scene.court_keypoint_contract = contract
    return scene


def _make_legacy_scene(scene_id: str = "scene_000000") -> SceneData:
    scene = _make_physical_scene(scene_id)
    scene.court_keypoint_contract = None
    for camera in scene.cameras:
        camera.court_view = None
    return scene


def _writer_for_selector(root: Path, selector: str | None) -> PLCSDatasetWriter:
    if selector is None:
        return PLCSDatasetWriter(root, legacy_metadata_free_v1=True)
    return PLCSDatasetWriter(
        root,
        court_keypoint_contract=resolve_court_keypoint_contract(selector),
    )


def _scene_for_selector(selector: str | None, scene_id: str) -> SceneData:
    if selector is None:
        return _make_legacy_scene(scene_id)
    if selector == "physical_v1":
        return _make_physical_scene(scene_id)
    return make_camera_view_scene(scene_id)
