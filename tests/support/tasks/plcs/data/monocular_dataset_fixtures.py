from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, open_dict

from src.tasks.base.generate_dataset import (
    apply_court_view_record,
    build_court_view_record,
    resolve_court_keypoint_contract,
)
from src.tasks.plcs.generate_dataset.io.dataset_io import PLCSDatasetWriter
from src.tasks.plcs.generate_dataset.scene_generator import CameraData, SceneData
from src.utils.projection.camera_projector import (
    MIXED_LAYOUT,
    CameraConfig,
    CameraProjector,
)
from src.utils.schema.court import STANDARD_COURT_CONFIG
from src.utils.schema.court_normalization import normalize_court_position

_CONFIG_DIR = Path("src/tasks/plcs/configs").resolve()


def _write_mixed_synthetic_dataset(root: Path) -> Path:
    """Create a valid physical_v1 dataset with mixed fixed + broadcast cameras."""
    dataset_dir = root / "plcs_mono_test"
    contract = resolve_court_keypoint_contract("physical_v1")
    projector = CameraProjector(
        config=CameraConfig(
            z_min=3.2,
            z_max=5.0,
            hfov_deg=60.0,
            image_size=(1280, 720),
            fixed_look_at=(0.0, 0.0, 0.0),
            fixed_baseline_clear_extra=0.0,
            fixed_position_noise_radius=0.0,
            fixed_look_at_xy_radius=0.0,
            layout=MIXED_LAYOUT,
            broadcast_setback=22.0,
            broadcast_height=8.0,
            broadcast_hfov_deg=35.0,
            broadcast_look_at_y=0.0,
            broadcast_look_at_height=0.5,
            broadcast_position_noise_radius=0.0,
            broadcast_look_at_xy_radius=0.0,
            broadcast_hfov_jitter_deg=0.0,
            broadcast_setback_range=(20.0, 26.0),
            broadcast_height_range=(7.0, 10.0),
            broadcast_court_width_frac_range=(0.55, 0.75),
        ),
        court_config=STANDARD_COURT_CONFIG,
    )
    writer = PLCSDatasetWriter(dataset_dir, court_keypoint_contract=contract)
    writer.save_meta_json()

    court_3d = projector.court_kp_3d
    for idx, num_frames in enumerate((20, 28)):
        t = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
        root_xyz = np.stack(
            [1.0 * np.sin(2.0 * np.pi * t), -5.0 + 2.0 * t, np.full_like(t, 0.92)],
            axis=-1,
        )
        joint_offsets = np.linspace(-0.25, 0.45, 17 * 3, dtype=np.float32).reshape(
            17, 3
        )
        joint_offsets[11] = [-0.11, 0.0, 0.0]
        joint_offsets[12] = [0.11, 0.0, 0.0]
        world_kp = (root_xyz[:, None, :] + joint_offsets[None, :, :]).astype(np.float32)
        position = np.asarray(normalize_court_position(root_xyz), dtype=np.float32)
        rotation = np.repeat(
            np.array([[1.0, 0.0]], dtype=np.float32), num_frames, axis=0
        )
        canonical = np.repeat(joint_offsets[None, :, :], num_frames, axis=0)

        cameras_data: list[CameraData] = []
        for cam_i, cam in enumerate(projector.cameras()):
            uv_t, vis_t = projector.project_points_to_uv(
                torch.from_numpy(world_kp), cam
            )
            court_uv_t, court_vis_t = projector.project_points_to_uv(court_3d, cam)
            court_view = build_court_view_record(
                camera_id=f"camera_{cam_i}",
                camera_center_court_m=cam.C.numpy(),
                contract=contract,
            )
            court_uv_arr = apply_court_view_record(
                court_uv_t.numpy(), court_view, keypoint_axis=0
            )
            court_vis_arr = apply_court_view_record(
                court_vis_t.numpy(), court_view, keypoint_axis=0
            )
            cameras_data.append(
                CameraData(
                    camera_params={
                        "C": cam.C.tolist(),
                        "R": cam.R.tolist(),
                        "f": cam.f,
                        "cx": cam.cx,
                        "cy": cam.cy,
                        "w": cam.w,
                        "h": cam.h,
                        "image_size": (cam.w, cam.h),
                    },
                    human_kp_uv=uv_t.numpy().astype(np.float32),
                    court_kp_uv=np.tile(court_uv_arr[None], (num_frames, 1, 1)).astype(
                        np.float32
                    ),
                    human_kp_vis=vis_t.numpy().astype(bool),
                    court_kp_vis=np.tile(court_vis_arr[None], (num_frames, 1)).astype(
                        bool
                    ),
                    human_visibility_ratio=float(vis_t.any(dim=-1).float().mean()),
                    court_visibility_count=float(court_vis_t.float().sum()),
                    court_view=court_view,
                )
            )

        scene = SceneData(
            meta={
                "scene_id": f"scene_{idx:06d}",
                "motion_source": f"synthetic_{idx}",
                "motion_category": "tennis",
                "gender": "neutral",
                "fps": 60.0,
                "num_frames": num_frames,
                "initial_position": [0.0, -5.0],
                "initial_yaw": 0.0,
                "num_cameras_sampled": len(cameras_data),
                "motion_source_kind": "amass_smplh_v1",
                "motion_source_id": f"src_{idx}",
            },
            position=position,
            rotation=rotation,
            canonical_pose_3d=canonical,
            cameras=cameras_data,
            num_persons=1,
            human_kp_3d=world_kp,
            court_keypoint_contract=contract,
        )
        writer.save_scene(scene)

    writer.save_meta_json()
    split_content = "scene_000000\nscene_000001\n"
    for split in ("train", "val", "test"):
        (dataset_dir / f"{split}.txt").write_text(split_content, encoding="utf-8")
    return dataset_dir


def _compose_monocular_config(data_root: Path) -> DictConfig:
    with initialize_config_dir(config_dir=str(_CONFIG_DIR), version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=[
                "data=monocular_sequence",
                "model=monocular_gvhmr_htd",
                "loss=monocular_htd",
            ],
        )
    with open_dict(cfg):
        cfg.paths.data_root = str(data_root)
        cfg.data.scene_dir = "plcs_mono_test"
        cfg.data.seq_len_range = [12, 20]
        cfg.data.batch_size = 2
        cfg.data.num_workers = 0
    return cfg
