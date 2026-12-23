"""Small BLCS scenes written in the real on-disk format."""

from __future__ import annotations

import torch

from src.tasks.blcs.generate_dataset.io.dataset_io import BLCSDatasetWriter
from src.tasks.blcs.generate_dataset.scene_generator import BLCSSceneData, CameraData
from src.utils.schema.court_normalization import (
    normalize_court_position,
    normalize_court_velocity,
)
from tests.support.model_contracts.inputs import camera_observations
from tests.support.physics.ball_record import simulated_record


def write_scene(writer: BLCSDatasetWriter, name: str, frames: int) -> None:
    """Save one single-camera scene of ``frames`` frames."""
    position, record = simulated_record(frames)
    observation = camera_observations(frames, index=0, joints=1)
    world = torch.from_numpy(position)
    velocity = torch.from_numpy(record.velocity)
    writer.save_scene(
        BLCSSceneData(
            scene_id=name,
            initial_from_cell=0,
            initial_from_side="near",
            rally_length=1,
            end_reason="finished",
            winner_side=None,
            shots=[],
            ball_pos_world=world,
            ball_pos_norm=normalize_court_position(world),
            ball_vel_world=velocity,
            ball_vel_norm=normalize_court_velocity(velocity),
            cameras=[
                CameraData(
                    camera_params=observation["camera_params"],
                    ball_uv=observation["uv"][:, 0],
                    ball_vis=observation["vis"][:, 0],
                    ball_visibility_ratio=1.0 - 1.0 / frames,
                    court_kp_uv=observation["court_kp_uv"],
                    court_kp_vis=observation["court_kp_vis"],
                    court_visibility_count=19.0,
                )
            ],
            num_cameras_sampled=1,
            physics_record=record,
            fps_out=30,
            sim_fps=120,
            physics_config_dict={},
            court_config_dict={},
            num_balls=1,
        )
    )
