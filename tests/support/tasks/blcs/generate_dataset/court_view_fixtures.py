from __future__ import annotations

import torch

from src.tasks.blcs.generate_dataset.scene_generator import (
    BLCSSceneData,
    CameraData,
)
from src.utils.projection.camera_projector import Camera, CameraView
from src.utils.schema.court_normalization import (
    normalize_court_position,
    normalize_court_velocity,
)
from tests.support.physics.ball_record import simulated_record


def _view(y: float) -> CameraView:
    center = torch.tensor([3.0, y, 5.0])
    camera = Camera(
        C=center,
        R=torch.eye(3),
        f=100.0,
        cx=50.0,
        cy=40.0,
        w=100,
        h=80,
    )
    return CameraView(
        camera=camera,
        camera_params={
            "C": center.tolist(),
            "R": torch.eye(3).tolist(),
            "f": 100.0,
            "cx": 50.0,
            "cy": 40.0,
            "w": 100,
            "h": 80,
        },
        court_kp_uv=torch.arange(40, dtype=torch.float32).reshape(20, 2),
        court_kp_vis=(torch.arange(20) % 2 == 0),
        points_uv=torch.zeros(3, 2),
        points_vis=torch.ones(3, dtype=torch.bool),
    )


def _scene(camera: CameraData) -> BLCSSceneData:
    position = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    velocity = torch.tensor([[4.0, 5.0, 6.0]], dtype=torch.float32)
    return BLCSSceneData(
        scene_id="scene_000000",
        initial_from_cell=0,
        initial_from_side="near",
        rally_length=1,
        end_reason="finished",
        winner_side=None,
        shots=[],
        ball_pos_world=position,
        ball_pos_norm=normalize_court_position(position),
        ball_vel_world=velocity,
        ball_vel_norm=normalize_court_velocity(velocity),
        cameras=[camera],
        num_cameras_sampled=1,
        physics_record=simulated_record(len(position))[1],
        fps_out=30,
        sim_fps=120,
        physics_config_dict={},
        court_config_dict={},
        num_balls=1,
    )
