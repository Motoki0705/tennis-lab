from __future__ import annotations

import torch
from torch import Tensor

from src.tasks.blcs.models.blcs_multiview_axial_model import BLCSMultiViewAxialModel


def _axial_model() -> BLCSMultiViewAxialModel:
    return BLCSMultiViewAxialModel(
        hidden_dim=8,
        num_heads=2,
        attention_type="mha",
        num_kv_heads=None,
        ffn_dim=16,
        ffn_type="swiglu",
        dropout=0.0,
        rope_dim=4,
        rope_theta_time=10_000.0,
        rope_theta_camera=1_000.0,
        num_layers=1,
        predict_velocity=False,
        max_seq_len=3,
        max_num_cameras=2,
        invisible_init_std=0.02,
        num_court_tokens=2,
        time_window_radius=1,
        camera_layers_per_stage=[1],
        time_layers_per_stage=[1],
        time_global_stage_mask=[False],
    )


def _multiview_inputs() -> dict[str, Tensor]:
    return {
        "ball_uv": torch.rand(1, 2, 3, 2),
        "ball_vis": torch.ones(1, 2, 3, dtype=torch.bool),
        "court_kp": torch.rand(1, 2, 3, 2, 2),
        "court_vis": torch.ones(1, 2, 3, 2, dtype=torch.bool),
        "padding_mask": torch.tensor([[[False, False, True], [False, True, True]]]),
    }
