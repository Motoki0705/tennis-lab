from __future__ import annotations

import torch
from omegaconf import OmegaConf

from src.tasks.base.model_io import ModelCall
from src.tasks.blcs.model_io import compose_blcs_trajectory_model_io
from src.utils.models.components import TransformerBlock
from src.utils.models.components.ffn_layers import DeepSeekV4SwiGLU
from tests.support.tasks.blcs.models.blcs_multiview_axial_model_fixtures import _config


def test_multiview_axial_model_forward_accepts_single_view() -> None:
    torch.manual_seed(0)
    binding = compose_blcs_trajectory_model_io(
        OmegaConf.create(
            _config(
                max_num_cameras=1,
                max_seq_len=4,
                ffn_type="deepseek_v4_swiglu",
            )
        )
    )
    binding.model.eval()
    inputs = {
        "ball_uv": torch.rand(2, 1, 4, 2),
        "court_kp": torch.rand(2, 1, 4, 20, 2),
        "ball_vis": torch.ones(2, 1, 4),
        "padding_mask": torch.zeros(2, 1, 4, dtype=torch.bool),
        "court_vis": torch.ones(2, 1, 4, 20),
    }

    with torch.no_grad():
        out = binding.execute_call(binding.build_call(inputs))

    blocks = [
        module
        for module in binding.model.modules()
        if isinstance(module, TransformerBlock)
    ]
    assert blocks
    assert all(isinstance(block.ffn, DeepSeekV4SwiGLU) for block in blocks)
    assert out["position"].shape == (2, 4, 3)


def test_multiview_axial_model_masks_invisible_court_coordinates() -> None:
    torch.manual_seed(1)
    binding = compose_blcs_trajectory_model_io(
        OmegaConf.create(_config(max_num_cameras=2, max_seq_len=3))
    )
    binding.model.eval()
    inputs = {
        "ball_uv": torch.rand(1, 2, 3, 2),
        "court_kp": torch.rand(1, 2, 3, 20, 2),
        "ball_vis": torch.ones(1, 2, 3),
        "padding_mask": torch.zeros(1, 2, 3, dtype=torch.bool),
        "court_vis": torch.ones(1, 2, 3, 20),
    }
    inputs["court_vis"][:, 1, :, 4] = 0
    changed = {key: value.clone() for key, value in inputs.items()}
    changed["court_kp"][:, 1, :, 4] = torch.nan

    with torch.no_grad():
        prepared = binding.build_call(inputs)
        output = binding.execute_call(prepared)
        changed_call = dict(prepared.kwargs)
        changed_call["court_kp"] = changed["court_kp"]
        changed_output = binding.execute_call(ModelCall(kwargs=changed_call))

    torch.testing.assert_close(output["position"], changed_output["position"])
