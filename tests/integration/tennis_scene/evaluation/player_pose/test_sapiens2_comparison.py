from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import pytest
import torch
from safetensors.torch import save_file

from src.utils.inference_benchmark import ConditionUnavailable, Status
from tests.support.tennis_scene.evaluation.player_pose.sapiens2_comparison_fixtures import (
    adapter as adapter,
)


def test_sapiens2_checkpoint_identity_and_strict_load_keep_fp32_rope(
    adapter: ModuleType, tmp_path: Path
) -> None:
    class SmallPose(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 1, bias=False)
            self.backbone = torch.nn.Module()
            self.backbone.rope_embed = torch.nn.Module()
            self.backbone.rope_embed.register_buffer("periods", torch.ones(1))

    path = tmp_path / "weights.safetensors"
    state = {
        "linear.weight": torch.tensor([[3.0, 7.0]]),
        "backbone.rope_embed.periods": torch.tensor([1.234567]),
    }
    save_file(state, path)
    blob = path.read_bytes()
    spec = adapter.Checkpoint("1b", "revision", sha256(blob).hexdigest(), len(blob), 3)
    adapter.verify_checkpoint(spec, path)
    with pytest.raises(ConditionUnavailable, match="pinned SHA-256") as error:
        adapter.verify_checkpoint(replace(spec, sha256="0" * 64), path)
    assert error.value.status is Status.UNAVAILABLE

    official = adapter.OfficialPose(
        lambda config: SmallPose(), {}, None, None, None, ()
    )
    model = adapter.load_model(official, path, torch.device("cpu"), torch.float16)
    torch.testing.assert_close(
        model.linear.weight, torch.tensor([[3, 7]], dtype=torch.float16)
    )
    torch.testing.assert_close(
        model.backbone.rope_embed.periods,
        state["backbone.rope_embed.periods"],
        atol=0,
        rtol=0,
    )
    assert not model.training and not model.linear.weight.requires_grad
    save_file({"linear.weight": state["linear.weight"]}, path)
    with pytest.raises(
        ConditionUnavailable, match="Missing key.*rope_embed.periods"
    ) as error:
        adapter.load_model(official, path, torch.device("cpu"), torch.float16)
    assert error.value.status is Status.UNAVAILABLE
