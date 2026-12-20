from types import SimpleNamespace

import torch
from torch import nn

from tests.support.tennis_scene.evaluation.player_pose.rtdetrv4_fixtures import (
    adapter as adapter,
)


def test_loads_release_serialization_and_selects_ema_weights(adapter, tmp_path):
    class Deployable(nn.Linear):
        def deploy(self):
            return self

    path = tmp_path / "official.pth"
    torch.save(
        {
            "ema": {"module": {"weight": torch.tensor([[1.0, -2.0]])}},
            "model": {"weight": torch.tensor([[3.0, 4.0]])},
        },
        path,
        _use_new_zipfile_serialization=False,
    )
    assets = adapter.Assets("rtdetrv4-l", tmp_path, path)
    config = SimpleNamespace(model=Deployable(2, 1, bias=False))

    loaded = adapter._load_pt_model(assets, config)

    assert loaded.model(torch.tensor([[5.0, 3.0]])).item() == -1.0
