from __future__ import annotations

from types import SimpleNamespace

import torch

from tests.support.knowledge.codino_fixtures import adapter as adapter


def test_loads_vit_ema_from_ordinary_model_keys(adapter, tmp_path, monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setitem(
        adapter._load_model.__globals__,
        "import_module",
        lambda _name: SimpleNamespace(build_detector=lambda _cfg: model),
    )
    checkpoint = tmp_path / "vit.pth"
    torch.save(
        {
            "state_dict": {
                "0.weight": torch.tensor([[2.0]]),
                "ema_0_weight": torch.tensor([[7.0]]),
            }
        },
        checkpoint,
    )
    assets = adapter.Assets("codino-vit-l", tmp_path, checkpoint)

    detector = adapter._load_model(assets, SimpleNamespace(model={}))

    assert detector(torch.tensor([[4.0]])).item() == 8.0
