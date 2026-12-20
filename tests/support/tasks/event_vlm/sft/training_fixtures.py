import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor, nn

from src.tasks.base.training.random_state import (
    capture_random_state,
    restore_random_state,
)
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat


class _TinyDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dropout = nn.Dropout(0.35)
        self.projection = nn.Linear(8, 8, bias=False)

    def get_video_features(
        self, pixels: Tensor, grid: Tensor, *, return_dict: bool
    ) -> Tensor:
        assert not torch.is_grad_enabled() and return_dict
        return pixels

    def forward(
        self,
        *,
        input_ids: Tensor,
        mm_encoder_outputs: dict[str, Tensor],
        use_cache: bool,
        **kwargs: Tensor,
    ) -> SimpleNamespace:
        assert not use_cache
        features = nn.functional.one_hot(input_ids, 8).float().cumsum(dim=1)
        features = features + mm_encoder_outputs["video"][:, None, :] / 10
        return SimpleNamespace(
            last_hidden_state=self.projection(self.dropout(features))
        )


class _TinyAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _TinyDecoder()
        self.lm_head = nn.Linear(8, 8, bias=False)

    def save_pretrained(self, path: Path, **kwargs: Any) -> None:
        path.mkdir()
        (path / "adapter_config.json").write_text("{}\n", encoding="utf-8")
        save_file(self.state_dict(), path / "adapter_model.safetensors")


def _encoded(
    index: int, ids: list[int], labels: list[int], pixels: float
) -> EncodedChat:
    batch = {
        "input_ids": torch.tensor([ids]),
        "labels": torch.tensor([labels]),
        "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
        "mm_token_type_ids": torch.tensor([[2, *([0] * (len(ids) - 1))]]),
        "pixel_values_videos": torch.tensor([[pixels]]),
        "video_grid_thw": torch.tensor([[1, 2, 2]]),
    }
    supervised = sum(label != -100 for label in labels)
    return EncodedChat(
        str(index),
        "tiny",
        8,
        batch,
        ChatTokens(len(ids), 0, 1, len(ids) - supervised - 1, supervised),
    )


@pytest.fixture
def isolated_random_state() -> Any:
    state = capture_random_state()
    try:
        random.seed(12)
        np.random.seed(34)
        torch.manual_seed(56)
        yield
    finally:
        restore_random_state(state)
