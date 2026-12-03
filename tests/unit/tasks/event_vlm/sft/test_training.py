import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from src.tasks.base.training.random_state import (
    capture_random_state,
    restore_random_state,
)
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat
from src.tasks.event_vlm.sft.training.checkpoint import (
    ADAPTER_WEIGHTS,
    read_checkpoint,
    restore_training_state,
    save_checkpoint,
)
from src.tasks.event_vlm.sft.training.config import TrainingConfig
from src.tasks.event_vlm.sft.training.loop import (
    epoch_order,
    make_optimizer,
    supervised_loss,
    train_update,
)
from src.tasks.event_vlm.sft.training.model import language_lora_targets


def test_only_answer_and_turn_end_contribute_to_causal_loss() -> None:
    class FixedLogits(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(7, 8))
            with torch.no_grad():
                self.logits[3, 5] = torch.log(torch.tensor(7.0))
                self.logits[4, 6] = torch.log(torch.tensor(21.0))

        def forward(
            self,
            *,
            input_ids: Tensor,
            pixel_values_videos: Tensor,
            logits_to_keep: Tensor,
            use_cache: bool,
        ) -> SimpleNamespace:
            assert input_ids[0, 1].item() == 2
            assert pixel_values_videos[0, 0].item() == 11
            assert not use_cache
            return SimpleNamespace(logits=self.logits[logits_to_keep][None])

    model = FixedLogits()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7]]),
        "pixel_values_videos": torch.tensor([[11.0]]),
        "labels": torch.tensor([[-100, -100, -100, -100, 5, 6, -100]]),
    }
    loss, count = supervised_loss(model, batch, torch.device("cpu"))
    # Answer and EOS probabilities are 7/(7+7) and 21/(21+7).
    assert loss.item() == pytest.approx(-np.log(0.5 * 0.75), abs=1e-6)
    assert count == 2
    loss.backward()
    assert model.logits.grad is not None
    assert torch.where(model.logits.grad.abs().sum(dim=1) > 0)[0].tolist() == [3, 4]


class _TinyAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dropout = nn.Dropout(0.35)
        self.projection = nn.Linear(8, 8, bias=False)

    def forward(
        self, *, input_ids: Tensor, logits_to_keep: Tensor, use_cache: bool
    ) -> SimpleNamespace:
        assert not use_cache
        features = nn.functional.one_hot(input_ids, 8).float().cumsum(dim=1)
        return SimpleNamespace(
            logits=self.projection(self.dropout(features[:, logits_to_keep]))
        )

    def save_pretrained(self, path: Path, **kwargs: Any) -> None:
        path.mkdir()
        (path / "adapter_config.json").write_text("{}\n", encoding="utf-8")
        save_file(self.state_dict(), path / "adapter_model.safetensors")


def _toy_encoded(index: int) -> EncodedChat:
    first = random.randrange(8)
    second = int(np.random.randint(8))
    batch = {
        "input_ids": torch.tensor([[first, second, index, 5, 6, 7]]),
        "labels": torch.tensor([[-100, -100, -100, 5, 6, -100]]),
    }
    return EncodedChat(str(index), "tiny", 8, batch, ChatTokens(6, 0, 0, 4, 2))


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


def test_checkpoint_restores_optimizer_scheduler_and_next_update(
    tmp_path: Path, isolated_random_state: None
) -> None:
    config_file = Path("src/tasks/event_vlm/sft/training/m4-a1.json")
    cfg = TrainingConfig.model_validate_json(config_file.read_bytes()).model_copy(
        update={"learning_rate": 0.1}
    )
    device = torch.device("cpu")
    model = _TinyAdapter()
    optimizer, scheduler = make_optimizer(model, cfg, 4)
    batches = epoch_order(3, cfg.seed, epoch=0)
    for _ in range(2):
        train_update(model, optimizer, scheduler, batches[:2], _toy_encoded, device)
    checkpoint = tmp_path / "step-000002"
    identity = {"settings": cfg.model_dump(), "backend": "cpu"}
    expected_rng = capture_random_state()
    save_checkpoint(checkpoint, model, optimizer, scheduler, identity, {"step": 2})
    expected_lr = scheduler.get_last_lr()
    expected = train_update(
        model, optimizer, scheduler, batches[2:], _toy_encoded, device
    )

    # Constructing a fresh model and advancing each generator changes the RNGs.
    random.random()
    np.random.random()
    restarted = _TinyAdapter()
    resumed_optimizer, resumed_scheduler = make_optimizer(restarted, cfg, 4)
    assert read_checkpoint(checkpoint, identity) == {"step": 2}
    restarted.load_state_dict(load_file(checkpoint / ADAPTER_WEIGHTS))
    restore_training_state(checkpoint, resumed_optimizer, resumed_scheduler)
    resumed_rng = capture_random_state()
    assert resumed_rng["python"] == expected_rng["python"]
    assert resumed_rng["numpy"] == expected_rng["numpy"]
    assert torch.equal(resumed_rng["torch"], expected_rng["torch"])
    assert resumed_scheduler.get_last_lr() == expected_lr
    resumed = train_update(
        restarted,
        resumed_optimizer,
        resumed_scheduler,
        batches[2:],
        _toy_encoded,
        device,
    )
    assert resumed == expected
    torch.testing.assert_close(
        restarted.state_dict(), model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        resumed_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0
    )
    assert resumed_scheduler.state_dict() == scheduler.state_dict()

    with pytest.raises(ValueError, match="does not match"):
        read_checkpoint(checkpoint, {**identity, "backend": "changed"})
    (checkpoint / ADAPTER_WEIGHTS).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        read_checkpoint(checkpoint, identity)


def test_language_lora_targets_exclude_vision_projector_and_head() -> None:
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    model.model.language_model.layers = nn.ModuleList(
        [
            nn.ModuleDict(
                {
                    "self_attn": nn.ModuleDict({"q_proj": nn.Linear(3, 4)}),
                    "mlp": nn.ModuleDict({"up_proj": nn.Linear(3, 5)}),
                }
            ),
            nn.ModuleDict(
                {
                    "linear_attn": nn.ModuleDict({"in_proj_z": nn.Linear(3, 4)}),
                    "mlp": nn.ModuleDict({"down_proj": nn.Linear(5, 3)}),
                }
            ),
        ]
    )
    model.model.visual = nn.ModuleDict(
        {"q_proj": nn.Linear(3, 4), "merger": nn.Linear(3, 5)}
    )
    model.lm_head = nn.Linear(3, 8)
    assert language_lora_targets(model) == [
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.1.linear_attn.in_proj_z",
        "model.language_model.layers.1.mlp.down_proj",
    ]
