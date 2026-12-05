import random
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.base.training.random_state import (
    capture_random_state,
    restore_random_state,
)
from src.tasks.event_vlm.sft.adapters import ChatTokens, EncodedChat
from src.tasks.event_vlm.sft.training.batches import collate_chats, micro_batches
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
from src.tasks.event_vlm.sft.training.model import language_lora_targets, merge_adapter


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
            mm_encoder_outputs: dict[str, Tensor],
            use_cache: bool,
            **kwargs: Tensor,
        ) -> SimpleNamespace:
            assert input_ids[0, 1].item() == 2
            assert mm_encoder_outputs["video"].item() == 11
            assert not use_cache
            return SimpleNamespace(last_hidden_state=self.logits[None])

        def get_video_features(
            self, pixels: Tensor, grid: Tensor, *, return_dict: bool
        ) -> Tensor:
            assert not torch.is_grad_enabled() and return_dict
            return pixels

    decoder = FixedLogits()
    model = nn.Module()
    model.model, model.lm_head = decoder, nn.Identity()
    chat = _encoded(
        0, [1, 2, 3, 4, 5, 6, 7], [-100, -100, -100, -100, 5, 6, -100], 11.0
    )
    batch = collate_chats([chat], pad_token_id=0)
    loss = supervised_loss(model, batch, torch.device("cpu"))
    # Answer and EOS probabilities are 7/(7+7) and 21/(21+7).
    assert loss.item() == pytest.approx(-np.log(0.5 * 0.75), abs=1e-6)
    assert batch.targets.tolist() == [5, 6]
    loss.backward()
    assert decoder.logits.grad is not None
    assert torch.where(decoder.logits.grad.abs().sum(dim=1) > 0)[0].tolist() == [3, 4]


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


def _toy_encoded(index: int) -> EncodedChat:
    first = random.randrange(8)
    second = int(np.random.randint(8))
    return _encoded(
        index,
        [first, second, index, 5, 6, 7],
        [-100, -100, -100, 5, 6, -100],
        float(index),
    )


def test_batched_masked_projection_matches_full_logit_loss_and_gradients(
    isolated_random_state: None,
) -> None:
    chats = [
        _encoded(0, [1, 4, 2, 5, 6], [-100, -100, -100, 5, 6], 11.0),
        _encoded(1, [6, 3, 4, 2, 5, 3, 7], [-100, -100, -100, 2, 5, 3, -100], -7.0),
    ]
    reference = _TinyAdapter().eval()
    model = deepcopy(reference)
    baseline = []
    for chat in chats:
        hidden = reference.model(
            input_ids=chat.batch["input_ids"],
            mm_encoder_outputs={"video": chat.batch["pixel_values_videos"]},
            use_cache=False,
        ).last_hidden_state
        logits = reference.lm_head(hidden)[:, :-1]
        baseline.append(
            nn.functional.cross_entropy(
                logits.flatten(0, 1), chat.batch["labels"][0, 1:], reduction="sum"
            )
        )
    expected = sum(baseline) / 5
    expected.backward()

    batch = collate_chats(chats, pad_token_id=7)
    assert batch.inputs["input_ids"][0].tolist() == [1, 4, 2, 5, 6, 7, 7]
    assert batch.inputs["attention_mask"][0].tolist() == [1, 1, 1, 1, 1, 0, 0]
    assert batch.inputs["pixel_values_videos"].flatten().tolist() == [11.0, -7.0]
    assert batch.rows.tolist() == [0, 0, 1, 1, 1]
    assert batch.positions.tolist() == [2, 3, 2, 3, 4]
    projected = []
    model.lm_head.register_forward_hook(
        lambda module, args, output: projected.append(args[0].shape[0])
    )
    actual = supervised_loss(model, batch, torch.device("cpu")) / batch.targets.numel()
    actual.backward()
    assert projected == [5]
    torch.testing.assert_close(actual, expected)
    for optimized, original in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(optimized.grad, original.grad, atol=1e-7, rtol=2e-6)


def test_micro_batches_keep_the_same_examples_in_each_update() -> None:
    order = [5, 4, 0, 2, 3, 1, 6]
    lengths = [7, 4, 6, 9, 5, 2, 8]
    assert micro_batches(order, lengths, 4, 2) == [[[5, 4], [2, 0]], [[1, 6], [3]]]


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
        train_update(
            model,
            optimizer,
            scheduler,
            [collate_chats([_toy_encoded(i) for i in batches[:2]], pad_token_id=0)],
            device,
        )
    checkpoint = tmp_path / "step-000002"
    identity = {
        "settings": cfg.model_dump(),
        "backend": "cpu",
        "model": "Qwen/Qwen3.8-27B",
        "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    }
    expected_rng = capture_random_state()
    save_checkpoint(checkpoint, model, optimizer, scheduler, identity, {"step": 2})
    expected_lr = scheduler.get_last_lr()
    expected = train_update(
        model,
        optimizer,
        scheduler,
        [collate_chats([_toy_encoded(i) for i in batches[2:]], pad_token_id=0)],
        device,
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
        [collate_chats([_toy_encoded(i) for i in batches[2:]], pad_token_id=0)],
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
    checkpoint_sha256 = sha256_file(checkpoint / "checkpoint.json")
    merged = tmp_path / "merged"
    with pytest.raises(ValueError, match="does not match the pinned M2"):
        merge_adapter("M2", tmp_path, checkpoint, checkpoint_sha256, merged)
    (checkpoint / ADAPTER_WEIGHTS).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        read_checkpoint(checkpoint, identity)
    with pytest.raises(ValueError, match="SHA-256"):
        merge_adapter("M4", tmp_path, checkpoint, checkpoint_sha256, merged)
    assert not merged.exists()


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
