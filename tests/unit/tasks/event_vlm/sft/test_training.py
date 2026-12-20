import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from src.tasks.event_vlm.sft.training.batches import collate_chats, micro_batches
from src.tasks.event_vlm.sft.training.checkpoint import read_checkpoint
from src.tasks.event_vlm.sft.training.loop import (
    supervised_loss,
)
from src.tasks.event_vlm.sft.training.model import language_lora_targets
from tests.support.tasks.event_vlm.sft.training_fixtures import _encoded, _TinyAdapter
from tests.support.tasks.event_vlm.sft.training_fixtures import (
    isolated_random_state as isolated_random_state,
)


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


@pytest.mark.parametrize(
    ("revision", "reason"),
    [("stale", "resolved training settings"), ("pinned", "Incomplete checkpoint")],
)
def test_resume_rejects_changed_identity_before_loading_weights(
    tmp_path: Path, revision: str, reason: str
) -> None:
    manifest = {"schema_version": 1, "identity": {"revision": revision}, "files": {}}
    (tmp_path / "checkpoint.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=reason):
        read_checkpoint(tmp_path, {"revision": "pinned"})
