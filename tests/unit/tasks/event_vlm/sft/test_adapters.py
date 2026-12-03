import pytest
import torch

from src.tasks.event_vlm.sft.adapters import (
    ChatTokens,
    EncodedChat,
    SequenceTooLong,
    pack_chats,
)


def _encoded(name: str, tokens: list[int], labels: list[int]) -> EncodedChat:
    return EncodedChat(
        name,
        "model-revision",
        32,
        {"input_ids": torch.tensor([tokens]), "labels": torch.tensor([labels])},
        ChatTokens(
            len(tokens), 0, 0, labels.count(-100), len(labels) - labels.count(-100)
        ),
    )


def test_packing_stops_at_the_budget_and_preserves_causal_and_loss_boundaries() -> None:
    left = _encoded("left", [50, 12, 99, 51], [-100, 12, 99, -100])
    right = _encoded("right", [16, 99, 37, 99, 51], [-100, -100, 37, 99, -100])
    first, second = tuple(pack_chats([left, right, left], max_length=9))
    assert first.boundaries == (0, 4, 9)
    assert second.boundaries == (0, 4)
    assert first.labels.tolist() == [-100, 12, 99, -100, -100, -100, 37, 99, -100]
    assert first.examples == (left, right)
    mask = first.causal_mask()
    assert not mask[4:, :4].any()
    assert not mask[:4, 4:].any()
    assert mask[8, 4] and not mask[4, 8]
    with pytest.raises(SequenceTooLong, match="right cannot fit"):
        list(pack_chats([right], max_length=4))
