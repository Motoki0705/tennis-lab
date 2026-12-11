import math

import pytest
import torch
from torch import Tensor, nn

from src.utils import token_entropy
from src.utils.token_entropy import full_vocab_entropy


def test_known_distributions() -> None:
    head = nn.Linear(1, 7, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[-1000], [-1], [0], [1], [2], [3], [1000]]))
    states = torch.tensor([[0], [1]], dtype=torch.bfloat16, requires_grad=True)
    entropy = full_vocab_entropy(
        states, head, position_chunk_size=1, vocab_chunk_size=3
    )
    assert entropy.dtype == torch.float32
    assert not entropy.requires_grad
    assert entropy.tolist() == pytest.approx([math.log(7), 0.0], abs=1e-6)


def test_position_and_vocabulary_chunks_match_dense_softmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = nn.Linear(2, 5)
    with torch.no_grad():
        head.weight.copy_(
            torch.tensor([[0.2, 1], [-0.1, 0], [1, 2], [2, -1], [3, 0.1]])
        )
        head.bias.copy_(torch.tensor([-torch.inf, -torch.inf, 1e4, 1e4, 1e4]))
    hidden = torch.tensor([[2.5, 0.1], [-0.2, 2.0], [0.0, -0.3]])
    expected = torch.special.entr(head(hidden).softmax(-1)).sum(-1)
    dense = full_vocab_entropy(hidden, head, position_chunk_size=3, vocab_chunk_size=5)

    original = token_entropy.F.linear
    shapes = []

    def linear(states: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
        shapes.append((states.size(0), weight.size(0)))
        return original(states, weight, bias)

    monkeypatch.setattr(token_entropy.F, "linear", linear)
    actual = full_vocab_entropy(hidden, head, position_chunk_size=2, vocab_chunk_size=2)

    torch.testing.assert_close(dense, expected)
    torch.testing.assert_close(actual, expected)
    assert shapes == [(2, 2), (2, 2), (2, 1), (1, 2), (1, 2), (1, 1)]
