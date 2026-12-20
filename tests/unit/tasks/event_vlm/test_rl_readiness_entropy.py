from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor

from src.tasks.event_vlm.rl_readiness.entropy import (
    completion_hidden_states,
    summarize_completion,
    verify_prompt_tokens,
)
from src.tasks.event_vlm.rl_readiness.entropy_run import read_completions
from tests.support.tasks.event_vlm.rl_readiness_entropy_fixtures import _completion


def test_prompt_digest_rejects_a_changed_token_with_the_same_length() -> None:
    ids = torch.tensor([[2, 12, 31]])
    # SHA-256 of the UTF-8 JSON array "[2,12,31]".
    sha = "3920c97fdc7915de577ba8bbfed7d70929b9204d3493086cebe6118e3ca5d517"
    prompt = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    verify_prompt_tokens(prompt, count=3, sha256=sha)
    ids[0, 1] = 13
    with pytest.raises(ValueError, match="Prompt token IDs do not match generation"):
        verify_prompt_tokens(prompt, count=3, sha256=sha)


def test_padded_prompt_is_rejected() -> None:
    with pytest.raises(ValueError, match="unpadded prompt"):
        verify_prompt_tokens(
            {
                "input_ids": torch.tensor([[11, 15, 0]]),
                "attention_mask": torch.tensor([[1, 1, 0]]),
            },
            count=3,
            sha256="unused",
        )


def test_shared_prefill_selects_the_causal_positions_and_isolates_branches() -> None:
    calls = []

    def forward(
        input_ids: Tensor,
        *,
        use_cache: bool,
        past_key_values: dict[str, Tensor] | None = None,
    ) -> SimpleNamespace:
        assert use_cache
        assert not torch.is_grad_enabled()
        calls.append(input_ids.tolist())
        if past_key_values is None:
            past_key_values = {"state": torch.zeros(1, dtype=torch.long)}
        hidden = input_ids.cumsum(-1) + past_key_values["state"]
        past_key_values["state"].copy_(hidden[0, -1:])
        return SimpleNamespace(
            last_hidden_state=hidden[:, :, None], past_key_values=past_key_values
        )

    states = completion_hidden_states(
        SimpleNamespace(model=forward),
        {"input_ids": torch.tensor([[50, 6, 2]])},
        [[8, 9, 31], [21, 31], [31], []],
    )

    assert [hidden.squeeze(-1).tolist() for hidden in states] == [
        [58, 66, 75],
        [58, 79],
        [58],
        [],
    ]
    assert calls == [[[50, 6, 2]], [[8, 9]], [[21]]]


@pytest.mark.parametrize(
    ("token_ids", "enable_thinking", "reasoning", "answer"),
    [
        ([17, 18, 31], True, [1.0, 2.0], [3.0]),
        ([17, 21, 31], True, [1.0, 2.0, 3.0], []),
        ([17, 18, 31], False, [], [1.0, 2.0, 3.0]),
        ([], True, [], []),
    ],
)
def test_entropy_spans_count_returned_stop_tokens(
    token_ids: list[int],
    enable_thinking: bool,
    reasoning: list[float],
    answer: list[float],
) -> None:
    values = [1.0, 2.0, 3.0][: len(token_ids)]
    result = summarize_completion(
        token_ids, values, think_end_token_id=18, enable_thinking=enable_thinking
    )
    for stats, expected in zip(result, (values, reasoning, answer), strict=True):
        assert stats.token_count == len(expected)
        assert stats.sum_nats == sum(expected)
        assert stats.mean_nats == (sum(expected) / len(expected) if expected else None)


def test_saved_completions_require_unique_sample_indices(tmp_path: Path) -> None:
    path = tmp_path / "completions.jsonl"
    path.write_text((_completion("q1", 0).model_dump_json() + "\n") * 2)
    with pytest.raises(ValueError, match="Missing or duplicate completions"):
        read_completions(path, n_samples=2)
