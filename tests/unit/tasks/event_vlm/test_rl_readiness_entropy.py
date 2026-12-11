from collections.abc import Sequence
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
from src.tasks.event_vlm.rl_readiness.entropy_run import read_completions, save_entropy
from src.tasks.event_vlm.rl_readiness.records import (
    CompletionRecord,
    EntropyRunRequest,
    TokenEntropyRecord,
    iter_jsonl,
)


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


def _completion(question_id: str, index: int) -> CompletionRecord:
    return CompletionRecord(
        question_id=question_id,
        task="a1",
        split="val",
        sample_index=index,
        group_index=index // 8,
        text="example",
        token_ids=[17, 31],
        finish_reason="stop",
        truncated=False,
        prompt_token_ids_sha256="1" * 64,
        prompt_token_count=14,
    )


def _entropy_record(row: CompletionRecord) -> TokenEntropyRecord:
    total, reasoning, answer = summarize_completion(
        row.token_ids, [1.0, 2.0], think_end_token_id=18, enable_thinking=True
    )
    return TokenEntropyRecord(
        question_id=row.question_id,
        task=row.task,
        split=row.split,
        sample_index=row.sample_index,
        total=total,
        reasoning=reasoning,
        answer=answer,
    )


def test_resume_reuses_saved_rows_and_repairs_a_torn_line(tmp_path: Path) -> None:
    completions = tmp_path / "completions.jsonl"
    rows = [_completion(qid, i) for qid in ("q1", "q2") for i in range(2)]
    completions.write_text("".join(row.model_dump_json() + "\n" for row in rows))
    groups, digest = read_completions(completions, n_samples=2)
    output = tmp_path / "out"
    score_calls = []
    interrupted = True

    def score(
        pending: Sequence[CompletionRecord],
    ) -> tuple[list[TokenEntropyRecord], float | None]:
        score_calls.append([row.key for row in pending])
        if interrupted and pending[0].question_id == "q2":
            raise RuntimeError("interrupted")
        return [_entropy_record(row) for row in pending], None

    def run(resume: bool, source_digest: str = digest) -> dict:
        result: dict = save_entropy(
            output=output,
            groups=groups,
            request=EntropyRunRequest(
                completions_sha256=source_digest, entropy_version="v1"
            ),
            runtime_identity={"verify_direct": False},
            score_prompt=score,
            measurements=dict,
            resume=resume,
        )
        return result

    with pytest.raises(RuntimeError, match="interrupted"):
        run(False)
    with (output / "entropy.jsonl").open("a") as handle:
        handle.write(_entropy_record(rows[2]).model_dump_json() + '\n{"question_id"')
    interrupted = False
    with pytest.raises(ValueError, match="request differs"):
        run(True, "2" * 64)
    metrics = run(True)
    assert list(iter_jsonl(output / "entropy.jsonl", TokenEntropyRecord)) == [
        _entropy_record(row) for row in rows
    ]
    assert score_calls == [
        [rows[0].key, rows[1].key],
        [rows[2].key, rows[3].key],
        [rows[3].key],
    ]
    assert metrics["completed_completions"] == 4
    assert [attempt["scored_completions"] for attempt in metrics["attempts"]] == [2, 1]
    assert run(True) == metrics
    assert len(score_calls) == 3
    path = output / "entropy.jsonl"
    with path.open("ab") as binary:
        binary.write(b'{"question_id"')
    with pytest.raises(
        ValueError, match="Completed entropy contains an unfinished line"
    ):
        run(True)
    assert path.read_bytes().endswith(b'{"question_id"')


def test_saved_completions_require_unique_sample_indices(tmp_path: Path) -> None:
    path = tmp_path / "completions.jsonl"
    path.write_text((_completion("q1", 0).model_dump_json() + "\n") * 2)
    with pytest.raises(ValueError, match="Missing or duplicate completions"):
        read_completions(path, n_samples=2)
