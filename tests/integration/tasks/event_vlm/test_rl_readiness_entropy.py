from collections.abc import Sequence
from pathlib import Path

import pytest

from src.tasks.event_vlm.rl_readiness.entropy import (
    summarize_completion,
)
from src.tasks.event_vlm.rl_readiness.entropy_run import read_completions, save_entropy
from src.tasks.event_vlm.rl_readiness.records import (
    CompletionRecord,
    EntropyRunRequest,
    TokenEntropyRecord,
    iter_jsonl,
)
from tests.support.tasks.event_vlm.rl_readiness_entropy_fixtures import _completion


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
