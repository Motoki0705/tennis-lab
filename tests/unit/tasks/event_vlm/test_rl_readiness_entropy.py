from collections.abc import Sequence
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor

from src.tasks.event_vlm.db_qa.bundle import (
    load_bundled_video_payloads,
    pack_db_qa_media_bundle,
)
from src.tasks.event_vlm.db_qa.bundle_v1 import read_legacy_jpegs
from src.tasks.event_vlm.rl_readiness.entropy import (
    completion_hidden_states,
    summarize_completion,
    verify_prompt_tokens,
)
from src.tasks.event_vlm.rl_readiness.entropy_inputs import DbQaPrompts
from src.tasks.event_vlm.rl_readiness.entropy_run import read_completions, save_entropy
from src.tasks.event_vlm.rl_readiness.records import (
    CompletionRecord,
    EntropyRunRequest,
    TokenEntropyRecord,
    iter_jsonl,
)
from src.utils.io import write_json_atomic
from tests.unit.tasks.event_vlm.test_mixed_sft import (
    _make_db_qa_record,
    _write_color_mp4,
    _write_qa_records,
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


def test_saved_completions_require_unique_sample_indices(tmp_path: Path) -> None:
    path = tmp_path / "completions.jsonl"
    path.write_text((_completion("q1", 0).model_dump_json() + "\n") * 2)
    with pytest.raises(ValueError, match="Missing or duplicate completions"):
        read_completions(path, n_samples=2)


def test_entropy_uses_the_pinned_v1_val_bundle(tmp_path: Path) -> None:
    row = _make_db_qa_record(split="val", cameras=1)
    val = tmp_path / "val.jsonl"
    _write_qa_records(val, [row])
    records_digest = sha256(val.read_bytes()).hexdigest()
    raw = tmp_path / "raw"
    _write_color_mp4(raw / "cam0.mp4", [(50, 100, 150)] * 12)
    bundle = tmp_path / "bundle"
    packed = pack_db_qa_media_bundle([row], raw, bundle, allowed_splits=("val",))
    (expected,) = load_bundled_video_payloads(row, bundle, packed)
    entry = packed["entries"][row.variant_id]
    del entry["record_sha256"], entry["frame_contract_sha256"]
    payload = bundle / entry["path"]
    with np.load(payload, allow_pickle=False) as data:
        metadata = {key: data[key] for key in ("frame_indices", "fps", "num_videos")}
        offsets, packed_jpegs = data["video_0_offsets"], data["video_0"]
    jpegs = [
        packed_jpegs[start:end].tobytes()
        for start, end in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    np.savez(payload, **metadata, video_0=np.array(jpegs, dtype=object))
    entry["bytes"] = payload.stat().st_size
    entry["sha256"] = sha256(payload.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "event_vlm.db_qa_media_bundle.v1",
        "allowed_splits": ["val"],
        "unique_variants": 1,
        "entries": {row.variant_id: entry},
    }
    path = bundle / "manifest.json"
    write_json_atomic(path, manifest)
    digest = sha256(path.read_bytes()).hexdigest()

    def load(bundle_digest: str) -> DbQaPrompts:
        return DbQaPrompts.load(
            val, bundle, records_sha256=records_digest, bundle_sha256=bundle_digest
        )

    prompts = load(digest)
    (video,) = prompts.videos(prompts.rows[row.question_id])
    np.testing.assert_array_equal(video.frames, expected.frames)
    assert video.indices == (0, 3, 6)
    assert video.fps == 10

    entry["num_frames"] += 1
    write_json_atomic(path, manifest)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load(digest)
    with pytest.raises(ValueError, match="bundle video metadata differs"):
        load(sha256(path.read_bytes()).hexdigest())


def test_legacy_jpeg_array_rejects_unexpected_global() -> None:
    buffer = BytesIO()
    np.save(buffer, np.array([complex(1, 2)], dtype=object))
    buffer.seek(0)
    with pytest.raises(ValueError, match="Unsupported global in v1 JPEG array"):
        read_legacy_jpegs(buffer, frame_count=1)
