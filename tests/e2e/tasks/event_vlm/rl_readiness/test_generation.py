from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Self

import pytest

from src.tasks.event_vlm.contact_tool import CONTACT_TOOL
from src.tasks.event_vlm.evaluation.inference import candidate_seed
from src.tasks.event_vlm.evaluation.model_files import (
    MERGED_CHECKPOINT_METADATA,
    directory_files_sha256,
)
from src.tasks.event_vlm.rl import rollout_vllm
from src.tasks.event_vlm.rl.config import GrpoConfig
from src.tasks.event_vlm.rl.dataset import MixedPromptSources
from src.tasks.event_vlm.rl.provenance import RoundPrompt
from src.tasks.event_vlm.rl_readiness import __main__ as cli
from src.tasks.event_vlm.rl_readiness import (
    entropy_run,
    generation,
    generation_run,
    prompt_budget,
)
from src.tasks.event_vlm.rl_readiness.manifest import ValInputs
from src.tasks.event_vlm.rl_readiness.records import (
    GENERATION_PROFILE_V1,
    GENERATION_PROFILE_V2,
    CompletionRecord,
    RunRequest,
)
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS
from src.utils.io import write_json_atomic
from tests.support.tasks.event_generation import _CFG, _args
from tests.support.tasks.event_generation import inputs as inputs
from tests.support.tasks.event_sft import (
    _model_snapshot,
)

_PROMPT_DIGEST = hashlib.sha256(b"[9,4,91]").hexdigest()


class FakeVllm:
    def __init__(self, **opts: Any) -> None:
        assert opts["generation_config"] == "auto"
        self.max_model_len = opts["max_model_len"]
        self.pending: list[SimpleNamespace] = []
        self.llm_engine = SimpleNamespace(
            vllm_config=SimpleNamespace(
                cache_config=SimpleNamespace(
                    num_gpu_blocks=80,
                    kv_cache_size_tokens=1280,
                    block_size=16,
                    resolved_gpu_memory_utilization=0.92,
                )
            )
        )


class FakeMemory:
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def observed_peak(self) -> tuple[int, None]:
        return 1024, None


@pytest.fixture
def fake_vllm(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(
        calls=[], fail_index=None, dispatched_batch_sizes=[], token_count=2, contexts=[]
    )

    def chat(
        llm: FakeVllm, messages: list[Any], **kwargs: Any
    ) -> list[SimpleNamespace]:
        if len(state.calls) == state.fail_index:
            raise RuntimeError("interrupted")
        state.calls.append((messages, kwargs))
        state.contexts.append(llm.max_model_len)
        params = kwargs["sampling_params"]
        n, seed = params["n"], params["seed"]
        return [
            SimpleNamespace(
                finished=True,
                prompt_token_ids=[9, 4, 91],
                outputs=[
                    SimpleNamespace(
                        index=index,
                        text=f"sample {index}<|im_end|><|endoftext|>",
                        token_ids=(
                            random.Random(seed + index).randrange(2**31),
                            *((8,) * (state.token_count - 2)),
                            248046,
                        ),
                        finish_reason="stop" if index % 2 == 0 else "length",
                    )
                    for index in range(n)
                ],
            )
            for _ in messages
        ]

    def enqueue_chat(llm: FakeVllm, messages: list[Any], **kwargs: Any) -> list[str]:
        (output,) = chat(llm, messages, **kwargs)
        request_id = str(len(state.calls))
        output.request_id = request_id
        llm.pending.append(output)
        return [f"{request_id}-a4b9c12f"]

    def wait_for_completion(llm: FakeVllm, *, use_tqdm: bool) -> list[SimpleNamespace]:
        assert not use_tqdm
        state.dispatched_batch_sizes.append(len(llm.pending))
        out = list(reversed(llm.pending))
        llm.pending.clear()
        return out

    def module(name: str, **attrs: Any) -> None:
        fake = ModuleType(name)
        fake.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, fake)

    monkeypatch.setattr(FakeVllm, "chat", chat, raising=False)
    monkeypatch.setattr(FakeVllm, "enqueue_chat", enqueue_chat, raising=False)
    monkeypatch.setattr(
        FakeVllm, "wait_for_completion", wait_for_completion, raising=False
    )
    module("vllm", LLM=FakeVllm, SamplingParams=dict)
    module("vllm.lora.request", LoRARequest=object)
    module(
        "vllm.multimodal.video",
        VIDEO_LOADER_REGISTRY=SimpleNamespace(register=lambda _: lambda impl: impl),
    )
    monkeypatch.setattr(generation, "GpuMemory", FakeMemory)
    monkeypatch.setattr(generation, "version", lambda package: "0.34.0")
    monkeypatch.setattr(
        generation.ModelAdapter,
        "load",
        lambda *_args, **_kwargs: SimpleNamespace(
            inputs=SimpleNamespace(
                processor=SimpleNamespace(chat_template="fixed contact template")
            )
        ),
    )
    return state


def test_quarter_prompt_check_uses_readiness_messages_and_v1_limits(
    tmp_path: Path,
    inputs: ValInputs,
    fake_vllm: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def load(**kwargs: Any) -> ValInputs:
        assert kwargs["subset"] == "quarter"
        return inputs

    tool_calls = []

    def renderer(engine: dict[str, Any]) -> Any:
        assert engine["max_model_len"] == 8192

        def render(messages: list[Any], options: dict[str, Any]) -> list[int]:
            assert messages and options["chat_template_kwargs"]["enable_thinking"]
            tool_calls.append("tools" in options)
            return [1] * (7169 if len(tool_calls) == 3 else 7168)

        return render

    monkeypatch.setattr(prompt_budget, "load_val_inputs", load)
    monkeypatch.setattr(prompt_budget, "_cpu_renderer", renderer)
    monkeypatch.setattr(prompt_budget, "version", lambda _: "0.34.0")
    args = _args(tmp_path, "budget.json", subset="quarter")
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "check-prompt-budget",
                *args[1 : args.index("--question-batch-size")],
                "--generation-profile",
                GENERATION_PROFILE_V1,
            ]
        )
    assert error.value.code == 2
    report = json.loads((tmp_path / "budget.json").read_bytes())
    assert tool_calls == [True, True, False]
    assert report["question_counts"] == {"quarter/a1": 1, "quarter/db_qa": 2}
    assert report["question_ids_sha256"] == {"quarter": inputs.question_ids_sha256}
    assert report["max_new_tokens"] == 1024
    assert [row["question_id"] for row in report["over_budget"]] == ["t_net_zone_count"]


def test_v2_matches_rl_token_limits_and_resumes_long_completions(
    tmp_path: Path, inputs: ValInputs, fake_vllm: SimpleNamespace
) -> None:
    cli.main(_args(tmp_path, "v1"))
    v1_calls = fake_vllm.calls[:]
    fake_vllm.calls.clear()
    fake_vllm.token_count = 1025
    args = _args(tmp_path, "v2")
    v2_args = [*args, "--generation-profile", GENERATION_PROFILE_V2]
    cli.main(v2_args)
    questions = len(inputs.questions)
    assert fake_vllm.contexts == [8192] * questions + [11920] * questions
    for (messages_v1, request_v1), (messages_v2, request_v2) in zip(
        v1_calls, fake_vllm.calls, strict=True
    ):
        assert messages_v1 == messages_v2
        assert request_v2 == {
            **request_v1,
            "sampling_params": {**request_v1["sampling_params"], "max_tokens": 5120},
        }
    v1 = json.loads((tmp_path / "v1/run_request.json").read_bytes())
    v2 = json.loads((tmp_path / "v2/run_request.json").read_bytes())
    assert v1["generation_profile_version"] == GENERATION_PROFILE_V1
    assert v2 == {
        **v1,
        "generation_profile_version": GENERATION_PROFILE_V2,
        "sampling": {**v1["sampling"], "max_tokens": 5120},
        "engine": {**v1["engine"], "max_model_len": 11920},
    }
    stats = json.loads((tmp_path / "v2/run_stats.json").read_bytes())
    assert stats["completion_tokens"] == 1025 * 8 * len(inputs.questions)
    calls = len(fake_vllm.calls)
    cli.main(v2_args)
    with pytest.raises(ValueError, match="run_request.json differs"):
        cli.main(args)
    assert len(fake_vllm.calls) == calls


def test_same_vllm_requests_and_completion_payload_as_rollout(
    tmp_path: Path,
    inputs: ValInputs,
    fake_vllm: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli.main(_args(tmp_path))
    eval_calls = fake_vllm.calls[:]
    fake_vllm.calls.clear()
    contents = [inputs.prompt(question) for question in inputs.questions]
    prompts = [
        RoundPrompt(
            i,
            question.question_id,
            question.task,
            "type",
            "separate",
            ("cam0",),
            content,
        )
        for i, (question, (content, _)) in enumerate(
            zip(inputs.questions, contents, strict=True)
        )
    ]
    sources = MixedPromptSources(
        inputs.release,
        {inputs.questions[0].question_id: inputs.release.evaluation("val")[0]},
        {},
    )
    monkeypatch.setattr(
        rollout_vllm,
        "_load_prompt_sources",
        lambda **_: ({"db_qa_jsonl_sha256": "c" * 64}, sources, {}),
    )
    monkeypatch.setattr(rollout_vllm, "round_prompts", lambda *_, **__: prompts)
    monkeypatch.setattr(
        rollout_vllm,
        "policy_provenance",
        lambda **_: (tmp_path / "hf", {"init_kind": "base"}, {"adapter_dir": None}),
    )
    monkeypatch.setattr(rollout_vllm, "video_payloads", lambda *_: contents[0][1])
    monkeypatch.setattr(
        rollout_vllm, "load_bundled_video_payloads", lambda *_: contents[0][1]
    )
    monkeypatch.setattr(Release, "media_root", lambda *_, **__: tmp_path)
    rollout_out = tmp_path / "rollout"
    round_seed = candidate_seed(0, inputs.questions[0].question_id)
    rollout_vllm.generate_round_rollouts_vllm(
        cfg=GrpoConfig.load(_CFG),
        prepared_root=tmp_path,
        prepared_sha256="c" * 64,
        a1_data_root=tmp_path,
        a1_manifest_sha256="c" * 64,
        db_qa_jsonl=tmp_path,
        db_qa_bundle_dir=tmp_path,
        db_qa_bundle_sha256="c" * 64,
        cache=tmp_path / "hf",
        output_dir=rollout_out,
        indices=[0, 1, 2],
        round_seed=round_seed,
    )
    rollout_calls = [
        (message, kwargs)
        for messages, kwargs in fake_vllm.calls
        for message in messages
    ]
    assert len(rollout_calls) == len(eval_calls) == 3
    for i, (([message], evaluation), (rollout_message, rollout)) in enumerate(
        zip(eval_calls, rollout_calls, strict=True)
    ):
        assert message == rollout_message
        content = message[0]["content"]
        assert content[0]["type"] == "video_url"
        assert content[-1] == {"type": "text", "text": contents[i][0].question}
        assert evaluation["chat_template_kwargs"] == {"enable_thinking": True}
        if i < 2:
            assert evaluation["tools"] == [CONTACT_TOOL]
            assert evaluation["chat_template"] == "fixed contact template"
        else:
            assert "tools" not in evaluation and "chat_template" not in evaluation
        seed = candidate_seed(0, inputs.questions[i].question_id)
        assert evaluation["sampling_params"]["seed"] == seed
        assert {
            **evaluation,
            "sampling_params": {**evaluation["sampling_params"], "seed": round_seed},
        } == rollout

    eval_row = json.loads(
        (tmp_path / "run/completions.jsonl").read_bytes().splitlines()[0]
    )
    rollout_row = json.loads(
        (rollout_out / "rollouts.jsonl").read_bytes().splitlines()[0]
    )
    assert rollout_row["completions"][0] == {
        "token_ids": [random.Random(round_seed).randrange(2**31), 248046],
        "text": "sample 0",
        "finish_reason": "stop",
        "truncated": False,
    }
    assert {key: eval_row[key] for key in rollout_row["completions"][0]} == rollout_row[
        "completions"
    ][0]
    assert eval_row["prompt_token_ids_sha256"] == _PROMPT_DIGEST
    assert eval_row["prompt_token_count"] == 3


def test_resume_keeps_request_seeds_and_writes_every_sample_once(
    tmp_path: Path, inputs: ValInputs, fake_vllm: SimpleNamespace
) -> None:
    cli.main(_args(tmp_path, "baseline", "pilot"))
    expected = (tmp_path / "baseline/completions.jsonl").read_bytes()
    baseline_lines = expected.splitlines(keepends=True)
    fake_vllm.fail_index = len(fake_vllm.calls) + 1
    args = _args(tmp_path, subset="pilot")
    with pytest.raises(RuntimeError, match="interrupted"):
        cli.main(args)
    output = tmp_path / "run"
    records = output / "completions.jsonl"
    assert records.read_bytes() == b"".join(baseline_lines[:64])
    with records.open("ab") as handle:
        handle.write(b"".join(baseline_lines[64:74]) + b'{"question_id":')

    fake_vllm.fail_index = None
    cli.main(args)
    assert records.read_bytes() == expected
    assert [kwargs["sampling_params"]["seed"] for _, kwargs in fake_vllm.calls] == [
        candidate_seed(0, question.question_id) for question in inputs.questions
    ] * 2
    request = RunRequest.model_validate_json((output / "run_request.json").read_bytes())
    assert request.n_samples == 64
    rows = [CompletionRecord.model_validate_json(line) for line in baseline_lines]
    assert [(r.question_id, r.sample_index, r.group_index) for r in rows] == [
        (question.question_id, sample, sample // 8)
        for question in inputs.questions
        for sample in range(64)
    ]
    stats = json.loads((output / "run_stats.json").read_bytes())
    assert stats["status"] == "completed"
    assert stats["completions"] == 192 and stats["completion_tokens"] == 384
    assert stats["prompt_tokens"] == 9 and stats["truncated"] == 96
    assert len(stats["attempts"]) == 2
    assert stats["attempts"][-1]["peak_vram_mib"] == 1024
    assert stats["attempts"][-1]["kv_cache"] == {
        "num_gpu_blocks": 80,
        "kv_cache_size_tokens": 1280,
        "block_size": 16,
        "gpu_memory_utilization": 0.92,
    }
    calls = len(fake_vllm.calls)
    cli.main(args)
    assert len(fake_vllm.calls) == calls
    with pytest.raises(ValueError, match="run_request.json differs"):
        cli.main([*args, "--seed", "19"])
    snapshot = _model_snapshot(tmp_path / "hf")
    (snapshot / "weights.safetensors").write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="run_request.json differs"):
        cli.main(args)


def test_batched_generation_preserves_mixed_templates_seeds_and_output_order(
    tmp_path: Path, inputs: ValInputs, fake_vllm: SimpleNamespace
) -> None:
    cli.main(_args(tmp_path, "serial", "pilot"))
    serial_calls = fake_vllm.calls[:]
    fake_vllm.calls.clear()
    cli.main(_args(tmp_path, "batched", "pilot", batch_size=4))
    assert fake_vllm.dispatched_batch_sizes == [3]
    assert fake_vllm.calls == serial_calls
    assert "tools" in fake_vllm.calls[1][1] and "tools" not in fake_vllm.calls[2][1]
    assert (tmp_path / "batched/completions.jsonl").read_bytes() == (
        tmp_path / "serial/completions.jsonl"
    ).read_bytes()
    request = json.loads((tmp_path / "batched/run_request.json").read_bytes())
    assert request["question_batch_size"] == 4 and request["samples_per_question"] == 64


def test_resume_discards_rows_written_before_batched_checkpoint(
    tmp_path: Path,
    inputs: ValInputs,
    fake_vllm: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extra = replace(inputs.questions[-1], question_id="last-plain-qa")
    roster = (*inputs.questions, extra)
    monkeypatch.setattr(
        generation, "load_val_inputs", lambda **_: replace(inputs, questions=roster)
    )
    cli.main(_args(tmp_path, "serial", "pilot"))
    expected = (tmp_path / "serial/completions.jsonl").read_bytes()
    fake_vllm.calls.clear()
    interrupted = True

    def save(path: Path, payload: dict[str, Any]) -> None:
        if (
            interrupted
            and path.name == "run_stats.json"
            and payload["completions"] == 256
        ):
            raise OSError("interrupted after writing rows")
        write_json_atomic(path, payload)

    monkeypatch.setattr(generation_run, "write_json_atomic", save)
    args = _args(tmp_path, subset="pilot", batch_size=2)
    with pytest.raises(OSError, match="interrupted after writing rows"):
        cli.main(args)
    raw = tmp_path / "run/completions.jsonl"
    assert raw.read_bytes() == expected
    assert (
        json.loads((tmp_path / "run/run_stats.json").read_bytes())["completions"] == 128
    )
    committed = b"".join(expected.splitlines(keepends=True)[:128])
    raw.write_bytes(committed + b"uncommitted row\n" + b'{"question_id":')

    interrupted = False
    cli.main(args)
    assert raw.read_bytes() == expected
    assert fake_vllm.dispatched_batch_sizes == [2, 2, 2]
    assert [params["sampling_params"]["seed"] for _, params in fake_vllm.calls] == [
        candidate_seed(0, question.question_id) for question in (*roster, *roster[2:])
    ]
    with pytest.raises(ValueError, match="run_request.json differs"):
        cli.main([*args, "--question-batch-size", "1"])


@pytest.mark.parametrize("damage", ["duplicate", "hole", "missing_tail"])
def test_resume_rejects_duplicate_or_missing_records(
    tmp_path: Path, inputs: ValInputs, fake_vllm: SimpleNamespace, damage: str
) -> None:
    args = _args(tmp_path)
    cli.main(args)
    path = tmp_path / "run/completions.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if damage == "duplicate":
        lines.insert(3, lines[2])
    elif damage == "hole":
        del lines[6]
    else:
        lines.pop()
    path.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="[Dd]uplicate|[Mm]issing"):
        cli.main(args)
    assert len(fake_vllm.calls) == len(inputs.questions)


def test_generation_checks_merged_checkpoint_metadata_and_pin(
    tmp_path: Path, inputs: ValInputs, fake_vllm: SimpleNamespace
) -> None:
    snapshot = _model_snapshot(tmp_path / "hf")
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_bytes((snapshot / "config.json").read_bytes())
    weights = merged / "model.safetensors"
    weights.write_bytes(b"the original merged weights")
    args = [*_args(tmp_path, subset="pilot"), "--checkpoint", str(merged)]
    with pytest.raises(ValueError, match="missing base model metadata"):
        cli.main(args)
    pin = directory_files_sha256(merged)
    cli.main([*args, "--expected-model-files-sha256", pin])
    weights.write_bytes(b"changed merged weights")
    with pytest.raises(ValueError, match="model files SHA-256 mismatch"):
        cli.main([*args, "--expected-model-files-sha256", pin])
    other = EVALUATION_MODEL_SPECS["M4"]
    write_json_atomic(
        merged / MERGED_CHECKPOINT_METADATA,
        {
            "schema_version": 1,
            "base_model": other.repo_id,
            "base_revision": other.revision,
        },
    )
    with pytest.raises(ValueError, match="base model or revision differs"):
        cli.main(args)
    assert len(fake_vllm.calls) == len(inputs.questions)


@pytest.mark.parametrize(
    ("generation_profile", "subset"),
    [
        (GENERATION_PROFILE_V1, "pilot"),
        (GENERATION_PROFILE_V2, "pilot"),
        (GENERATION_PROFILE_V1, "quarter"),
    ],
)
def test_entropy_accepts_the_pin_used_to_generate_with_legacy_weights(
    tmp_path: Path,
    inputs: ValInputs,
    fake_vllm: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    generation_profile: str,
    subset: str,
) -> None:
    snapshot = _model_snapshot(tmp_path / "hf")
    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_bytes((snapshot / "config.json").read_bytes())
    weights = merged / "model.safetensors"
    weights.write_bytes(b"the original merged weights")
    checkpoint_args = ["--checkpoint", str(merged)]
    pin_args = ["--expected-model-files-sha256", directory_files_sha256(merged)]
    cli.main(
        [
            *_args(tmp_path, subset=subset),
            "--generation-profile",
            generation_profile,
            *checkpoint_args,
            *pin_args,
        ]
    )

    if subset == "quarter":
        request = json.loads((tmp_path / "run/run_request.json").read_bytes())
        assert len(request["git_commit"]) == 40
        assert request["samples_per_question"] == 64 and request["group_size"] == 8

    def load_fixed_inputs(**kwargs: Any) -> ValInputs:
        assert kwargs["subset"] == subset
        assert kwargs["expected_manifest_sha256"] == inputs.manifest_sha256
        return inputs

    class ReachedModel(Exception):
        pass

    def check_model_source(source: Path, *_args: Any, **_kwargs: Any) -> None:
        assert source == merged
        raise ReachedModel

    monkeypatch.setattr(entropy_run, "load_val_inputs", load_fixed_inputs)
    monkeypatch.setattr(entropy_run, "M2EntropyBackend", check_model_source)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.touch()
    args = [
        "token-entropy",
        "--generation-dir",
        str(tmp_path / "run"),
        "--manifest",
        str(manifest_path),
        "--dataset",
        str(inputs.release.root),
        "--inputs",
        str(tmp_path),
        "--db-qa-jsonl",
        str(tmp_path / "val.jsonl"),
        "--db-qa-bundle",
        str(inputs.bundle_dir),
        "--cache",
        str(tmp_path / "hf"),
        "--output",
        str(tmp_path / "entropy"),
        *checkpoint_args,
    ]
    with pytest.raises(ValueError, match="missing base model metadata"):
        cli.main(args)
    with pytest.raises(ReachedModel):
        cli.main([*args, *pin_args])
    weights.write_bytes(b"different merged weights")
    with pytest.raises(
        ValueError, match="Merged checkpoint model files SHA-256 mismatch"
    ):
        cli.main([*args, *pin_args])
    with pytest.raises(ValueError, match="^Model files SHA-256 mismatch"):
        cli.main(
            [*args, "--expected-model-files-sha256", directory_files_sha256(merged)]
        )
