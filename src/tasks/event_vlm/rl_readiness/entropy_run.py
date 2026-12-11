"""Read saved completions and run resumable M2 teacher forcing on val."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import Any, BinaryIO

import torch
from torch import Tensor

from src.tasks.event_vlm.contact_tool import THINK_END
from src.tasks.event_vlm.evaluation.model_files import (
    model_snapshot,
    resolve_model_identity,
)
from src.tasks.event_vlm.rl.provenance import round_lock
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.utils.io import write_json_atomic

from .entropy import (
    DIRECT_ATOL_NATS,
    completion_entropies,
    summarize_completion,
    verify_prompt_tokens,
)
from .entropy_inputs import encode_prompt
from .manifest import load_val_inputs
from .records import (
    GENERATION_PROFILE_V1,
    CompletionRecord,
    EntropyRunRequest,
    QuestionKey,
    RunRequest,
    TokenEntropyRecord,
)

ENTROPY_VERSION = "event_vlm.rl_readiness.m2_vocab_entropy.v1"
ScorePrompt = Callable[
    [Sequence[CompletionRecord]], tuple[list[TokenEntropyRecord], float | None]
]


def read_completions(
    path: Path, *, n_samples: int
) -> tuple[dict[QuestionKey, list[CompletionRecord]], str]:
    groups: dict[QuestionKey, list[CompletionRecord]] = {}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                raise ValueError("Completions contain an unfinished line")
            digest.update(line)
            row = CompletionRecord.model_validate_json(line)
            if row.split != "val":
                raise ValueError("Entropy only accepts val completions")
            groups.setdefault((row.task, row.question_id), []).append(row)
    if not groups:
        raise ValueError("No completions to score")
    for key, rows in groups.items():
        rows.sort(key=lambda row: row.sample_index)
        if [row.sample_index for row in rows] != list(range(n_samples)):
            raise ValueError(f"Missing or duplicate completions for {key}")
        if (
            len({(row.prompt_token_ids_sha256, row.prompt_token_count) for row in rows})
            != 1
        ):
            raise ValueError(f"Conflicting prompt tokens for {key}")
    return groups, digest.hexdigest()


def _validate_record(entropy: TokenEntropyRecord, completion: CompletionRecord) -> None:
    if (
        entropy.key != completion.key
        or entropy.total.token_count != len(completion.token_ids)
        or entropy.reasoning.token_count + entropy.answer.token_count
        != entropy.total.token_count
    ):
        raise ValueError(f"Entropy record does not match completion {completion.key}")


def _saved_count(
    handle: BinaryIO, expected: Sequence[CompletionRecord], *, repair: bool
) -> int:
    count = offset = 0
    for line in handle:
        if not line.endswith(b"\n"):
            if not repair:
                raise ValueError("Completed entropy contains an unfinished line")
            handle.truncate(offset)
            break
        if count == len(expected):
            raise ValueError("Unexpected extra entropy record")
        _validate_record(TokenEntropyRecord.model_validate_json(line), expected[count])
        count += 1
        offset += len(line)
    return count


def save_entropy(
    *,
    output: Path,
    groups: dict[QuestionKey, list[CompletionRecord]],
    request: EntropyRunRequest,
    runtime_identity: dict[str, Any],
    score_prompt: ScorePrompt,
    measurements: Callable[[], dict[str, Any]],
    resume: bool,
) -> dict[str, Any]:
    started = monotonic()
    output.mkdir(parents=True, exist_ok=resume)
    request_path = output / "entropy_request.json"
    runtime_path = output / "entropy_runtime.json"
    stats_path = output / "entropy_metrics.json"
    results = output / "entropy.jsonl"
    with round_lock(output / ".entropy.lock"):
        if request_path.exists():
            if (
                EntropyRunRequest.model_validate_json(request_path.read_bytes())
                != request
            ):
                raise ValueError("Entropy request differs from the saved run")
        elif results.exists():
            raise ValueError("Existing entropy records require entropy_request.json")
        else:
            write_json_atomic(request_path, request.model_dump(mode="json"))
        if runtime_path.exists():
            if json.loads(runtime_path.read_bytes()) != runtime_identity:
                raise ValueError("Entropy execution settings differ from the saved run")
        elif results.exists():
            raise ValueError("Existing entropy records require entropy_runtime.json")
        else:
            write_json_atomic(runtime_path, runtime_identity)

        expected = [row for rows in groups.values() for row in rows]
        previous = json.loads(stats_path.read_bytes()) if stats_path.exists() else {}
        completed_run = previous.get("status") == "completed"
        with results.open("a+b") as handle:
            handle.seek(0)
            saved = _saved_count(handle, expected, repair=not completed_run)
            if previous.get("completed_completions", 0) > saved:
                raise ValueError(
                    "Missing entropy records previously committed to the run"
                )
            if completed_run:
                handle.seek(0)
                if (
                    saved != len(expected)
                    or previous.get("entropy_sha256")
                    != hashlib.file_digest(handle, "sha256").hexdigest()
                ):
                    raise ValueError("Entropy records differ from the completed run")
                return previous

            offset = count = saved
            max_error = None
            try:
                for rows in groups.values():
                    completed = min(offset, len(rows))
                    offset -= completed
                    pending = rows[completed:]
                    if not pending:
                        continue
                    scored, error = score_prompt(pending)
                    for entropy, completion in zip(scored, pending, strict=True):
                        _validate_record(entropy, completion)
                    if error is not None:
                        max_error = max(max_error or 0.0, error)
                    handle.write(
                        "".join(row.model_dump_json() + "\n" for row in scored).encode()
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                    count += len(scored)
            finally:
                attempt = {
                    "wall_seconds": monotonic() - started,
                    "scored_completions": count - saved,
                    "scored_tokens": sum(
                        len(row.token_ids) for row in expected[saved:count]
                    ),
                    "max_direct_error_nats": max_error,
                    **measurements(),
                }
                stats = {
                    "status": "completed" if count == len(expected) else "incomplete",
                    "completed_completions": count,
                    "target_completions": len(expected),
                    "direct_atol_nats": DIRECT_ATOL_NATS
                    if runtime_identity["verify_direct"]
                    else None,
                    "attempts": [*previous.get("attempts", []), attempt],
                }
                if count == len(expected):
                    handle.seek(0)
                    stats["entropy_sha256"] = hashlib.file_digest(
                        handle, "sha256"
                    ).hexdigest()
                write_json_atomic(stats_path, stats)
    return stats


class M2EntropyBackend:
    def __init__(
        self,
        source: Path,
        adapter: ModelAdapter,
        encode: Callable[[CompletionRecord], dict[str, Tensor]],
        *,
        position_chunk_size: int,
        vocab_chunk_size: int,
        direct_questions: set[QuestionKey],
    ) -> None:
        think_end = adapter.inputs.tokenizer.encode(THINK_END, add_special_tokens=False)
        if len(think_end) != 1:
            raise ValueError("Expected a single M2 thinking-end token")
        self.think_end_token_id = think_end[0]
        self.encode = encode
        self.source = source
        self.position_chunk_size = position_chunk_size
        self.vocab_chunk_size = vocab_chunk_size
        self.direct_questions = direct_questions
        self.direct_checks = 0
        self.device = torch.device("cuda:0")
        self.model: Any = None
        self.model_load_seconds: float | None = None

    def _load_model(self) -> None:
        from transformers import AutoModelForImageTextToText

        started = monotonic()
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(self.device)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                self.source, dtype=torch.bfloat16, local_files_only=True
            )
            .eval()
            .to(self.device)
        )
        torch.cuda.synchronize(self.device)
        self.model_load_seconds = monotonic() - started

    def score_prompt(
        self, rows: Sequence[CompletionRecord]
    ) -> tuple[list[TokenEntropyRecord], float | None]:
        row = rows[0]
        prompt = self.encode(row)
        try:
            verify_prompt_tokens(
                prompt, count=row.prompt_token_count, sha256=row.prompt_token_ids_sha256
            )
        except ValueError as error:
            raise ValueError(f"{row.task}/{row.question_id}: {error}") from error
        if self.model is None:
            self._load_model()
        tokens = [r.token_ids for r in rows]
        device_prompt = {name: value.to(self.device) for name, value in prompt.items()}
        verify_direct = (
            row.sample_index == 0
            and (row.task, row.question_id) in self.direct_questions
        )
        entropies = completion_entropies(
            self.model,
            device_prompt,
            tokens,
            position_chunk_size=self.position_chunk_size,
            vocab_chunk_size=self.vocab_chunk_size,
            verify_direct_index=0 if verify_direct else None,
        )
        results = []
        max_error = None
        for row, (values, error_value) in zip(rows, entropies, strict=True):
            total, reasoning, answer = summarize_completion(
                row.token_ids,
                values,
                think_end_token_id=self.think_end_token_id,
                enable_thinking=True,
            )
            results.append(
                TokenEntropyRecord(
                    task=row.task,
                    split=row.split,
                    question_id=row.question_id,
                    sample_index=row.sample_index,
                    total=total,
                    reasoning=reasoning,
                    answer=answer,
                )
            )
            if error_value is not None:
                self.direct_checks += 1
                max_error = max(max_error or 0.0, error_value)
        return results, max_error

    def measurements(self) -> dict[str, Any]:
        if self.model is None:
            return {}
        return {
            "model_load_seconds": self.model_load_seconds,
            "direct_checks": self.direct_checks,
            "gpu": torch.cuda.get_device_name(self.device),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
        }


def evaluate_saved_entropy(
    *,
    generation_dir: Path,
    manifest_path: Path,
    dataset: Path,
    inputs_root: Path,
    db_qa_jsonl: Path,
    db_qa_bundle: Path,
    cache: Path,
    checkpoint: Path | None,
    expected_model_files_sha256: str | None = None,
    output: Path,
    position_chunk_size: int,
    vocab_chunk_size: int,
    verify_direct: bool,
    resume: bool,
) -> dict[str, Any]:
    if min(position_chunk_size, vocab_chunk_size) < 1:
        raise ValueError("Chunk sizes must be positive")
    source_bytes = (generation_dir / "run_request.json").read_bytes()
    generation = RunRequest.model_validate_json(source_bytes)
    if (
        generation.split != "val"
        or generation.generation_profile != GENERATION_PROFILE_V1
    ):
        raise ValueError("Expected the M2 RL readiness v1 generation profile on val")
    extras = generation.model_extra or {}
    if extras.get("enable_thinking", True) is not True:
        raise ValueError("The v1 generation profile requires thinking mode")
    subset = extras.get("subset")
    if (
        subset not in ("full", "pilot", "smoke")
        or generation.question_ids_sha256 is None
    ):
        raise ValueError(
            "Entropy requires the generation subset and question IDs digest"
        )
    groups, digest = read_completions(
        generation_dir / "completions.jsonl", n_samples=generation.n_samples
    )
    val = load_val_inputs(
        dataset=dataset,
        inputs_root=inputs_root,
        db_qa_jsonl=db_qa_jsonl,
        db_qa_bundle=db_qa_bundle,
        subset=subset,
        manifest_path=manifest_path,
        expected_manifest_sha256=generation.manifest_sha256,
    )
    questions = {
        (question.task, question.question_id): question for question in val.questions
    }
    direct_questions: set[QuestionKey] = set()
    if verify_direct:
        smoke = json.loads(manifest_path.read_bytes())["smoke"]["question_ids"]
        direct_questions = {key for key in questions if key[1] in smoke[key[0]]}
    if (
        generation.question_ids_sha256 != val.question_ids_sha256
        or groups.keys() != questions.keys()
    ):
        raise ValueError(
            "Completion question IDs differ from the fixed generation subset"
        )
    source, model_digest = resolve_model_identity(
        model_snapshot(cache, "M2"),
        checkpoint,
        model="M2",
        expected_model_files_sha256=expected_model_files_sha256,
    )
    if model_digest != generation.model_files_sha256:
        raise ValueError(f"Model files SHA-256 mismatch: {model_digest}")
    adapter = ModelAdapter.load("M2", cache, contact_tool=True)

    def encode(row: CompletionRecord) -> dict[str, Tensor]:
        content, videos = val.prompt(questions[row.task, row.question_id])
        return dict(encode_prompt(adapter, content, videos))

    backend = M2EntropyBackend(
        source,
        adapter,
        encode,
        position_chunk_size=position_chunk_size,
        vocab_chunk_size=vocab_chunk_size,
        direct_questions=direct_questions,
    )
    return save_entropy(
        output=output,
        groups=groups,
        resume=resume,
        request=EntropyRunRequest(
            completions_sha256=digest, entropy_version=ENTROPY_VERSION
        ),
        runtime_identity={
            "generation_request_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "position_chunk_size": position_chunk_size,
            "vocab_chunk_size": vocab_chunk_size,
            "verify_direct": verify_direct,
            "dtype": "bfloat16",
            "torch": version("torch"),
            "transformers": version("transformers"),
        },
        score_prompt=backend.score_prompt,
        measurements=backend.measurements,
    )
