"""Read saved completions and run resumable M2 teacher forcing on val."""

from __future__ import annotations

import argparse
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
    model_files_sha256,
    model_snapshot,
    model_source,
)
from src.tasks.event_vlm.rl.provenance import round_lock
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

from .entropy import (
    DIRECT_ATOL_NATS,
    completion_entropies,
    summarize_completion,
    verify_prompt_tokens,
)
from .entropy_inputs import A1Prompts, DbQaPrompts
from .records import (
    GENERATION_PROFILE_V1,
    CompletionRecord,
    EntropyRunRequest,
    QuestionKey,
    RunRequest,
    TokenEntropyRecord,
    question_ids_sha256,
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


def _saved_count(handle: BinaryIO, expected: Sequence[CompletionRecord]) -> int:
    count = offset = 0
    for line in handle:
        if not line.endswith(b"\n"):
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
        with results.open("a+b") as handle:
            handle.seek(0)
            saved = _saved_count(handle, expected)
            if previous.get("completed_completions", 0) > saved:
                raise ValueError(
                    "Missing entropy records previously committed to the run"
                )
            if previous.get("status") == "completed":
                handle.seek(0)
                if (
                    previous.get("entropy_sha256")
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
        verify_direct: bool,
    ) -> None:
        think_end = adapter.inputs.tokenizer.encode(THINK_END, add_special_tokens=False)
        if len(think_end) != 1:
            raise ValueError("Expected a single M2 thinking-end token")
        self.think_end_token_id = think_end[0]
        self.encode = encode
        self.source = source
        self.position_chunk_size = position_chunk_size
        self.vocab_chunk_size = vocab_chunk_size
        self.verify_direct = verify_direct
        self.device = torch.device("cuda:0")
        self.model: Any = None
        self.model_load_seconds: float | None = None

    def _load_model(self) -> None:
        from transformers import AutoModelForImageTextToText

        started = monotonic()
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
        entropies = completion_entropies(
            self.model,
            device_prompt,
            tokens,
            position_chunk_size=self.position_chunk_size,
            vocab_chunk_size=self.vocab_chunk_size,
            verify_direct=self.verify_direct,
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
                max_error = max(max_error or 0.0, error_value)
        return results, max_error

    def measurements(self) -> dict[str, Any]:
        if self.model is None:
            return {}
        return {
            "model_load_seconds": self.model_load_seconds,
            "gpu": torch.cuda.get_device_name(self.device),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "generation-dir",
        "manifest",
        "dataset",
        "inputs",
        "db-qa-jsonl",
        "db-qa-bundle",
        "cache",
        "output-dir",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--position-chunk-size", type=int, default=32)
    parser.add_argument("--vocab-chunk-size", type=int, default=32768)
    parser.add_argument(
        "--verify-direct",
        action="store_true",
        help="Also project each completion without chunking",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.position_chunk_size, args.vocab_chunk_size) < 1:
        parser.error("Chunk sizes must be positive")

    source_bytes = (args.generation_dir / "run_request.json").read_bytes()
    generation = RunRequest.model_validate_json(source_bytes)
    if (
        generation.split != "val"
        or generation.generation_profile != GENERATION_PROFILE_V1
    ):
        raise ValueError("Expected the M2 RL readiness v1 generation profile on val")
    manifest = read_pinned_json(args.manifest, generation.manifest_sha256)
    groups, digest = read_completions(
        args.generation_dir / "completions.jsonl", n_samples=generation.n_samples
    )
    extras = generation.model_extra or {}
    if extras.get("enable_thinking", True) is not True:
        raise ValueError("The v1 generation profile requires thinking mode")
    if (
        generation.question_ids_sha256 is not None
        and question_ids_sha256(groups) != generation.question_ids_sha256
    ):
        raise ValueError("Completion question IDs differ from the generation request")
    model_digest = model_files_sha256(args.cache, "M2", args.checkpoint)
    if model_digest != generation.model_files_sha256:
        raise ValueError(f"Model files SHA-256 mismatch: {model_digest}")
    source = model_source(model_snapshot(args.cache, "M2"), args.checkpoint, model="M2")
    adapter = ModelAdapter.load("M2", args.cache, contact_tool=True)
    a1 = A1Prompts.load(args.dataset, args.inputs, manifest["a1_manifest_sha256"])
    qa = DbQaPrompts.load(
        args.db_qa_jsonl,
        args.db_qa_bundle,
        records_sha256=manifest["db_qa_jsonl_sha256"],
        bundle_sha256=manifest["db_qa_bundle_sha256"],
    )

    def encode(row: CompletionRecord) -> dict[str, Tensor]:
        inputs = a1 if row.task == "a1" else qa
        return inputs.encode(adapter, row.question_id)

    backend = M2EntropyBackend(
        source,
        adapter,
        encode,
        position_chunk_size=args.position_chunk_size,
        vocab_chunk_size=args.vocab_chunk_size,
        verify_direct=args.verify_direct,
    )
    stats = save_entropy(
        output=args.output_dir,
        groups=groups,
        resume=args.resume,
        request=EntropyRunRequest(
            completions_sha256=digest, entropy_version=ENTROPY_VERSION
        ),
        runtime_identity={
            "generation_request_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "position_chunk_size": args.position_chunk_size,
            "vocab_chunk_size": args.vocab_chunk_size,
            "verify_direct": args.verify_direct,
            "dtype": "bfloat16",
            "torch": version("torch"),
            "transformers": version("transformers"),
        },
        score_prompt=backend.score_prompt,
        measurements=backend.measurements,
    )
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
