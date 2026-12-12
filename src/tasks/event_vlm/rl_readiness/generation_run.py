"""Persist and resume raw completions in fixed question and sample order."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.evaluation.inference import candidate_seed
from src.tasks.event_vlm.rl.provenance import round_lock
from src.utils.io import write_json_atomic

from .manifest import Question, json_digest
from .profile import get_generation_profile
from .records import CompletionRecord, RunRequest


class Backend(Protocol):
    def generate(
        self, questions: Sequence[tuple[Question, int]], *, n: int
    ) -> list[list[CompletionRecord]]: ...

    def measurements(self) -> dict[str, Any]: ...


@dataclass
class Progress:
    completions: int = 0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    truncated: int = 0

    def add(self, record: CompletionRecord) -> None:
        self.completions += 1
        self.completion_tokens += len(record.token_ids)
        self.truncated += int(record.truncated)
        if record.sample_index == 0:
            self.prompt_tokens += record.prompt_token_count


def _require_position(
    record: CompletionRecord, question: Question, sample_index: int, max_tokens: int
) -> None:
    if record.key != (question.task, "val", question.question_id, sample_index):
        raise ValueError(
            f"Duplicate, missing or out-of-order completion: expected "
            f"{question.task}/val/{question.question_id} sample {sample_index}, got "
            f"{record.task}/{record.split}/{record.question_id} sample {record.sample_index}"
        )
    if len(record.token_ids) > max_tokens:
        raise ValueError("Completion exceeds the generation budget")


@dataclass
class SavedProgress:
    counts: Progress = field(default_factory=Progress)
    partial_question: list[CompletionRecord] = field(default_factory=list)
    committed_bytes: int = 0
    uncommitted_tail: bool = False


def _read_progress(
    path: Path,
    questions: Sequence[Question],
    n: int,
    *,
    max_tokens: int,
    committed: int | None,
) -> SavedProgress:
    saved = SavedProgress()
    if not path.exists():
        return saved
    with path.open("rb") as handle:
        for line in handle:
            if saved.counts.completions == committed or not line.endswith(b"\n"):
                saved.uncommitted_tail = True
                break
            question_index, sample_index = divmod(saved.counts.completions, n)
            if question_index == len(questions):
                raise ValueError("Unexpected extra completion in the saved run")
            record = CompletionRecord.model_validate_json(line)
            _require_position(
                record, questions[question_index], sample_index, max_tokens
            )
            if saved.partial_question:
                first = saved.partial_question[0]
                if (record.prompt_token_ids_sha256, record.prompt_token_count) != (
                    first.prompt_token_ids_sha256,
                    first.prompt_token_count,
                ):
                    raise ValueError(
                        "Inconsistent prompt tokens within a saved question"
                    )
            saved.partial_question.append(record)
            if sample_index == n - 1:
                saved.partial_question.clear()
            saved.counts.add(record)
            saved.committed_bytes += len(line)
    return saved


def save_generation_run(
    *,
    output: Path,
    questions: Sequence[Question],
    request: RunRequest,
    question_batch_size: int,
    backend: Callable[[], AbstractContextManager[Backend]],
) -> dict[str, Any]:
    n = request.n_samples
    max_tokens = get_generation_profile(request.generation_profile).sampling.max_tokens
    request_payload = request.model_dump(mode="json", by_alias=True)
    request_path = output / "run_request.json"
    completions_path = output / "completions.jsonl"
    stats_path = output / "run_stats.json"
    target = len(questions) * n

    with round_lock(output / ".generation.lock"):
        if request_path.exists():
            previous_request = json.loads(request_path.read_bytes())
            if json_digest(previous_request) != json_digest(request_payload):
                raise ValueError(
                    "Saved run_request.json differs from the requested run"
                )
        elif completions_path.exists() or stats_path.exists():
            raise ValueError("Existing generation files require run_request.json")
        else:
            write_json_atomic(request_path, request_payload)

        previous = json.loads(stats_path.read_bytes()) if stats_path.exists() else {}
        completed = previous.get("status") == "completed"
        checkpoint = previous.get("completions", 0)
        committed = None
        if question_batch_size > 1 and not completed:
            if (
                type(checkpoint) is not int
                or not 0 <= checkpoint <= target
                or (checkpoint != target and checkpoint % (question_batch_size * n))
            ):
                raise ValueError(
                    "Saved generation checkpoint is outside batch boundaries"
                )
            committed = checkpoint
        saved = _read_progress(
            completions_path, questions, n, max_tokens=max_tokens, committed=committed
        )
        counts = saved.counts
        if counts.completions < checkpoint:
            raise ValueError("Missing completions previously committed to the run")
        if completed:
            if (
                counts.completions != target
                or saved.uncommitted_tail
                or sha256_file(completions_path) != previous["completions_sha256"]
            ):
                raise ValueError("Saved completions differ from the completed run")
            return previous

        attempts = previous.get("attempts", [])
        with completions_path.open("ab") as handle:
            if saved.uncommitted_tail:
                # A batch commits when its stats have been replaced after fsync.
                handle.truncate(saved.committed_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            if counts.completions < target:
                with backend() as engine:
                    start = counts.completions // n
                    for offset in range(start, len(questions), question_batch_size):
                        batch = questions[offset : offset + question_batch_size]
                        generated = engine.generate(
                            [
                                (q, candidate_seed(request.seed, q.question_id))
                                for q in batch
                            ],
                            n=n,
                        )
                        new_records = []
                        for question, records in zip(batch, generated, strict=True):
                            if len(records) != n:
                                raise ValueError(
                                    f"Missing completions for {question.question_id}"
                                )
                            for index, record in enumerate(records):
                                _require_position(record, question, index, max_tokens)
                            prefix = saved.partial_question
                            if records[: len(prefix)] != prefix:
                                raise ValueError(
                                    f"Replayed completions differ for {question.question_id}"
                                )
                            new_records.extend(records[len(prefix) :])
                            saved.partial_question = []
                        handle.write(
                            "".join(
                                record.model_dump_json() + "\n"
                                for record in new_records
                            ).encode("utf-8")
                        )
                        handle.flush()
                        os.fsync(handle.fileno())
                        for record in new_records:
                            counts.add(record)
                        write_json_atomic(
                            stats_path,
                            {
                                **asdict(counts),
                                "status": "incomplete",
                                "attempts": [*attempts, engine.measurements()],
                            },
                        )
                    attempts = [*attempts, engine.measurements()]

        stats = {
            **asdict(counts),
            "status": "completed",
            "questions": len(questions),
            "completions_sha256": sha256_file(completions_path),
            "attempts": attempts,
        }
        write_json_atomic(stats_path, stats)
        return stats
