"""Build val-only requests and keep every completion before scoring."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock, Thread
from typing import BinaryIO

from src.tasks.event_vlm.inputs import InputSettings
from src.tasks.event_vlm.schema import Ratio, Record, Size
from src.tasks.event_vlm.sft.chat import WEB_SETTINGS, Example, Sport, prepare_chat
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.teacher.planning import PILOT_SHARED
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS

from .inference import Backend, Prompt, candidate_seed
from .scoring import AnswerFormat, Engine, GenerationSettings, RawPrediction

CLARIFICATION = "Output exactly one JSON object with the keys status, kind, and subtype. Output only the object."


class EvaluationInputs(Record):
    fps: Ratio = WEB_SETTINGS.sample_fps
    before_s: float = WEB_SETTINGS.before_s
    after_s: float = WEB_SETTINGS.after_s
    size: Size | None = WEB_SETTINGS.size
    tennis_views: tuple[str, ...] = WEB_SETTINGS.camera_ids
    soft_tennis_views: tuple[str, ...] = PILOT_SHARED.camera_ids
    show_upstream_kind: bool = False

    def for_sport(self, sport: Sport) -> InputSettings:
        return InputSettings(
            before_s=self.before_s,
            after_s=self.after_s,
            sample_fps=self.fps,
            camera_ids=self.tennis_views
            if sport == "tennis"
            else self.soft_tennis_views,
            size=self.size,
        )


def validation_rows(release: Release, split: str, limit: int | None) -> list[Example]:
    if split != "val":
        raise ValueError("This evaluation only accepts the val split")
    rows: list[Example] = release.evaluation("val")
    if not rows or len({row.candidate.candidate_id for row in rows}) != len(rows):
        raise ValueError("The val partition must have nonempty, unique candidate IDs")
    if limit is None:
        return rows
    if not 1 <= limit <= len(rows):
        raise ValueError("The sample limit must be within the val partition size")
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(row.candidate.candidate_id.encode()).digest(),
    )
    first_by_source: dict[str, Example] = {}
    for row in ranked:
        first_by_source.setdefault(row.candidate.source, row)
    first = list(first_by_source.values())
    seen = {row.candidate.candidate_id for row in first}
    return [*first, *(row for row in ranked if row.candidate.candidate_id not in seen)][
        :limit
    ]


def prepare_eval_prompt(
    release: Release,
    row: Example,
    inputs: EvaluationInputs,
    answer_format: AnswerFormat,
) -> Prompt:
    chat = prepare_chat(
        row,
        "a1",
        for_training=False,
        show_upstream_kind=inputs.show_upstream_kind,
        settings=inputs.for_sport(row.sport),
    )
    if answer_format == "clarified":
        chat = replace(chat, question=f"{chat.question} {CLARIFICATION}")
    return Prompt(chat, release.media_root(row, for_training=False))


def evaluate(
    release: Release,
    rows: Sequence[Example],
    backend: Backend | None,
    output: BinaryIO,
    *,
    dataset_sha256: str,
    model: str,
    model_files_sha256: str,
    engine: Engine,
    checkpoint: Path | None,
    inputs: EvaluationInputs,
    generation: GenerationSettings,
    peak_memory: Callable[[], tuple[int | None, str | None]],
    saved: list[RawPrediction],
    before_generation: Callable[[], None] | None = None,
) -> list[RawPrediction]:
    if any(row.candidate.split != "val" for row in rows):
        raise ValueError("This evaluation only accepts val candidates")
    pending = {row.candidate.candidate_id: (i, row) for i, row in enumerate(rows)}
    checkpoint_name = checkpoint.name if checkpoint is not None else None
    revision = EVALUATION_MODEL_SPECS[model].revision
    for prior in saved:
        original = pending.pop(prior.candidate_id, None)
        seed = (
            candidate_seed(generation.seed, prior.candidate_id)
            if engine == "vllm" and generation.seed is not None
            else None
        )
        if original is None or (
            prior.sample_index,
            prior.dataset_sha256,
            prior.model,
            prior.revision,
            prior.model_files_sha256,
            prior.checkpoint,
            prior.engine,
            prior.generation,
            prior.request_seed,
            prior.source,
            prior.input,
            prior.show_upstream_kind,
            prior.reference,
            prior.label_disputed,
        ) != (
            original[0],
            dataset_sha256,
            model,
            revision,
            model_files_sha256,
            checkpoint_name,
            engine,
            generation,
            seed,
            original[1].candidate.source,
            inputs.for_sport(original[1].sport),
            inputs.show_upstream_kind,
            original[1].label,
            original[1].label_disputed,
        ):
            raise ValueError(f"Saved prediction is incompatible: {prior.candidate_id}")
    if not pending:
        return saved
    if backend is None:
        raise ValueError("The remaining candidates require an inference backend")
    if before_generation is not None:
        before_generation()
    prompts = (
        prepare_eval_prompt(release, row, inputs, generation.answer_format)
        for _, row in tuple(pending.values())
    )
    for result in backend.generate(prompts):
        prompt, completion = result.prompt, result.completion
        entry = pending.pop(prompt.candidate_id, None)
        if entry is None:
            raise ValueError(
                f"Unexpected or repeated completion: {prompt.candidate_id}"
            )
        sample_index, row = entry
        peak, peak_unavailable = peak_memory()
        raw = RawPrediction(
            dataset_sha256=dataset_sha256,
            candidate_id=prompt.candidate_id,
            sample_index=sample_index,
            source=row.candidate.source,
            reference=row.label,
            label_disputed=row.label_disputed,
            model=model,
            revision=revision,
            model_files_sha256=model_files_sha256,
            checkpoint=checkpoint_name,
            engine=engine,
            input=prompt.chat.plan.settings,
            input_sha256=prompt.chat.plan.sha256,
            question_sha256=hashlib.sha256(prompt.chat.question.encode()).hexdigest(),
            show_upstream_kind=inputs.show_upstream_kind,
            generation=generation,
            request_seed=result.request_seed,
            text=completion.text,
            thinking_text=completion.thinking_text,
            final_answer=completion.final_answer,
            thinking_tokens=completion.thinking_tokens,
            thinking_end_token_id=completion.thinking_end_token_id,
            prompt_tokens=completion.prompt_tokens,
            visual_tokens=completion.visual_tokens,
            generated_tokens=completion.generated_tokens,
            finish_reason=completion.finish_reason,
            stop_token_id=completion.stop_token_id,
            tool_parser_mismatch=completion.tool_parser_mismatch,
            batch_size=result.batch_size,
            prepare_seconds=result.prepare_seconds,
            prepare_work_seconds=result.prepare_work_seconds,
            inference_seconds=result.inference_seconds,
            peak_vram_mib=peak,
            peak_vram_unavailable_reason=peak_unavailable,
        )
        output.write((raw.model_dump_json() + "\n").encode())
        output.flush()
        saved.append(raw)
    if pending:
        raise ValueError(f"The backend omitted {len(pending)} candidates")
    return saved


def read_completed_predictions(output: BinaryIO) -> tuple[list[RawPrediction], int]:
    """Read complete JSONL records and return the offset before any torn write."""
    output.seek(0)
    saved = []
    end = 0
    for line in output:
        if not line.endswith(b"\n"):
            break
        saved.append(RawPrediction.model_validate_json(line))
        end += len(line)
    return saved, end


class GpuMemory:
    """Sample device memory across both in-process and subprocess inference."""

    def __init__(self) -> None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.command = [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]
        if visible:
            if "," in visible:
                raise ValueError("Evaluation requires a single visible GPU")
            self.command.append(f"--id={visible}")
        self._stop = Event()
        self._lock = Lock()
        self._unavailable: str | None = None
        self._peak: int | None = None
        self.sample_timeouts = 0
        self._thread = Thread(target=self._sample_periodically)

    def _sample(self, *, timeout: int = 5) -> None:
        result = subprocess.run(
            self.command, capture_output=True, text=True, check=True, timeout=timeout
        )
        memory = int(result.stdout.strip())
        with self._lock:
            self._peak = max(memory, self._peak or 0)

    def _sample_with_retry(self) -> None:
        try:
            self._sample()
        except (ValueError, subprocess.SubprocessError, OSError) as error:
            self.sample_timeouts += isinstance(error, subprocess.TimeoutExpired)
            try:
                self._sample(timeout=15)
            except (ValueError, subprocess.SubprocessError, OSError) as retry_error:
                self.sample_timeouts += isinstance(
                    retry_error, subprocess.TimeoutExpired
                )
                with self._lock:
                    self._unavailable = f"nvidia-smi failed after retry: {retry_error}"
                self._stop.set()

    def _sample_periodically(self) -> None:
        while not self._stop.wait(0.5):
            self._sample_with_retry()

    def __enter__(self) -> GpuMemory:
        self._sample_with_retry()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def observed_peak(self) -> tuple[int | None, str | None]:
        with self._lock:
            return (
                (self._peak, None)
                if self._unavailable is None
                else (None, self._unavailable)
            )
