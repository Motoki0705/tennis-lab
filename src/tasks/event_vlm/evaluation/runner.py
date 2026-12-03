"""Build val-only requests and keep every completion before scoring."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Callable, Sequence
from itertools import islice
from pathlib import Path
from threading import Event, Lock, Thread
from typing import TextIO

from src.tasks.event_vlm.inputs import InputSettings
from src.tasks.event_vlm.schema import Ratio, Record, Size
from src.tasks.event_vlm.sft.chat import WEB_SETTINGS, Example, Sport, prepare_chat
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.teacher.planning import PILOT_SHARED
from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS

from .inference import Backend, Prompt
from .scoring import Engine, GenerationSettings, RawPrediction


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


def evaluate(
    release: Release,
    rows: Sequence[Example],
    backend: Backend,
    output: TextIO,
    *,
    dataset_sha256: str,
    model: str,
    engine: Engine,
    checkpoint: Path | None,
    inputs: EvaluationInputs,
    generation: GenerationSettings,
    batch_size: int,
    peak_memory: Callable[[], int | None],
) -> list[RawPrediction]:
    if any(row.candidate.split != "val" for row in rows):
        raise ValueError("This evaluation only accepts val candidates")
    remaining = iter(rows)
    saved = []
    while batch := list(islice(remaining, batch_size)):
        prompts = [
            Prompt(
                prepare_chat(
                    row,
                    "a1",
                    for_training=False,
                    show_upstream_kind=inputs.show_upstream_kind,
                    settings=inputs.for_sport(row.sport),
                ),
                release.media_root(row, for_training=False),
            )
            for row in batch
        ]
        result = backend.generate(prompts)
        peak = peak_memory()
        if len(result.completions) != len(batch):
            raise ValueError("The backend must return one completion per candidate")
        for row, prompt, completion in zip(
            batch, prompts, result.completions, strict=True
        ):
            raw = RawPrediction(
                dataset_sha256=dataset_sha256,
                candidate_id=row.candidate.candidate_id,
                source=row.candidate.source,
                reference=row.label,
                label_disputed=row.label_disputed,
                model=model,
                revision=MODEL_SPECS[model].revision,
                checkpoint=checkpoint.name if checkpoint is not None else None,
                engine=engine,
                input=prompt.chat.plan.settings,
                input_sha256=prompt.chat.plan.sha256,
                question_sha256=hashlib.sha256(
                    prompt.chat.question.encode()
                ).hexdigest(),
                show_upstream_kind=inputs.show_upstream_kind,
                generation=generation,
                text=completion.text,
                thinking_text=completion.thinking_text,
                final_answer=completion.final_answer,
                thinking_tokens=completion.thinking_tokens,
                prompt_tokens=completion.prompt_tokens,
                visual_tokens=completion.visual_tokens,
                generated_tokens=completion.generated_tokens,
                finish_reason=completion.finish_reason,
                stop_token_id=completion.stop_token_id,
                batch_size=len(batch),
                prepare_seconds=result.prepare_seconds / len(batch),
                inference_seconds=result.inference_seconds / len(batch),
                peak_vram_mib=peak,
            )
            output.write(raw.model_dump_json() + "\n")
            saved.append(raw)
        output.flush()
    return saved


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
        self._error: Exception | None = None
        self._interval_peak = 0
        self.peak = 0
        self._thread = Thread(target=self._sample_periodically)

    def _sample(self) -> None:
        result = subprocess.run(
            self.command, capture_output=True, text=True, check=True, timeout=5
        )
        memory = int(result.stdout.strip())
        with self._lock:
            self._interval_peak = max(memory, self._interval_peak)
            self.peak = max(memory, self.peak)

    def _sample_periodically(self) -> None:
        try:
            while not self._stop.wait(0.5):
                self._sample()
        except (ValueError, subprocess.SubprocessError, OSError) as exc:
            self._error = exc

    def __enter__(self) -> GpuMemory:
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def batch_peak(self) -> int:
        if self._error is not None:
            raise RuntimeError("GPU memory sampling failed") from self._error
        self._sample()
        with self._lock:
            peak, self._interval_peak = self._interval_peak, 0
        return peak
