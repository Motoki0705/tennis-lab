"""Resolve registered A1 and DB QA data through their evaluation and SFT contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from src.tasks.event_vlm.camera_layout import VideoLayout
from src.tasks.event_vlm.db_qa.schema import AnswerSpec, QaRecord
from src.tasks.event_vlm.db_qa.sft_bridge import build_db_qa_messages
from src.tasks.event_vlm.evaluation.runner import (
    CLARIFICATION,
    EvaluationInputs,
    prepare_eval_prompt,
)
from src.tasks.event_vlm.evaluation.scoring import AnswerFormat, RawPrediction
from src.tasks.event_vlm.evaluation.vllm_video import video_part
from src.tasks.event_vlm.schema import ContactLabel, Nonempty, Record
from src.tasks.event_vlm.sft.adapters import video_payloads
from src.tasks.event_vlm.sft.chat import Example
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.vlm_inputs import VideoFrames

A1_DATASET = "event-vlm-sft-v1"
DB_QA_DATASET = "meiji-db-qa-v2-3696"
Split = Literal["train", "val"]


class SampleRef(Record):
    dataset: Nonempty = A1_DATASET
    split: Split
    sample_id: Nonempty


@dataclass(frozen=True)
class PreparedSample:
    messages: list[dict[str, Any]]
    videos: tuple[VideoFrames, ...]
    reference: ContactLabel | AnswerSpec
    input_sha256: str
    question_sha256: str
    origin: str
    layout: VideoLayout
    camera_ids: tuple[str, ...]

    def video_messages(self) -> list[dict[str, Any]]:
        videos = iter(self.videos)
        return [
            {
                **message,
                "content": [
                    video_part(next(videos)) if part["type"] == "video" else part
                    for part in message["content"]
                ],
            }
            for message in self.messages
        ]


@dataclass(frozen=True)
class A1Release:
    root: Path
    inputs: Path
    sha256: str
    splits: tuple[Split, ...] = ("train", "val")

    @cached_property
    def release(self) -> Release:
        return Release.load(self.root, self.inputs, self.sha256)

    @cached_property
    def val(self) -> dict[str, Example]:
        return self._index(self.release.evaluation("val"))

    @cached_property
    def train(self) -> dict[str, Example]:
        return self._index(self.release.training("a1"))

    def records(self, split: Split) -> dict[str, Example]:
        if split not in self.splits:
            raise ValueError(f"Unsupported A1 split: {split}")
        return self.val if split == "val" else self.train

    @staticmethod
    def _index(rows: list[Example]) -> dict[str, Example]:
        index = {row.candidate.candidate_id: row for row in rows}
        if len(index) != len(rows):
            raise ValueError("Repeated candidate ID in A1 partition")
        return index

    def matches_replay(self, digest: str) -> bool:
        # The evaluator packs a val-only projection of the same release.
        manifest = self.release.manifest
        val_projection = {
            key: manifest[key] for key in ("schema_version", "version", "inputs")
        }
        val_projection.update(
            partitions={"val": manifest["partitions"]["val"]},
            source_manifest_sha256=self.sha256,
        )
        payload = json.dumps(val_projection, ensure_ascii=False, sort_keys=True) + "\n"
        return digest in (self.sha256, hashlib.sha256(payload.encode()).hexdigest())


@dataclass(frozen=True)
class DbQaMedia:
    source: Literal["fixed-jpeg", "raw-mp4"]
    decode: Callable[[QaRecord], tuple[VideoFrames, ...]]
    bundle_sha256: str | None = None


class DatasetUnavailableError(ValueError):
    pass


@dataclass(frozen=True)
class DbQaRelease:
    records_for: Callable[[Split], dict[str, QaRecord]]
    media_for: Callable[[Split], DbQaMedia]
    load_val_sha256: Callable[[], str]

    @cached_property
    def val_sha256(self) -> str:
        return self.load_val_sha256()

    @cached_property
    def val(self) -> dict[str, QaRecord]:
        return self.records_for("val")

    @cached_property
    def train(self) -> dict[str, QaRecord]:
        return self.records_for("train")

    def records(self, split: Split) -> dict[str, QaRecord]:
        self.media_for(split)
        try:
            return self.val if split == "val" else self.train
        except FileNotFoundError as exc:
            raise DatasetUnavailableError(
                f"DB QA data for {split} is unavailable: {exc}"
            ) from exc

    def decode(self, record: QaRecord) -> tuple[VideoFrames, ...]:
        return self.media_for(record.split).decode(record)


def _question_hash(messages: list[dict[str, Any]]) -> str:
    (question,) = (
        part["text"]
        for message in messages
        for part in message["content"]
        if part["type"] == "text"
    )
    return hashlib.sha256(question.encode()).hexdigest()


class Samples:
    def __init__(self, datasets: Mapping[str, A1Release | DbQaRelease]):
        self.datasets = datasets

    def get(
        self, ref: SampleRef
    ) -> tuple[A1Release, Example] | tuple[DbQaRelease, QaRecord]:
        dataset = self.datasets[ref.dataset]
        if isinstance(dataset, A1Release):
            return dataset, dataset.records(ref.split)[ref.sample_id]
        return dataset, dataset.records(ref.split)[ref.sample_id]

    def prepare(
        self,
        ref: SampleRef,
        *,
        answer_format: AnswerFormat,
        show_upstream_kind: bool,
        replay: RawPrediction | None = None,
    ) -> PreparedSample:
        dataset, row = self.get(ref)
        if isinstance(dataset, A1Release):
            assert isinstance(row, Example)
            inputs = EvaluationInputs(show_upstream_kind=show_upstream_kind)
            settings = inputs.for_sport(row.sport)
            if replay is not None:
                if ref.split != "val" or not dataset.matches_replay(
                    replay.dataset_sha256
                ):
                    raise ValueError("Replay belongs to a different validation dataset")
                settings = replay.input
                inputs = EvaluationInputs(
                    fps=settings.sample_fps,
                    before_s=settings.before_s,
                    after_s=settings.after_s,
                    size=settings.size,
                    tennis_views=settings.camera_ids,
                    soft_tennis_views=settings.camera_ids,
                    show_upstream_kind=show_upstream_kind,
                )
            prompt = prepare_eval_prompt(dataset.release, row, inputs, answer_format)
            chat = prompt.chat
            messages = chat.messages()
            prepared = PreparedSample(
                messages,
                (),
                row.label,
                chat.plan.sha256,
                _question_hash(messages),
                row.candidate.source,
                chat.layout,
                chat.plan.settings.camera_ids,
            )
            if replay is not None and (
                prepared.input_sha256 != replay.input_sha256
                or prepared.question_sha256 != replay.question_sha256
                or prepared.reference != replay.reference
                or prepared.origin != replay.source
            ):
                raise ValueError(f"Replay input differs for {ref.sample_id}")
            return replace(prepared, videos=video_payloads(chat, prompt.media_root))
        assert not isinstance(row, Example)
        if replay is not None or show_upstream_kind:
            raise ValueError("DB QA has no upstream-kind option or saved A1 replay")
        messages = build_db_qa_messages(row)
        if row.answer.answer_type != "contact_a1" and answer_format != "free":
            raise ValueError("Typed DB QA requires the free answer format")
        if answer_format == "clarified":
            messages[0]["content"][-1]["text"] += f" {CLARIFICATION}"
        return PreparedSample(
            messages,
            dataset.decode(row),
            row.answer,
            hashlib.sha256(row.window.model_dump_json().encode()).hexdigest(),
            _question_hash(messages),
            row.question_type,
            row.window.layout,
            row.window.camera_ids,
        )
