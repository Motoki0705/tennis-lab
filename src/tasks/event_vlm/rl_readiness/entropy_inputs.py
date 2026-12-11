"""Rebuild M2 prompts from the same val media and templates as RL generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch import Tensor

from src.tasks.event_vlm.db_qa.bundle import (
    decode_bundle_entry,
    load_pinned_val_bundle_entries,
)
from src.tasks.event_vlm.db_qa.eval_vllm import load_val_records
from src.tasks.event_vlm.db_qa.schema import QaRecord
from src.tasks.event_vlm.db_qa.sft_bridge import build_db_qa_messages
from src.tasks.event_vlm.evaluation.runner import validation_rows
from src.tasks.event_vlm.sft.adapters import ModelAdapter
from src.tasks.event_vlm.sft.chat import Example
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.sft.training.mixed import prepare_mixed_a1_chat
from src.tasks.event_vlm.vlm_inputs import VideoFrames


@dataclass(frozen=True)
class A1Prompts:
    release: Release
    rows: dict[str, Example]

    @classmethod
    def load(cls, dataset: Path, inputs: Path, sha256: str) -> A1Prompts:
        release = Release.load(dataset, inputs, sha256)
        rows = {
            row.candidate.candidate_id: row
            for row in validation_rows(release, "val", None)
        }
        return cls(release, rows)

    def encode(self, adapter: ModelAdapter, question_id: str) -> dict[str, Tensor]:
        row = self.rows[question_id]
        chat = prepare_mixed_a1_chat(
            row,
            camera_seed=3696,
            min_cameras=2,
            max_cameras=4,
            for_training=False,
        )
        encoded = adapter.encode(
            chat,
            self.release.media_root(row, for_training=False),
            contact_tool=True,
            enable_thinking=True,
        )
        return dict(encoded.batch)


@dataclass(frozen=True)
class DbQaPrompts:
    rows: dict[str, QaRecord]
    bundle_dir: Path
    bundle_entries: dict[str, dict[str, Any]]

    @classmethod
    def load(
        cls, jsonl: Path, bundle_dir: Path, *, records_sha256: str, bundle_sha256: str
    ) -> DbQaPrompts:
        rows = load_val_records(jsonl, expected_sha256=records_sha256)
        entries = load_pinned_val_bundle_entries(bundle_dir, bundle_sha256, rows)
        by_id = {row.question_id: row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError("Duplicate question IDs in DB QA val records")
        return cls(by_id, bundle_dir, entries)

    def videos(self, row: QaRecord) -> tuple[VideoFrames, ...]:
        return tuple(
            decode_bundle_entry(
                row,
                self.bundle_dir,
                self.bundle_entries[row.variant_id],
                legacy_v1=True,
            )
        )

    def encode(self, adapter: ModelAdapter, question_id: str) -> dict[str, Tensor]:
        row = self.rows[question_id]
        videos = self.videos(row)
        encode = (
            adapter.inputs.encode_contact_chat
            if row.answer.answer_type == "contact_a1"
            else adapter.inputs.encode_chat
        )
        return dict(
            encode(build_db_qa_messages(row), videos=videos, enable_thinking=True)
        )
