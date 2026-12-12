"""Train-only mixed RL prompt dataset reusing pinned SFT vision/text caches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor
from torch.utils.data import Dataset

from src.tasks.event_vlm.db_qa.schema import QA_RECORD_ADAPTER, QaRecord
from src.tasks.event_vlm.schema import ContactLabel, require_training_split
from src.tasks.event_vlm.sft.chat import Example
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.sft.training.bundle import load_train_release, training_rows
from src.tasks.event_vlm.sft.training.config import training_model_spec
from src.tasks.event_vlm.sft.training.mixed import MixedPreparedInputs
from src.utils.inference_benchmark_inputs import read_pinned_bytes

from .rewards import RewardTarget

NON_THINK_SUFFIX_TEXT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
THINK_SUFFIX_TEXT = "<|im_start|>assistant\n<think>\n"


@dataclass(frozen=True)
class PromptItem:
    """Single prompt with pre-encoded vision tensors and ground-truth reward target."""

    index: int
    example_id: str
    input_ids: Tensor  # [1, L_prompt]
    attention_mask: Tensor  # [1, L_prompt]
    mm_token_type_ids: Tensor  # [1, L_prompt]
    pixel_values_videos: Tensor
    video_grid_thw: Tensor
    target: RewardTarget

    @property
    def prompt_tokens(self) -> int:
        return int(self.input_ids.shape[1])


def convert_non_thinking_prompt_to_thinking(
    input_ids: Tensor,
    attention_mask: Tensor,
    mm_token_type_ids: Tensor,
    *,
    non_think_suffix: tuple[int, ...],
    think_suffix: tuple[int, ...],
    example_id: str,
) -> tuple[Tensor, Tensor, Tensor]:
    """Replace the verified non-thinking assistant suffix with the thinking prefix."""
    suffix_len = len(non_think_suffix)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Expected [1, L] prompt tensors for {example_id}")
    seq_len = int(input_ids.shape[1])
    if seq_len < suffix_len:
        raise ValueError(f"Prompt too short for suffix check: {example_id}")
    actual_suffix = tuple(int(v) for v in input_ids[0, -suffix_len:].tolist())
    if actual_suffix != non_think_suffix:
        raise ValueError(
            f"Unexpected non-thinking prompt suffix for {example_id}: "
            f"got {actual_suffix}, expected {non_think_suffix}"
        )
    if torch.any(mm_token_type_ids[0, -suffix_len:] != 0):
        raise ValueError(
            f"Non-zero mm_token_type_ids inside assistant suffix: {example_id}"
        )

    prefix_len = seq_len - suffix_len
    think_ids = torch.tensor([list(think_suffix)], dtype=input_ids.dtype)
    think_mask = torch.ones((1, len(think_suffix)), dtype=attention_mask.dtype)
    think_mm = torch.zeros((1, len(think_suffix)), dtype=mm_token_type_ids.dtype)

    new_ids = torch.cat([input_ids[:, :prefix_len], think_ids], dim=1)
    new_mask = torch.cat([attention_mask[:, :prefix_len], think_mask], dim=1)
    new_mm = torch.cat([mm_token_type_ids[:, :prefix_len], think_mm], dim=1)
    return new_ids, new_mask, new_mm


@dataclass(frozen=True)
class MixedPromptSources:
    release: Release
    a1_by_id: dict[str, Example]
    db_qa_by_id: dict[str, QaRecord]


def load_mixed_prompt_sources(
    *,
    manifest: dict[str, Any],
    a1_data_root: Path,
    a1_manifest_sha256: str,
    db_qa_jsonl: Path,
) -> MixedPromptSources:
    """Read the train sources pinned by the mixed prepared manifest."""
    expected_a1_sha = manifest.get("a1_train_manifest_sha256")
    if expected_a1_sha != a1_manifest_sha256:
        raise ValueError(
            f"A1 manifest SHA mismatch: prepared expects {expected_a1_sha}, got {a1_manifest_sha256}"
        )

    expected_dbqa_sha = manifest.get("db_qa_jsonl_sha256")
    if not isinstance(expected_dbqa_sha, str):
        raise ValueError("Mixed prepared manifest missing db_qa_jsonl_sha256")
    db_qa_bytes = read_pinned_bytes(db_qa_jsonl, expected_dbqa_sha)

    release = load_train_release(a1_data_root, a1_manifest_sha256)
    a1_rows = training_rows(release)
    a1_by_id: dict[str, Example] = {}
    for row in a1_rows:
        require_training_split(row.candidate.split)
        cid = row.candidate.candidate_id
        if cid in a1_by_id:
            raise ValueError(f"Duplicate A1 candidate_id in train release: {cid}")
        a1_by_id[cid] = row

    db_qa_by_id: dict[str, QaRecord] = {}
    for line_idx, line in enumerate(db_qa_bytes.decode("utf-8").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        row_obj = json.loads(stripped)
        payload = (
            row_obj["record"]
            if isinstance(row_obj, dict) and "record" in row_obj
            else row_obj
        )
        rec: QaRecord = QA_RECORD_ADAPTER.validate_python(payload)
        require_training_split(rec.split)
        eid = f"dbqa:{line_idx:05d}:{rec.variant_id}"
        db_qa_by_id[eid] = rec

    return MixedPromptSources(release, a1_by_id, db_qa_by_id)


def load_mixed_reward_targets(
    *,
    prepared: MixedPreparedInputs,
    a1_data_root: Path,
    a1_manifest_sha256: str,
    db_qa_jsonl: Path,
    sources: MixedPromptSources | None = None,
) -> list[RewardTarget]:
    """Match train-only reward targets to the ordered mixed prepared entries."""
    manifest = prepared.manifest
    if sources is None:
        sources = load_mixed_prompt_sources(
            manifest=manifest,
            a1_data_root=a1_data_root,
            a1_manifest_sha256=a1_manifest_sha256,
            db_qa_jsonl=db_qa_jsonl,
        )
    metadata_list: list[dict[str, Any]] = manifest["metadata"]
    if len(metadata_list) != len(prepared):
        raise ValueError("Mixed prepared metadata count does not match example count")

    targets: list[RewardTarget] = []
    for entry, meta in zip(prepared.entries, metadata_list, strict=True):
        eid = entry.candidate_id
        if meta["example_id"] != eid:
            raise ValueError(
                f"Metadata example_id mismatch: {meta['example_id']} != {eid}"
            )
        source_kind: Literal["web_a1", "meiji_a1_multicam", "db_qa"] = meta[
            "source_kind"
        ]
        qtype = str(meta["question_type"])

        if source_kind in ("web_a1", "meiji_a1_multicam"):
            if eid not in sources.a1_by_id:
                raise KeyError(f"Prepared A1 example not found in train release: {eid}")
            targets.append(
                RewardTarget(
                    example_id=eid,
                    source_kind=source_kind,
                    question_type=qtype,
                    contact_label=sources.a1_by_id[eid].label,
                )
            )
        elif source_kind == "db_qa":
            if eid not in sources.db_qa_by_id:
                raise KeyError(
                    f"Prepared DB QA example not found in train_balanced: {eid}"
                )
            rec = sources.db_qa_by_id[eid]
            if rec.answer.answer_type == "contact_a1":
                label = ContactLabel.model_validate(rec.answer.value)
                targets.append(
                    RewardTarget(
                        example_id=eid,
                        source_kind="db_qa",
                        question_type=rec.question_type,
                        contact_label=label,
                    )
                )
            else:
                targets.append(
                    RewardTarget(
                        example_id=eid,
                        source_kind="db_qa",
                        question_type=rec.question_type,
                        db_qa_answer=rec.answer,
                    )
                )
        else:
            raise ValueError(f"Unsupported mixed source_kind: {source_kind!r}")

    return targets


class MixedRlDataset(Dataset[PromptItem]):
    """Train-only RL prompt dataset reusing pinned mixed SFT vision and text tensors."""

    def __init__(
        self,
        *,
        prepared_root: Path,
        prepared_sha256: str,
        a1_data_root: Path,
        a1_manifest_sha256: str,
        db_qa_jsonl: Path,
        model: str,
        max_length: int,
        max_prompt_tokens: int,
        enable_thinking: bool,
        non_think_suffix: tuple[int, ...],
        think_suffix: tuple[int, ...],
        sources: MixedPromptSources | None = None,
    ) -> None:
        training_model_spec(model)
        self.prepared = MixedPreparedInputs(
            prepared_root,
            prepared_sha256,
            # GRPO applies a new generation budget to the cached prompt only.
            None,
            model=model,
            a1_train_manifest_sha256=a1_manifest_sha256,
        )
        if max_length > self.prepared.context_length:
            raise ValueError(
                f"GRPO max_length={max_length} exceeds the prepared model context "
                f"of {self.prepared.context_length} tokens"
            )
        self.targets = load_mixed_reward_targets(
            prepared=self.prepared,
            a1_data_root=a1_data_root,
            a1_manifest_sha256=a1_manifest_sha256,
            db_qa_jsonl=db_qa_jsonl,
            sources=sources,
        )
        self.max_prompt_tokens = max_prompt_tokens
        self.enable_thinking = enable_thinking
        self.non_think_suffix = non_think_suffix
        self.think_suffix = think_suffix
        self.pad_token_id = self.prepared.pad_token_id

    def __len__(self) -> int:
        return len(self.prepared)

    def __getitem__(self, index: int) -> PromptItem:
        encoded = self.prepared[index]
        target = self.targets[index]
        batch = encoded.batch
        labels = batch["labels"][0]
        supervised_pos = torch.nonzero(labels != -100, as_tuple=False)
        if supervised_pos.numel() == 0:
            raise ValueError(
                f"No supervised boundary found in prepared example {target.example_id}"
            )
        prompt_len = int(supervised_pos[0].item())
        if prompt_len < 1:
            raise ValueError(f"Empty prompt in prepared example {target.example_id}")

        input_ids = batch["input_ids"][:, :prompt_len].contiguous()
        attention_mask = batch["attention_mask"][:, :prompt_len].contiguous()
        mm_token_type_ids = batch["mm_token_type_ids"][:, :prompt_len].contiguous()

        if self.enable_thinking:
            input_ids, attention_mask, mm_token_type_ids = (
                convert_non_thinking_prompt_to_thinking(
                    input_ids,
                    attention_mask,
                    mm_token_type_ids,
                    non_think_suffix=self.non_think_suffix,
                    think_suffix=self.think_suffix,
                    example_id=target.example_id,
                )
            )
        if int(input_ids.shape[1]) > self.max_prompt_tokens:
            raise ValueError(
                f"Prompt {target.example_id} has {input_ids.shape[1]} tokens, "
                f"exceeding max_prompt_tokens={self.max_prompt_tokens}"
            )
        return PromptItem(
            index=index,
            example_id=target.example_id,
            input_ids=input_ids,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
            pixel_values_videos=batch["pixel_values_videos"],
            video_grid_thw=batch["video_grid_thw"],
            target=target,
        )
