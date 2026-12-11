"""Read the fixed val partition and select the pre-registered question lists."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.tasks.event_vlm.camera_layout import video_item_count
from src.tasks.event_vlm.db_qa.bundle import decode_bundle_entry
from src.tasks.event_vlm.db_qa.eval_vllm import load_val_records
from src.tasks.event_vlm.db_qa.schema import QaRecord
from src.tasks.event_vlm.sft.adapters import video_payloads
from src.tasks.event_vlm.sft.chat import Chat, Example
from src.tasks.event_vlm.sft.release import Release
from src.tasks.event_vlm.sft.training.mixed import prepare_mixed_a1_chat
from src.tasks.event_vlm.vlm_inputs import VideoFrames
from src.utils.inference_benchmark_inputs import read_pinned_json

from .profile import A1_CAMERA_SEED, A1_MAX_CAMERAS, A1_MIN_CAMERAS
from .records import Task, question_ids_sha256

MANIFEST_PATH = Path(__file__).with_name("val_manifest.json")
MANIFEST_VERSION = "event_vlm.rl_readiness.val.v1"
Subset = Literal["full", "pilot", "smoke"]


def json_digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _roster_digest(ids: dict[Task, list[str]]) -> str:
    digest: str = question_ids_sha256(
        (task, qid) for task, keys in ids.items() for qid in keys
    )
    return digest


@dataclass(frozen=True)
class Question:
    question_id: str
    task: Task
    row: Example | QaRecord


@dataclass(frozen=True)
class ValInputs:
    questions: tuple[Question, ...]
    manifest_sha256: str
    question_ids_sha256: str
    release: Release
    bundle_dir: Path
    bundle_entries: dict[str, dict[str, Any]]

    def prompt(
        self, question: Question
    ) -> tuple[Chat | QaRecord, tuple[VideoFrames, ...]]:
        row = question.row
        if isinstance(row, Example):
            chat = prepare_mixed_a1_chat(
                row,
                camera_seed=A1_CAMERA_SEED,
                min_cameras=A1_MIN_CAMERAS,
                max_cameras=A1_MAX_CAMERAS,
                for_training=False,
            )
            return chat, video_payloads(
                chat, self.release.media_root(row, for_training=False)
            )
        return row, decode_bundle_entry(
            row, self.bundle_dir, self.bundle_entries[row.variant_id], legacy_v1=True
        )


def _val_bundle_entries(
    bundle: Path, expected_sha256: str, records: Sequence[QaRecord]
) -> dict[str, dict[str, Any]]:
    # The published val bundle predates the v2 record contract. Both the QA
    # records and manifest are pinned by val_manifest.json.
    manifest = read_pinned_json(bundle / "manifest.json", expected_sha256)
    entries: dict[str, dict[str, Any]] = manifest["entries"]
    if (
        manifest["schema_version"] != "event_vlm.db_qa_media_bundle.v1"
        or manifest["allowed_splits"] != ["val"]
        or manifest["unique_variants"] != len(records)
        or len(entries) != len(records)
        or entries.keys() != {record.variant_id for record in records}
    ):
        raise ValueError("Fixed DB QA val bundle differs from the pinned record set")
    for record in records:
        entry = entries[record.variant_id]
        window = record.window
        if (
            entry["split"] != record.split
            or entry["layout"] != window.layout
            or entry["num_videos"]
            != video_item_count(len(window.camera_ids), window.layout)
            or entry["num_frames"] != len(window.sample_frames)
            or entry["composed_size"] != list(window.composed_size)
        ):
            raise ValueError(
                f"Fixed DB QA bundle video metadata differs: {record.variant_id}"
            )
    return entries


def _select_question_ids(
    manifest: dict[str, Any],
    a1_by_id: dict[str, Example],
    qa_by_id: dict[str, QaRecord],
    subset: Subset,
) -> dict[Task, list[str]]:
    all_ids: dict[Task, list[str]] = {"a1": sorted(a1_by_id), "db_qa": sorted(qa_by_id)}
    if {task: len(ids) for task, ids in all_ids.items()} != manifest["question_counts"]:
        raise ValueError("Question counts differ from the fixed val manifest")

    for name in ("pilot", "smoke"):
        ids = manifest[name]["question_ids"]
        if (
            ids.keys() != all_ids.keys()
            or any(
                ids[task] != sorted(set(ids[task]))
                or not set(ids[task]) <= set(all_ids[task])
                for task in all_ids
            )
            or _roster_digest(ids) != manifest[name]["question_ids_sha256"]
        ):
            raise ValueError(f"Invalid fixed {name} question IDs or SHA-256")

    pilot = manifest["pilot"]["question_ids"]
    smoke = manifest["smoke"]["question_ids"]
    qa_types = Counter(qa_by_id[qid].question_type for qid in pilot["db_qa"])
    if (
        len(pilot["a1"]) != 64
        or qa_types
        != dict.fromkeys({row.question_type for row in qa_by_id.values()}, 4)
        or len(pilot["db_qa"]) != 48
        or any(
            len(smoke[task]) != 2 or not set(smoke[task]) <= set(pilot[task])
            for task in all_ids
        )
    ):
        raise ValueError("Fixed pilot or smoke has the wrong question composition")

    selected: dict[Task, list[str]] = (
        all_ids if subset == "full" else manifest[subset]["question_ids"]
    )
    return selected


def load_val_inputs(
    *,
    dataset: Path,
    inputs_root: Path,
    db_qa_jsonl: Path,
    db_qa_bundle: Path,
    subset: Subset,
    split: str = "val",
) -> ValInputs:
    if split != "val":
        raise ValueError("RL readiness generation only accepts split='val'")
    if subset not in ("full", "pilot", "smoke"):
        raise ValueError(f"Unknown fixed val subset: {subset}")

    raw = MANIFEST_PATH.read_bytes()
    manifest = json.loads(raw)
    if manifest["schema_version"] != MANIFEST_VERSION or manifest["split"] != split:
        raise ValueError("Unsupported RL readiness val manifest")

    release = Release.load(dataset, inputs_root, manifest["a1_manifest_sha256"])
    a1 = release.evaluation("val")
    qa = load_val_records(db_qa_jsonl, expected_sha256=manifest["db_qa_jsonl_sha256"])
    a1_by_id = {row.candidate.candidate_id: row for row in a1}
    qa_by_id = {row.question_id: row for row in qa}
    if len(a1_by_id) != len(a1) or len(qa_by_id) != len(qa):
        raise ValueError("Duplicate question IDs in fixed val inputs")
    ids = _select_question_ids(manifest, a1_by_id, qa_by_id, subset)
    bundle_entries = _val_bundle_entries(
        db_qa_bundle, manifest["db_qa_bundle_sha256"], qa
    )
    questions = (
        *(Question(qid, "a1", a1_by_id[qid]) for qid in ids["a1"]),
        *(Question(qid, "db_qa", qa_by_id[qid]) for qid in ids["db_qa"]),
    )
    return ValInputs(
        questions,
        hashlib.sha256(raw).hexdigest(),
        _roster_digest(ids),
        release,
        db_qa_bundle,
        bundle_entries,
    )
