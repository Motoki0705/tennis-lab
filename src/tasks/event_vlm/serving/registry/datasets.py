"""Read the published train and val sample lists without decoding media."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from src.utils.inference_benchmark_inputs import read_pinned_bytes, read_pinned_json

from .schema import DatasetEntry, DatasetKind, ServingSplit

if TYPE_CHECKING:
    from src.tasks.event_vlm.db_qa.schema import QaRecord
    from src.tasks.event_vlm.sft.chat import Example

_SERVING_SPLIT: TypeAdapter[ServingSplit] = TypeAdapter(ServingSplit)


@dataclass(frozen=True)
class Sample:
    dataset_id: str
    kind: DatasetKind
    split: ServingSplit
    sample_id: str
    record: Example | QaRecord


def asset_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Asset escapes its configured root: {relative}")
    return path


def _a1_samples(
    entry: DatasetEntry, split: ServingSplit, manifest_path: Path
) -> list[Sample]:
    from src.tasks.event_vlm.sft.release import SCHEMA, read_partition_examples

    manifest = read_pinned_json(manifest_path, entry.manifest.sha256)
    if manifest["schema_version"] != SCHEMA or manifest["version"] != entry.version:
        raise ValueError(f"Unexpected SFT dataset release: {entry.dataset_id}")
    rows = read_partition_examples(
        manifest_path.parent, manifest["partitions"][split], split
    )
    return [
        Sample(entry.dataset_id, entry.kind, split, row.candidate.candidate_id, row)
        for row in rows
    ]


def _db_qa_samples(
    entry: DatasetEntry, split: ServingSplit, manifest_path: Path
) -> list[Sample]:
    from src.tasks.event_vlm.db_qa.schema import QA_RECORD_ADAPTER

    manifest = read_pinned_json(manifest_path, entry.manifest.sha256)
    if (
        manifest["schema_version"]
        not in ("event_vlm.db_qa_manifest.v2", "event_vlm.db_qa_manifest.v3")
        or manifest["test_split_excluded"] is not True
        or "test" in manifest["split_counts"]
    ):
        raise ValueError(f"Unexpected DB QA dataset release: {entry.dataset_id}")
    name = "train_balanced.jsonl" if split == "train" else "val.jsonl"
    rows = read_pinned_bytes(
        asset_path(manifest_path.parent, name), manifest["files_sha256"][name]
    )
    samples = []
    for line in rows.splitlines():
        data = json.loads(line)
        record = QA_RECORD_ADAPTER.validate_python(
            data["record"] if split == "train" else data
        )
        if record.split != split:
            raise ValueError(
                f"QA record {record.variant_id} is outside its {split} split"
            )
        sample_id = record.variant_id
        if split == "train":
            repeat = data["repeat_index"]
            if type(repeat) is not int or repeat < 1:
                raise ValueError(f"Invalid repeat index for {record.variant_id}")
            sample_id = f"{sample_id}/repeat-{repeat}"
        samples.append(Sample(entry.dataset_id, entry.kind, split, sample_id, record))
    return samples


_READERS = {"a1": _a1_samples, "db_qa": _db_qa_samples}


def read_samples(
    entry: DatasetEntry, split: str, data_root: Path
) -> tuple[Sample, ...]:
    if split == "test":
        raise ValueError("The test split is excluded from serving")
    allowed_split = _SERVING_SPLIT.validate_python(split)
    if allowed_split not in entry.splits:
        raise ValueError(f"{entry.dataset_id} does not offer the {split} split")
    manifest_path = asset_path(data_root, entry.manifest.path)
    samples = _READERS[entry.kind](entry, allowed_split, manifest_path)
    if len({sample.sample_id for sample in samples}) != len(samples):
        raise ValueError(f"Duplicate sample ID in {entry.dataset_id}/{split}")
    return tuple(samples)
