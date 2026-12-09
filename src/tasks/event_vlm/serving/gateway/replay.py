"""Expose hash-verified validation runs as read-only inference models."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from src.tasks.event_vlm.evaluation.scoring import RawPrediction
from src.tasks.event_vlm.schema import Sha256

from .samples import A1_DATASET, SampleRef

SHA = TypeAdapter(Sha256)
M4_NODE = "run-i3506-m4-nonthinking-tool-val848"
M5_NODE = "run-i3478-m5-thinking-tool-val848"
BASE_NODE = "run-i3585-m2-a0-nonthinking-tool-val848"
A1_NODE = "run-i3585-m2-a1-nonthinking-tool-val848"


def evaluation_node(knowledge_root: Path, node_id: str) -> Any:
    # The model registry supplies the common provenance reader.
    try:
        provenance = import_module("src.utils.provenance")
    except ModuleNotFoundError as exc:
        if exc.name != "src.utils.provenance":
            raise
        raise RuntimeError(
            "Replay requires the serving provenance reader from #4068"
        ) from exc
    return provenance.load_node(knowledge_root, "event_vlm", node_id)


def pinned_rows(raw: Path, sha256: str) -> list[RawPrediction]:
    expected = SHA.validate_python(sha256)
    with raw.open("rb") as stream:
        measured = hashlib.file_digest(stream, "sha256").hexdigest()
        if measured != expected:
            raise ValueError(
                f"raw.jsonl SHA-256 mismatch at {raw}: {measured} != {expected}"
            )
        stream.seek(0)
        return [RawPrediction.model_validate_json(line) for line in stream]


@dataclass(frozen=True)
class Replay:
    run_id: str
    summary: str
    rows: dict[str, RawPrediction]

    @classmethod
    def load(cls, raw: Path, knowledge_root: Path, node_id: str) -> Replay:
        node = evaluation_node(knowledge_root, node_id)
        rows = pinned_rows(raw, node.artifacts["sha256"]["raw.jsonl"])
        expected = node.config["model_files_sha256"]
        if (
            node.config["split"] != "val"
            or not rows
            or any(row.model_files_sha256 != expected for row in rows)
        ):
            raise ValueError(f"Replay model weights or split disagree with {node_id}")
        index = {row.candidate_id: row for row in rows}
        if len(index) != len(rows):
            raise ValueError(f"Repeated candidate IDs in {raw}")
        return cls(node.node_id, node.title, index)

    def get(self, ref: SampleRef) -> RawPrediction:
        if ref.split != "val" or ref.dataset != A1_DATASET:
            raise ValueError("The saved run only contains event-vlm-sft-v1 val")
        return self.rows[ref.sample_id]
