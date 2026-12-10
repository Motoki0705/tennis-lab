"""Policy and input provenance shared by GRPO round planning, rollout and training."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.camera_layout import VideoLayout
from src.tasks.event_vlm.db_qa.schema import QaRecord
from src.tasks.event_vlm.evaluation.model_files import directory_files_sha256
from src.tasks.event_vlm.sft.chat import Chat
from src.tasks.event_vlm.sft.training.checkpoint import ADAPTER_CONFIG, ADAPTER_WEIGHTS
from src.tasks.event_vlm.sft.training.mixed import (
    MIXED_CAMERA_SEED,
    MIXED_MAX_CAMERAS,
    MIXED_MIN_CAMERAS,
    prepare_mixed_a1_chat,
)

from .dataset import MixedPromptSources
from .model import resolve_base_model_path

ROUND_PLAN_SCHEMA = "event_vlm.grpo_round_plan.v2"
ROLLOUTS_MANIFEST = "rollouts_manifest.json"


def require_matches(
    actual: Mapping[str, Any], expected: Mapping[str, Any], *, context: str
) -> None:
    for name, value in expected.items():
        if (
            name not in actual
            or type(actual[name]) is not type(value)
            or actual[name] != value
        ):
            raise ValueError(f"{context} {name} mismatch")


def read_round_plan(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    plan = json.loads(raw)
    if (
        not isinstance(plan, dict)
        or plan.get("schema_version") != ROUND_PLAN_SCHEMA
        or plan.get("done") is not False
    ):
        raise ValueError(f"Expected an active {ROUND_PLAN_SCHEMA} plan at {path}")
    return plan, sha256(raw).hexdigest()


def path_identity(path: Path | None) -> str | None:
    return str(path.resolve()) if path is not None else None


def policy_provenance(
    *,
    model: str,
    cache: Path,
    base_checkpoint: Path | None,
    adapter_dir: Path | None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    base_path, init_meta = resolve_base_model_path(
        model=model, cache_dir=cache, base_checkpoint=base_checkpoint
    )
    adapter_sha = None
    if adapter_dir is not None:
        for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS):
            path = adapter_dir / Path(name).name
            if not path.is_file():
                raise FileNotFoundError(f"Missing GRPO adapter file: {path}")
        adapter_sha = directory_files_sha256(adapter_dir, include_hidden=True)
    return (
        base_path,
        init_meta,
        {
            "model": init_meta["base_model"],
            "base_revision": init_meta["base_revision"],
            "base_checkpoint": path_identity(base_checkpoint),
            "base_model_files_sha256": directory_files_sha256(base_path),
            "adapter_dir": path_identity(adapter_dir),
            "adapter_files_sha256": adapter_sha,
        },
    )


def prepared_camera_seed(manifest: Mapping[str, Any]) -> int:
    # Older mixed caches used these fixed sampling settings without recording them.
    seed: int = manifest.get("meiji_camera_seed", MIXED_CAMERA_SEED)
    return seed


@dataclass(frozen=True)
class RoundPrompt:
    index: int
    example_id: str
    source_kind: str
    question_type: str
    layout: VideoLayout
    camera_ids: tuple[str, ...]
    content: Chat | QaRecord

    def provenance(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "example_id": self.example_id,
            "source_kind": self.source_kind,
            "question_type": self.question_type,
            "layout": self.layout,
            "camera_ids": list(self.camera_ids),
        }


def round_prompts(
    manifest: Mapping[str, Any],
    sources: MixedPromptSources,
    indices: Sequence[int],
    *,
    camera_seed: int,
) -> list[RoundPrompt]:
    require_matches(
        {"camera_seed": camera_seed},
        {"camera_seed": prepared_camera_seed(manifest)},
        context="Mixed prepared cache",
    )
    metadata = manifest["metadata"]
    examples = manifest["examples"]
    if len(metadata) != len(examples):
        raise ValueError("Mixed prepared metadata and example counts differ")
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate prompt indices in GRPO round")

    prompts = []
    for index in indices:
        if type(index) is not int or not 0 <= index < len(metadata):
            raise ValueError(f"Invalid prompt index in GRPO round: {index!r}")
        meta = metadata[index]
        example_id = examples[index]["candidate_id"]
        source_kind = meta["source_kind"]
        content: Chat | QaRecord
        if source_kind == "db_qa":
            record = sources.db_qa_by_id[example_id]
            content = record
            cameras, layout = record.window.camera_ids, record.window.layout
            question_type = record.question_type
        elif source_kind in {"web_a1", "meiji_a1_multicam"}:
            row = sources.a1_by_id[example_id]
            source_kind = "web_a1" if row.sport == "tennis" else "meiji_a1_multicam"
            chat = prepare_mixed_a1_chat(
                row,
                camera_seed=camera_seed,
                min_cameras=manifest.get("meiji_min_cameras", MIXED_MIN_CAMERAS),
                max_cameras=manifest.get("meiji_max_cameras", MIXED_MAX_CAMERAS),
            )
            content = chat
            cameras = tuple(view.camera_id for view in chat.plan.views)
            layout, question_type = chat.layout, "contact_classification"
        else:
            raise ValueError(f"Unsupported mixed source_kind: {source_kind!r}")
        expected = {
            "example_id": example_id,
            "source_kind": source_kind,
            "question_type": question_type,
            "camera_count": len(cameras),
            "layout": layout,
        }
        for key in ("cameras", "camera_ids"):
            if key in meta:
                expected[key] = list(cameras)
        require_matches(
            meta, expected, context=f"Mixed prepared metadata for {example_id}"
        )
        prompts.append(
            RoundPrompt(
                index, example_id, source_kind, question_type, layout, cameras, content
            )
        )
    return prompts


@contextmanager
def round_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            flock(handle, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another GRPO process holds {path}") from error
        yield
