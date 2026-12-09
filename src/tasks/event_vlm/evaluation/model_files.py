"""Resolve and identify the model files used by an evaluation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path

from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file
from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS


def model_snapshot(cache: Path, model: str) -> Path:
    spec = EVALUATION_MODEL_SPECS[model]
    repo_id: str = spec.repo_id
    revision: str = spec.revision
    path = cache / ("models--" + repo_id.replace("/", "--")) / "snapshots" / revision
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Missing local {model} snapshot at {revision}")
    return path


MERGED_CHECKPOINT_METADATA = "merged_checkpoint.json"


def _expected_base_identity(snapshot: Path, model: str | None) -> tuple[str, str]:
    if model is not None:
        spec = EVALUATION_MODEL_SPECS[model]
        return spec.repo_id, spec.revision
    repo_dir = snapshot.parents[1].name
    if snapshot.parent.name != "snapshots" or not repo_dir.startswith("models--"):
        raise ValueError(
            f"Cannot infer base model identity from snapshot path: {snapshot}"
        )
    repo_id = repo_dir.removeprefix("models--").replace("--", "/")
    return repo_id, snapshot.name


def model_source(
    snapshot: Path, checkpoint: Path | None, *, model: str | None = None
) -> Path:
    if checkpoint is None:
        return snapshot
    if (checkpoint / "adapter_config.json").is_file():
        raise ValueError(
            "Merge the PEFT adapter into full Hugging Face weights before evaluation"
        )
    if not (checkpoint / "config.json").is_file():
        raise ValueError(
            "A checkpoint must be a Hugging Face directory with config.json"
        )
    checkpoint_config = json.loads((checkpoint / "config.json").read_bytes())
    snapshot_config = json.loads((snapshot / "config.json").read_bytes())
    if (
        checkpoint_config.get("model_type") != snapshot_config.get("model_type")
        or checkpoint_config != snapshot_config
    ):
        raise ValueError("Checkpoint architecture differs from the selected model")
    metadata_path = checkpoint / MERGED_CHECKPOINT_METADATA
    if not metadata_path.is_file():
        raise ValueError(
            f"Merged checkpoint is missing base model metadata ({MERGED_CHECKPOINT_METADATA})"
        )
    metadata = json.loads(metadata_path.read_bytes())
    expected_repo, expected_revision = _expected_base_identity(snapshot, model)
    if metadata.get("schema_version") != 1 or (
        metadata.get("base_model"),
        metadata.get("base_revision"),
    ) != (expected_repo, expected_revision):
        raise ValueError(
            "Checkpoint base model or revision differs from the selected model"
        )
    return checkpoint


def _resolve_model_asset(path: Path, within: Path | None) -> Path:
    resolved = path.resolve(strict=True)
    if within is not None and not resolved.is_relative_to(within):
        raise ValueError(f"Model asset escapes its checkpoint root: {path}")
    return resolved


def _files(
    directory: Path,
    resolved: Path,
    *,
    within: Path | None,
    ancestors: tuple[Path, ...] = (),
) -> Iterator[tuple[Path, Path]]:
    if resolved in ancestors:
        raise ValueError(f"Cycle in model directory: {directory}")
    for entry in resolved.iterdir():
        if entry.name.startswith("."):
            continue
        path = directory / entry.name
        target = _resolve_model_asset(entry, within)
        if target.is_dir():
            yield from _files(
                path, target, within=within, ancestors=(*ancestors, resolved)
            )
        elif target.is_file():
            yield path, target
        else:
            raise ValueError(f"Model asset is not a readable file: {path}")


def model_file_digests(
    directory: Path, *, hub_blobs: Path | None = None, within: Path | None = None
) -> dict[str, str]:
    """Hash visible model files, optionally bounding their resolved locations."""
    if within is not None:
        within = within.resolve(strict=True)
    resolved = _resolve_model_asset(directory, within)
    digests = {}
    for path, target in _files(directory, resolved, within=within):
        if (
            target.parent == hub_blobs
            and re.fullmatch(r"[0-9a-f]{64}", target.name)
            and path.suffix in {".safetensors", ".bin"}
        ):
            # The Hub stores pinned LFS weights by their SHA-256.
            digest = target.name
        else:
            digest = sha256_file(target)
        digests[path.relative_to(directory).as_posix()] = digest
    return digests


def model_identity_sha256(
    snapshot: dict[str, str], checkpoint: dict[str, str] | None = None
) -> str:
    """Calculate the identity recorded by evaluation and knowledge."""
    files = {"snapshot": snapshot}
    if checkpoint is not None:
        files["checkpoint"] = checkpoint
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def model_files_sha256(cache: Path, model: str, checkpoint: Path | None) -> str:
    snapshot = model_snapshot(cache, model)
    source = model_source(snapshot, checkpoint, model=model)
    # M5 hashes the bytes of all shards, including the CPU-offloaded Engram.
    hub_blobs = None if model == "M5" else (snapshot.parents[1] / "blobs").resolve()
    return model_identity_sha256(
        model_file_digests(snapshot, hub_blobs=hub_blobs),
        model_file_digests(source) if source != snapshot else None,
    )
