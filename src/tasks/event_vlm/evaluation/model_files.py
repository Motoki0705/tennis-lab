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
    snapshot: Path,
    checkpoint: Path | None,
    *,
    model: str | None = None,
    expected_model_files_sha256: str | None = None,
) -> Path:
    if checkpoint is None:
        if expected_model_files_sha256 is not None:
            raise ValueError(
                "--expected-model-files-sha256 requires a merged checkpoint"
            )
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
    if not any(path.is_file() for path in checkpoint.glob("*.safetensors")):
        raise ValueError(
            "A merged checkpoint must contain at least one *.safetensors weight file"
        )
    metadata_path = checkpoint / MERGED_CHECKPOINT_METADATA
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_bytes())
        expected_repo, expected_revision = _expected_base_identity(snapshot, model)
        if metadata.get("schema_version") != 1 or (
            metadata.get("base_model"),
            metadata.get("base_revision"),
        ) != (expected_repo, expected_revision):
            raise ValueError(
                "Checkpoint base model or revision differs from the selected model"
            )
    elif expected_model_files_sha256 is None:
        raise ValueError(
            f"Merged checkpoint is missing base model metadata ({MERGED_CHECKPOINT_METADATA}). "
            "Legacy weights require --expected-model-files-sha256"
        )
    if expected_model_files_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_model_files_sha256):
            raise ValueError("Expected a lowercase SHA-256 for the merged model files")
        actual = directory_files_sha256(checkpoint)
        if actual != expected_model_files_sha256:
            raise ValueError(
                f"Merged checkpoint model files SHA-256 mismatch: {actual}"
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
    include_hidden: bool,
    ancestors: tuple[Path, ...] = (),
) -> Iterator[tuple[Path, Path]]:
    if resolved in ancestors:
        raise ValueError(f"Cycle in model directory: {directory}")
    for entry in resolved.iterdir():
        if not include_hidden and entry.name.startswith("."):
            continue
        path = directory / entry.name
        target = _resolve_model_asset(entry, within)
        if target.is_dir():
            yield from _files(
                path,
                target,
                within=within,
                include_hidden=include_hidden,
                ancestors=(*ancestors, resolved),
            )
        elif target.is_file():
            yield path, target
        else:
            raise ValueError(f"Model asset is not a readable file: {path}")


def model_file_digests(
    directory: Path,
    *,
    hub_blobs: Path | None = None,
    within: Path | None = None,
    include_hidden: bool = False,
) -> dict[str, str]:
    """Hash model files, optionally bounding their resolved locations."""
    if within is not None:
        within = within.resolve(strict=True)
    resolved = _resolve_model_asset(directory, within)
    digests = {}
    for path, target in _files(
        directory, resolved, within=within, include_hidden=include_hidden
    ):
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


def directory_files_sha256(directory: Path, *, include_hidden: bool = False) -> str:
    """Hash the sorted relative-path to file-byte SHA-256 mapping for a weight directory."""
    return hashlib.sha256(
        json.dumps(
            model_file_digests(directory, include_hidden=include_hidden), sort_keys=True
        ).encode()
    ).hexdigest()


def model_identity_sha256(
    snapshot: dict[str, str], checkpoint: dict[str, str] | None = None
) -> str:
    """Calculate the identity recorded by evaluation and knowledge."""
    files = {"snapshot": snapshot}
    if checkpoint is not None:
        files["checkpoint"] = checkpoint
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def resolve_model_identity(
    snapshot: Path,
    checkpoint: Path | None,
    *,
    model: str,
    expected_model_files_sha256: str | None = None,
) -> tuple[Path, str]:
    """Validate the weight source and report the combined snapshot/checkpoint identity."""
    source = model_source(
        snapshot,
        checkpoint,
        model=model,
        expected_model_files_sha256=expected_model_files_sha256,
    )
    # M5 hashes the bytes of all shards, including the CPU-offloaded Engram.
    hub_blobs = None if model == "M5" else (snapshot.parents[1] / "blobs").resolve()
    digest = model_identity_sha256(
        model_file_digests(snapshot, hub_blobs=hub_blobs),
        model_file_digests(source) if checkpoint is not None else None,
    )
    return source, digest


def model_files_sha256(cache: Path, model: str, checkpoint: Path | None) -> str:
    _, digest = resolve_model_identity(
        model_snapshot(cache, model), checkpoint, model=model
    )
    return digest
