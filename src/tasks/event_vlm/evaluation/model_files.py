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


def model_source(snapshot: Path, checkpoint: Path | None) -> Path:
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
    model_type = json.loads((checkpoint / "config.json").read_bytes())["model_type"]
    if model_type != json.loads((snapshot / "config.json").read_bytes())["model_type"]:
        raise ValueError("Checkpoint architecture differs from the selected model")
    return checkpoint


def _files(directory: Path, ancestors: tuple[Path, ...] = ()) -> Iterator[Path]:
    resolved = directory.resolve(strict=True)
    if resolved in ancestors:
        raise ValueError(f"Cycle in model directory: {directory}")
    for path in directory.iterdir():
        if path.name.startswith("."):
            continue
        if path.is_dir():
            yield from _files(path, (*ancestors, resolved))
        elif path.is_file():
            yield path
        else:
            raise ValueError(f"Model asset is not a readable file: {path}")


def _file_digests(directory: Path, hub_blobs: Path | None = None) -> dict[str, str]:
    digests = {}
    for path in _files(directory):
        target = path.resolve(strict=True)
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


def model_files_sha256(cache: Path, model: str, checkpoint: Path | None) -> str:
    snapshot = model_snapshot(cache, model)
    source = model_source(snapshot, checkpoint)
    # M5 hashes the bytes of all shards, including the CPU-offloaded Engram.
    hub_blobs = None if model == "M5" else (snapshot.parents[1] / "blobs").resolve()
    files = {"snapshot": _file_digests(snapshot, hub_blobs)}
    if source != snapshot:
        files["checkpoint"] = _file_digests(source)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
