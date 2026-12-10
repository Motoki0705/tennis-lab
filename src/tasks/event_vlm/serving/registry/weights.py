"""Verify the exact model and PEFT files used by serving."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .datasets import asset_path
from .schema import AdapterSource, ModelEntry, Pin, WeightFormat

if TYPE_CHECKING:
    from . import Registry

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"


@dataclass(frozen=True)
class VerifiedArtifact:
    path: Path
    sha256: str
    files: dict[str, str]


@dataclass(frozen=True)
class VerifiedWeights:
    model_id: str
    format: WeightFormat
    model_path: Path
    adapter_path: Path | None
    sha256: str
    artifacts: tuple[VerifiedArtifact, ...]


@dataclass(frozen=True)
class WeightSelection:
    hub: ModelEntry
    base: ModelEntry
    adapter: Pin | None


def select_weights(
    registry: Registry, model_id: str, format: WeightFormat
) -> WeightSelection:
    if format not in ("bf16", "lora", "lora-training-base"):
        raise ValueError(f"Unknown serving weight format: {format!r}")
    model = registry.resolve_model(model_id)
    hub = registry.base_model(model_id)
    if format == "bf16":
        return WeightSelection(hub, model, None)
    source = model.source
    if not isinstance(source, AdapterSource):
        return WeightSelection(hub, hub, None)
    if format == "lora-training-base":
        return WeightSelection(
            hub, registry.resolve_model(source.base_model_id), source.adapter
        )
    return WeightSelection(hub, hub, model.joined_adapter or source.adapter)


def require_digest(path: Path, actual: str, expected: str) -> None:
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch at {path}: {actual} != {expected}")


def adapter_file_digests(
    directory: Path, *, checkpoint_root: Path | None = None
) -> dict[str, str]:
    from src.tasks.event_vlm.evaluation.model_files import model_file_digests

    files: dict[str, str] = model_file_digests(directory, within=checkpoint_root)
    if files.keys() != {ADAPTER_CONFIG, ADAPTER_WEIGHTS}:
        raise ValueError(f"Expected a PEFT config and safetensors at {directory}")
    return files


def adapter_identity_sha256(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify_adapter(root: Path, pin: Pin) -> VerifiedArtifact:
    path = asset_path(root, pin.path)
    files = adapter_file_digests(path, checkpoint_root=root)
    digest = adapter_identity_sha256(files)
    require_digest(path, digest, pin.sha256)
    return VerifiedArtifact(path, digest, files)


def inspect_merged(
    path: Path,
    snapshot: VerifiedArtifact | None,
    *,
    checkpoint_root: Path | None = None,
) -> VerifiedArtifact:
    from src.tasks.event_vlm.evaluation.model_files import (
        model_file_digests,
        model_identity_sha256,
    )

    files = model_file_digests(path, within=checkpoint_root)
    if "config.json" not in files or not any(f.endswith(".safetensors") for f in files):
        raise ValueError(f"Expected Hugging Face model weights at {path}")
    digest = (
        model_identity_sha256(files)
        if snapshot is None
        else model_identity_sha256(snapshot.files, files)
    )
    return VerifiedArtifact(path, digest, files)


def _verify_merged(
    root: Path, model: ModelEntry, snapshot: VerifiedArtifact | None
) -> VerifiedArtifact:
    if model.merged.sha256 is None:
        raise ValueError(f"No registered BF16 SHA-256 for {model.model_id}")
    path = asset_path(root, model.merged.path)
    checked = inspect_merged(path, snapshot, checkpoint_root=root)
    require_digest(path, checked.sha256, model.merged.sha256)
    return checked


def verify_weights(
    registry: Registry, model_id: str, root: Path, format: WeightFormat
) -> VerifiedWeights:
    from src.tasks.event_vlm.evaluation.model_files import model_identity_sha256

    selection = select_weights(registry, model_id, format)
    snapshot = _verify_merged(root, selection.hub, None)
    artifacts = [snapshot]
    serving_model = snapshot
    adapter = None
    digest = snapshot.sha256
    if selection.base != selection.hub:
        serving_model = _verify_merged(root, selection.base, snapshot)
        artifacts.append(serving_model)
        digest = serving_model.sha256
    if selection.adapter is not None:
        adapter = verify_adapter(root, selection.adapter)
        artifacts.append(adapter)
        digest = model_identity_sha256(serving_model.files, adapter.files)
    return VerifiedWeights(
        model_id,
        format,
        serving_model.path,
        adapter.path if adapter else None,
        digest,
        tuple(artifacts),
    )
