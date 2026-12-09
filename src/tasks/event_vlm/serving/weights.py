"""Fetch, prepare and verify local event VLM weights."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.tasks.event_vlm.evaluation.model_files import MERGED_CHECKPOINT_METADATA
from src.utils.paths import PROJECT_ROOT

from .checkpoint import Checkpoint
from .registry import Registry
from .registry.schema import AdapterSource, HubSource, ModelEntry, Pin
from .registry.weights import (
    VerifiedArtifact,
    adapter_file_digests,
    adapter_identity_sha256,
    inspect_merged,
    require_digest,
    verify_adapter,
)

_DRIVE_TOOL = PROJECT_ROOT / ".agents/skills/tennis-drive/scripts/drive.py"


def _hub_source(registry: Registry, model_id: str) -> HubSource:
    source = registry.base_model(model_id).source
    assert isinstance(source, HubSource)
    return source


def _adapter_fingerprints(directory: Path, checkpoint: Checkpoint) -> VerifiedArtifact:
    adapter_dir = directory / "adapter"
    files = adapter_file_digests(adapter_dir)
    for name, sha in files.items():
        require_digest(adapter_dir / name, sha, checkpoint.files[f"adapter/{name}"])
    return VerifiedArtifact(adapter_dir, adapter_identity_sha256(files), files)


def fingerprint_adapter(directory: Path) -> tuple[str, VerifiedArtifact]:
    digest = hashlib.sha256((directory / "checkpoint.json").read_bytes()).hexdigest()
    checkpoint = Checkpoint.load(directory, Pin(path="checkpoint.json", sha256=digest))
    return digest, _adapter_fingerprints(directory, checkpoint)


def _verify_checkpoint(
    registry: Registry, model: ModelEntry, directory: Path
) -> VerifiedArtifact:
    source = model.source
    assert isinstance(source, AdapterSource)
    checkpoint = Checkpoint.load(
        directory, Pin(path="checkpoint.json", sha256=source.checkpoint.sha256)
    )
    hub = _hub_source(registry, model.model_id)
    identity = checkpoint.identity
    if (identity["model"], identity["revision"]) != (hub.repo_id, hub.revision):
        raise ValueError(
            f"Checkpoint has a different Hub model or revision: {directory}"
        )
    parent = registry.resolve_model(source.base_model_id).source
    expected_base = (
        parent.checkpoint.sha256 if isinstance(parent, AdapterSource) else None
    )
    if identity.get("base_checkpoint_sha256") != expected_base:
        raise ValueError(f"Checkpoint names a different training base: {directory}")
    adapter = _adapter_fingerprints(directory, checkpoint)
    require_digest(adapter.path, adapter.sha256, source.adapter.sha256)
    return adapter


def fetch_adapter(
    registry: Registry, model_id: str, output: Path, *, rclone_config: Path
) -> VerifiedArtifact:
    model = registry.resolve_model(model_id)
    source = model.source
    if not isinstance(source, AdapterSource):
        raise ValueError(f"{model_id} has no Drive adapter")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(_DRIVE_TOOL),
        "--rclone-config",
        str(rclone_config),
        "--timeout-seconds",
        "900",
    ]

    def drive(*args: str) -> dict[str, Any]:
        result = subprocess.run(
            [*command, *args], capture_output=True, text=True, check=False
        )
        receipt: dict[str, Any] = json.loads(result.stdout)
        if result.returncode != 0:
            raise ValueError(receipt.get("error", f"Drive {args[0]} failed"))
        return receipt

    def verify_source() -> None:
        receipt = drive("inspect", source.drive_path, "--metadata-only")
        if receipt["id"] != source.drive_id or receipt["type"] != "directory":
            raise ValueError(f"Drive checkpoint identity changed: {source.drive_path}")

    verify_source()
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "source"
        stage.mkdir()
        for name in ("checkpoint.json", "adapter"):
            receipt = drive(
                "download", f"{source.drive_path}/{name}", str(stage / name), "--verify"
            )
            if receipt["verified"] is not True:
                raise ValueError(f"Drive did not verify {source.drive_path}/{name}")
        verify_source()
        verified = _verify_checkpoint(registry, model, stage)
        stage.rename(output)
    return VerifiedArtifact(output / "adapter", verified.sha256, verified.files)


def _prepare_adapter(
    registry: Registry,
    model: ModelEntry,
    root: Path,
    stage: Path,
    checkpoint: Path,
    output: Path,
    merged_source: Path | None,
) -> VerifiedArtifact:
    source = model.source
    assert isinstance(source, AdapterSource)
    hub_source = _hub_source(registry, model.model_id)
    parent = registry.resolve_model(source.base_model_id)
    training_base = registry.verify_weights(parent.model_id, checkpoint_root=root)
    snapshot = training_base.artifacts[0]
    shutil.copyfile(checkpoint / "checkpoint.json", stage / "checkpoint.json")
    shutil.copytree(checkpoint / "adapter", stage / "adapter")
    _verify_checkpoint(registry, model, stage)

    if merged_source is not None:
        shutil.copytree(merged_source, output)
    else:
        from src.tasks.event_vlm.sft.training.config import (
            TRAINING_MODELS,
            training_model_spec,
        )
        from src.tasks.event_vlm.sft.training.model import merge_adapter

        candidates = [
            key
            for key in TRAINING_MODELS
            if (training_model_spec(key).repo_id, training_model_spec(key).revision)
            == (hub_source.repo_id, hub_source.revision)
        ]
        if len(candidates) != 1:
            raise ValueError(f"No merge-adapter model for {hub_source.repo_id}")
        merge_adapter(
            candidates[0],
            None,
            stage,
            source.checkpoint.sha256,
            output,
            snapshot=snapshot.path,
            base_checkpoint=(
                training_base.model_path
                if isinstance(parent.source, AdapterSource)
                else None
            ),
        )

    metadata_path = output / MERGED_CHECKPOINT_METADATA
    if merged_source is None or source.include_merge_metadata:
        metadata = json.loads(metadata_path.read_bytes())
        if (
            metadata.get("schema_version") != 1
            or metadata.get("checkpoint_sha256") != source.checkpoint.sha256
            or (metadata.get("base_model"), metadata.get("base_revision"))
            != (hub_source.repo_id, hub_source.revision)
        ):
            raise ValueError(f"Unexpected merged checkpoint metadata: {output}")
        if not source.include_merge_metadata:
            # Reproduce the historical file set after checking the local export.
            metadata_path.unlink()
    elif model.merged.sha256 is None:
        raise ValueError(
            "A recovered historical export requires a registered BF16 SHA-256"
        )
    inspected = inspect_merged(output, snapshot)
    if model.merged.sha256 is not None:
        require_digest(output, inspected.sha256, model.merged.sha256)

    if model.joined_adapter is not None:
        from .lora import concatenate_adapters

        assert isinstance(parent.source, AdapterSource)
        ancestor = verify_adapter(root, parent.joined_adapter or parent.source.adapter)
        joined = stage / "joined-adapter"
        concatenate_adapters(ancestor.path, stage / "adapter", joined, hub=hub_source)
        files = adapter_file_digests(joined)
        require_digest(
            joined, adapter_identity_sha256(files), model.joined_adapter.sha256
        )
    return inspected


def prepare_weights(
    registry: Registry,
    model_id: str,
    root: Path,
    *,
    hub_snapshot: Path | None = None,
    checkpoint: Path | None = None,
    merged_source: Path | None = None,
    candidate: bool = False,
) -> VerifiedArtifact:
    """Produce one verifiable, immutable version directory in the supplied root."""
    model = registry.resolve_model(model_id)
    source = model.source
    pinned = model.merged.sha256
    if (pinned is None) != candidate:
        raise ValueError(
            "Use --candidate only for a draft entry with a null BF16 SHA-256"
        )
    unit, *suffix = Path(model.merged.path).parts
    if len(suffix) != 1:
        raise ValueError(
            "Preparation requires a version directory and BF16 subdirectory"
        )
    if isinstance(source, AdapterSource):
        if (
            source.checkpoint.path != f"{unit}/checkpoint.json"
            or source.adapter.path != f"{unit}/adapter"
            or (
                model.joined_adapter
                and model.joined_adapter.path != f"{unit}/joined-adapter"
            )
        ):
            raise ValueError(
                "Checkpoint and adapter paths must share the BF16 version directory"
            )
        if hub_snapshot is not None or checkpoint is None:
            raise ValueError("An adapter entry requires --checkpoint")
    elif checkpoint is not None or merged_source is not None or hub_snapshot is None:
        raise ValueError("A Hub entry requires --hub-snapshot")
    output = root / unit
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / unit
        stage.mkdir()
        full = stage / suffix[0]
        if isinstance(source, HubSource):
            assert hub_snapshot is not None
            if not source.files:
                raise ValueError(f"No registered Hub file set for {model_id}")
            for relative in source.files:
                path = full / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(hub_snapshot / relative, path)
            verified = inspect_merged(full, None)
            if pinned is not None:
                require_digest(full, verified.sha256, pinned)
        else:
            assert checkpoint is not None
            verified = _prepare_adapter(
                registry, model, root, stage, checkpoint, full, merged_source
            )
        stage.rename(output)
    return VerifiedArtifact(output / suffix[0], verified.sha256, verified.files)
