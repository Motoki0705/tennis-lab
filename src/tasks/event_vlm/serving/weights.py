"""Fetch, prepare and verify local event VLM weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.tasks.event_vlm.evaluation.model_files import MERGED_CHECKPOINT_METADATA
from src.utils.paths import PROJECT_ROOT

from .checkpoint import Checkpoint
from .registry import DEFAULT_REGISTRY, Registry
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

    metadata = json.loads((output / MERGED_CHECKPOINT_METADATA).read_bytes())
    if (
        metadata.get("schema_version") != 1
        or metadata.get("checkpoint_sha256") != source.checkpoint.sha256
        or (metadata.get("base_model"), metadata.get("base_revision"))
        != (hub_source.repo_id, hub_source.revision)
    ):
        raise ValueError(f"Unexpected merged checkpoint metadata: {output}")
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fingerprint = commands.add_parser("fingerprint-adapter")
    fingerprint.add_argument("checkpoint", type=Path)
    fetch = commands.add_parser("fetch-adapter")
    fetch.add_argument("--rclone-config", type=Path, required=True)
    fetch.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--hub-snapshot", type=Path)
    prepare.add_argument("--checkpoint", type=Path)
    prepare.add_argument("--merged-source", type=Path)
    prepare.add_argument("--candidate", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument(
        "--format", choices=("bf16", "lora", "lora-training-base"), default="bf16"
    )
    for cmd in (fetch, prepare, verify):
        cmd.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
        cmd.add_argument("--model-id", required=True)
    for cmd in (prepare, verify):
        cmd.add_argument("--checkpoint-root", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fingerprint-adapter":
            digest = hashlib.sha256(
                (args.checkpoint / "checkpoint.json").read_bytes()
            ).hexdigest()
            pin = Pin(path="checkpoint.json", sha256=digest)
            artifact = _adapter_fingerprints(
                args.checkpoint, Checkpoint.load(args.checkpoint, pin)
            )
            result = {"checkpoint_sha256": digest, "adapter": asdict(artifact)}
        else:
            registry = Registry.load(args.registry)
            if args.command == "fetch-adapter":
                artifact = fetch_adapter(
                    registry,
                    args.model_id,
                    args.output,
                    rclone_config=args.rclone_config,
                )
                result = asdict(artifact)
            elif args.command == "prepare":
                artifact = prepare_weights(
                    registry,
                    args.model_id,
                    args.checkpoint_root,
                    hub_snapshot=args.hub_snapshot,
                    checkpoint=args.checkpoint,
                    merged_source=args.merged_source,
                    candidate=args.candidate,
                )
                result = {
                    "status": "candidate" if args.candidate else "verified",
                    **asdict(artifact),
                }
            else:
                weights = registry.verify_weights(
                    args.model_id,
                    checkpoint_root=args.checkpoint_root,
                    format=args.format,
                )
                result = asdict(weights)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
