"""Project event VLM training and validation evidence onto a serving card."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.provenance import ProvenanceCard, build_card, load_node

from .checkpoint import Checkpoint
from .registry import Registry
from .registry.schema import AdapterSource


def model_provenance(
    registry: Registry, model_id: str, *, knowledge_root: Path, checkpoint_root: Path
) -> ProvenanceCard:
    model = registry.resolve_model(model_id)
    source = model.source
    links = model.knowledge
    if links is None:
        if not isinstance(source, AdapterSource):
            raise ValueError(
                f"{model_id} has no checkpoint metadata or knowledge evidence"
            )
        checkpoint = Checkpoint.load(checkpoint_root, source.checkpoint)
        identity = checkpoint.identity
        config = identity["config"]
        return build_card(
            model_id,
            base={
                "model": identity["model"],
                "revision": identity["revision"],
                "base_checkpoint_sha256": identity.get("base_checkpoint_sha256"),
            },
            method=identity["variant"] if "variant" in identity else identity["schema"],
            data={
                key: identity[key]
                for key in (
                    "source_manifest_sha256",
                    "train_manifest_sha256",
                    "prepared_manifest_sha256",
                    "examples_per_epoch",
                    "a1_manifest_sha256",
                    "db_qa_jsonl_sha256",
                    "prepared_sha256",
                )
                if key in identity
            },
            checkpoint={
                "checkpoint_sha256": source.checkpoint.sha256,
                "files": checkpoint.files,
                "progress": checkpoint.progress,
                "config": config,
            },
            summary=f"step {checkpoint.progress['step']}",
        )

    task = "event_vlm"
    train = load_node(knowledge_root, task, links.training) if links.training else None
    val = tuple(
        load_node(knowledge_root, task, node_id) for node_id in links.validation
    )
    checkpoint_info: dict[str, Any] = {"model_files_sha256": model.merged.sha256}
    dataset: dict[str, Any]
    if isinstance(source, AdapterSource):
        if train is None:
            raise ValueError(f"Missing training knowledge link for {model_id}")
        epoch = Path(source.drive_path).name
        train.require_digest(
            f"checkpoints/{epoch}/checkpoint.json", source.checkpoint.sha256
        )
        if (
            train.artifacts["merged_bf16_model_files_sha256"][epoch]
            != model.merged.sha256
        ):
            raise ValueError(
                f"Integrated checkpoint differs from knowledge for {model_id}"
            )
        checkpoint = Checkpoint.load(checkpoint_root, source.checkpoint)
        if (
            checkpoint.identity.get("train_manifest_sha256")
            != train.config["train_manifest_sha256"]
        ):
            raise ValueError(
                f"Training manifest differs from {train.node_id} for {model_id}"
            )
        checkpoint_info.update(epoch=epoch, checkpoint_sha256=source.checkpoint.sha256)
        method = str(train.config["method"])
        base_config = train.config
        dataset = {
            key: train.config[key]
            for key in ("dataset", "split", "train_examples", "train_manifest_sha256")
        }
        validation_digest_key = "selected_model_files_sha256"
    else:
        if not val:
            raise ValueError(
                f"Missing baseline evaluation knowledge link for {model_id}"
            )
        epoch = None
        base_config = val[0].config
        method = "未学習"
        dataset = {}
        validation_digest_key = "model_files_sha256"
    for node in val:
        if (
            node.config["split"] != "val"
            or node.config[validation_digest_key] != model.merged.sha256
        ):
            raise ValueError(
                f"Validation evidence does not match {model_id}: {node.node_id}"
            )
    summary = [str(base_config["model"])]
    if epoch is not None:
        summary.append(epoch)
    if val:
        accuracy = val[0].metrics["subtype_accuracy"]
        summary.append(f"val 詳細分類精度 {accuracy:.2%}（{val[0].metrics['rows']}件）")
    return build_card(
        model_id,
        base={"model": base_config["model"], "revision": base_config["revision"]},
        method=method,
        data=dataset,
        checkpoint=checkpoint_info,
        training=train,
        validation=val,
        summary=" ".join(summary),
    )
