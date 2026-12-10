"""Connect the gateway to the serving registry and local artifact paths."""

from __future__ import annotations

from functools import cache, partial
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from src.tasks.event_vlm.db_qa.schema import DbQaRecord, LedgerQaRecord, QaRecord
from src.tasks.event_vlm.db_qa.sft_bridge import decode_raw_video_payloads
from src.tasks.event_vlm.schema import Record, Sha256
from src.tasks.event_vlm.vlm_inputs import VideoFrames
from src.utils.inference_benchmark_inputs import read_pinned_json

from ..engine.profile import HOST, Port, WeightPin, model_profile, weight_pin
from ..provenance import model_provenance
from ..registry import DatasetEntry, Registry
from ..registry.datasets import asset_path
from ..registry.weights import select_weights
from .app import LiveModel, create_app
from .picker import SamplePicker
from .replay import M4_NODE, M5_NODE, Replay
from .samples import (
    A1_DATASET,
    A1Release,
    DatasetUnavailableError,
    DbQaMedia,
    DbQaRelease,
    Samples,
    Split,
)


class QaBundle(Record):
    root: Path
    sha256: Sha256


class GatewayConfig(Record):
    schema_version: Literal[1]
    port: Port = 8000
    registry: Path
    data_root: Path
    a1_inputs: Path
    db_qa_raw_videos: Path | None = None
    db_qa_bundles: dict[Split, QaBundle] = Field(default_factory=dict)
    checkpoint_root: Path
    knowledge_root: Path = Path("knowledge")
    replay_root: Path | None = None
    lease: Path
    journal: Path
    previews: Path
    live_models: tuple[str, ...] | None = None

    @classmethod
    def load(cls, path: Path) -> GatewayConfig:
        config: GatewayConfig = cls.model_validate_json(path.read_bytes())
        return config


def _qa_media(config: GatewayConfig, split: Split) -> DbQaMedia:
    if (bundle := config.db_qa_bundles.get(split)) is not None:
        try:
            module = import_module("src.tasks.event_vlm.db_qa.bundle")
        except ModuleNotFoundError as exc:
            if exc.name != "src.tasks.event_vlm.db_qa.bundle":
                raise
            raise DatasetUnavailableError(
                "DB QA fixed JPEG requires the bundle loader from #4021"
            ) from exc
        try:
            manifest = read_pinned_json(bundle.root / "manifest.json", bundle.sha256)
        except (FileNotFoundError, ValueError) as exc:
            raise DatasetUnavailableError(
                f"DB QA bundle for {split} is unavailable: {exc}"
            ) from exc

        def decode(record: QaRecord) -> tuple[VideoFrames, ...]:
            result: tuple[VideoFrames, ...] = module.load_bundled_video_payloads(
                record, bundle.root, manifest
            )
            return result

        return DbQaMedia("fixed-jpeg", decode, bundle.sha256)
    if config.db_qa_raw_videos is not None:
        return DbQaMedia(
            "raw-mp4",
            partial(decode_raw_video_payloads, raw_video_dir=config.db_qa_raw_videos),
        )
    raise DatasetUnavailableError(f"No DB QA media configured for {split}")


def _qa_val_sha256(entry: DatasetEntry, data_root: Path) -> str:
    path = asset_path(data_root, entry.manifest.path)
    manifest = read_pinned_json(path, entry.manifest.sha256)
    digest: str = manifest["files_sha256"]["val.jsonl"]
    return digest


def _qa_records(
    registry: Registry, dataset_id: str, data_root: Path, split: Split
) -> dict[str, QaRecord]:
    result: dict[str, QaRecord] = {}
    for item in registry.list_samples(dataset_id, split, data_root=data_root):
        record = item.record
        if not isinstance(record, (DbQaRecord, LedgerQaRecord)):
            raise ValueError(f"Registry entry {item.sample_id} is not a DB QA record")
        result[item.sample_id] = record
    return result


def build_samples(config: GatewayConfig, registry: Registry) -> Samples:
    datasets: dict[str, A1Release | DbQaRelease] = {}
    media_for = cache(partial(_qa_media, config))
    for entry in registry.datasets:
        if entry.kind == "a1":
            path = asset_path(config.data_root, entry.manifest.path)
            dataset: A1Release | DbQaRelease = A1Release(
                path.parent, config.a1_inputs, entry.manifest.sha256, entry.splits
            )
        else:
            dataset = DbQaRelease(
                partial(_qa_records, registry, entry.dataset_id, config.data_root),
                media_for,
                partial(_qa_val_sha256, entry, config.data_root),
            )
        datasets[entry.dataset_id] = dataset
    return Samples(datasets)


def _live_models(config: GatewayConfig, registry: Registry) -> dict[str, LiveModel]:
    profiles = {
        entry.model_id: profile
        for entry in registry.models
        if (profile := model_profile(entry)) is not None
    }
    training_bases = {
        select_weights(registry, model_id, "lora-training-base").base.model_id
        for model_id, profile in profiles.items()
        if "lora-training-base" in profile.formats
    }
    ids = tuple(profiles) if config.live_models is None else config.live_models
    models = {}
    for model_id in ids:
        if model_id not in profiles:
            raise ValueError(f"No serving profile for {model_id}")
        profile = profiles[model_id]
        card = model_provenance(
            registry,
            model_id,
            knowledge_root=config.knowledge_root,
            checkpoint_root=config.checkpoint_root,
        )
        weights: dict[str, tuple[WeightPin, ...]] = {
            format: (pin,)
            for format in profile.formats
            if (pin := weight_pin(registry, model_id, format)) is not None
        }
        if model_id in training_bases and (
            base := weight_pin(registry, model_id, "bf16")
        ):
            weights["lora-training-base"] = (
                *weights.get("lora-training-base", ()),
                base,
            )
        models[model_id] = LiveModel(
            card.description,
            weights,
            profile,
            {
                "base": card.base,
                "method": card.method,
                "data": card.data,
                "checkpoint": {
                    key: value
                    for key, value in card.checkpoint.items()
                    if key not in {"files", "config", "progress"}
                },
                "training": card.training.node_id if card.training else None,
                "validation": [node.node_id for node in card.validation],
                "knowledge_status": card.knowledge_status,
            },
        )
    return models


def load_app(config: GatewayConfig) -> Any:
    registry = Registry.load(config.registry)
    samples = build_samples(config, registry)
    replays = {}
    if config.replay_root is not None:
        for name, node_id in (("m4", M4_NODE), ("m5", M5_NODE)):
            replays[f"{name}-replay"] = Replay.load(
                config.replay_root / name / "raw.jsonl", config.knowledge_root, node_id
            )
    return create_app(
        samples,
        _live_models(config, registry),
        replays,
        lease_path=config.lease,
        journal_path=config.journal,
        preview_root=config.previews,
        url=f"http://{HOST}:{config.port}",
        picker=(
            SamplePicker(registry, config.data_root)
            if isinstance(samples.datasets.get(A1_DATASET), A1Release)
            else None
        ),
    )
