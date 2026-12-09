"""Connect the gateway to the serving registry and local artifact paths."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from src.tasks.event_vlm.db_qa.schema import DbQaRecord, LedgerQaRecord, QaRecord
from src.tasks.event_vlm.db_qa.sft_bridge import decode_raw_video_payloads
from src.tasks.event_vlm.schema import Record, Sha256
from src.tasks.event_vlm.vlm_inputs import VideoFrames
from src.utils.inference_benchmark_inputs import read_pinned_json

from ..engine.profile import HOST, PROFILES, Port, WeightPin
from .app import LiveModel, create_app
from .replay import M4_NODE, M5_NODE, Replay
from .samples import A1Release, DbQaRelease, Samples, Split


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


def _qa_decoder(config: GatewayConfig) -> Callable[[QaRecord], tuple[VideoFrames, ...]]:
    bundles = {
        split: (
            entry.root,
            read_pinned_json(entry.root / "manifest.json", entry.sha256),
        )
        for split, entry in config.db_qa_bundles.items()
    }
    if not bundles and config.db_qa_raw_videos is None:
        raise ValueError(
            "A registered DB QA release needs camera videos or a verified bundle"
        )

    bundle_loader = None
    if bundles:
        try:
            module = import_module("src.tasks.event_vlm.db_qa.bundle")
        except ModuleNotFoundError as exc:
            if exc.name != "src.tasks.event_vlm.db_qa.bundle":
                raise
            raise RuntimeError(
                "DB QA bundle configuration requires the loader from #4021"
            ) from exc
        bundle_loader = module.load_bundled_video_payloads

    def decode(record: QaRecord) -> tuple[VideoFrames, ...]:
        if bundle_loader is not None and record.split in bundles:
            root, manifest = bundles[record.split]
            result: tuple[VideoFrames, ...] = bundle_loader(record, root, manifest)
            return result
        if config.db_qa_raw_videos is None:
            raise ValueError(f"No DB QA media for {record.split}")
        videos: tuple[VideoFrames, ...] = decode_raw_video_payloads(
            record, config.db_qa_raw_videos
        )
        return videos

    return decode


def _qa_records(
    registry: Any, dataset_id: str, data_root: Path, split: Split
) -> dict[str, QaRecord]:
    result: dict[str, QaRecord] = {}
    for item in registry.list_samples(dataset_id, split, data_root=data_root):
        record = item.record
        if not isinstance(record, (DbQaRecord, LedgerQaRecord)):
            raise ValueError(f"Registry entry {item.sample_id} is not a DB QA record")
        result[item.sample_id] = record
    return result


def build_samples(config: GatewayConfig, registry: Any) -> Samples:
    from ..registry.datasets import asset_path  # type: ignore[import-not-found]

    datasets: dict[str, A1Release | DbQaRelease] = {}
    for entry in registry.datasets:
        path = asset_path(config.data_root, entry.manifest.path)
        if entry.kind == "a1":
            dataset: A1Release | DbQaRelease = A1Release(
                path.parent, config.a1_inputs, entry.manifest.sha256, entry.splits
            )
        else:
            manifest = read_pinned_json(path, entry.manifest.sha256)
            dataset = DbQaRelease(
                partial(_qa_records, registry, entry.dataset_id, config.data_root),
                _qa_decoder(config),
                manifest["files_sha256"]["val.jsonl"],
            )
        datasets[entry.dataset_id] = dataset
    return Samples(datasets)


def _live_models(config: GatewayConfig, registry: Any) -> dict[str, LiveModel]:
    from ..provenance import model_provenance  # type: ignore[import-not-found]

    selected = config.live_models
    ids = (
        [entry.model_id for entry in registry.models] if selected is None else selected
    )
    models = {}
    for model_id in ids:
        entry = registry.resolve_model(model_id)
        hub = registry.base_model(model_id)
        description = model_provenance(
            registry,
            model_id,
            knowledge_root=config.knowledge_root,
            checkpoint_root=config.checkpoint_root,
        ).description
        profile = PROFILES.models[model_id]
        weights = {}
        if entry.merged.sha256 is not None:
            weights["bf16"] = WeightPin(entry.merged.sha256)
        if "lora" in profile.formats and hub.merged.sha256 is not None:
            adapter = (
                None
                if entry.source.kind == "hub"
                else (entry.joined_adapter or entry.source.adapter).sha256
            )
            weights["lora"] = WeightPin(hub.merged.sha256, adapter)
        if entry.source.kind == "adapter" and "lora-training-base" in profile.formats:
            base = registry.resolve_model(entry.source.base_model_id)
            if base.merged.sha256 is not None:
                weights["lora-training-base"] = WeightPin(
                    base.merged.sha256, entry.source.adapter.sha256
                )
        models[model_id] = LiveModel(description, weights)
    return models


def load_app(config: GatewayConfig) -> Any:
    from ..registry import Registry  # type: ignore[import-not-found]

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
    )
