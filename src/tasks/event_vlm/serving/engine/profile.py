"""The fixed serving profiles and the verified files required to start them."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from src.tasks.event_vlm.schema import Nonempty, Record

from ..registry import ModelEntry, Registry, WeightFormat
from ..registry.schema import ModelProfile
from ..registry.weights import select_weights

HOST = "127.0.0.1"
Port = Annotated[int, Field(ge=1, le=65535)]


class Runtime(Record):
    vllm_version: Literal["0.34.0"]
    dtype: Literal["bfloat16"]
    video_loader: Nonempty
    limit_mm_per_prompt: dict[str, int]
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float
    chat_template: Nonempty
    tool_call_parser: Nonempty
    reasoning_parser: Nonempty
    enable_lora: dict[WeightFormat, bool]
    max_lora_rank: int


class Profiles(Record):
    schema_version: Literal[1]
    runtime: Runtime
    models: dict[str, ModelProfile]


PROFILES = Profiles.model_validate_json(
    Path(__file__).with_name("profiles.json").read_bytes()
)


def model_profile(entry: ModelEntry) -> ModelProfile | None:
    profile: ModelProfile | None = PROFILES.models.get(
        entry.model_id, entry.serving_profile
    )
    return profile


class LaunchSpec(Record):
    schema_version: Literal[1]
    registry: Path
    checkpoint_root: Path
    weight_format: WeightFormat = "lora"
    models: tuple[Nonempty, ...] = Field(
        default_factory=lambda: tuple(PROFILES.models), min_length=1
    )


@dataclass(frozen=True)
class WeightPin:
    base_sha256: str
    adapter_sha256: str | None = None
    snapshot_sha256: str | None = None


def weight_pin(
    registry: Registry, model_id: str, format: WeightFormat
) -> WeightPin | None:
    selection = select_weights(registry, model_id, format)
    base = selection.base.merged.sha256
    snapshot = selection.hub.merged.sha256
    if base is None or snapshot is None:
        return None
    return WeightPin(
        base,
        selection.adapter.sha256 if selection.adapter else None,
        snapshot if selection.base != selection.hub and selection.adapter else None,
    )


@dataclass(frozen=True)
class VerifiedLaunch:
    weight_format: WeightFormat
    base_model_id: str
    tokenizer_path: Path
    model_path: Path
    adapters: dict[str, Path]
    weights: dict[str, str]
    base_sha256: str
    adapter_sha256: dict[str, str]
    bytes_on_disk: int
    base_files: dict[str, str] = field(default_factory=dict)
    snapshot_files: dict[str, str] = field(default_factory=dict)
    adapter_files: dict[str, dict[str, str]] = field(default_factory=dict)
    registered_profiles: dict[str, ModelProfile] = field(default_factory=dict)


def prepare_launch(spec: LaunchSpec) -> VerifiedLaunch:
    registry = Registry.load(spec.registry)
    registered_profiles = {}
    for name in spec.models:
        profile = model_profile(registry.resolve_model(name))
        if profile is None or spec.weight_format not in profile.formats:
            raise ValueError(f"No {spec.weight_format} serving profile for {name}")
        if name not in PROFILES.models:
            registered_profiles[name] = profile
    if len(set(spec.models)) != len(spec.models) or (
        spec.weight_format == "bf16" and len(spec.models) != 1
    ):
        raise ValueError("BF16 serves a single model and model IDs must be unique")
    model_id = spec.models[0]
    base = select_weights(registry, model_id, spec.weight_format).base
    names = dict.fromkeys((base.model_id, *spec.models))
    checked = {
        name: registry.verify_weights(
            name,
            checkpoint_root=spec.checkpoint_root,
            format="bf16" if name == base.model_id else spec.weight_format,
        )
        for name in names
    }
    base_files = checked[base.model_id]
    if any(item.model_path != base_files.model_path for item in checked.values()):
        raise ValueError("The selected models require different loaded base weights")
    files = {
        (artifact.path / relative).resolve(strict=True)
        for item in checked.values()
        for artifact in item.artifacts
        for relative in artifact.files
    }
    return VerifiedLaunch(
        spec.weight_format,
        base.model_id,
        base_files.artifacts[0].path,
        base_files.model_path,
        {
            name: item.adapter_path
            for name, item in checked.items()
            if item.adapter_path is not None
        },
        {name: item.sha256 for name, item in checked.items()},
        base_files.sha256,
        {
            name: item.artifacts[-1].sha256
            for name, item in checked.items()
            if item.adapter_path is not None
        },
        sum(path.stat().st_size for path in files),
        base_files.artifacts[-1].files,
        base_files.artifacts[0].files,
        {
            name: item.artifacts[-1].files
            for name, item in checked.items()
            if item.adapter_path is not None
        },
        registered_profiles,
    )
