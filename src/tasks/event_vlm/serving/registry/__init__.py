"""Resolve registered serving models, weight files and dataset samples."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from src.utils.io import write_json_atomic

from .datasets import Sample, read_samples
from .schema import (
    AdapterSource,
    DatasetEntry,
    ModelEntry,
    RegistryRecord,
    WeightFormat,
)
from .weights import VerifiedWeights, verify_weights

__all__ = [
    "DEFAULT_REGISTRY",
    "DatasetEntry",
    "ModelEntry",
    "Registry",
    "Sample",
    "VerifiedWeights",
    "WeightFormat",
]

DEFAULT_REGISTRY = Path(__file__).with_name("mvp.json")


class Registry(RegistryRecord):
    schema_version: Literal[1]
    models: tuple[ModelEntry, ...]
    datasets: tuple[DatasetEntry, ...]

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def validate_entries(self) -> Self:
        if len({m.model_id for m in self.models}) != len(self.models):
            raise ValueError("Duplicate model ID")
        if len({d.dataset_id for d in self.datasets}) != len(self.datasets):
            raise ValueError("Duplicate dataset ID")
        for model in self.models:
            self.base_model(model.model_id)
            chained = isinstance(model.source, AdapterSource) and isinstance(
                self.resolve_model(model.source.base_model_id).source, AdapterSource
            )
            if chained != (model.joined_adapter is not None):
                raise ValueError(
                    f"Joined adapter is required exactly for chained adapters: {model.model_id}"
                )
        return self

    @classmethod
    def load(cls, path: Path = DEFAULT_REGISTRY) -> Registry:
        registry: Registry = cls.model_validate_json(path.read_bytes())
        return registry

    def save(self, path: Path) -> None:
        write_json_atomic(path, self.model_dump(mode="json"))

    def resolve_model(self, model_id: str) -> ModelEntry:
        for model in self.models:
            if model.model_id == model_id:
                return model
        raise ValueError(f"Unregistered model: {model_id!r}")

    def base_model(self, model_id: str) -> ModelEntry:
        """Return the original Hub model for a checkpoint ancestry."""
        visited = set()
        model = self.resolve_model(model_id)
        while isinstance(model.source, AdapterSource):
            if model.model_id in visited:
                raise ValueError(f"Cyclic base model ancestry: {model_id}")
            visited.add(model.model_id)
            model = self.resolve_model(model.source.base_model_id)
        return model

    def resolve_dataset(self, dataset_id: str) -> DatasetEntry:
        for dataset in self.datasets:
            if dataset.dataset_id == dataset_id:
                return dataset
        raise ValueError(f"Unregistered dataset: {dataset_id!r}")

    def list_samples(
        self, dataset_id: str, split: str, *, data_root: Path
    ) -> tuple[Sample, ...]:
        samples: tuple[Sample, ...] = read_samples(
            self.resolve_dataset(dataset_id), split, data_root
        )
        return samples

    def resolve_sample(
        self, dataset_id: str, split: str, sample_id: str, *, data_root: Path
    ) -> Sample:
        for sample in self.list_samples(dataset_id, split, data_root=data_root):
            if sample.sample_id == sample_id:
                return sample
        raise ValueError(f"Unregistered sample: {dataset_id}/{split}/{sample_id}")

    def verify_weights(
        self,
        model_id: str,
        *,
        checkpoint_root: Path,
        format: WeightFormat = "bf16",
    ) -> VerifiedWeights:
        """Verify all registered weight paths against the caller's single root."""
        return verify_weights(self, model_id, checkpoint_root, format)
