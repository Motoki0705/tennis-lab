"""Versioned references to serving assets and their sources."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
ServingSplit = Literal["train", "val"]
DatasetKind = Literal["a1", "db_qa"]
WeightFormat = Literal["bf16", "lora", "lora-training-base"]


def _relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or ".." in path.parts
        or "\\" in value
    ):
        raise ValueError("Expected a canonical root-relative path")
    return value


RelativePath = Annotated[str, AfterValidator(_relative_path)]


class RegistryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Pin(RegistryRecord):
    path: RelativePath
    sha256: Sha256


class MergedWeights(RegistryRecord):
    path: RelativePath
    sha256: Sha256 | None


class HubSource(RegistryRecord):
    kind: Literal["hub"]
    repo_id: Annotated[str, StringConstraints(pattern=r"^[\w.-]+/[\w.-]+$")]
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
    files: tuple[RelativePath, ...] = ()


class AdapterSource(RegistryRecord):
    kind: Literal["adapter"]
    base_model_id: Identifier
    drive_path: RelativePath
    drive_id: Identifier
    checkpoint: Pin
    adapter: Pin
    include_merge_metadata: bool = True


class KnowledgeLinks(RegistryRecord):
    training: Identifier | None = None
    validation: tuple[Identifier, ...] = ()

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def has_node(self) -> Self:
        if not (self.training or self.validation):
            raise ValueError("Expected a training or validation knowledge node")
        return self


class ModelProfile(RegistryRecord):
    a1_condition: Annotated[str, StringConstraints(min_length=1)]
    formats: tuple[WeightFormat, ...] = Field(min_length=1)
    enable_thinking: bool = False
    temperature: float = Field(default=0.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = Field(default=0, ge=0)
    max_new_tokens: int = Field(default=1024, gt=0)


class ModelEntry(RegistryRecord):
    model_id: Identifier
    merged: MergedWeights
    source: Annotated[HubSource | AdapterSource, Field(discriminator="kind")]
    joined_adapter: Pin | None = None
    knowledge: KnowledgeLinks | None = None
    serving_profile: ModelProfile | None = None


class DatasetEntry(RegistryRecord):
    dataset_id: Identifier
    kind: DatasetKind
    version: Identifier
    manifest: Pin
    splits: tuple[ServingSplit, ...] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")  # type: ignore[untyped-decorator]
    def distinct_splits(self) -> Self:
        if len(self.splits) != len(set(self.splits)):
            raise ValueError("Duplicate dataset split")
        return self
