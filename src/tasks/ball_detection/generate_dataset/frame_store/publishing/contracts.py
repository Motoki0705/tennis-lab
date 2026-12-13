"""Web publication receipts, source splits and publication requests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Protocol, Self, TypeVar

from pydantic import Field

from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    Digest,
    Document,
    FrameRange,
    Identifier,
    after_validator,
)
from src.tasks.base.annotation.plan import ProductPlan

Split = Literal["train", "val", "test"]
_M = TypeVar("_M")


class _Validator(Protocol):
    def __call__(self, function: Callable[[_M], _M]) -> Callable[[_M], _M]: ...


_after: _Validator = after_validator


class SourceSplit(Document):
    source_id: Digest
    split: Split


class SourcePartition(Document):
    """Freeze an ID-only allocation rule before collecting replacement sources."""

    method: Literal["ranked_source_hash"] = "ranked_source_hash"
    seed: str = Field(min_length=1)
    train_weight: int = Field(gt=0)
    validation_weight: int = Field(gt=0)
    test_weight: int = Field(gt=0)


class BallPublicationPolicy(Document):
    jpeg_quality: Literal[90] = 90
    source_splits: tuple[SourceSplit, ...]
    source_partition: SourcePartition | None = None

    @_after
    def unique_sources(self) -> Self:
        if self.source_partition is not None and self.source_splits:
            raise ValueError(
                "Choose explicit source splits or a source partition recipe"
            )
        if len({s.source_id for s in self.source_splits}) != len(self.source_splits):
            raise ValueError("publication source splits must be unique")
        return self


class LegacySourceGroup(Document):
    """Explicitly bridge old source/group names to fixed-evaluation identities."""

    source: Literal["tracknet", "meiji", "chat_annotation"]
    group_id: str = Field(min_length=1)
    source_id: Digest


class LegacyClipRange(Document):
    """Explicit source-frame interval for an imported chat-annotation clip."""

    store_clip_id: str = Field(min_length=1)
    source_range: FrameRange


class WebPublication(Document):
    """Immutable receipt attachment. Images and annotations stay in the Web root."""

    digest: Digest
    request_id: Digest
    previous_digest: Digest | None
    clip_ids: tuple[str, ...]
    reused_ids: tuple[Digest, ...]


class PublishRequest(Document):
    plan: ArtifactRef
    product: Identifier
    adoptions: tuple[ArtifactRef, ...] = Field(min_length=1)

    @_after
    def unique_adoptions(self) -> Self:
        digests = [a.digest for a in self.adoptions]
        if digests != sorted(set(digests)):
            raise ValueError("adoption receipts must be unique and sorted by digest")
        return self


class SavedVideoAnnotation(Document):
    """A saved revision and its independently registered blank input."""

    context: ArtifactRef
    annotation: ArtifactRef


class VideoPublishRequest(Document):
    """Explicit output selection for a complete local annotation plan.

    LocalAnnotationPlan deliberately has no model, learning recipe or products.
    """

    plan: ArtifactRef
    output: ProductPlan
    annotations: tuple[SavedVideoAnnotation, ...] = Field(min_length=1)

    @property
    def product(self) -> str:
        return str(self.output.product)

    @property
    def adoptions(self) -> tuple[ArtifactRef, ...]:
        # Completed judgments are trusted directly, without a legacy QA seal.
        return ()

    @_after
    def unique_annotations(self) -> Self:
        keys = [a.context.digest for a in self.annotations]
        if keys != sorted(set(keys)):
            raise ValueError(
                "video annotation contexts must be unique and digest sorted"
            )
        return self


class MigratedVideoAnnotation(Document):
    """A converter result, pinned decoder input, original v2, and native images."""

    expected_input: ArtifactRef
    annotation: ArtifactRef
    original: ArtifactRef
    migration: ArtifactRef
    manifest: ArtifactRef
    source_media: ArtifactRef


class MigrationPublishRequest(Document):
    """Publish the exact selected migration set without creating annotation work.

    The immutable request is the complete input selection. It has no worker,
    execution/resource budget, or implicit collection of unrelated inputs.
    """

    output: ProductPlan
    annotations: tuple[MigratedVideoAnnotation, ...] = Field(min_length=1)

    @property
    def product(self) -> str:
        return str(self.output.product)

    @property
    def adoptions(self) -> tuple[ArtifactRef, ...]:
        return ()

    @_after
    def unique_annotations(self) -> Self:
        keys = [a.expected_input.digest for a in self.annotations]
        if keys != sorted(set(keys)):
            raise ValueError("migration inputs must be unique and digest sorted")
        return self
