"""Legacy import for conversion of archived player pose inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import Field

from src.tasks.ball_detection.data.clip_identity import clip_semantic_digest
from src.tasks.ball_detection.data.store import (
    SCHEMA_VERSION,
    BallFrameStore,
    shard_name,
)
from src.tasks.base.annotation.artifacts import (
    data_reference as _data_reference,
)
from src.tasks.base.annotation.artifacts import (
    read_document,
    verify_reference,
    write_document,
)
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    Digest,
    Document,
    content_digest,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.storage.catalog import StorageCatalog
from src.tasks.base.annotation.storage.references import protection

from .contracts import LegacyClipRange, LegacySourceGroup, Split, _after


class SnapshotClip(Document):
    clip_id: Digest
    canonical_clip_id: Digest | None
    store_clip_id: str = Field(min_length=1)
    source_id: Digest
    split: Split
    semantic_digest: Digest
    shard: ArtifactRef


class BallSnapshot(Document):
    schema_version: Literal["ball.snapshot.v1"] = "ball.snapshot.v1"
    index: ArtifactRef
    metadata: ArtifactRef
    clips: tuple[SnapshotClip, ...] = Field(min_length=1)
    # None is an explicitly imported v1 baseline, never an adopted snapshot.
    request: ArtifactRef | None
    legacy_groups: tuple[LegacySourceGroup, ...]

    @_after
    def identities(self) -> Self:
        if (
            self.index.role != "data"
            or self.metadata.role != "data"
            or any(c.shard.role != "data" for c in self.clips)
        ):
            raise ValueError(
                "snapshot index, metadata and shards must be data artifacts"
            )
        if len({c.clip_id for c in self.clips}) != len(self.clips) or len(
            {c.store_clip_id for c in self.clips}
        ) != len(self.clips):
            raise ValueError("snapshot clip identities must be unique")
        canonical_ids = [c.canonical_clip_id for c in self.clips if c.canonical_clip_id]
        if len(set(canonical_ids)) != len(canonical_ids):
            raise ValueError("snapshot canonical clip identities must be unique")
        if bool(self.legacy_groups) != (self.request is None):
            raise ValueError(
                "snapshot must declare either a legacy import or a publication request"
            )
        return self


def validate_snapshot(
    layout: AnnotationLayout,
    snapshot: BallSnapshot,
    *,
    staging: Path | None = None,
) -> BallFrameStore:
    """Staging is only used by the publisher, with final paths pinned in the manifest."""
    destination = layout.artifact_path(snapshot.index).parent
    if (
        snapshot.index.path
        != snapshot.metadata.path.removesuffix("metadata.json") + "index.npz"
    ):
        raise ValueError("snapshot index/metadata must share the store directory")
    if Path(snapshot.metadata.path).name != "metadata.json":
        raise ValueError("snapshot metadata filename is invalid")
    for reference in (
        snapshot.index,
        snapshot.metadata,
        *(c.shard for c in snapshot.clips),
    ):
        source = layout.artifact_path(reference)
        if not source.is_relative_to(destination):
            raise ValueError("snapshot file escapes its store directory")
        if staging is None:
            verify_reference(layout, reference)
        else:
            candidate = staging / source.relative_to(destination)
            # The same data-root/symlink boundary applies to in-progress files.
            if _data_reference(layout, candidate).model_dump(
                exclude={"path"}
            ) != reference.model_dump(exclude={"path"}):
                raise ValueError("staging snapshot file hash or size changed")
    store = BallFrameStore(staging or destination)
    if len(store.clips) != len(snapshot.clips):
        raise ValueError("snapshot membership differs from the store")
    splits: dict[str, str] = {}
    for clip, identity in zip(store.clips, snapshot.clips, strict=True):
        if (clip.clip_id, clip.split, clip_semantic_digest(store, clip)) != (
            identity.store_clip_id,
            identity.split,
            identity.semantic_digest,
        ):
            raise ValueError("snapshot clip labels, timeline or split changed")
        expected = destination / store.image_path(clip).relative_to(store.directory)
        if layout.artifact_path(identity.shard) != expected:
            raise ValueError("snapshot clip refers to the wrong RGB shard")
        video = store.video_frames.get(clip.clip_id)
        if video and (identity.shard.digest, identity.shard.size_bytes) != (
            video.media_sha256,
            video.media_bytes,
        ):
            raise ValueError("snapshot video hash differs from its storage contract")
        if splits.setdefault(identity.source_id, identity.split) != identity.split:
            raise ValueError("snapshot splits one source across partitions")
        if (
            store.target_semantics == "active_ball"
            and identity.source_id != clip.group_id
        ):
            raise ValueError(
                "snapshot source differs from its original recording group"
            )
        if (
            store.target_semantics == "active_ball"
            and identity.shard.digest != clip.media_sha256
        ):
            raise ValueError(
                "snapshot images differ from the registered native JPEG archive"
            )
    return store


def load_snapshot(
    layout: AnnotationLayout, reference: ArtifactRef
) -> tuple[BallSnapshot, BallFrameStore]:
    snapshot = read_document(layout, reference, BallSnapshot)
    return snapshot, validate_snapshot(layout, snapshot)


def freeze_legacy_store(
    layout: AnnotationLayout,
    directory: Path,
    groups: tuple[LegacySourceGroup, ...],
    *,
    clip_ranges: tuple[LegacyClipRange, ...] = (),
) -> ArtifactRef:
    """Pin a v1 baseline without rewriting it or inventing canonical source IDs."""
    index = _data_reference(layout, directory / "index.npz")
    metadata = _data_reference(layout, directory / "metadata.json")
    store = BallFrameStore(directory)
    if store.metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            "only a v1 baseline may be imported; reuse an adopted snapshot manifest"
        )
    mapping = {(g.source, g.group_id): g.source_id for g in groups}
    if len(mapping) != len(groups) or set(mapping) != {
        (c.source, c.group_id) for c in store.clips
    }:
        raise ValueError(
            "legacy source bindings must cover each stored group exactly once"
        )
    ranges = {c.store_clip_id: c.source_range for c in clip_ranges}
    if len(ranges) != len(clip_ranges) or set(ranges) != {
        c.clip_id for c in store.clips if c.source == "chat_annotation"
    }:
        raise ValueError(
            "legacy clip ranges must cover each chat_annotation clip exactly once"
        )
    for clip in store.clips:
        if clip.clip_id in ranges:
            interval = ranges[clip.clip_id]
            if interval.stop - interval.start != clip.frame_count:
                raise ValueError(
                    "legacy source range must match the stored frame count"
                )
    snapshot = BallSnapshot(
        index=index,
        metadata=metadata,
        request=None,
        legacy_groups=tuple(sorted(groups, key=lambda g: (g.source, g.group_id))),
        clips=tuple(
            SnapshotClip(
                clip_id=content_digest(["legacy_ball_clip", c.source, c.clip_id]),
                canonical_clip_id=content_digest(
                    [mapping[c.source, c.group_id], ranges[c.clip_id].model_dump()]
                )
                if c.clip_id in ranges
                else None,
                store_clip_id=c.clip_id,
                source_id=mapping[c.source, c.group_id],
                split=c.split,
                semantic_digest=clip_semantic_digest(store, c),
                shard=_data_reference(
                    layout, directory / "shards" / shard_name(c.index)
                ),
            )
            for c in store.clips
        ),
    )
    validate_snapshot(layout, snapshot)
    result: ArtifactRef = write_document(
        layout,
        layout.path("campaigns", "imported-ball-snapshots", snapshot.sha256 + ".json"),
        snapshot,
    )
    StorageCatalog(layout).protect(
        protection(
            layout,
            identity="snapshot-v1-" + result.digest,
            kind="publication",
            reason="explicitly frozen ball baseline and every native store file",
            roots=(result,),
            documents=(snapshot,),
        )
    )
    return result
