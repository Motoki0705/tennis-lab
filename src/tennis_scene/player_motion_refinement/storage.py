"""Publish and read the independent refined player artifact."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_motion_refinement.contracts import (
    NODE,
    SCHEMA,
    VERSION,
    RefinedPlayerMotion,
)
from src.utils.io import json_value

CODEC = ArtifactCodec(RefinedPlayerMotion)


def publish_motion(
    store: ClipStore,
    motion: RefinedPlayerMotion,
) -> ArtifactRef:
    if (
        store.source["clip_id"] != motion.timeline.clip_id
        or tuple(video["camera_id"] for video in store.source["videos"])
        != motion.timeline.camera_ids
        or store.references().keys() - {NODE}
    ):
        raise ValueError(
            "Refined motion requires a separate output store for the same clip"
        )
    # Raw inputs belong to other stores. Their hashes stay in provenance and
    # execution identity instead of becoming unresolved local dependencies.
    provenance: dict[str, Any] = json_value(motion.provenance)
    return store.publish(
        NODE,
        motion,
        CODEC,
        schema=SCHEMA,
        version=VERSION,
        identity={
            "schema": SCHEMA,
            "version": VERSION,
            "source_sha256": store.source_key,
            "config": json_value(motion.config),
            **provenance,
        },
        dependencies={},
        provenance=provenance,
    )


def read_motion(
    root: Path, reference: ArtifactRef | None = None
) -> RefinedPlayerMotion:
    """Read a pinned or active revision without creating or writing to a store."""
    root = root.resolve()
    index = json.loads((root / "scene.json").read_text())
    if (
        index["schema"] != "tennis_scene_index_v1"
        or document_digest(index["source"]) != index["source_sha256"]
    ):
        raise ValueError("Invalid refined motion store source")
    record = index["artifacts"][NODE] if reference is None else json_value(reference)
    if (record["schema"], record["version"]) != (SCHEMA, VERSION):
        raise ValueError("Unsupported refined player motion schema")
    descriptor = read_component_descriptor(
        root, record, node=NODE, source_sha256=index["source_sha256"]
    )
    if (
        descriptor["status"] != "complete"
        or descriptor["execution_key"] != record["execution_key"]
    ):
        raise ValueError("Incomplete refined player motion artifact")
    motion: RefinedPlayerMotion = CODEC.load(
        descriptor["payload"], (root / record["path"]).parent, descriptor["arrays"]
    )
    if json_value(motion.provenance) != descriptor["provenance"]:
        raise ValueError("Refined motion payload and descriptor provenance disagree")
    return motion
