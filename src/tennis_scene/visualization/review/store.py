"""Read only the component artifacts adopted by one scene index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.pipeline.storage.scene_index import (
    has_scene_index_schema,
    read_component_descriptor,
)
from src.tennis_scene.pipeline.storage.scene_pointers import stable_scene_pointers
from src.tennis_scene.pipeline.storage.scene_source import scene_video_path


class StoreReader:
    """Read a saved ``scene.json`` without inference, output directories or writes.

    Payloads retain their stored schema. Consumers select supported schema/versions
    from the returned descriptor; this reader never converts historical artifacts.
    """

    def __init__(self, index: Path, *, document: dict[str, Any] | None = None) -> None:
        self.index_path = index.resolve()
        self.root = self.index_path.parent
        self._live = document is None
        if document is None:
            document = self._read_live_index()
        self.document = document
        if not has_scene_index_schema(document):
            raise ValueError("Unsupported scene index schema")
        self.source = document["source"]
        self.source_sha256 = str(document["source_sha256"])
        self.camera_ids = tuple(video["camera_id"] for video in self.source["videos"])
        self.videos = {
            video["camera_id"]: scene_video_path(self.root, self.source["clip_id"], video["camera_id"], video["path"])
            for video in self.source["videos"]
        }
        self.frame_count = int(self.source["videos"][0]["num_frames"])
        self.size = (int(self.source["videos"][0]["width"]), int(self.source["videos"][0]["height"]))
        self.references: dict[str, dict[str, Any]] = document["artifacts"]
        self._active_by_artifact = {reference["artifact_id"]: node for node, reference in self.references.items()}
        self._staleness: dict[str, tuple[str, ...]] = {}

    def _read_live_index(self) -> dict[str, Any]:
        with stable_scene_pointers(self.root):
            document: dict[str, Any] = json.loads(self.index_path.read_text(encoding="utf-8"))
        return document

    def assert_unchanged(self) -> None:
        """Verify that a live index was not replaced while reading its artifacts."""
        if self._live and self._read_live_index() != self.document:
            raise ValueError(f"Scene index changed during loading: {self.index_path}")

    def descriptor(self, node: str) -> dict[str, Any]:
        """Return the descriptor after verifying its path, checksum and index entry."""
        descriptor: dict[str, Any] = read_component_descriptor(self.root, self.references[node], node=node, source_sha256=self.source_sha256)
        return descriptor

    def payload(self, node: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return ``(payload, descriptor)`` after verifying stored array checksums."""
        reference = self.references[node]
        descriptor = self.descriptor(node)
        location = (self.root / reference["path"]).resolve().parent
        payload = unpack_value(descriptor["payload"], location, descriptor["arrays"])
        if not isinstance(payload, dict):
            raise TypeError(f"{node} must have a structured component payload")
        return payload, descriptor

    def stale_dependencies(self, node: str, ancestors: frozenset[str] = frozenset()) -> tuple[str, ...]:
        """Do not show descendants of an artifact superseded in scene.json."""
        if node in self._staleness:
            return self._staleness[node]
        if node in ancestors:
            raise ValueError(f"Cyclic component artifact dependencies at {node}")
        descriptor = self.descriptor(node)
        reasons: list[str] = []
        for port, dependency in descriptor["dependencies"].items():
            producer = self._active_by_artifact.get(dependency["artifact_id"])
            if producer is None:
                reasons.append(f"{port}: upstream artifact {dependency['artifact_id'][:12]} was superseded")
            elif self.references[producer] != dependency:
                reasons.append(f"{port}: upstream artifact reference disagrees with the adopted index")
            elif self.stale_dependencies(producer, ancestors | {node}):
                reasons.append(f"{port}: upstream component {producer} is stale")
        result = tuple(reasons)
        self._staleness[node] = result
        return result
