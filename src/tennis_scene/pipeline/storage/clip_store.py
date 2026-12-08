"""Immutable component artifacts; scene.json is the clip's published index."""

from __future__ import annotations

import fcntl
import json
import math
import os
import sys
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast

import numpy as np
import torch

from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, verified_array_path
from src.tennis_scene.pipeline.storage.scene_index import (
    COMPONENT_SCHEMA,
    COMPONENT_VERSION,
    SCENE_INDEX_SCHEMA,
    SCENE_INDEX_VERSION,
    assert_current_component_lineage,
    has_scene_index_schema,
    read_component_descriptor,
)
from src.tennis_scene.pipeline.storage.scene_pointers import (
    require_stable_scene_pointers,
)
from src.tennis_scene.pipeline.storage.scene_source import scene_source_document
from src.utils.checksum import FileIntegrityError, dual_sha256
from src.utils.inference_recording import measured, span, temporary_directory
from src.utils.io import json_value, write_json_atomic

OutputT = TypeVar("OutputT")
OutputCo = TypeVar("OutputCo", covariant=True)


class ArtifactReader(Protocol[OutputCo]):
    @property
    def output_type(self) -> type[OutputCo]: ...
    def load(self, payload: Any, directory: Path, arrays: Mapping[str, Any]) -> OutputCo: ...


@dataclass(frozen=True)
class ArtifactRef:
    artifact_id: str
    path: str
    sha256: str
    schema: str
    version: int
    execution_key: str


def artifact_memory_bytes(value: Any) -> int:
    """Estimate retained objects, including array/tensor storage and mapped pages."""
    seen: set[int] = set()

    def size(item: Any) -> int:
        if id(item) in seen:
            return 0
        seen.add(id(item))
        header = sys.getsizeof(item)
        if isinstance(item, np.ndarray):
            if isinstance(item.base, np.ndarray):
                return header + size(item.base)
            return max(header, int(item.nbytes)) if item.flags.owndata else header + int(item.nbytes)
        if isinstance(item, torch.Tensor):
            return header + int(item.untyped_storage().nbytes())
        if is_dataclass(item) and not isinstance(item, type):
            return header + sum(size(getattr(item, f.name)) for f in fields(item))
        if isinstance(item, Mapping):
            return header + sum(size(k) + size(v) for k, v in item.items())
        if isinstance(item, (list, tuple)):
            return header + sum(size(element) for element in item)
        return header

    return size(value)


class ClipStoreCache:
    """One byte-limited LRU shared by all stores in a video plan."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.bytes = self.peak_bytes = 0
        self._values: OrderedDict[tuple[Path, str], tuple[Any, int]] = OrderedDict()

    def get(self, key: tuple[Path, str]) -> Any:
        if key in self._values:
            self._values.move_to_end(key)
            return self._values[key][0]
        return None

    def remember(self, key: tuple[Path, str], value: Any) -> None:
        if not self.max_bytes:
            return
        self.discard(key)
        size = artifact_memory_bytes(value) + sys.getsizeof(key) + sys.getsizeof(key[1])
        if size > self.max_bytes:
            return
        while self.bytes + size > self.max_bytes:
            self.bytes -= self._values.popitem(last=False)[1][1]
        self._values[key] = value, size
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def discard(self, key: tuple[Path, str]) -> None:
        previous = self._values.pop(key, None)
        if previous is not None:
            self.bytes -= previous[1]


def _component_name(node: str) -> str:
    parts = node.split("/")
    if not parts or any(not p or p in (".", "..") or not all(c.isalnum() or c in "_-" for c in p) for p in parts):
        raise ValueError(f"Invalid component node: {node}")
    return parts[0]


@contextmanager
def clip_store_lock(root: Path) -> Iterator[None]:
    """Use the same publication lock for components, exports and dataset markers."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".scene.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class ClipArtifactReader:
    """Read immutable artifacts by reference, without opening an index for writing."""

    def __init__(self, root: Path, source_key: str, *, memory_entries: int = 0,
                 shared_cache: ClipStoreCache | None = None) -> None:
        self.root = root.resolve()
        self.source_key = source_key
        self.memory_entries = memory_entries
        self.shared_cache = shared_cache
        self._memory: OrderedDict[str, Any] = OrderedDict()

    def _path(self, relative: str) -> Path:
        result = (self.root / relative).resolve()
        if not result.is_relative_to(self.root):
            raise ValueError("Artifact path escapes clip store")
        return result

    def descriptor(self, reference: ArtifactRef) -> dict[str, Any]:
        document: dict[str, Any] = read_component_descriptor(
            self.root, json_value(reference), node=None, source_sha256=self.source_key,
        )
        return document

    @measured("artifact_load")
    def load(self, reference: ArtifactRef, codec: ArtifactReader[OutputT], *,
             reserve: Callable[[int], None] | None = None) -> OutputT:
        descriptor = self.descriptor(reference)
        arrays = descriptor["arrays"]
        directory = self._path(reference.path).parent
        if reserve is not None:
            # Charge the mappings, restored metadata and temporary buffers
            # before the codec maps/copies arrays and validates their values.
            array_bytes = sum(math.prod(item["shape"]) * np.dtype(item["dtype"]).itemsize
                              for item in arrays.values())
            reserve(2 * (array_bytes + artifact_memory_bytes(descriptor["payload"])))
        artifact_id = reference.artifact_id
        shared_key = (self.root, artifact_id)
        if self.shared_cache is not None:
            value = self.shared_cache.get(shared_key)
            cached = value is not None
        else:
            cached = artifact_id in self._memory
            value = self._memory.get(artifact_id)
            if cached:
                self._memory.move_to_end(artifact_id)
        if cached:
            if not isinstance(value, codec.output_type):
                raise TypeError("Cached artifact output contract mismatch")
            # An existing mmap can reflect writes to its backing files.
            try:
                for name in arrays:
                    verified_array_path(directory, name, arrays)
            except (FileIntegrityError, ValueError, OSError):
                if self.shared_cache is not None:
                    self.shared_cache.discard(shared_key)
                else:
                    del self._memory[artifact_id]
                raise
            return value
        value = codec.load(descriptor["payload"], directory, arrays)
        self._remember(artifact_id, value)
        return value

    def _remember(self, key: str, value: Any) -> None:
        if self.shared_cache is not None:
            self.shared_cache.remember((self.root, key), value)
            return
        self._memory[key] = value
        while len(self._memory) > max(0, self.memory_entries):
            self._memory.popitem(last=False)

class ClipStore(ClipArtifactReader):
    """Disk is authoritative; bounded in-memory entries never change semantics."""

    def __init__(self, root: Path, source: Mapping[str, Any], *, memory_entries: int = 8,
                 shared_cache: ClipStoreCache | None = None, defer_adoption: bool = False) -> None:
        self.source = scene_source_document(root.resolve(), source)
        super().__init__(root, document_digest(self.source), memory_entries=memory_entries, shared_cache=shared_cache)
        self.root.mkdir(parents=True, exist_ok=True)
        self._staged_index: dict[str, Any] | None = None
        self._base_index: str | None = None
        with self._lock():
            if defer_adoption:
                require_stable_scene_pointers(self.root)
            if not self.index_path.exists():
                write_json_atomic(self.index_path, {"schema": SCENE_INDEX_SCHEMA, "schema_version": SCENE_INDEX_VERSION, "source": self.source,
                    "source_sha256": self.source_key, "revision": 0, "artifacts": {}, "exports": {}})
            snapshot = self.index_path.read_bytes().decode("utf-8")
            index = self._decode_index(snapshot)
            if defer_adoption:
                self._base_index = snapshot
                self._staged_index = index

    @property
    def index_path(self) -> Path:
        return self.root / "scene.json"

    @contextmanager
    def _lock(self) -> Iterator[None]:
        with clip_store_lock(self.root):
            yield

    def _decode_index(self, snapshot: str) -> dict[str, Any]:
        value = json.loads(snapshot)
        if not has_scene_index_schema(value) or value.get("source_sha256") != self.source_key:
            raise ValueError("Clip store source/schema mismatch; use a separate clip store")
        return cast(dict[str, Any], value)

    def _index(self) -> dict[str, Any]:
        if self._staged_index is not None:
            return self._staged_index
        return self._decode_index(self.index_path.read_text(encoding="utf-8"))

    def _save_index(self, index: dict[str, Any]) -> None:
        if self._staged_index is None:
            write_json_atomic(self.index_path, index)
        else:
            self._staged_index = index

    def staged_index_for_publication(self, live: str) -> dict[str, Any]:
        """Check the original live index under the caller's publication lock."""
        if self._staged_index is None or live != self._base_index:
            raise ValueError(f"Live clip index changed since the publication was staged: {self.root}")
        return deepcopy(self._staged_index)

    def references(self) -> dict[str, ArtifactRef]:
        return {key: ArtifactRef(**value) for key, value in self._index()["artifacts"].items()}

    def active(self, node: str) -> ArtifactRef | None:
        _component_name(node)
        return self.references().get(node)

    def stage_artifact(self, node: str) -> tempfile.TemporaryDirectory[str]:
        """Leave a private same-filesystem directory for the caller to clean up."""
        parent = self.root / "components" / _component_name(node)
        parent.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix=".writing-", dir=parent)

    @measured("publication")
    def publish(self, node: str, value: OutputT, codec: ArtifactCodec[OutputT], *, schema: str,
                version: int, identity: Mapping[str, Any], dependencies: Mapping[str, ArtifactRef],
                provenance: Mapping[str, Any], adopt: bool = True) -> ArtifactRef:
        """Write an immutable artifact, optionally installing its reference in the index."""
        with self.stage_artifact(node) as directory:
            staging = Path(directory)
            reference = prepare_artifact(staging, node, value, codec, schema=schema, version=version,
                source_key=self.source_key, identity=identity, dependencies=dependencies, provenance=provenance)
            return self._install_artifact(staging, node, reference, adopt=adopt)

    @measured("publication")
    def adopt_artifact(self, staging: Path, node: str, reference: ArtifactRef, *,
                       schema: str, version: int, identity: Mapping[str, Any],
                       dependencies: Mapping[str, ArtifactRef]) -> ArtifactRef:
        """Check a worker's private files and admit them through the owning index."""
        return self._install_artifact(staging, node, reference, adopt=True,
            expected=(schema, version, document_digest(identity), json_value(dependencies)))

    def _install_artifact(self, staging: Path, node: str, reference: ArtifactRef, *, adopt: bool,
                          expected: tuple[str, int, str, Any] | None = None) -> ArtifactRef:
        component = _component_name(node)
        parent = self.root / "components" / component
        if staging.parent != parent or not staging.name.startswith(".writing-"):
            raise ValueError(f"Invalid staging directory for component: {node}")
        if len(reference.artifact_id) != 64 or any(c not in "0123456789abcdef" for c in reference.artifact_id):
            raise ValueError(f"Invalid artifact identifier: {node}")
        destination = parent / reference.artifact_id
        filename = f"{component}.json"
        if reference.path != str((destination / filename).relative_to(self.root)):
            raise ValueError(f"Worker artifact path does not match component: {node}")
        with self._lock():
            if adopt:
                require_stable_scene_pointers(self.root)
                index = self._index()
            if expected is not None:
                schema, version, execution_key, dependencies = expected
                document = read_component_descriptor(staging, {**json_value(reference), "path": filename},
                    node=node, source_sha256=self.source_key)
                if ((reference.schema, reference.version, reference.execution_key) != (schema, version, execution_key)
                        or document["execution_key"] != execution_key or document["dependencies"] != dependencies
                        or document_digest(document["identity"]) != execution_key
                        or document["status"] != "complete"
                        or document_digest({k: v for k, v in document.items() if k != "artifact_id"}) != reference.artifact_id):
                    raise ValueError(f"Worker artifact disagrees with the plan: {node}")
                if any(encoded not in index["artifacts"].values() for encoded in dependencies.values()):
                    raise ValueError(f"Cannot adopt an artifact with a superseded dependency: {node}")
                for name in document["arrays"]:
                    verified_array_path(destination if destination.exists() else staging, name, document["arrays"])
            if destination.exists():
                if (destination / filename).read_bytes() != (staging / filename).read_bytes():
                    raise ValueError("Artifact identity collision")
            else:
                os.replace(staging, destination)
            if adopt:
                encoded = json_value(reference)
                if index["artifacts"].get(node) != encoded:
                    # A scene only represents one complete lineage. Withdraw the
                    # pointer on change while keeping old export bytes immutable.
                    index["exports"].clear()
                index["artifacts"][node] = encoded
                index["revision"] += 1
                self._save_index(index)
        self._memory.pop(reference.artifact_id, None)
        return reference

    @measured("publication")
    def record_export(self, name: str, files: Mapping[str, Path], inputs: Mapping[str, ArtifactRef], *,
                      prepare: Callable[[], None] | None = None) -> None:
        """Prepare/validate files and adopt their checksums under one clip lock."""
        with self._lock():
            require_stable_scene_pointers(self.root)
            index = self._index()
            for node, reference in inputs.items():
                if index["artifacts"].get(node) != json_value(reference):
                    raise ValueError(f"Cannot export a superseded component artifact: {node}")
            assert_current_component_lineage(index, self.root, json_value(inputs))
            if prepare is not None:
                prepare()
            index["exports"][name] = {"files": {key: {"path": str(path.resolve().relative_to(self.root)), "sha256": dual_sha256(path)} for key, path in files.items()},
                "inputs": json_value(inputs)}
            index["revision"] += 1
            self._save_index(index)



def prepare_artifact(staging: Path, node: str, value: OutputT, codec: ArtifactCodec[OutputT], *,
                     schema: str, version: int, source_key: str, identity: Mapping[str, Any],
                     dependencies: Mapping[str, ArtifactRef], provenance: Mapping[str, Any]) -> ArtifactRef:
    """Encode the same immutable component files for local or worker execution."""
    component = _component_name(node)
    execution_key = document_digest(identity)
    with temporary_directory(staging), span("save", operation="artifact_codec"):
        payload, arrays = codec.dump(value, staging)
    document = {"schema": COMPONENT_SCHEMA, "schema_version": COMPONENT_VERSION, "node": node, "output_schema": schema,
        "output_version": version, "source_sha256": source_key, "execution_key": execution_key,
        "identity": json_value(identity), "dependencies": json_value(dependencies),
        "provenance": json_value(provenance), "payload": payload, "arrays": arrays, "status": "complete"}
    artifact_id = document_digest(document)
    document["artifact_id"] = artifact_id
    filename = f"{component}.json"
    path = staging / filename
    write_json_atomic(path, document)
    return ArtifactRef(artifact_id, str(Path("components") / component / artifact_id / filename),
        dual_sha256(path), schema, version, execution_key)
