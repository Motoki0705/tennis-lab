"""Resolve a published scene without guessing among component revisions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.tennis_scene.pipeline.storage.scene_pointers import (
    ScenePointerUpdateError,
    require_stable_scene_pointers,
    stable_scene_pointers,
)
from src.utils.checksum import dual_sha256

SCENE_INDEX_SCHEMA = "tennis_scene_index"
SCENE_INDEX_VERSION = 1
COMPONENT_SCHEMA = "component_artifact"
COMPONENT_VERSION = 1
COMPONENT_REFERENCE_KEYS = {"artifact_id", "execution_key", "path", "schema", "sha256", "version"}


def has_scene_index_schema(index: Mapping[str, Any]) -> bool:
    return (
        index.get("schema") == SCENE_INDEX_SCHEMA
        and type(index.get("schema_version")) is int
        and index["schema_version"] == SCENE_INDEX_VERSION
    )


def has_component_schema(descriptor: Mapping[str, Any]) -> bool:
    return (
        descriptor.get("schema") == COMPONENT_SCHEMA
        and type(descriptor.get("schema_version")) is int
        and descriptor["schema_version"] == COMPONENT_VERSION
    )


def read_component_descriptor(root: Path, reference: Mapping[str, Any], *, node: str | None, source_sha256: str) -> dict[str, Any]:
    """Read one component descriptor after checking its path, checksum and index entry.

    ``node=None`` skips the node-name check (a store reads by reference only).
    """
    path = (root / reference["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Component descriptor path/checksum mismatch: {node or reference['path']}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError(f"Component descriptor path/checksum mismatch: {node or reference['path']}")
    descriptor = json.loads(raw)
    if not isinstance(descriptor, dict):
        raise ValueError("Component descriptor must be an object")
    expected = (reference["artifact_id"], reference["schema"], reference["version"], source_sha256)
    actual = (descriptor.get("artifact_id"), descriptor.get("output_schema"), descriptor.get("output_version"), descriptor.get("source_sha256"))
    if actual != expected or (node is not None and descriptor.get("node") != node):
        raise ValueError(f"Component descriptor disagrees with the scene index: {node or reference['path']}")
    return descriptor


def assert_current_component_lineage(
    document: dict[str, Any], root: Path, inputs: dict[str, Any], *,
    file_checksums: Mapping[Path, str] | None = None,
    retained_files: set[Path] | None = None,
) -> set[str]:
    """Reject an old export even if its file checksum still matches."""
    artifacts = document.get("artifacts")
    if not isinstance(artifacts, dict) or not isinstance(inputs, dict) or not inputs:
        raise ValueError("Scene export has no component input lineage")
    checked: set[str] = set()
    visiting: set[str] = set()
    retained: dict[str, dict[str, Any]] = {}
    source_sha256 = str(document.get("source_sha256"))

    def check_arrays(reference: dict[str, Any], descriptor: dict[str, Any]) -> None:
        if retained_files is not None or file_checksums is not None:
            metadata = root / reference["path"]
            if retained_files is not None:
                retained_files.add(metadata)
            for name, array in descriptor["arrays"].items():
                path = metadata.parent / name
                if Path(name).name != name or (file_checksums is not None and file_checksums.get(path) != array["sha256"]):
                    raise ValueError(f"Component array checksum mismatch: {descriptor['node']}/{name}")
                if retained_files is not None:
                    retained_files.add(path)

    def check_retained(value: Any) -> None:
        if isinstance(value, dict):
            if not COMPONENT_REFERENCE_KEYS.issubset(value):
                for child in value.values():
                    check_retained(child)
                return
            path = value["path"]
            if path in retained:
                if retained[path] != value:
                    raise ValueError("Retained component references disagree")
                return
            descriptor = read_component_descriptor(root, value, node=None, source_sha256=source_sha256)
            retained[path] = value
            check_arrays(value, descriptor)
            check_retained(descriptor)
        elif isinstance(value, list):
            for child in value:
                check_retained(child)

    def visit(node: str) -> None:
        if node in checked:
            return
        if node in visiting:
            raise ValueError("Scene export contains cyclic component dependencies")
        visiting.add(node)
        reference = artifacts.get(node)
        if not isinstance(reference, dict):
            raise ValueError(f"Scene export missing active component: {node}")
        descriptor = read_component_descriptor(root, reference, node=node, source_sha256=source_sha256)
        check_arrays(reference, descriptor)
        # A match inventory includes the base of the multiview import as well as the active export.
        if (file_checksums is not None or retained_files is not None) and node == "multiview_scene_inputs":
            pins = descriptor.get("identity", {}).get("pins", {})
            legacy = pins.get("legacy_scene")
            if not isinstance(legacy, dict) or not COMPONENT_REFERENCE_KEYS.issubset(legacy):
                raise ValueError("Multiview scene inputs lack a retained scene reference")
            if descriptor.get("payload", {}).get("pins") != pins:
                raise ValueError("Multiview scene input references disagree with their identity")
            check_retained(legacy)
        dependencies = descriptor.get("dependencies")
        if not isinstance(dependencies, dict):
            raise ValueError(f"Scene export component has invalid dependencies: {node}")
        for dependency in dependencies.values():
            producers = [name for name, active in artifacts.items() if active == dependency]
            if len(producers) != 1:
                raise ValueError(f"Scene export references a superseded component dependency: {node}")
            visit(producers[0])
        visiting.remove(node)
        checked.add(node)

    for node, reference in inputs.items():
        if artifacts.get(node) != reference:
            raise ValueError(f"Scene export references a superseded component: {node}")
        visit(node)
    return checked


def _read_live_index(index_path: Path) -> dict[str, Any]:
    with stable_scene_pointers(index_path.parent):
        document: dict[str, Any] = json.loads(index_path.read_text())
    return document


def indexed_scene_path(index_path: Path, *, required_components: Mapping[str, Any] | None = None) -> Path:
    return resolve_indexed_scene(
        _read_live_index(index_path), index_path.parent.resolve(), required_components=required_components
    )


def resolve_indexed_scene(
    document: dict[str, Any], root: Path, *,
    required_components: Mapping[str, Any] | None = None,
    file_checksums: Mapping[Path, str] | None = None,
) -> Path:
    """Verify a scene index snapshot, including one staged for publication."""
    files = scene_export_files(
        document, root, required_components=required_components, file_checksums=file_checksums
    )
    for role, (path, expected) in files.items():
        digest = dual_sha256(path) if file_checksums is None else file_checksums.get(path)
        if digest != expected:
            raise ValueError(f"Scene export {role} path/checksum mismatch")
    return files["scene"][0]


def scene_export_files(
    document: dict[str, Any], root: Path, *,
    required_components: Mapping[str, Any] | None = None,
    file_checksums: Mapping[Path, str] | None = None,
) -> dict[str, tuple[Path, str]]:
    """Resolve the active export with its recorded checksums. The caller compares the files."""
    if not has_scene_index_schema(document):
        raise ValueError("Unsupported scene index schema")
    export = document.get("exports", {}).get("scene")
    if not isinstance(export, dict):
        raise ValueError("Clip has no completed scene export")
    inputs = export.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Scene export has no component input lineage")
    included = assert_current_component_lineage(document, root, inputs, file_checksums=file_checksums)
    for name, ref in (required_components or {}).items():
        if name not in included or document["artifacts"][name] != ref:
            raise ValueError(f"Scene export does not use the required component: {name}")
    files: dict[str, tuple[Path, str]] = {}
    for role in ("scene", "metadata"):
        record = export["files"][role]
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Scene export {role} path/checksum mismatch")
        files[role] = path, record["sha256"]
    if files["scene"][0].with_suffix(".metadata.json") != files["metadata"][0]:
        raise ValueError("Scene export sidecar mismatch")
    return files


def annotation_scene_path(directory: Path, marker: dict[str, Any], *, required_components: Mapping[str, Any] | None = None) -> Path:
    """Resolve the scene a dataset marker publishes through the clip's ``scene.json``.

    Only the component-store layout is readable. A marker without
    ``scene_index`` (the retired v1 layout that named ``scene.npz`` directly)
    is rejected; such a clip must be regenerated by the declared pipeline.
    """
    require_stable_scene_pointers(directory)
    if "scene_index" not in marker:
        raise ValueError("Annotation marker has no scene_index: the v1 layout is not readable; "
                         "regenerate the clip with src.tennis_scene.scripts.generate_dataset")
    if marker["scene_index"] != "scene.json":
        raise ValueError("Annotation marker scene_index must be 'scene.json'")
    relative = marker.get("scene_result")
    if not isinstance(relative, str) or not relative:
        raise ValueError("Annotation marker requires an explicit scene_result")
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()) or path.suffix != ".npz":
        raise ValueError("Annotation scene path escapes its publication or has an invalid suffix")
    index = _read_live_index(directory / "scene.json")
    if (
        index.get("exports", {}).get("scene") is None
        or resolve_indexed_scene(index, directory.resolve(), required_components=required_components)
        != path
    ):
        raise ScenePointerUpdateError(
            f"Annotation marker and scene index disagree in {directory}. Retry the read. "
            "If the mismatch persists, re-run the original publish command or "
            "restore the clip using its recorded publication receipt."
        )
    return path
