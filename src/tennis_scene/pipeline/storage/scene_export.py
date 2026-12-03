"""Immutable integrated-scene exports recorded in a clip store index."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.archive import load_scene_result, save_scene_result
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
from src.tennis_scene.schema import SceneResult
from src.utils.checksum import dual_sha256
from src.utils.inference_recording import measured, temporary_directory
from src.utils.io import json_value


def validate_scene_reference(scene: SceneResult, reference: ArtifactRef) -> None:
    """Require the scene payload to match its published artifact contract."""
    version = scene.schema_version
    if reference.schema != "scene_result" or type(reference.version) is not int or reference.version != version:
        raise ValueError(
            f"SceneResult v{version} requires a scene_result v{version} artifact, "
            f"got {reference.schema} version {reference.version!r}"
        )


def write_scene_archive_extension(
    base: Path,
    path: Path,
    *,
    arrays: Mapping[str, NDArray[Any]],
    metadata: dict[str, Any],
) -> None:
    """Append new NPY members to an archive copy in a private staging directory."""
    metadata_text = json.dumps(metadata, ensure_ascii=False, indent=2)
    shutil.copyfile(base, path)
    with ZipFile(path, "a", compression=ZIP_DEFLATED) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or any(f"{name}.npy" in names for name in arrays):
            raise ValueError(f"Base archive has duplicate or already present members: {base}")
        for name, value in arrays.items():
            with archive.open(f"{name}.npy", "w") as member:
                np.lib.format.write_array(member, value, allow_pickle=False)
    path.with_suffix(".metadata.json").write_text(metadata_text, encoding="utf-8")


def verify_scene_archive_extension(
    base: Path, derived: Path, *, added_fields: tuple[str, ...], require_all: bool = True
) -> int:
    """Compare every original NPY member byte for byte and check the field inventory."""
    with ZipFile(base) as old, ZipFile(derived) as new:
        original, current = set(old.namelist()), set(new.namelist())
        added = current - original
        allowed = {f"{name}.npy" for name in added_fields}
        if (
            len(original) != len(old.namelist())
            or len(current) != len(new.namelist())
            or not original <= current
            or not added
            or not added <= allowed
            or (require_all and added != allowed)
        ):
            raise ValueError(f"Derived NPZ has unexpected or duplicate members: {derived}")
        for name in sorted(original):
            with old.open(name) as before, new.open(name) as after:
                while block := before.read(4 * 1024**2):
                    if block != after.read(len(block)):
                        raise ValueError(f"Derived NPZ changed original array {name}: {derived}")
                if after.read(1):
                    raise ValueError(f"Derived NPZ changed the size of original array {name}: {derived}")
    return len(original)


def validate_scene_export(scene: SceneResult, path: Path) -> None:
    """An immutable export must still contain the scene being published."""
    saved = load_scene_result(path)
    for field in fields(SceneResult):
        expected, actual = getattr(scene, field.name), getattr(saved, field.name)
        if isinstance(expected, np.ndarray):
            equal = (
                isinstance(actual, np.ndarray)
                and expected.dtype == actual.dtype
                and np.array_equal(
                    expected.view(f"V{expected.itemsize}"), actual.view(f"V{actual.itemsize}"),
                )
            )
        elif field.name == "metadata":
            equal = json_value(expected) == json_value(actual)
        else:
            equal = expected == actual
        if not equal:
            raise ValueError(f"Scene export disagrees with reconstructed field {field.name}")


def write_scene_export(
    scene: SceneResult, destination: Path, *,
    save: Callable[[SceneResult, Path], None] | None = None,
) -> None:
    """Create an archive directory once under the caller's publication lock."""
    destination.parent.mkdir(exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".writing-", dir=destination.parent))
    writer = save_scene_result if save is None else save
    try:
        with temporary_directory(temporary):
            writer(scene, temporary / "scene.npz")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def stage_scene_export(store: ClipStore) -> tempfile.TemporaryDirectory[str]:
    parent = store.root / "exports"
    parent.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=".writing-", dir=parent)


def _record_scene_export(
    store: ClipStore, reference: ArtifactRef, *, node: str,
    create: Callable[[Path], None], validate: Callable[[Path], None],
) -> Path:
    destination = store.root / "exports" / reference.artifact_id
    scene_path = destination / "scene.npz"
    inputs = {node: reference}

    def prepare() -> None:
        if destination.exists():
            current = json.loads(store.index_path.read_text())["exports"].get("scene")
            if current is not None and current.get("inputs") == json_value(inputs):
                # Never bless changed bytes by replacing the previously recorded checksum.
                indexed_scene_path(store.index_path)
            validate(scene_path)
        else:
            create(destination)

    store.record_export("scene", {"scene": scene_path, "metadata": destination / "scene.metadata.json"},
        inputs, prepare=prepare)
    return scene_path


@measured("save")
def export_scene(
    store: ClipStore, scene: SceneResult, reference: ArtifactRef, *, node: str,
    save: Callable[[SceneResult, Path], None] | None = None,
) -> Path:
    """Write an immutable archive and publish it under the clip lock."""
    validate_scene_reference(scene, reference)
    return _record_scene_export(store, reference, node=node,
        create=lambda destination: write_scene_export(scene, destination, save=save),
        validate=lambda path: validate_scene_export(scene, path))


@measured("save")
def adopt_scene_export(
    store: ClipStore, reference: ArtifactRef, staging: Path, *, node: str, checksums: Mapping[str, str],
) -> Path:
    """Install files written by a worker, after checking their bytes and lineage."""
    if staging.parent != store.root / "exports" or not staging.name.startswith(".writing-"):
        raise ValueError("Invalid scene export staging directory")

    def check_worker_files() -> None:
        names = ("scene.npz", "scene.metadata.json")
        if set(checksums) != set(names) or any(dual_sha256(staging / name) != checksums[name] for name in names):
            raise ValueError(f"Worker scene export changed during publication: {node}")

    def create(destination: Path) -> None:
        check_worker_files()
        os.replace(staging, destination)

    def validate(path: Path) -> None:
        check_worker_files()
        validate_scene_export(load_scene_result(staging / "scene.npz"), path)

    return _record_scene_export(store, reference, node=node, create=create, validate=validate)
