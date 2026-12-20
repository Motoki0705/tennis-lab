"""A verified snapshot is a coherent generation, not a successful copy command."""

from __future__ import annotations

import pytest

from src.utils.artifact_store import ArtifactStoreError
from tests.support.artifact_snapshots import FilesystemStore
from tests.support.artifact_snapshots import store as store


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/b", ".", ".."])
def test_generation_cannot_escape_its_remote_root(store: FilesystemStore, name: str) -> None:
    with pytest.raises(ArtifactStoreError):
        store.publish(name)


def test_snapshot_refuses_local_symlinks(store: FilesystemStore) -> None:
    (store.local_root / "alias").symlink_to(store.local_root / "latest.json")
    with pytest.raises(ArtifactStoreError, match="symlink"):
        store.publish("unsafe")


@pytest.mark.parametrize("include", [["missing"], ["latest.json", "latest.json"], []])
def test_invalid_file_selection_is_rejected(store: FilesystemStore, include: list[str]) -> None:
    with pytest.raises(ArtifactStoreError):
        store.publish("invalid", include=include)
