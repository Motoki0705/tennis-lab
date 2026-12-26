"""Durable artifact stores shared by training and workflow code."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .contracts import ArtifactStore, ArtifactStoreError
from .google_drive import GoogleDriveArtifactStore
from .local import LocalArtifactStore
from .rclone import RcloneArtifactStore

if TYPE_CHECKING:
    from .snapshots import RcloneSnapshotStore

__all__ = [
    "ArtifactStore",
    "ArtifactStoreError",
    "GoogleDriveArtifactStore",
    "LocalArtifactStore",
    "RcloneArtifactStore",
    "RcloneSnapshotStore",
]


def __getattr__(name: str) -> type[RcloneSnapshotStore]:
    """Load snapshots on request: they need PyTorch, and saving must not.

    The worker on a Colab VM has only the standard library.
    """
    if name != "RcloneSnapshotStore":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    store: type[RcloneSnapshotStore] = import_module(
        ".snapshots", __name__
    ).RcloneSnapshotStore
    globals()[name] = store
    return store
