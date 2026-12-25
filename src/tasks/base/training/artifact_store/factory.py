"""Construct artifact stores from the strict shared training config."""

from __future__ import annotations

import json
import os
from pathlib import Path

from src.tasks.base.configuration import ArtifactStoreConfig
from src.utils.artifact_store import (
    ArtifactStore,
    GoogleDriveArtifactStore,
    LocalArtifactStore,
    RcloneArtifactStore,
)


def build_artifact_store(
    config: ArtifactStoreConfig,
    *,
    local_root: Path,
) -> ArtifactStore:
    """Build the explicitly selected store without fallback between backends."""
    expected_value = os.environ.get("TENNIS_COLAB_ARTIFACT_ROOTS")
    if expected_value is not None:
        expected = json.loads(expected_value)
        if (
            not isinstance(expected, list)
            or not expected
            or not all(isinstance(item, str) for item in expected)
        ):
            raise RuntimeError(
                "TENNIS_COLAB_ARTIFACT_ROOTS must name the declared Drive output roots"
            )
        actual = f"{config.remote}:{config.remote_root}"
        if config.mode != "google_drive" or actual not in expected:
            raise RuntimeError(
                "Colab runner output requires run.artifact_store.mode=google_drive and "
                f"a declared Drive root, one of {expected}; got mode={config.mode} and "
                f"{actual}. Colab ends a GPU VM on which rclone transfers something"
            )
    if config.mode == "local":
        return LocalArtifactStore(local_root)
    config_value = os.environ.get("RCLONE_CONFIG")
    if not config_value:
        raise RuntimeError(
            f"run.artifact_store.mode={config.mode} requires the RCLONE_CONFIG "
            "environment variable"
        )
    assert config.remote is not None
    assert config.remote_root is not None
    stores: dict[str, type[GoogleDriveArtifactStore | RcloneArtifactStore]] = {
        "google_drive": GoogleDriveArtifactStore,
        "rclone": RcloneArtifactStore,
    }
    return stores[config.mode](
        local_root,
        remote=config.remote,
        remote_root=config.remote_root,
        config_path=Path(config_value),
    )
