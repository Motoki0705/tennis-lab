"""Tests for runner-owned artifact persistence integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from src.tasks.base.training.artifact_store import build_artifact_store
from src.tasks.base.training.runner import BaseTrainingRunner
from src.utils.artifact_store import (
    ArtifactStore,
    GoogleDriveArtifactStore,
    LocalArtifactStore,
    RcloneArtifactStore,
)
from src.utils.configuration import SemanticConfigurationError


def test_local_mode_builds_explicit_noop_backend(make_training_config: Any) -> None:
    config = OmegaConf.create(make_training_config())
    runtime = BaseTrainingRunner().validate_runtime_config(config)

    store = build_artifact_store(
        runtime.run.artifact_store,
        local_root=runtime.run.output_dir,
    )

    assert isinstance(store, LocalArtifactStore)
    assert store.enabled is False


def _remote(mode: str, remote_root: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "remote": "drive",
        "remote_root": remote_root,
        "sync_interval_seconds": 60,
    }


def _build(make_training_config: Any, artifact_store: dict[str, Any]) -> ArtifactStore:
    config = make_training_config(run={"artifact_store": artifact_store})
    runtime = BaseTrainingRunner().validate_runtime_config(OmegaConf.create(config))
    return build_artifact_store(
        runtime.run.artifact_store, local_root=runtime.run.output_dir
    )


@pytest.fixture
def login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    secret = tmp_path / "rclone.conf"
    secret.write_text(
        "[drive]\ntype = drive\nclient_id = id\nclient_secret = secret\n"
        'token = {"refresh_token": "token"}\n',
        encoding="utf-8",
    )
    secret.chmod(0o600)
    monkeypatch.setenv("RCLONE_CONFIG", str(secret))
    return secret


@pytest.mark.parametrize(
    "artifact_store",
    [
        {
            "mode": "local",
            "remote": None,
            "remote_root": None,
            "sync_interval_seconds": None,
        },
        _remote("google_drive", "project/outputs/different"),
        # Colab ends the VM of a GPU session on which rclone transfers something.
        _remote("rclone", "project/outputs/declared"),
    ],
)
def test_a_declared_colab_output_accepts_no_other_store(
    make_training_config: Any,
    login: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_store: dict[str, Any],
) -> None:
    monkeypatch.setenv(
        "TENNIS_COLAB_ARTIFACT_ROOTS", json.dumps(["drive:project/outputs/declared"])
    )
    with pytest.raises(RuntimeError, match="mode=google_drive and a declared Drive"):
        _build(make_training_config, artifact_store)


def test_a_declared_colab_output_accepts_the_matching_drive_store(
    make_training_config: Any, login: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "TENNIS_COLAB_ARTIFACT_ROOTS", json.dumps(["drive:project/outputs/declared"])
    )
    store = _build(
        make_training_config, _remote("google_drive", "project/outputs/declared")
    )
    assert isinstance(store, GoogleDriveArtifactStore)
    assert store.remote_uri == "drive:project/outputs/declared"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("google_drive", GoogleDriveArtifactStore), ("rclone", RcloneArtifactStore)],
)
def test_a_remote_mode_uses_the_login_that_the_environment_names(
    make_training_config: Any,
    login: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected: type[GoogleDriveArtifactStore | RcloneArtifactStore],
) -> None:
    store = _build(make_training_config, _remote(mode, "runs/run-1/training"))
    assert isinstance(store, expected)
    assert store.remote_uri == "drive:runs/run-1/training"
    monkeypatch.delenv("RCLONE_CONFIG")
    with pytest.raises(RuntimeError, match=f"mode={mode} requires the RCLONE_CONFIG"):
        _build(make_training_config, _remote(mode, "runs/run-1/training"))


@pytest.mark.parametrize("mode", ["google_drive", "rclone"])
@pytest.mark.parametrize("missing", ["remote", "remote_root", "sync_interval_seconds"])
def test_a_remote_mode_needs_every_setting(
    make_training_config: Any, mode: str, missing: str
) -> None:
    settings = {**_remote(mode, "runs/run-1"), missing: None}
    with pytest.raises(SemanticConfigurationError, match=f"{mode} artifact_store"):
        _build(make_training_config, settings)


def test_local_mode_rejects_remote_fields(make_training_config: Any) -> None:
    config = OmegaConf.create(
        make_training_config(
            run={
                "artifact_store": {
                    "mode": "local",
                    "remote": "drive",
                    "remote_root": None,
                    "sync_interval_seconds": None,
                }
            }
        )
    )

    with pytest.raises(SemanticConfigurationError, match="local artifact_store"):
        BaseTrainingRunner().validate_runtime_config(config)
