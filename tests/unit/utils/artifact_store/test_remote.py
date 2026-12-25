"""What a store checks before it uses a remote."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.artifact_store import (
    ArtifactStoreError,
    GoogleDriveArtifactStore,
    RcloneArtifactStore,
)

STORES = (GoogleDriveArtifactStore, RcloneArtifactStore)


def _login(folder: Path, mode: int = 0o600) -> Path:
    config = folder / "rclone.conf"
    config.write_text(
        "[drive]\ntype = drive\nclient_id = id\nclient_secret = secret\n"
        'token = {"refresh_token": "token"}\n'
    )
    config.chmod(mode)
    return config


@pytest.mark.parametrize("store", STORES)
def test_a_store_names_its_folder_on_the_remote(
    tmp_path: Path, store: type[GoogleDriveArtifactStore | RcloneArtifactStore]
) -> None:
    made = store(
        tmp_path, remote="drive", remote_root="runs/1", config_path=_login(tmp_path)
    )
    assert made.enabled and made.remote_uri == "drive:runs/1"


@pytest.mark.parametrize("store", STORES)
@pytest.mark.parametrize(
    ("changed", "problem"),
    [
        ({"remote_root": "/absolute"}, "remote_root"),
        ({"remote_root": "parent/../escape"}, "remote_root"),
        ({"remote_root": "remote:child"}, "remote_root"),
        ({"remote_root": "a//b"}, "remote_root"),
        ({"remote_root": "a\\b"}, "remote_root"),
        ({"remote_root": " a"}, "remote_root"),
        ({"remote_root": ""}, "remote_root"),
        ({"remote": "-flag"}, "remote name"),
        ({"config_path": Path("/absent/rclone.conf")}, "not a regular file"),
    ],
)
def test_an_unsafe_remote_is_refused(
    tmp_path: Path,
    store: type[GoogleDriveArtifactStore | RcloneArtifactStore],
    changed: dict[str, object],
    problem: str,
) -> None:
    usual = {
        "remote": "drive",
        "remote_root": "runs/1",
        "config_path": _login(tmp_path),
    }
    with pytest.raises(ArtifactStoreError, match=problem):
        store(tmp_path, **{**usual, **changed})  # type: ignore[arg-type]


@pytest.mark.parametrize("store", STORES)
def test_a_login_that_others_can_read_is_refused(
    tmp_path: Path, store: type[GoogleDriveArtifactStore | RcloneArtifactStore]
) -> None:
    config = _login(tmp_path, mode=0o640)
    with pytest.raises(ArtifactStoreError, match="group/other"):
        store(tmp_path, remote="drive", remote_root="runs/1", config_path=config)
