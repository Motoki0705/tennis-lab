"""Check the store's rclone options against the real binary."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.utils.artifact_store import RcloneArtifactStore

pytestmark = pytest.mark.system_deps


def test_sync_tree_saves_a_log_that_keeps_growing(tmp_path: Path) -> None:
    """A command writes to its log while it is saved; that must not be an error."""
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    config = tmp_path / "rclone.conf"
    config.write_text(f"[test]\ntype = alias\nremote = {remote}\n")
    config.chmod(0o600)
    log = local / "train.log"
    before = 64 * 1024 * 1024  # Large enough to grow during the copy.
    log.write_bytes(b"0" * before)
    store = RcloneArtifactStore(
        local, remote="test", remote_root="run", config_path=config
    )
    done = threading.Event()

    def grow() -> None:
        with log.open("ab", buffering=0) as stream:
            while not done.is_set():
                stream.write(b"line\n")

    writer = threading.Thread(target=grow)
    writer.start()
    try:
        store.sync_tree()
    finally:
        done.set()
        writer.join()

    saved = (remote / "run/train.log").read_bytes()
    assert len(saved) >= before
    assert log.read_bytes().startswith(saved)
