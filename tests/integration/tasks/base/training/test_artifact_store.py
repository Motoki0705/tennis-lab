from __future__ import annotations

from pathlib import Path

from src.tasks.base.training.artifact_store.checkpoint_io import PublishingCheckpointIO
from src.utils.artifact_store import (
    ArtifactStore,
)


class _RecordingStore(ArtifactStore):
    def __init__(self, local_root: Path) -> None:
        super().__init__(local_root)
        self.published: list[Path] = []
        self.removed: list[Path] = []

    @property
    def enabled(self) -> bool:
        return True

    def publish_file(self, path: Path) -> None:
        self.relative_path(path)
        self.published.append(path)

    def fetch_file(self, path: Path) -> None:
        self.relative_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fetched")

    def remove_file(self, path: Path) -> None:
        self.relative_path(path)
        self.removed.append(path)

    def sync_tree(self) -> None:
        return None


def test_checkpoint_io_publishes_after_local_serialization(tmp_path: Path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    store = _RecordingStore(root)
    checkpoint_io = PublishingCheckpointIO(store)
    target = root / "checkpoints/model.ckpt"

    checkpoint_io.save_checkpoint({"epoch": 2}, target)

    assert target.is_file()
    assert store.published == [target]
    loaded = checkpoint_io.load_checkpoint(target, weights_only=False)
    assert loaded["epoch"] == 2


def test_checkpoint_io_removes_local_and_remote_file(tmp_path: Path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    store = _RecordingStore(root)
    checkpoint_io = PublishingCheckpointIO(store)
    target = root / "checkpoints/model.ckpt"
    checkpoint_io.save_checkpoint({"epoch": 1}, target)

    checkpoint_io.remove_checkpoint(target)

    assert not target.exists()
    assert store.removed == [target]
