"""No preview may consume pixels before the selected clip's shard is trusted."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.tasks.ball_detection.visualization.io.store_frames import StoreSceneFrames


def test_shard_outside_dataset_is_rejected_before_open(tmp_path: Path) -> None:
    store, clip = MagicMock(root=tmp_path), MagicMock()
    clip.metadata.shard = "../elsewhere"
    with pytest.raises(ValueError, match="outside the dataset root"):
        StoreSceneFrames(store, clip).read_jpeg(0)
    store.verify_shard.assert_not_called()
    clip.__getitem__.assert_not_called()


def test_failed_verification_blocks_even_the_first_frame(tmp_path: Path) -> None:
    store, clip = MagicMock(root=tmp_path), MagicMock()
    clip.metadata.shard = "selected.bin"
    clip.metadata.clip_id = "selected"
    store.verify_shard.side_effect = ValueError("changed shard")
    with pytest.raises(ValueError, match="changed shard"):
        StoreSceneFrames(store, clip).read_rgb(0)
    store.verify_shard.assert_called_once_with("selected")
    clip.__getitem__.assert_not_called()
