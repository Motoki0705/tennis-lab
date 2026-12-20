"""A preview never crosses clip boundaries or scores an unreviewed estimate."""

from pathlib import Path

import pytest

from tests.support.tasks.ball_detection.web import frame, write_web_clip


def test_display_checks_the_whole_shard_before_reading_a_frame(tmp_path: Path) -> None:
    from src.tasks.ball_detection.data.datasets.reader import BallDataset
    from src.tasks.ball_detection.visualization.io.store_frames import StoreSceneFrames

    key = "chat_annotation/match__camera"
    root = write_web_clip(tmp_path / "web", key, [frame(0), frame(1)])
    dataset = BallDataset(root, "web")
    path = root / dataset.metadata(key).shard
    frames = StoreSceneFrames(dataset, dataset.read_clip(key))
    assert frames.read_jpeg(0).startswith(b"\xff\xd8")
    # Corrupt only the second JPEG without changing the file length.
    payload = bytearray(path.read_bytes())
    payload[-3] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="shard changed"):
        frames.read_jpeg(0)
    reopened = BallDataset(root, "web")
    camera = reopened.read_clip(key)
    assert camera[0].image.read_jpeg().startswith(b"\xff\xd8")
    with pytest.raises(ValueError, match="SHA-256"):
        StoreSceneFrames(reopened, camera).read_rgb(0)
