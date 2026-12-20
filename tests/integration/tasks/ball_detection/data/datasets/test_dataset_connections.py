from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.datasets.writer import dataset_writer
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    _pixels,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    meiji_3cam_root as meiji_3cam_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    meiji_4cam_root as meiji_4cam_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    tracknet_root as tracknet_root,
)
from tests.support.tasks.ball_detection.data.datasets.dataset_fixtures import (
    web_root as web_root,
)
from tests.support.tasks.ball_detection.revision import fixed_revision as fixed_revision


def test_writer_failure_cannot_publish_partial_root(
    tmp_path: Path, web_root: Path
) -> None:
    destination = tmp_path / "incomplete"
    dataset = BallDataset(web_root, "web")
    with (
        pytest.raises(ValueError, match="expected BGR"),
        dataset_writer(destination, "web") as writer,
    ):
        clip = dataset.read_clip(dataset.clips[0].clip_id)
        writer.encode_clip(
            clip.metadata, [(clip.rows[0], np.zeros((4, 8, 3), dtype=np.uint8))]
        )
    assert not destination.exists()
    assert not list(tmp_path.glob(".web-*"))
    with pytest.raises(FileExistsError), dataset_writer(web_root, "web"):
        pytest.fail("Should fail before starting a stage")


@pytest.mark.parametrize("changes", [{"frame_count": 2}, {"media_sha256": "b" * 64}])
def test_publish_rejects_replacement_clip_metadata(
    tmp_path: Path, web_root: Path, changes: dict[str, object]
) -> None:
    destination = tmp_path / "replacement"
    dataset = BallDataset(web_root, "web")
    clip = dataset.read_clip(dataset.clips[0].clip_id)
    with dataset_writer(destination, "web") as writer:
        writer.encode_clip(clip.metadata, ((row, _pixels(42)) for row in clip.rows))
        with pytest.raises(ValueError, match="written clip metadata"):
            writer.publish([(clip.metadata.model_copy(update=changes), "val")])
        assert not destination.exists()
        writer.publish([(clip.metadata, "val")])
    assert len(BallDataset(destination, "web").read_clip(clip.metadata.clip_id)) == 3
