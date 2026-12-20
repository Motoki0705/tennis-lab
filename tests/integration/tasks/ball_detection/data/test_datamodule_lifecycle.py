from pathlib import Path

import pytest

from src.tasks.ball_detection.data.datamodule import BallDataModule
from tests.support.tasks.ball_detection.revision import fixed_revision as fixed_revision
from tests.support.tasks.ball_detection.training_data import (
    tracknet,
    training_config,
)


def test_resume_rejects_changed_dataset_digest_for_identical_clip_ids(
    tmp_path: Path,
) -> None:
    for root, x in ((tmp_path / "one", 10), (tmp_path / "two", 30)):
        tracknet(root, ["train"], ["observed", ""], xy=(x, 20))
    cfg = training_config(tmp_path / "one")
    first = BallDataModule(cfg)
    state = first.state_dict()
    BallDataModule(cfg).load_state_dict(state)
    cfg.paths.data_root = str(tmp_path / "two")
    changed = BallDataModule(cfg)
    assert (
        changed.inputs.identity["clip_splits_sha256"]
        == first.inputs.identity["clip_splits_sha256"]
    )
    with pytest.raises(ValueError, match="digest"):
        changed.load_state_dict(state)
