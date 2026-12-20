from __future__ import annotations

from pathlib import Path

import pytest

from tests.support.tasks.base.data.datamodule_fixtures import (
    _DM,
    _config,
    _make_scene_root,
)


def test_setup_fit_builds_train_and_val(tmp_path: Path) -> None:
    root = _make_scene_root(tmp_path, splits=("train", "val"))
    dm = _DM(_config(root))
    dm.setup("fit")
    assert dm.train_dataset is not None
    assert dm.val_dataset is not None
    assert dm.train_dataset is not dm.val_dataset
    assert dm.train_dataset.seed != dm.val_dataset.seed  # type: ignore[attr-defined]


def test_dataloaders_require_setup(tmp_path: Path) -> None:
    dm = _DM(_config(tmp_path))
    with pytest.raises(RuntimeError, match="Call setup"):
        dm.train_dataloader()
    with pytest.raises(RuntimeError, match="Call setup"):
        dm.val_dataloader()
    with pytest.raises(RuntimeError, match="Call setup"):
        dm.test_dataloader()
