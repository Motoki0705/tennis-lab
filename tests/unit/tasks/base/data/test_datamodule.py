"""Unit tests for SceneDirectoryDataModule setup/validation logic."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.configuration import MissingConfigurationKeyError
from tests.support.tasks.base.data.datamodule_fixtures import (
    _DM,
    _config,
    _make_scene_root,
)

pytestmark = pytest.mark.unit


def test_config_parsing_rejects_missing_paths() -> None:
    with pytest.raises(MissingConfigurationKeyError, match="configuration.paths"):
        _DM({})


def test_config_parsing_explicit_values(tmp_path: Path) -> None:
    dm = _DM(
        _config(
            tmp_path,
            scene_dir="scenes",
            batch_size=8,
            num_workers=2,
            pin_memory=False,
        )
    )
    assert dm.batch_size == 8
    assert dm.num_workers == 2
    assert dm.pin_memory is False
    assert dm.scene_dir == tmp_path / "scenes"
    assert dm.seed == 42


def test_config_parsing_rejects_missing_seed(tmp_path: Path) -> None:
    config = _config(tmp_path, scene_dir="scenes")
    del config["run"]
    with pytest.raises(MissingConfigurationKeyError, match="configuration.run"):
        _DM(config)


def test_setup_missing_scene_dir_raises(tmp_path: Path) -> None:
    dm = _DM(_config(tmp_path, scene_dir="absent"))
    with pytest.raises(RuntimeError, match="Scene directory not found"):
        dm.setup("fit")


def test_setup_missing_train_split_raises(tmp_path: Path) -> None:
    root = _make_scene_root(tmp_path, splits=("val",))  # no train.txt
    dm = _DM(_config(root))
    with pytest.raises(RuntimeError, match="Missing required split file"):
        dm.setup("fit")


def test_setup_fit_missing_val_split_raises(tmp_path: Path) -> None:
    root = _make_scene_root(tmp_path, splits=("train",))  # no val.txt
    dm = _DM(_config(root))
    with pytest.raises(RuntimeError, match="Missing required split file"):
        dm.setup("fit")


def test_setup_test_missing_split_raises(tmp_path: Path) -> None:
    root = _make_scene_root(tmp_path, splits=("train",))  # no test.txt
    dm = _DM(_config(root))
    with pytest.raises(RuntimeError, match="Missing required split file"):
        dm.setup("test")


def test_train_loader_shuffles_and_drops_last(tmp_path: Path) -> None:
    root = _make_scene_root(tmp_path, splits=("train", "val"))
    dm = _DM(_config(root, batch_size=2))
    dm.setup("fit")
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    assert train_loader.drop_last is True
    assert val_loader.drop_last is False
    assert train_loader.batch_size == 2


def test_train_loader_rejects_a_split_smaller_than_one_batch(tmp_path: Path) -> None:
    """The last incomplete batch is dropped, so 32 scenes give no batch of 33."""
    root = _make_scene_root(tmp_path, splits=("train", "val"))
    exact = _DM(_config(root, batch_size=32))
    exact.setup("fit")
    assert len(exact.train_dataloader()) == 1

    short = _DM(_config(root, batch_size=33))
    short.setup("fit")
    with pytest.raises(ValueError, match=r"32 samples.*batch_size=33"):
        short.train_dataloader()
    # Evaluation keeps the incomplete batch, so a small split is valid there.
    assert len(short.val_dataloader()) == 1


def test_train_shuffle_replays_between_process_equivalent_modules(
    tmp_path: Path,
) -> None:
    root = _make_scene_root(tmp_path, splits=("train", "val"))
    first = _DM(_config(root, batch_size=4))
    replay = _DM(_config(root, batch_size=4))
    first.setup("fit")
    replay.setup("fit")

    first_loader = first.train_dataloader()
    replay_loader = replay.train_dataloader()
    first_epoch = [int(item) for batch in first_loader for item in batch]
    replay_epoch = [int(item) for batch in replay_loader for item in batch]
    second_epoch = [int(item) for batch in first_loader for item in batch]

    assert first_epoch == replay_epoch
    assert first_epoch != second_epoch
