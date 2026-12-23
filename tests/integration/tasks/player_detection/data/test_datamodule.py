"""Train loader limits of the player detection DataModule."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.tasks.player_detection.data.datamodule import PlayerDetectionDataModule
from tests.support.tasks.player_detection.chat_root import SyntheticRoot
from tests.support.tasks.player_detection.negative_frames import data_config
from tests.support.tasks.player_detection.store import build_fixture_store
from tests.unit.tasks.player_detection.conftest import synthetic_root as synthetic_root


def test_train_loader_rejects_an_epoch_smaller_than_one_batch(
    synthetic_root: SyntheticRoot,
) -> None:
    config = replace(
        data_config(build_fixture_store(synthetic_root.config)),
        train_samples_per_epoch=1,
        batch_size=2,
    )
    with pytest.raises(ValueError, match=r"1 samples.*batch_size=2"):
        PlayerDetectionDataModule(config).train_dataloader()
