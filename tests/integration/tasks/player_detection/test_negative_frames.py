from __future__ import annotations

import json

import pytest

from src.tasks.player_detection.data.datamodule import PlayerDetectionDataModule
from src.tasks.player_detection.data.store import (
    METADATA_FILE,
)
from src.tasks.player_detection.generate_dataset.builder import build_dataset
from tests.support.tasks.player_detection.chat_root import SyntheticRoot
from tests.support.tasks.player_detection.negative_frames import (
    data_config,
)
from tests.unit.tasks.player_detection.conftest import synthetic_root as synthetic_root


def test_negative_only_clips_reach_train_loader_but_cannot_supply_ap_validation(synthetic_root: SyntheticRoot) -> None:
    for path in (synthetic_root.root / "annotated/processed/player").glob("*.json"):
        raw = json.loads(path.read_text())
        for frame in raw["frames"]:
            frame["players"] = []
        path.write_text(json.dumps(raw))
    directory = build_dataset(synthetic_root.config)
    module = PlayerDetectionDataModule(data_config(directory))
    batches = list(module.train_dataloader())
    assert len(batches) == 2 and module.selection_stats["train"]["negative_frames"] == 12
    assert module.store.instances["bbox_xyxy"].shape == (0, 4)
    assert all(boxes.shape == (0, 4) for batch in batches for boxes in batch.boxes_cxcywh)
    assert all(labels.shape == (0,) for batch in batches for labels in batch.labels)
    path = directory / METADATA_FILE
    raw = json.loads(path.read_text())
    raw["clips"][0]["split"] = "val"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="positive target instances"):
        PlayerDetectionDataModule(data_config(directory)).val_dataloader()
