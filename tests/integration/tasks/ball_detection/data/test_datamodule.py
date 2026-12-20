from collections import Counter
from pathlib import Path

import pytest
import torch

from src.tasks.ball_detection.data.datamodule import BallDataModule
from src.tasks.ball_detection.data.datasets.contracts import SPLITS
from tests.support.tasks.ball_detection.training_data import (
    meiji,
    tracknet,
    training_config,
)


def test_mixed_loader_split_isolation_and_masked_targets(tmp_path: Path) -> None:
    tracknet(tmp_path, SPLITS, ["observed", "occlusion_estimated", "", "observed"])
    meiji(tmp_path, SPLITS, 4)
    cfg = training_config(tmp_path, names=("tracknet", "meiji"))
    module = BallDataModule(cfg)
    module.setup()
    for split, ds in zip(
        SPLITS,
        (module.train_dataset, module.val_dataset, module.test_dataset),
        strict=True,
    ):
        assert ds is not None
        assert {ds.inputs.clips[w.clip_id].split for w in ds.windows} == {split}
    batches = list(module.train_dataloader())
    assert len(batches[-1]["source"]) == 1
    assert Counter(name for batch in batches for name in batch["source"]) == {
        "tracknet": 4,
        "meiji": 5,
    }
    assert module.val_dataset is not None
    sample = module.val_dataset[0]
    assert sample["supervised"].tolist() == [True, False]
    assert sample["visibility"].sum(dim=1).tolist() == [1, 0]
    assert sample["heatmaps"][0].max() > 0.5 and not sample["heatmaps"][1].any()
    torch.testing.assert_close(sample["coords"][0, 0], torch.tensor([10.0, 20.0]))
    assert sample["images"].shape == (2, 3, 48, 64)
    assert module.val_dataset[1]["supervised"].tolist() == [True, True]
    assert not module.val_dataset[1]["heatmaps"][0].any()
    with pytest.raises(TypeError, match="integer"):
        module.val_dataset[0, 1]  # type: ignore[index]
    cfg.data.train_sampling.source_weights = {"tracknet": 8, "meiji": 1}
    cfg.data.num_workers = 2
    weighted = BallDataModule(cfg)
    weighted.setup()
    assert weighted.train_dataset is not None and weighted.test_dataset is not None and module.test_dataset is not None
    assert Counter(
        weighted.train_dataset.source_of(i) for i in weighted.train_sampler()
    ) == {"tracknet": 8, "meiji": 1}
    for a, b in zip(weighted.val_dataloader(), module.val_dataloader(), strict=True):
        torch.testing.assert_close(a["images"], b["images"])
        assert a["window_id"] == b["window_id"]
    assert weighted.test_dataset.windows == module.test_dataset.windows
