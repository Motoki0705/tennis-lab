"""Training must read each generated chunk, not only announce the switch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from torch import Tensor
from torch.utils.data import Dataset

from src.tasks.base.training.chunk_rotation_callback import ChunkRotationCallback
from tests.unit.tasks.base.data.test_chunked_datamodule import _DM, _config


class _ChunkNumber(Dataset[int]):
    """One batch of samples that name the chunk they belong to."""

    def __init__(self, scene_dir: Path) -> None:
        self.number = int(scene_dir.name.rpartition("_")[2])

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> int:
        return self.number

    def seed_worker(self, *, worker_seed: int, worker_id: int) -> None:
        del worker_seed, worker_id


class _ChunkedData(_DM):
    def _build_dataset(
        self, scene_dir: Any, split_file: Any, augment: Any, seed: Any = None
    ) -> Any:
        # The fixed splits have no chunk number, so training must not read them.
        if scene_dir == self.scene_dir:
            return super()._build_dataset(scene_dir, split_file, augment, seed)
        return _ChunkNumber(scene_dir)

    def _build_collate_fn(self) -> Any:
        return torch.tensor


class _ReadChunks(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.chunks_by_epoch: list[int] = []

    def training_step(self, batch: Tensor, batch_idx: int) -> Tensor:
        self.chunks_by_epoch.append(int(batch.unique()))
        return self.weight.sum()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.0)


def test_each_epoch_trains_on_the_current_chunk(tmp_path: Path) -> None:
    for split in ("train.txt", "val.txt"):
        (tmp_path / split).touch()
    module = _ReadChunks()
    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="cpu",
        limit_val_batches=0,
        reload_dataloaders_every_n_epochs=1,
        callbacks=[ChunkRotationCallback()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, datamodule=_ChunkedData(_config(tmp_path, epochs_per_chunk=2)))

    assert module.chunks_by_epoch == [0, 0, 1, 1, 2]
