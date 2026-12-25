"""Training must read the chunk of its epoch, also after a restart from a checkpoint."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from torch import Tensor

from src.tasks.base.data.chunk_manager import ChunkManager
from src.tasks.base.data.chunked_datamodule import BaseChunkedDataModule
from src.tasks.base.data.scene_dataset import (
    Scene,
    SceneDatasetBase,
    SceneDatasetConfig,
)
from tests.support.time_limit import time_limit
from tests.unit.tasks.base.conftest import write_scene_dir
from tests.unit.tasks.base.data.test_chunked_datamodule import _config

SCENES_PER_CHUNK = 4


class _Scenes(SceneDatasetBase[list[float]]):
    """Samples of the scene's number and a random draw, as for a crop or a camera choice."""

    def build_sample(self, scene: Scene) -> list[float]:
        return [float(scene.data["number"]), float(self.rng.random())]


class _ChunkedData(BaseChunkedDataModule):
    def __init__(self, config: object) -> None:
        super().__init__(config)
        self.first_scenes: list[int] = []

    def _build_collate_fn(self) -> Any:
        return torch.tensor

    def _dataset_name(self) -> str:
        return "test"

    def _build_dataset(self, scene_dir: Path, split_file: str, augment: bool, seed: int | None = None) -> Any:
        assert seed is not None
        return _Scenes(seed=seed, config=SceneDatasetConfig(
            scene_dir=scene_dir, split_file=scene_dir / split_file, seq_len_range=(1, 1), num_views_range=(1, 1),
            camera_mode="first", crop_mode="random", min_num_frames=1, min_num_cameras=1))

    def _build_chunk_manager(self) -> ChunkManager:
        def generate(chunk_dir: Path, *, first_scene: int, num_scenes: int, stop_event: threading.Event) -> None:
            del stop_event
            self.first_scenes.append(first_scene)
            for number in range(first_scene, first_scene + num_scenes):
                write_scene_dir(chunk_dir / "scenes" / f"scene_{number:06d}", num_frames=1, arrays={"number": np.array(number)})

        return ChunkManager(chunks_dir=self.chunks_dir, chunk_generator_factory=lambda: generate,
                            scenes_per_chunk=self.scenes_per_chunk, prefetch_chunks=self.prefetch_chunks)


class _RecordSamples(pl.LightningModule):
    def __init__(self, *, step_schedule: bool = False) -> None:
        super().__init__()
        self.step_schedule = step_schedule
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.samples: dict[int, list[list[float]]] = {}

    def training_step(self, batch: Tensor, batch_idx: int) -> Tensor:
        self.samples.setdefault(self.current_epoch, []).extend(batch.tolist())
        return self.weight.sum()

    def validation_step(self, batch: Tensor, batch_idx: int) -> None:
        self.log("score", float(self.current_epoch))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        if self.step_schedule:
            # Needs the loader's length, before Lightning restores the epoch.
            assert self.trainer.estimated_stepping_batches > 0
        return torch.optim.SGD(self.parameters(), lr=0.0)


@pytest.fixture
def scene_root(tmp_path: Path) -> Path:
    root = tmp_path / "saved"
    write_scene_dir(root / "scenes/scene_saved", num_frames=1, arrays={"number": np.array(-1)})
    for split in ("train.txt", "val.txt"):
        (root / split).write_text("scene_saved\n", encoding="utf-8")
    return root


def _chunked_data(root: Path) -> _ChunkedData:
    return _ChunkedData(_config(root, scenes_per_chunk=SCENES_PER_CHUNK, epochs_per_chunk=2))


def _fit(module: _RecordSamples, data: _ChunkedData, *, epochs: int, resume: Path | None = None, **checkpoint: Any) -> None:
    saver = pl.callbacks.ModelCheckpoint(dirpath=data.scene_dir.parent / "checkpoints", filename="{epoch}", save_top_k=-1, **checkpoint)
    trainer = pl.Trainer(max_epochs=epochs, accelerator="cpu", reload_dataloaders_every_n_epochs=1, callbacks=[saver],
                         num_sanity_val_steps=0, logger=False, enable_progress_bar=False, enable_model_summary=False)
    with time_limit(60):
        trainer.fit(module, datamodule=data, ckpt_path=None if resume is None else str(resume), weights_only=False)


def _train(root: Path, *, epochs: int, resume: Path | None = None, **checkpoint: Any) -> dict[int, list[list[float]]]:
    module = _RecordSamples()
    _fit(module, _chunked_data(root), epochs=epochs, resume=resume, **checkpoint)
    return module.samples


def _scenes(samples: list[list[float]]) -> set[int]:
    return {int(number) for number, _ in samples}


def test_each_epoch_trains_on_its_own_chunk(scene_root: Path) -> None:
    samples = _train(scene_root, epochs=5)

    first, second, third = (_scenes(samples[epoch]) for epoch in (0, 2, 4))
    assert _scenes(samples[1]) == first and _scenes(samples[3]) == second
    # Every chunk brings new scenes, and the saved train split is never read.
    assert len(first) == len(second) == len(third) == SCENES_PER_CHUNK
    assert len(first | second | third) == 3 * SCENES_PER_CHUNK and min(first | second | third) >= 0
    # The random draws continue within a chunk instead of repeating.
    assert {draw for _, draw in samples[0]}.isdisjoint(draw for _, draw in samples[1])


@pytest.mark.parametrize("saved_epoch", [0, 1, 2])
def test_a_resumed_run_continues_with_the_same_samples(scene_root: Path, saved_epoch: int) -> None:
    uninterrupted = _train(scene_root, epochs=5)

    resumed = _train(scene_root, epochs=5, resume=scene_root.parent / f"checkpoints/epoch={saved_epoch}.ckpt")

    assert resumed == {epoch: uninterrupted[epoch] for epoch in range(saved_epoch + 1, 5)}


@pytest.mark.parametrize("saved_epoch", [0, 1])
def test_a_checkpoint_saved_after_validation_continues_with_the_same_chunks(scene_root: Path, saved_epoch: int) -> None:
    after_validation: dict[str, Any] = {"monitor": "score", "save_on_train_epoch_end": False}
    uninterrupted = _train(scene_root, epochs=5, **after_validation)

    resumed = _train(scene_root, epochs=5, resume=scene_root.parent / f"checkpoints/epoch={saved_epoch}.ckpt", **after_validation)

    # Lightning then creates one more iterator than without the interruption, which
    # changes the shuffled order (with fixed data too), but not what an epoch reads.
    assert {epoch: _scenes(samples) for epoch, samples in resumed.items()} == {
        epoch: _scenes(uninterrupted[epoch]) for epoch in range(saved_epoch + 1, 5)}


def test_a_resumed_run_with_a_step_schedule_does_not_generate_the_used_chunks_again(scene_root: Path) -> None:
    uninterrupted = _train(scene_root, epochs=5)
    module = _RecordSamples(step_schedule=True)
    data = _chunked_data(scene_root)

    _fit(module, data, epochs=5, resume=scene_root.parent / "checkpoints/epoch=2.ckpt")

    assert {epoch: _scenes(samples) for epoch, samples in module.samples.items()} == {
        epoch: _scenes(uninterrupted[epoch]) for epoch in (3, 4)}
    # Epoch 2 used the second chunk.
    assert min(data.first_scenes) == min(_scenes(uninterrupted[2]))


def test_a_failed_run_leaves_no_generated_chunks(scene_root: Path) -> None:
    class _FailInTraining(_RecordSamples):
        def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            raise RuntimeError("the training failed")

    data = _chunked_data(scene_root)

    with pytest.raises(RuntimeError, match="the training failed"):
        _fit(_FailInTraining(), data, epochs=1)

    assert data.first_scenes
    assert not list(data.chunks_dir.glob("session_*"))
