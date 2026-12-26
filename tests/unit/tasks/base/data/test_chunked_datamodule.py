"""Unit tests for the choice of the training chunk."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from torch.utils.data import Dataset

from src.tasks.base.data.chunked_datamodule import BaseChunkedDataModule
from src.utils.configuration import MissingConfigurationKeyError

pytestmark = pytest.mark.unit


class _FakeChunkManager:
    """Serves every chunk at once and records what was asked."""

    def __init__(self) -> None:
        self.used: list[int] = []
        self.stopped = False

    def use(self, number: int) -> Path:
        self.used.append(number)
        return Path(f"/chunks/chunk_{number}")

    def stop(self) -> None:
        self.stopped = True


class _DummyDataset(Dataset):
    def __init__(self, scene_dir: Path, seed: int) -> None:
        self.scene_dir = scene_dir
        self.seed = seed

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> int:
        return idx

    def seed_worker(self, *, worker_seed: int, worker_id: int) -> None:
        del worker_seed, worker_id


class _DM(BaseChunkedDataModule):
    def __init__(self, config: object) -> None:
        super().__init__(config)
        self.read_splits: list[str] = []

    def _build_collate_fn(self) -> None:
        return None

    def _build_dataset(self, scene_dir: Path, split_file: str, augment: bool, seed: int | None = None) -> Any:
        del augment
        assert seed is not None
        self.read_splits.append(split_file)
        return _DummyDataset(scene_dir, seed)

    def _dataset_name(self) -> str:
        return "dummy"

    def _build_chunk_manager(self) -> Any:
        return _FakeChunkManager()


def _config(
    root: Path,
    *,
    scenes_per_chunk: int = 1000,
    epochs_per_chunk: int = 3,
    prefetch_chunks: int = 1,
    generation_workers: int = 1,
    generator_device: str = "cpu",
) -> dict[str, object]:
    return {
        "paths": {
            "project_root": str(root.parent),
            "data_root": str(root.parent),
            "checkpoint_root": "checkpoints",
            "artifact_root": str(root.parent),
            "output_root": "outputs",
            "cache_root": ".cache",
            "external_asset_root": "external",
        },
        "data": {
            "scene_dir": root.name,
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "chunk": {
                "scenes_per_chunk": scenes_per_chunk,
                "epochs_per_chunk": epochs_per_chunk,
                "prefetch_chunks": prefetch_chunks,
                "chunks_dir": "chunks",
                "generation_workers": generation_workers,
            },
            "generator_device": generator_device,
        },
        "run": {"seed": 42},
    }


def test_chunk_config_parsing(tmp_path: Path) -> None:
    scene_root = tmp_path / "dataset_fixture"
    dm = _DM(
        _config(
            scene_root,
            scenes_per_chunk=500,
            epochs_per_chunk=2,
            prefetch_chunks=3,
            generation_workers=4,
            generator_device="cuda",
        )
    )
    assert dm.scenes_per_chunk == 500
    assert dm.epochs_per_chunk == 2
    assert dm.prefetch_chunks == 3
    assert dm.chunks_dir == tmp_path / "chunks"
    assert dm.generation_workers == 4
    assert dm.generator_device == "cuda"


def test_chunk_config_allows_zero_prefetch(tmp_path: Path) -> None:
    dm = _DM(_config(tmp_path / "dataset_fixture", prefetch_chunks=0))

    assert dm.prefetch_chunks == 0


def test_chunk_config_rejects_missing_contract() -> None:
    with pytest.raises(MissingConfigurationKeyError, match="configuration.paths"):
        _DM({})


@pytest.fixture
def data(tmp_path: Path) -> _DM:
    root = tmp_path / "scenes"
    root.mkdir()
    for split in ("train", "val"):
        (root / f"{split}.txt").write_text("scene_0000\n", encoding="utf-8")
    module = _DM(_config(root, epochs_per_chunk=2))
    module.setup("fit")
    return module


def _train_dataset(data: _DM, epoch: int) -> _DummyDataset:
    data.trainer = SimpleNamespace(current_epoch=epoch)  # type: ignore[assignment]
    dataset = data.train_dataloader().dataset
    assert isinstance(dataset, _DummyDataset)
    return dataset


def test_the_epoch_decides_the_chunk(data: _DM) -> None:
    datasets = [_train_dataset(data, epoch) for epoch in range(5)]

    assert [dataset.scene_dir.name for dataset in datasets] == ["chunk_0", "chunk_0", "chunk_1", "chunk_1", "chunk_2"]
    # Two epochs share one dataset, whose random stream then continues.
    assert datasets[0] is datasets[1] and datasets[2] is datasets[3]
    assert len({dataset.seed for dataset in datasets}) == 3
    assert data.chunk_manager.used == [0, 1, 2]  # type: ignore[union-attr]


def test_a_resumed_run_starts_with_the_chunk_of_its_epoch(data: _DM) -> None:
    assert _train_dataset(data, epoch=7).scene_dir.name == "chunk_3"
    assert data.chunk_manager.used == [3]  # type: ignore[union-attr]


def test_the_fixed_train_split_is_never_read(data: _DM) -> None:
    assert data.read_splits == ["val.txt"]
    assert data.train_dataset is None
    assert data.val_dataset is not None


def test_a_checkpoint_without_its_chunk_is_refused(data: _DM) -> None:
    with pytest.raises(ValueError, match="does not name its training chunk"):
        data.load_state_dict({"loader_rng": {}, "dataset_rng": {}})


def test_teardown_stops_the_generation(data: _DM) -> None:
    _train_dataset(data, epoch=0)
    manager: Any = data.chunk_manager

    data.teardown("fit")

    assert manager.stopped is True
    assert data.chunk_manager is None
