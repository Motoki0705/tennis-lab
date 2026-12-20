from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from src.tasks.base.data.datamodule import SceneDirectoryDataModule


class _DummyDataset(Dataset):
    def __init__(self, name: str, seed: int, n: int = 32) -> None:
        self.name = name
        self.seed = seed
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        return idx

    def seed_worker(self, *, worker_seed: int, worker_id: int) -> None:
        del worker_seed, worker_id


class _DM(SceneDirectoryDataModule):
    def _build_collate_fn(self):
        return None

    def _build_dataset(self, scene_dir, split_file, augment, seed=None):
        del scene_dir
        if seed is None:
            raise ValueError("test dataset requires an explicit seed")
        return _DummyDataset(f"{split_file}:{augment}", seed)

    def _dataset_name(self) -> str:
        return "dummy"


def _make_scene_root(tmp_path: Path, *, splits: tuple[str, ...]) -> Path:
    root = tmp_path / "scene_dir"
    root.mkdir()
    for s in splits:
        (root / f"{s}.txt").write_text("scene_0000\n", encoding="utf-8")
    return root


def _config(
    data_root: Path,
    *,
    scene_dir: str | None = None,
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> dict[str, object]:
    role_root = data_root if scene_dir is not None else data_root.parent
    scene_child = scene_dir if scene_dir is not None else data_root.name
    return {
        "paths": {
            "project_root": str(role_root),
            "data_root": str(role_root),
            "checkpoint_root": "checkpoints",
            "artifact_root": "artifacts",
            "output_root": "outputs",
            "cache_root": ".cache",
            "external_asset_root": "external",
        },
        "data": {
            "scene_dir": scene_child,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
        },
        "run": {"seed": 42},
    }
