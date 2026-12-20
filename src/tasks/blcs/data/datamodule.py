"""PyTorch Lightning DataModule for BLCS."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from torch.utils.data import Dataset

from src.tasks.base.data.datamodule import SceneDirectoryDataModule
from src.tasks.blcs.data.dataset import BallTrajectoryDataset


class BLCSDataModuleHooks:
    """Task-local dataset/collate hooks shared by fixed and chunked loaders."""

    config: Any
    _collate_fn: Callable[..., Any]

    def _build_collate_fn(self) -> Callable[..., Any] | None:
        return self._collate_fn

    def _build_dataset(
        self,
        scene_dir: Path,
        split_file: str,
        augment: bool,
        seed: int | None = None,
    ) -> Dataset:
        return BallTrajectoryDataset(
            scene_dir=scene_dir,
            split_file=split_file,
            config=self.config,
            seed=int(self.config.metrics.evaluation_seed)
            if not augment
            else (
                cast("SceneDirectoryDataModule", self)._dataset_seed(
                    scene_dir, split_file
                )
                if seed is None
                else seed
            ),
            augment=augment,
        )

    def _dataset_name(self) -> str:
        return "blcs"


class BLCSDataModule(BLCSDataModuleHooks, SceneDirectoryDataModule):
    """Lightning DataModule for unified BLCS single/multiview training."""

    def __init__(self, config: Any, *, collate_fn: Callable[..., Any]) -> None:
        self._collate_fn = collate_fn
        super().__init__(config)
