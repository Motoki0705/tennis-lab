"""ConvNeXt data loaders and checkpointed experiment identity."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.utils.data import DataLoader, RandomSampler

from src.tasks.ball_detection.checkpoints.provenance import git_commit
from src.tasks.ball_detection.configuration import BallRuntimePaths, validate_data
from src.tasks.ball_detection.data.augmentation.spatial import BallDetectionAugmentation
from src.tasks.ball_detection.data.components.source_mix_sampler import SourceMixSampler
from src.tasks.ball_detection.data.datasets.contracts import Split
from src.tasks.ball_detection.data.selection import (
    Selection,
    TrainingInputs,
    source_name,
)
from src.tasks.ball_detection.data.sequences import SequenceDataset
from src.tasks.base.data.loader_state import LoaderRNGDataModule

if TYPE_CHECKING:
    from omegaconf import DictConfig


class BallDataModule(LoaderRNGDataModule):
    """Sampling quotas apply only to train. Evaluation always uses natural splits."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__(loader_seed=torch.initial_seed())
        self.config = config
        paths = BallRuntimePaths.from_config(config)
        data = validate_data(config, paths=paths)
        self.batch_size = int(data["batch_size"])
        self.num_workers = int(data["num_workers"])
        self.pin_memory = bool(data["pin_memory"])
        selection = Selection.from_data(data)
        self.inputs = TrainingInputs(selection, paths.data)
        frames = int(config.model.num_frames)
        stride = frames if data["eval_stride"] is None else int(data["eval_stride"])
        self.strides: dict[Split, int] = {
            "train": int(data["train_stride"]),
            "val": stride,
            "test": stride,
        }
        self.augmentation_config = data["augmentation"]
        self.train_sampling = data["train_sampling"]
        weights = selection.source_weights
        self.weights = {
            source_name(name): 1.0 if weights is None else weights[name]
            for name in self.inputs.datasets
        }
        self.experiment = dict(
            **self.inputs.identity,
            data=data,
            num_frames=frames,
            strides=self.strides,
            train_weights=self.weights if self.train_sampling is not None else None,
            seed=int(config.run.seed)
            if "run" in config and "seed" in config.run
            else None,
            git_commit=git_commit(),
        )
        self.selection_stats: dict[str, dict[str, dict[str, int]]] = {}
        self.train_dataset: SequenceDataset | None = None
        self.val_dataset: SequenceDataset | None = None
        self.test_dataset: SequenceDataset | None = None

    def state_dict(self) -> dict[str, Any]:
        return dict(**super().state_dict(), experiment=self.experiment)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("experiment") != self.experiment:
            raise ValueError(
                "Resume dataset digest, clip/split selection, settings, seed or Git commit changed"
            )
        super().load_state_dict(state_dict)

    def create_dataset(
        self, split: Split, *, augmentation: BallDetectionAugmentation | None
    ) -> SequenceDataset:
        dataset = SequenceDataset(
            self.inputs,
            split,
            stride=self.strides[split],
            config=self.config,
            augmentation=augmentation,
        )
        self.selection_stats[split] = dataset.stats
        print(
            f"[ball_detection] {split} windows: {json.dumps(dataset.stats, sort_keys=True)}"
        )
        return dataset

    def setup(self, stage: str | None = None) -> None:
        train_augmentation = BallDetectionAugmentation(self.augmentation_config)
        eval_augmentation = BallDetectionAugmentation.from_eval_config(
            self.augmentation_config
        )
        if stage in {"fit", None} and self.train_dataset is None:
            self.train_dataset = self.create_dataset(
                "train", augmentation=train_augmentation
            )
        if stage in {"fit", "validate", None} and self.val_dataset is None:
            self.val_dataset = self.create_dataset(
                "val", augmentation=eval_augmentation
            )
        if stage in {"test", None} and self.test_dataset is None:
            self.test_dataset = self.create_dataset(
                "test", augmentation=eval_augmentation
            )

    def train_sampler(self) -> SourceMixSampler | RandomSampler:
        dataset = self.train_dataset
        if dataset is None:
            raise RuntimeError("setup('fit') must run before train_dataloader().")
        if self.train_sampling is None:
            return RandomSampler(dataset, generator=self.loader_generator("train"))
        source_indices: dict[str, list[int]] = {name: [] for name in self.weights}
        for index in range(len(dataset)):
            source_indices[dataset.source_of(index)].append(index)
        return SourceMixSampler(
            source_indices=source_indices,
            weights=self.weights,
            samples_per_epoch=int(self.train_sampling["windows_per_epoch"]),
            seed=int(self.train_sampling["seed"]),
        )

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            cast(SequenceDataset, self.train_dataset),
            batch_size=self.batch_size,
            sampler=self.train_sampler(),
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
            generator=self.loader_generator("train"),
        )

    def _eval_loader(
        self, dataset: SequenceDataset | None, stage: str
    ) -> DataLoader[Any]:
        if dataset is None:
            raise RuntimeError(f"setup('{stage}') must run before its dataloader.")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            generator=self.loader_generator(stage),
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return self._eval_loader(self.val_dataset, "validate")

    def test_dataloader(self) -> DataLoader[Any]:
        return self._eval_loader(self.test_dataset, "test")


__all__ = ["BallDataModule"]
