"""Limit fit validation workers while reusing the standard Court loader."""

from __future__ import annotations

from typing import Any

from speed import SpeedRunner, Timings
from torch.utils.data import DataLoader

from src.tasks.court_detection.data.datamodule import CourtDetectionDataModule

VALIDATION_WORKERS = 0


class FitValidationDataModule(CourtDetectionDataModule):
    def val_dataloader(self) -> DataLoader[Any]:
        # Construct the same loader with a smaller validation worker pool. The
        # training and source-evaluation loaders retain their configured worker count.
        train_workers = self.num_workers
        self.num_workers = VALIDATION_WORKERS
        try:
            return super().val_dataloader()
        finally:
            self.num_workers = train_workers


class FitRunner(SpeedRunner):
    def __init__(
        self,
        timings: Timings,
        val_batches: int | None,
        *,
        serial_validation: bool = True,
    ) -> None:
        super().__init__(timings, val_batches)
        self.serial_validation = serial_validation

    def build_datamodule(self, config: Any) -> CourtDetectionDataModule:
        if not self.serial_validation:
            return super().build_datamodule(config)
        return FitValidationDataModule(
            config, mixed_config=self._require_mixed_config()
        )
