"""Composable data loading for Court detection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.tasks.court_detection.data.dataset import CourtDetectionDataset

if TYPE_CHECKING:
    from src.tasks.court_detection.data.datamodule import CourtDetectionDataModule

__all__ = ["CourtDetectionDataModule", "CourtDetectionDataset"]


def __getattr__(name: str) -> Any:
    if name == "CourtDetectionDataModule":
        from src.tasks.court_detection.data.datamodule import CourtDetectionDataModule

        return CourtDetectionDataModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
