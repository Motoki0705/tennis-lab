from __future__ import annotations

from pathlib import Path

from src.tasks.base.data.dataset_writer import BaseDatasetWriter


class _Writer(BaseDatasetWriter):
    def save_scene(self, scene_data) -> Path:  # pragma: no cover - not exercised here
        raise NotImplementedError
