from __future__ import annotations

from pathlib import Path

import torch

from src.tasks.player_detection.model_export import EXPORT_FORMAT


def _write_checkpoint(path: Path, **overrides: object) -> Path:
    metadata: dict[str, object] = {
        "format": EXPORT_FORMAT,
        "task": "player_detection",
        "class_id": 1,
        "source_checkpoint_sha256": "a" * 64,
        "epoch": 3,
        "global_step": 8000,
    }
    metadata.update(overrides)
    torch.save({"model": {}, "args": object(), "tennis_lab": metadata}, path)
    return path
