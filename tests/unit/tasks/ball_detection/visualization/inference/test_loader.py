"""Unit tests for the inference-only ball checkpoint loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.ball_detection.checkpoints.heatmap import (
    load_ball_checkpoint,
)
from src.tasks.ball_detection.visualization.inference.loader import load_ball_model


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_ball_model(tmp_path / "absent.ckpt", device="cpu")


def test_core_checkpoint_forbids_non_strict_loading(
    tmp_path: Path
) -> None:
    path = tmp_path / "absent.ckpt"
    with pytest.raises(ValueError, match="requires strict"):
        load_ball_checkpoint(path, strict=False)
