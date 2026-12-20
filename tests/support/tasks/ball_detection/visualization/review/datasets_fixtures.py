from __future__ import annotations

from pathlib import Path

from src.tasks.ball_detection.visualization.review.datasets import (
    BallDatasetCatalog,
)


def catalog_for(tmp_path: Path) -> BallDatasetCatalog:
    return BallDatasetCatalog(tmp_path)


def web_root(tmp_path: Path) -> Path:
    """Return the ``ball_detection/web`` fixture prefix below a synthetic data root."""
    return tmp_path / "ball_detection" / "web"
