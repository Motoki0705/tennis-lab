"""Regression tests for MDD panel construction in the visualization API."""

from __future__ import annotations

from tests.support.tasks.ball_detection.visualization.predict_mdd_fixtures import (
    _build,
)


def test_removed_model_layout_is_rejected() -> None:
    import pytest

    from src.tasks.ball_detection.model_io.contracts import BallModelIOError
    with pytest.raises(BallModelIOError, match="bcthw"):
        _build("btchw")
