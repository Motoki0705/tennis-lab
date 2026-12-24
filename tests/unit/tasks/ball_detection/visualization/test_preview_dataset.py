"""Preview indices and expectations shared with the stored-dataset test."""

from unittest.mock import MagicMock

import pytest

from src.tasks.ball_detection.visualization.preview.dataset import PreviewDataset


def assert_preview_window_identity_and_masks(preview: PreviewDataset) -> None:
    """Check the samples supplied by the two preview configurations."""
    assert len(preview) == 4
    edge_sample = preview[3]
    assert edge_sample["supervised"].tolist() == [True, True]
    assert edge_sample["candidate_reference"]["observed"].tolist() == [True, False]
    assert edge_sample["candidate_reference"]["xy"][0].tolist() == [63.5, 12.0]
    assert edge_sample["coords"][0, 0].tolist() == [63.5, 12.0]
    assert divmod(int(edge_sample["heatmaps"][0].argmax()), 64) == (8, 63)
    assert preview.window(1) == ("chat_annotation/x__a", 1)
    assert preview.window(2) == ("chat_annotation/y__b", 0)
    assert preview[0]["coords"][0, 0].tolist() == [25.0, 11.0]
    assert preview[0]["supervised"].tolist() == [True, False]
    second = preview[2]
    assert second["supervised"].tolist() == [False, True]
    # The visible ball is a positive heatmap target beside an offscreen ball,
    # but this multi-ball frame cannot supply a single-ball evaluation reference.
    assert second["visibility"][1].sum() == 1
    assert second["candidate_reference"]["observed"].tolist() == [False, False]


def test_preview_window_offsets_restart_without_crossing_clip_boundaries() -> None:
    preview = PreviewDataset.__new__(PreviewDataset)
    first, second = MagicMock(), MagicMock()
    first.metadata.clip_id = "first"
    second.metadata.clip_id = "second"
    preview.clips = (first, second)
    preview.starts = (0, 2, 3)
    assert preview.window(1) == ("first", 1)
    assert preview.window(2) == ("second", 0)
    with pytest.raises(IndexError, match="outside"):
        preview.window(3)
