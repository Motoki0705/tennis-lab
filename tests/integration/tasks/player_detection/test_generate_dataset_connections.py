"""Frame selection and index validation on a small synthetic player store."""

from __future__ import annotations

import numpy as np
import pytest

from src.tasks.player_detection.configuration import FrameSelectionConfig
from src.tasks.player_detection.data.detection_dataset import select_detection_frames
from src.tasks.player_detection.data.store import (
    INDEX_FILE,
    PlayerFrameStore,
)
from tests.support.tasks.player_detection.chat_root import (
    SyntheticRoot,
)
from tests.support.tasks.player_detection.store import build_fixture_store
from tests.unit.tasks.player_detection.conftest import synthetic_root as synthetic_root


def test_selection_drops_unresolved_frames_and_clips_truncated_boxes(synthetic_root: SyntheticRoot) -> None:
    store = PlayerFrameStore(build_fixture_store(synthetic_root.config))
    selection = select_detection_frames(
        store,
        "train",
        FrameSelectionConfig(require_reviewed=True, require_located_players=True, min_visible_box_px=4.0),
        frame_stride=1,
    )
    assert selection.frames.tolist() == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert selection.stats["dropped_unresolved_player"] == 1
    assert selection.stats["negative_frames"] == 9
    np.testing.assert_allclose(selection.boxes_xyxy[3], [[80, 20, 96, 64]])

    permissive = select_detection_frames(
        store,
        "train",
        FrameSelectionConfig(require_reviewed=True, require_located_players=False, min_visible_box_px=20.0),
        frame_stride=1,
    )
    # Frame 4's clipped box is 16 px wide (< 20): no visible box remains.
    assert permissive.frames.tolist() == [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11]
    assert permissive.stats["dropped_no_visible_box"] == 1


def test_store_rejects_inconsistent_index(synthetic_root: SyntheticRoot) -> None:
    destination = build_fixture_store(synthetic_root.config)
    with np.load(destination / INDEX_FILE) as data:
        columns = {name: data[name] for name in data.files}
    columns["bbox_xyxy"][0] = np.nan  # observed player without a box
    np.savez(destination / INDEX_FILE, **columns)
    with pytest.raises(ValueError, match="NaN boxes"):
        PlayerFrameStore(destination)
