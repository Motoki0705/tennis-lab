from __future__ import annotations

import numpy as np
import pytest
import torch

from src.tasks.player_detection.configuration import (
    FrameSelectionConfig,
)
from src.tasks.player_detection.data.detection_dataset import (
    PlayerDetectionDataset,
    collate_detection,
    select_detection_frames,
)
from src.tasks.player_detection.data.store import (
    INDEX_FILE,
    PlayerFrameStore,
)
from src.tasks.player_detection.review.service import StoreReview
from tests.support.tasks.player_detection.chat_root import SyntheticRoot
from tests.support.tasks.player_detection.negative_frames import (
    AUGMENTATION,
    SELECTION,
    data_config,
)
from tests.support.tasks.player_detection.store import build_fixture_store, legacy_store
from tests.unit.tasks.player_detection.conftest import synthetic_root as synthetic_root


def test_mixed_samples_preserve_empty_shapes_through_augmentation_and_collate(synthetic_root: SyntheticRoot) -> None:
    store = PlayerFrameStore(build_fixture_store(synthetic_root.config))
    selected = select_detection_frames(store, "train", SELECTION, frame_stride=1)
    data = PlayerDetectionDataset(store, selected, input_size=data_config(store.directory).input_size, augmentation=AUGMENTATION)
    negative, positive = data[0], data[1]
    batch = collate_detection([negative, positive])
    assert batch.boxes_cxcywh[0].shape == batch.boxes_xyxy_px[0].shape == (0, 4)
    assert batch.labels[0].shape == (0,) and batch.labels[0].dtype == torch.int64
    assert batch.boxes_cxcywh[1].shape == (2, 4) and batch.labels[1].shape == (2,)
    assert all(torch.isfinite(image).all() for image in batch.images)
    assert batch.frames == [0, 1]
    review = StoreReview(store.directory, SELECTION)
    assert review.frame(store.clips[0].clip_id, 0)["confirmed_empty"] is True
    assert review.frame(store.clips[0].clip_id, 0)["annotations"] == []
    assert review.summary()["counts"]["confirmed_empty"] == 9
    assert "confirmed_empty" in review.timeline(store.clips[0].clip_id)["frames"][0]["flags"]


def test_unknown_context_and_removed_boxes_never_turn_into_negative_teachers(synthetic_root: SyntheticRoot) -> None:
    directory = build_fixture_store(synthetic_root.config)
    with np.load(directory / INDEX_FILE) as saved:
        columns = {name: saved[name] for name in saved.files}
    columns["reviewed"][0] = False
    columns["is_target"][3] = False
    columns["confirmed_empty"][[0, 3, 5]] = False
    np.savez(directory / INDEX_FILE, **columns)
    store = PlayerFrameStore(directory)
    selection = FrameSelectionConfig(require_reviewed=False, require_located_players=True, min_visible_box_px=20.)
    selected = select_detection_frames(store, "train", selection, frame_stride=1)
    assert selected.frames.tolist() == [1, 6, 7, 8, 9, 10, 11]
    assert selected.stats["negative_frames"] == 6
    assert selected.stats["dropped_unconfirmed_empty"] == 2
    assert selected.stats["dropped_context"] == selected.stats["dropped_no_visible_box"] == 1
    assert selected.stats["dropped_unresolved_player"] == 1
    review = StoreReview(directory, selection)
    assert [i for i, reason in enumerate(review.reasons) if reason == "eligible"] == selected.frames.tolist()


@pytest.mark.parametrize("fault", ["positive", "unreviewed", "context", "missing"])
def test_invalid_confirmed_empty_flags_are_rejected(synthetic_root: SyntheticRoot, fault: str) -> None:
    directory = build_fixture_store(synthetic_root.config)
    with np.load(directory / INDEX_FILE) as saved:
        columns = {name: saved[name] for name in saved.files}
    if fault == "positive":
        columns["confirmed_empty"][1] = True
    elif fault == "missing":
        columns.pop("confirmed_empty")
    else:
        columns["reviewed" if fault == "unreviewed" else "is_target"][0] = False
    np.savez(directory / INDEX_FILE, **columns)
    with pytest.raises(ValueError, match="Confirmed empty|missing column"):
        PlayerFrameStore(directory)


def test_regular_reader_rejects_legacy_store(synthetic_root: SyntheticRoot) -> None:
    current = build_fixture_store(synthetic_root.config)
    directory = legacy_store(current, current.parent / "legacy-v1")
    with pytest.raises(ValueError, match="Unsupported player store schema"):
        PlayerFrameStore(directory)
