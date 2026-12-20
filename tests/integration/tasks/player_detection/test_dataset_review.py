from __future__ import annotations

import json

import pytest

from src.tasks.player_detection.data.detection_dataset import select_detection_frames
from src.tasks.player_detection.review.service import StoreReview
from tests.support.tasks.player_detection.review import review as review


def test_review_preserves_unresolved_and_unstored_frames(review: StoreReview) -> None:
    clip = review.store.clips[0]
    frame = review.frame(clip.clip_id, 2)
    assert frame["reviewed"] is True
    assert frame["selection_reason"] == "unresolved_player"
    unresolved = frame["annotations"][1]
    assert unresolved["bbox_source"] == "unresolved"
    assert unresolved["bbox_xyxy"] is None
    assert unresolved["visible_bbox_xyxy"] is None
    assert unresolved["visible_box_eligible"] is False
    assert unresolved["default_training_box"] is False
    assert frame["annotations"][0]["visible_box_eligible"] is True
    assert frame["annotations"][0]["default_training_box"] is False
    assert "NaN" not in json.dumps(frame, allow_nan=False)
    timeline = review.timeline(clip.clip_id)
    assert timeline["missing_ranges"] == [[0, 0], [3, 3], [5, 5]]
    assert timeline["unstored_frames"] == 3
    assert [frame["frame_index"] for frame in timeline["frames"]] == [1, 2, 4]
    with pytest.raises(FileNotFoundError, match="absence is not a negative"):
        review.frame(clip.clip_id, 0)


def test_review_eligibility_matches_training_selection_and_retains_amodal_boxes(review: StoreReview) -> None:
    selected = select_detection_frames(review.store, "train", review.selection, frame_stride=1)
    assert [row for row, reason in enumerate(review.reasons) if reason == "eligible"] == selected.frames.tolist()
    clip = review.store.clips[0]
    frame = review.frame(clip.clip_id, 4)
    bbox = frame["annotations"][0]
    assert bbox["truncated"] is True
    assert bbox["bbox_xyxy"] == [80.0, 20.0, 120.0, 70.0]
    assert bbox["visible_bbox_xyxy"] == [80.0, 20.0, 96.0, 64.0]
    assert frame["selection_reason"] == "eligible"
    assert review.summary()["counts"]["unresolved"] == 1
