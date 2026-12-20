from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
import pytest

from src.synthetic_data_generation.dataset.court.review.service import (
    ReviewService,
)
from tests.support.court_review import owner as owner


def test_overlay_reads_float_rgb_and_preserves_aspect(
    owner: tuple[ReviewService, dict[str, Any], str],
) -> None:
    service, _, revision = owner
    result = service.overlay("B00", revision, "sample-1", 40)
    image = cv2.imdecode(np.frombuffer(result, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    assert image.shape == (20, 40, 3)
    assert np.allclose(image, 128, atol=1)


def test_changed_revision_rejects_cached_image(
    owner: tuple[ReviewService, dict[str, Any], str],
) -> None:
    service, _, revision = owner
    service.overlay("B00", revision, "sample-1", 40)
    (service.root / "B00/datasets/court/dataset.json").write_text('{"new": true}')
    with pytest.raises(RuntimeError, match="changed"):
        service.overlay("B00", revision, "sample-1", 40)


def test_source_run_change_invalidates_images_and_details(
    owner: tuple[ReviewService, dict[str, Any], str],
) -> None:
    service, _, revision = owner
    (service.root / "B00/run.json").write_text(
        '{"scene_id":"B00","source_video":"changed.mp4"}'
    )
    with pytest.raises(RuntimeError, match="changed"):
        service.sample_detail("B00", revision, "sample-1")


def test_publication_distinguishes_missing_source_and_reject_details(
    owner: tuple[ReviewService, dict[str, Any], str],
) -> None:
    service, sample, _ = owner
    dataset: dict[str, Any] = {
        "schema": "canonical_court_dataset_v3",
        "status": "completed",
        "samples": [sample],
        "trajectory_groups": [],
        "metrics": {
            "accepted_frame_count": 1,
            "rejected_frame_count": 7,
            "split_frame_counts": {"train": 1, "validation": 0, "test": 0},
        },
    }
    descriptor = service.root / "B00/datasets/court/dataset.json"
    descriptor.write_text(json.dumps(dataset))
    result = service.publication("B00", dataset)
    assert result["source_video"] is None
    assert result["generation_state"] is None
    assert result["rejected_count"] == 7
    assert result["rejected_record_count"] is None
    assert result["renderer_rasters_retained"] is None
    dataset["metrics"]["accepted_frame_count"] = 2
    with pytest.raises(ValueError, match="acceptance metrics"):
        service.publication("B00", dataset)
