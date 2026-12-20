from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.synthetic_data_generation.dataset.court.review.service import (
    ReviewService,
)


@pytest.fixture
def owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ReviewService, dict[str, Any], str]:
    scene = tmp_path / "B00"
    root = scene / "datasets/court"
    root.mkdir(parents=True)
    (scene / "alignment").mkdir()
    (root / "dataset.json").write_text("{}")
    (scene / "alignment/alignment.json").write_text("{}")
    sample = {
        "sample_id": "sample-1",
        "width": 80,
        "height": 40,
        "rgb": "rgb.npy",
        "labels": "label.json",
        "projection": {"courts": []},
        "camera": {
            "camera_id": "sample-1",
            "intrinsics": np.eye(3).ravel().tolist(),
            "camera_to_scene": np.eye(4).ravel().tolist(),
        },
        "trajectory_id": "trajectory-1",
        "view_id": "view-1",
        "trajectory_frame_index": 0,
        "trajectory_group_id": "group-1",
        "split": "train",
    }
    np.save(root / "rgb.npy", np.full((40, 80, 3), 0.5, dtype=np.float32))
    (root / "label.json").write_text(json.dumps(sample))
    service = ReviewService(tmp_path)
    data = {
        "samples": {"sample-1": sample},
        "rejected_samples": {
            "reject-1": dict(
                sample,
                sample_id="reject-1",
                projection=None,
                reasons=["ambiguous_camera_relative_near_far:court-000"],
            )
        },
        "schema": "canonical_court_dataset_v3",
        "summary": {"id": "B00"},
        "image_store": None,
    }
    monkeypatch.setattr(service, "_cached_load", lambda scene, revision: data)
    return service, sample, service.revision("B00")
