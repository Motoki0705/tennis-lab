from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.plcs.visualization.review.dataset_service import PLCSDatasetReviewService
from tests.support.tasks.plcs_inspection import dataset as dataset


def test_saved_uv_and_visibility_corruption_are_reported(
    dataset: tuple[Path, PLCSDatasetReviewService],
) -> None:
    root, service = dataset
    scene = root / "scenes/scene_000000"
    uv = np.load(scene / "cam_0_human_kp_uv.npy")
    uv[0, 0, 0] += 0.01
    np.save(scene / "cam_0_human_kp_uv.npy", uv)
    visible = np.load(scene / "cam_0_human_kp_vis.npy")
    visible[1, 0] = True
    np.save(scene / "cam_0_human_kp_vis.npy", visible)
    scene_data = service.scene("single_object", "scene_000000")
    document = service.inspection("single_object", "scene_000000", scene_data["revision"]).document
    report = document["cameras"][0]["human"]
    assert report["max_error_px"] == pytest.approx(12.8, abs=1e-3)
    assert report["visibility_mismatch_count"] == 1
    assert report["visible_outside_count"] == 1
