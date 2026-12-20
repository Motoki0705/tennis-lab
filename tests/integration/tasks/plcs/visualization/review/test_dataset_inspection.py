"""Observation review must expose missing/malformed data and teacher correspondence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.tasks.plcs.visualization.review.dataset_inspection import split_inventory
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


def test_optional_canonical_absence_is_reported_without_replacing_world_teacher(
    dataset: tuple[Path, PLCSDatasetReviewService],
) -> None:
    root, service = dataset
    (root / "scenes/scene_000000/canonical_pose_3d.npy").unlink()
    scene_data = service.scene("single_object", "scene_000000")
    document = service.inspection("single_object", "scene_000000", scene_data["revision"]).document
    assert document["canonical_shape"] is None
    assert document["cameras"][0]["human"]["max_error_px"] == pytest.approx(0)


def test_split_integrity_reports_unknown_duplicate_and_unassigned_scenes(
    dataset: tuple[Path, PLCSDatasetReviewService],
) -> None:
    root, _ = dataset
    (root / "train.txt").write_text(
        "scene_000000\nscene_000000\nghost\n", encoding="utf-8"
    )
    (root / "val.txt").unlink()
    report = split_inventory(root)
    assert report["missing_files"] == ["val.txt"]
    assert report["unknown_scenes"] == ["train:ghost"]
    assert report["duplicate_entries"] == ["train:scene_000000"]
    assert report["unassigned_scenes"] == ["scene_000001"]
