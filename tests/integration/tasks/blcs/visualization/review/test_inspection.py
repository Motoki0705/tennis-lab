from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.support.tasks.blcs.visualization.review.inspection_fixtures import _evidence
from tests.support.tasks.blcs_inspection import _scene
from tests.support.tasks.blcs_inspection import review_root as review_root


def test_saved_uv_teachers_and_units_are_preserved(review_root: Path) -> None:
    evidence = _evidence(review_root)
    assert evidence["source"]["rgb"] == "not_saved"
    assert evidence["contract"]["court_saved_points"] == 20
    assert evidence["contract"]["normalization"]["scale_xyz_m"] == [11.885] * 3
    assert evidence["dataset"] == {
        "scene_count": 1,
        "split_counts": {"train": 1, "val": 0, "test": 0},
        "scene_splits": ["train"],
    }
    np.testing.assert_array_equal(
        evidence["ball"]["position_m"],
        np.load(_scene(review_root) / "ball_pos_world.npy"),
    )
    camera = evidence["cameras"][0]
    assert len(camera["court"]["saved_uv"]) == 20
    assert camera["ball"]["summary"]["max_error_px"] < 0.001
    assert camera["ball"]["summary"]["visibility_mismatches"] == 0
    assert camera["ball"]["saved_uv"][2][0] > 1  # keep the outside observation
    assert camera["ball"]["saved_visibility"][2] is False
    assert camera["ball"]["projected_uv"][3] == [
        None,
        None,
    ]  # behind-camera UV is undefined
    assert camera["ball"]["error_px"][3] is None
    assert evidence["ball"]["normalization"]["position"]["status"] == "ok"
