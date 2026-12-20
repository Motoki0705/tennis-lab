import json
from pathlib import Path

import numpy as np

from src.tasks.plcs.scripts.analysis.analyze_skeleton_validity import (
    main,
)
from tests.support.tasks.plcs_skeleton import _archive_arrays


def test_cli_surveys_target_prediction_exports_and_saved_scene_separately(
    tmp_path: Path,
) -> None:
    pose, padding = _archive_arrays()
    archive = tmp_path / "coco17.npz"
    np.savez(archive, pose_m=pose[None], padding_mask=padding[None, None])
    scene_dir = tmp_path / "scenes" / "sample"
    scene_dir.mkdir(parents=True)
    np.save(scene_dir / "human_kp_3d.npy", pose[:2])
    output = tmp_path / "report.json"
    assert (
        main(
            [
                "--target",
                str(archive),
                "--prediction",
                str(archive),
                "--target-scenes",
                str(scene_dir.parent),
                "--output",
                str(output),
                "--length-thresholds-m",
                "0",
                "4",
                "--plane-thresholds",
                "0",
                ".5",
            ]
        )
        == 0
    )
    result = json.loads(output.read_text())
    # The report records the adopted API domain (#1539) next to the candidates.
    assert result["api_thresholds"] == {
        "min_bone_length_m": 1e-6,
        "min_plane_sine": 1e-6,
    }
    assert set(result["sources"]) == {"target", "prediction", "target_scenes"}
    assert (
        result["sources"]["target"]["metrics"]
        == result["sources"]["prediction"]["metrics"]
    )
    assert (
        result["sources"]["target_scenes"]["metrics"]
        == result["sources"]["target"]["metrics"]
    )
