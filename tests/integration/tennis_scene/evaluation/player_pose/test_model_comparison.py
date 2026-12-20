import json

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.evaluation.player_pose.scoring import Predictions
from tests.support.tennis_scene.evaluation.player_pose.model_comparison_fixtures import (
    FRAMES,
)
from tests.support.tennis_scene.evaluation.player_pose.model_comparison_fixtures import (
    comparison as comparison,
)


def test_pose_rows_keep_both_people_and_zero_detection_frames(comparison, tmp_path):
    rows, _ = comparison
    header = rows.PredictionHeader(
        "meiji_4cam/pin", "1" * 64, "ecpose-l-o365", "pt16", True
    )
    keypoints: NDArray[np.float32] = np.zeros((2, 17, 3), np.float32)
    keypoints[1, 9] = (121, 56, 0.75)
    predictions = {
        FRAMES[0]: Predictions(
            np.array([[2, 4, 17, 32], [82, 37, 136, 119]], np.float32),
            np.array([0.5, 0.875], np.float32),
            keypoints,
        ),
        FRAMES[1]: Predictions(
            np.empty((0, 4), np.float32),
            np.empty(0, np.float32),
            np.empty((0, 17, 3), np.float32),
        ),
    }
    path = tmp_path / "predictions.jsonl"
    rows.write_predictions(path, header, predictions, expected_frames=FRAMES)

    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert saved[0] == {
        "schema": "player_model_predictions_v1",
        "benchmark_id": "meiji_4cam/pin",
        "manifest_sha256": "1" * 64,
        "model_id": "ecpose-l-o365",
        "backend": "pt16",
        "has_pose": True,
    }
    assert saved[1]["camera_id"] == "cam0"
    assert saved[1]["boxes_xyxy"] == saved[1]["keypoints_xyc"] == []
    assert saved[2]["keypoints_xyc"][1][9] == [121, 56, 0.75]
    restored = rows.read_predictions(path, header, expected_frames=FRAMES)
    assert restored[FRAMES[1]].keypoints_xyc.shape == (0, 17, 3)
    np.testing.assert_array_equal(restored[FRAMES[0]].boxes_xyxy[1], [82, 37, 136, 119])
    np.testing.assert_array_equal(
        restored[FRAMES[0]].keypoints_xyc[1, 9], [121, 56, 0.75]
    )
