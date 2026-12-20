from src.tasks.ball_detection.visualization.inference.service import DetectionService
from tests.unit.tasks.ball_detection.visualization.conftest import (
    make_clip_dataset as make_clip_dataset,
)
from tests.unit.tasks.ball_detection.visualization.conftest import (
    make_tiny_checkpoint as make_tiny_checkpoint,
)


def test_no_match_distance_is_undefined(
    tmp_path, make_clip_dataset, make_tiny_checkpoint
):
    make_clip_dataset(tmp_path / "data" / "ball_detection" / "web")
    make_tiny_checkpoint(
        tmp_path / "outputs" / "ball_detection" / "tiny.ckpt", num_frames=2
    )
    result = DetectionService(tmp_path).infer(
        "tiny.ckpt", "web::chat_annotation/game1__Clip1", count=2, threshold=1.0, device="cpu"
    )
    assert result["metrics"]["matched_detections"] == 0
    assert result["metrics"]["mean_distance_px"] is None
