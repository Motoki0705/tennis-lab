import torch

from src.tasks.ball_detection.model_io.contracts import (
    BallCandidates,
    BallPrediction,
)
from tests.support.tasks.ball_detection.training_data import (
    inputs,
    meiji,
)


class WindowPredictor:
    configured_frames = 4

    def __init__(self, ties=True):
        self.ties = ties

    def predict(self, images, *, candidate_config):
        assert images.dtype == torch.float32
        assert images.min() >= 0 and images.max() <= 1
        b, t = images.shape[:2]
        k, p = candidate_config.max_candidates, candidate_config.patch_size
        coords = torch.arange(t, dtype=torch.float32)[None, :, None].expand(b, t, 2) / 10
        score = torch.full((b, t), 0.8) if self.ties else 0.5 + coords[..., 0]
        return BallPrediction(coords, score, torch.zeros(b, t, 3, 3), BallCandidates(
            coords[:, :, None].expand(b, t, k, 2), score[:, :, None].expand(b, t, k),
            torch.ones(b, t, k, dtype=torch.bool), torch.zeros(b, t, k, 2, dtype=torch.long),
            torch.zeros(b, t, k, p, p), torch.ones(b, t, k, p, p, dtype=torch.bool), candidate_config,
        ))


def make_clip(tmp_path, n):
    meiji(tmp_path, ["test"], n, scale=2)
    return inputs(tmp_path, "meiji"), "meiji/video_001/clip_000/cam0"
