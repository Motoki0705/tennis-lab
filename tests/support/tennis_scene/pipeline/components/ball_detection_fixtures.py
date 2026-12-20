from __future__ import annotations

import torch

from src.tasks.ball_detection.model_io import BallPrediction
from src.tasks.ball_detection.model_io.candidates import decode_candidates
from src.tasks.ball_detection.model_io.contracts import BallCandidateConfig
from src.utils.data.heatmaps import heatmaps_to_argmax


class _TypedBallPredictor:
    configured_frames = 2

    def predict(self, images: torch.Tensor, *, candidate_config: BallCandidateConfig) -> BallPrediction:
        batch_size = images.shape[0]
        heatmaps = torch.full((batch_size, 2, 6, 11), .01)
        heatmaps[:, 0, 1, 1], heatmaps[:, 1, 2, 3] = .6, .8
        heatmaps[:, :, 5, 10] = .04
        return _prediction(heatmaps, candidate_config)


def _prediction(heatmaps: torch.Tensor, config: BallCandidateConfig) -> BallPrediction:
    coords, confidence = heatmaps_to_argmax(heatmaps)
    return BallPrediction(
        coords=coords, confidence=confidence, heatmaps=heatmaps,
        candidates=decode_candidates(heatmaps, config=config, subpixel_refine=False),
    )
