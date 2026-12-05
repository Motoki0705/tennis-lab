"""Small detector evidence fixtures for ball point contracts."""

import numpy as np
import torch
from numpy.typing import NDArray

from src.tasks.ball_detection.model_io.candidates import decode_candidates
from src.tasks.ball_detection.model_io.contracts import BallCandidateConfig
from src.tennis_scene.pipeline.components.ball.ball_evidence import BallHeatmapEvidence
from src.utils.geometry.keypoints import denormalize_grid_keypoints


def synthetic_evidence(maps: NDArray[np.float32], size: tuple[int, int], *, subpixel: bool = True) -> BallHeatmapEvidence:
    config = BallCandidateConfig(max_candidates=8, nms_kernel=5, patch_size=5)
    peaks = decode_candidates(torch.from_numpy(maps)[None], config=config, subpixel_refine=subpixel)
    frames: NDArray[np.int64] = np.arange(len(maps), dtype=np.int64)
    return BallHeatmapEvidence(
        size, config, maps, denormalize_grid_keypoints(peaks.coords[0].numpy(), *size),
        peaks.scores[0].numpy(), peaks.valid[0].numpy(), peaks.cells[0].numpy(), peaks.patches[0].numpy(),
        peaks.patch_valid[0].numpy(), frames, np.zeros_like(frames),
    )
