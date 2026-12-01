"""Small detector evidence and selector inputs for ball point contracts."""

from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import OmegaConf

from src.tasks.ball_detection.model_io.candidates import decode_candidates
from src.tasks.ball_detection.model_io.contracts import BallCandidateConfig
from src.tennis_scene.pipeline.components.ball.ball_evidence import BallHeatmapEvidence
from src.tennis_scene.pipeline.components.ball.ball_points import BallPointsConfig
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    BallCandidateSet,
    BallPointsMethod,
)
from src.tennis_scene.pipeline.components.ball.selection.tracklet_dp import (
    TrackletDPConfig,
)
from src.tennis_scene.pipeline.components.ball.selection.wasb import WasbConfig
from src.utils.geometry.keypoints import denormalize_grid_keypoints


def selector_config(method: BallPointsMethod, max_candidates: int) -> BallPointsConfig:
    defaults = OmegaConf.load(Path(__file__).parents[3] / "src/tennis_scene/configs/pipeline.yaml").ball_points
    return BallPointsConfig(method, max_candidates, WasbConfig(**defaults.wasb), TrackletDPConfig(**defaults.tracklet_dp))


def synthetic_evidence(maps: NDArray[np.float32], size: tuple[int, int], *, subpixel: bool = True) -> BallHeatmapEvidence:
    config = BallCandidateConfig(max_candidates=8, nms_kernel=5, patch_size=5)
    peaks = decode_candidates(torch.from_numpy(maps)[None], config=config, subpixel_refine=subpixel)
    frames: NDArray[np.int64] = np.arange(len(maps), dtype=np.int64)
    return BallHeatmapEvidence(
        size, config, maps, denormalize_grid_keypoints(peaks.coords[0].numpy(), *size),
        peaks.scores[0].numpy(), peaks.valid[0].numpy(), peaks.cells[0].numpy(), peaks.patches[0].numpy(),
        peaks.patch_valid[0].numpy(), frames, np.zeros_like(frames),
    )


def synthetic_candidates(points: NDArray[np.floating], scores: NDArray[np.floating]) -> BallCandidateSet:
    valid = scores > 0
    slots: NDArray[np.int64] = np.arange(scores.shape[1], dtype=np.int64)
    origins = np.where(valid, np.where(slots == 0, 1, 2), 0).astype(np.uint8)
    return BallCandidateSet(
        np.where(valid[..., None], points, 0).astype(np.float32), scores.astype(np.float32),
        origins, scores >= .5, np.where(valid, slots - 1, -1),
        np.zeros(len(scores), bool), np.zeros(len(scores), bool),
    )
