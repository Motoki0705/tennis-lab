"""One point per 30 Hz frame, without a threshold."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.ball_detection.vjepa.decoder import VJEPABallDecoder, decode_logits
from src.tasks.ball_detection.vjepa.grid import from_pairs, uv_to_source
from src.utils.data.heatmaps import heatmaps_to_argmax, refine_peaks_log_parabolic


def decode_peaks(logits: Tensor) -> tuple[NDArray[np.float64], NDArray[np.float32]]:
    """Highest cell of every heatmap in source pixels, refined like the X3D/CSN + DPT detector."""
    if not torch.isfinite(logits).all():
        raise ValueError("The decoder produced nonfinite logits")
    maps = logits.float().sigmoid()
    uv, score = heatmaps_to_argmax(maps)
    uv = refine_peaks_log_parabolic(maps, uv)
    height, width = maps.shape[-2:]
    return uv_to_source(uv.double().cpu().numpy(), (height, width)), score.cpu().numpy()


def predict_points(
    model: VJEPABallDecoder, features: Tensor, frames: int, *, device: torch.device, batch: int
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """``[frames, 2]`` source pixels and ``[frames]`` peak probabilities of one view."""
    model.eval()
    with torch.inference_mode():
        parts = [decode_peaks(decode_logits(model, part, device)) for part in features.split(batch)]
    xy, score = (np.concatenate(values) for values in zip(*parts, strict=True))
    return from_pairs(xy, frames).astype(np.float32), from_pairs(score, frames)
