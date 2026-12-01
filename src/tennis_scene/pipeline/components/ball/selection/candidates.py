"""Decode the saved detector maps and preserve the native NMS peak provenance."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.ball.ball_evidence import BallHeatmapEvidence
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    BallCandidateSet,
    CandidateOrigin,
)
from src.utils.data.heatmaps import heatmaps_to_argmax, refine_peaks_log_parabolic
from src.utils.geometry.keypoints import denormalize_grid_keypoints


@dataclass(frozen=True)
class BallCandidateDecoder:
    """Use the same threshold and subpixel setting as the detector."""

    score_threshold: float
    subpixel_refine: bool

    def __post_init__(self) -> None:
        if not isfinite(self.score_threshold) or not 0 <= self.score_threshold <= 1:
            raise ValueError("Ball candidate score threshold must be in [0,1]")
        if type(self.subpixel_refine) is not bool:
            raise ValueError("Ball subpixel_refine must be bool")

    def decode(self, evidence: BallHeatmapEvidence, max_candidates: int) -> BallCandidateSet:
        if max_candidates not in (1, 8) or evidence.config.max_candidates < max_candidates:
            raise ValueError("Candidate selection needs K=1 or K=8 and at least K saved NMS slots")
        heatmaps = evidence.heatmaps
        count, height, width = heatmaps.shape
        uv: NDArray[np.float32] = np.zeros((count, max_candidates, 2), np.float32)
        scores: NDArray[np.float32] = np.zeros((count, max_candidates), np.float32)
        origin: NDArray[np.uint8] = np.zeros((count, max_candidates), np.uint8)
        local_slots: NDArray[np.int64] = np.full((count, max_candidates), -1, np.int64)
        argmax_cells: NDArray[np.int64] = np.empty((count, 2), np.int64)
        # Bound the working copy and keep read-only artifact memory maps read-only.
        for start in range(0, count, 32):
            frames = slice(start, start + 32)
            maps = torch.from_numpy(np.array(heatmaps[frames], copy=True))
            raw, values = heatmaps_to_argmax(maps)
            argmax_cells[frames] = (raw * raw.new_tensor([width - 1, height - 1])).round().long().numpy()
            if self.subpixel_refine:
                raw = refine_peaks_log_parabolic(maps, raw)
            uv[frames, 0] = denormalize_grid_keypoints(raw.numpy(), *evidence.source_size_wh)
            scores[frames, 0] = values.numpy()

        raw_valid = scores[:, 0] > 0
        uv[~raw_valid, 0] = 0
        origin[raw_valid, 0] = CandidateOrigin.ARGMAX
        peak_valid = evidence.candidate_valid & (evidence.candidate_scores > 0)
        nms_available = peak_valid[:, 0]
        nms_match = nms_available & raw_valid & (evidence.candidate_cells[:, 0] == argmax_cells).all(axis=1)
        if max_candidates == 8:
            for frame in np.flatnonzero(raw_valid):
                seen = {tuple(argmax_cells[frame])}
                index = 1
                for slot in np.flatnonzero(peak_valid[frame]):
                    cell = tuple(evidence.candidate_cells[frame, slot])
                    if cell in seen:
                        continue
                    seen.add(cell)
                    uv[frame, index] = evidence.candidate_uv_px[frame, slot]
                    scores[frame, index] = evidence.candidate_scores[frame, slot]
                    origin[frame, index] = CandidateOrigin.LOCAL_PEAK
                    local_slots[frame, index] = slot
                    index += 1
                    if index == max_candidates:
                        break
        eligible = (origin != CandidateOrigin.MISSING) & (scores >= self.score_threshold)
        return BallCandidateSet(uv, scores, origin, eligible, local_slots, nms_available, nms_match)
