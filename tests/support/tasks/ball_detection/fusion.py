"""A small exported scene detector for the V-JEPA fusion tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from src.tasks.ball_detection.inference.x3d_dpt import scene_dpt_input_contract
from src.tasks.ball_detection.model_io.mdd_heatmap import heatmap_model_payload
from src.tasks.ball_detection.models.mdd import MDDDPTDetector
from src.tennis_scene.analytics.ingest.input_files import FileRef
from tests.support.tasks.ball_detection.temporal import small_model
from tests.support.tasks.ball_detection.top_point import digest


def scene_detector(path: Path, *, image_size: tuple[int, int], seed: int = 0) -> FileRef:
    """Random weights with the topology and the contracts of the adapted detector."""
    config = replace(small_model("dpt"), encoder_variant="x3d_csn", temporal_mixing="depthwise3d",
                     residual_blocks=(0, 1, 1, 1, 1, 1))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = MDDDPTDetector(config)
    contract = scene_dpt_input_contract(image_size=image_size, frames=config.frames, input_channels=5)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(heatmap_model_payload(model), scene_input_contract=contract), path)
    return FileRef(path, digest(path))
