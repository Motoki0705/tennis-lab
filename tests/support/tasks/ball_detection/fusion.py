"""A small scene detector for the V-JEPA fusion tests, exported to a file or in memory."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from src.tasks.ball_detection.inference.x3d_dpt import scene_dpt_input_contract
from src.tasks.ball_detection.model_io.mdd_heatmap import heatmap_model_payload
from src.tasks.ball_detection.models.mdd import MDDDPTDetector
from src.tasks.ball_detection.vjepa.fusion.cnn import FrozenCNN
from src.tasks.ball_detection.vjepa.grid import Size
from src.tennis_scene.analytics.ingest.input_files import FileRef
from tests.support.tasks.ball_detection.temporal import small_model
from tests.support.tasks.ball_detection.top_point import digest


def _detector(seed: int) -> MDDDPTDetector:
    """Random weights with the topology of the adapted detector."""
    config = replace(small_model("dpt"), encoder_variant="x3d_csn", temporal_mixing="depthwise3d",
                     residual_blocks=(0, 1, 1, 1, 1, 1))
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return MDDDPTDetector(config)


class UnsavedCNN(FrozenCNN):
    """The CNN of ``scene_detector`` with the same seed, without a file to restore it from.

    CPU Unit does not restore weights from files. An integration test compares
    this one with the CNN that the constructor of ``FrozenCNN`` restores.
    """

    def __init__(self, *, image_size: Size, seed: int = 0) -> None:
        self.detector = _detector(seed).eval().requires_grad_(False)
        self.reference, self.device = FileRef(Path("never-saved.pt"), "0" * 64), torch.device("cpu")
        self.image_size, self.frames = image_size, self.detector.config.frames


def scene_detector(path: Path, *, image_size: Size, seed: int = 0) -> FileRef:
    """The detector as the scene pipeline reads it, with its input contract."""
    model = _detector(seed)
    contract = scene_dpt_input_contract(image_size=image_size, frames=model.config.frames, input_channels=5)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(heatmap_model_payload(model), scene_input_contract=contract), path)
    return FileRef(path, digest(path))
