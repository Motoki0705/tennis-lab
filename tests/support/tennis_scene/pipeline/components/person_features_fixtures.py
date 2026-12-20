from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from src.tennis_scene.pipeline.components.people import person_features as module
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.contracts import SourceVideo


def inputs(tmp_path: Path) -> module.PersonFeaturesInput:
    # Empty middle and trailing frames; kept detector rows are deliberately sparse.
    video = SourceVideo('cam', tmp_path / 'source.mp4', 'media', 5, 30., 64, 48)
    detections = PersonDetectionOutput('cam', np.array([0, 2, 2, 3, 4, 4], np.int64),
        np.array([[2, 3, 18, 35], [31, 5, 55, 27], [4, 7, 26, 43], [32, 9, 60, 45]], np.float32),
        np.array([.8, .9, .6, .7], np.float32), np.array([3, 8, 11, 19], np.int64))
    return module.PersonFeaturesInput(video, detections)


class Encoder:
    name = 'clipreid_vitb16_market1501'
    input_size = (8, 4)
    calls: list[int] = []

    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        self.calls.append(len(pixels))
        result = torch.zeros((len(pixels), 1280))
        # The first channel identifies the source frame, the second its box.
        result[:, :2] = pixels[:, :2, 0, 0]
        return torch.nn.functional.normalize(result, dim=1)


def reader(*args: Any, **kwargs: Any) -> Any:
    for frame in range(5):
        image: np.ndarray = np.empty((48, 64, 3), np.uint8)
        image[..., 0] = 7
        image[..., 1] = np.arange(64)[None] + 20
        image[..., 2] = 50 + frame * 20
        yield SimpleNamespace(index=frame, frame=image)
