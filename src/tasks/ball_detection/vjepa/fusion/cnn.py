"""The frozen CNN of an exported scene detector: one feature per source frame.

Training takes the feature of a frame from the same window as scene inference:
T-frame windows every T/2 frames, the one whose centre is nearest (the earlier
one on a tie). A feature mixes up to 11 frames on both sides, so a frame near
the edge of another window would have a different feature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.ball_detection.inference.x3d_dpt import scene_dpt_input_contract
from src.tasks.ball_detection.model_io.mdd_heatmap import restore_heatmap_model
from src.tasks.ball_detection.models.mdd import MDDDPTDetector
from src.tasks.ball_detection.training.runtime.compilation import (
    compile_coordinate_model,
    coordinate_compile_scope,
)
from src.tasks.ball_detection.vjepa.grid import Size
from src.tennis_scene.analytics.ingest.input_files import FileRef

STRIDES = (8, 16, 32, 64)  # input pixels per cell of the four feature levels
Levels = tuple[Tensor, ...]


@dataclass(frozen=True)
class WindowPlan:
    """The windows that own some source frames, and where each of these frames is in them."""

    frames: NDArray[np.int64]  # source frames to decode, increasing
    windows: NDArray[np.int64]  # [W, T] positions in ``frames``
    window: NDArray[np.int64]  # [N] owning window of each wanted frame
    time: NDArray[np.int64]  # [N] its time in that window


def plan_windows(wanted: NDArray[np.int64], owners: NDArray[np.int64], length: int) -> WindowPlan:
    """``owners`` is the result of ``owner_starts`` for the complete video."""
    starts = owners[wanted]
    first, window = np.unique(starts, return_inverse=True)
    source = first[:, None] + np.arange(length)
    frames = np.unique(source)
    return WindowPlan(frames, np.searchsorted(frames, source), window, wanted - starts)


class FrozenCNN:
    """Input transform and encoder of the detector, without gradients.

    BF16 autocast on CUDA, FP32 on the CPU, as scene inference runs it.
    """

    def __init__(self, reference: FileRef, *, device: torch.device, compile_mode: str) -> None:
        saved = torch.load(reference.verify(), map_location="cpu", weights_only=True)
        self.detector: MDDDPTDetector = restore_heatmap_model(saved)
        config, contract = self.detector.config, saved.get("scene_input_contract", {})
        height, width = contract.get("image_size_hw", (0, 0))
        if contract != scene_dpt_input_contract(
            image_size=(height, width), frames=config.frames, input_channels=config.input_channels
        ):
            raise ValueError(f"{reference.path}: not an exported scene detector")
        self.reference, self.device = reference, device
        self.image_size: Size = (height, width)
        self.frames = config.frames
        self.detector.to(device).eval().requires_grad_(False)
        compile_coordinate_model(self.detector.encoder, mode=compile_mode)

    @property
    def level_shapes(self) -> tuple[tuple[int, int, int], ...]:
        height, width = self.image_size
        channels = self.detector.encoder.feature_channels
        return tuple(
            (count, -(-height // stride), -(-width // stride))
            for count, stride in zip(channels, STRIDES, strict=True)
        )

    def encode(self, rgb: Tensor) -> Levels:
        """uint8 RGB ``[T, 3, H, W]`` of one window to four levels ``[T, C, h, w]``."""
        if rgb.shape != (self.frames, 3, *self.image_size) or rgb.dtype != torch.uint8:
            raise ValueError(f"Expected one uint8 window of {self.frames} RGB frames {self.image_size}")
        cuda = self.device.type == "cuda"
        with (
            torch.no_grad(), coordinate_compile_scope(self.detector.encoder),
            torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda),
        ):
            levels = self.detector.encoder(self.detector.mdd(rgb.to(self.device, non_blocking=True)[None]))
        return tuple(level[0] for level in levels)

    def encode_frames(self, plan: WindowPlan, rgb: Tensor) -> Levels:
        """BF16 features of the wanted frames in host memory; ``rgb`` holds ``plan.frames``.

        BF16 loses nothing on CUDA: the first layer of the decoder converts its
        input to BF16 anyway.
        """
        parts = []
        for number, positions in enumerate(plan.windows):
            time = torch.from_numpy(plan.time[plan.window == number]).to(self.device)
            levels = self.encode(rgb[torch.from_numpy(positions).to(rgb.device)])
            parts.append([level[time].to(torch.bfloat16).cpu() for level in levels])
        return tuple(torch.cat(level) for level in zip(*parts, strict=True))
