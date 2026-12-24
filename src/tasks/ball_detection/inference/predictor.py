"""Inference predictor for ball detection."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Self

import torch
from torch import Tensor

from src.tasks.ball_detection.checkpoints.heatmap import load_ball_checkpoint
from src.tasks.ball_detection.model_io.adapters import BallModelIOAdapter
from src.tasks.ball_detection.model_io.contracts import (
    DEFAULT_CANDIDATE_CONFIG,
    BallCandidateConfig,
    BallModelIOError,
    BallPrediction,
)
from src.tasks.ball_detection.model_io.normalization import (
    IDENTITY_NORMALIZATION,
    BallImageNormalization,
)
from src.tasks.base.inference.predictor import BasePredictor
from src.tasks.base.model_io import BoundModelIO
from src.utils.configuration import PathResolver, PathRole
from src.utils.device import resolve_device
from src.utils.inference_recording import span


class BallDetectionPredictor(BasePredictor[BallPrediction]):
    """Predictor for ball detection.

    Provides inference over frame sequences to produce ball heatmaps and
    peak coordinates.

    Attributes:
        model: Ball detection model instance.
        device: Device for inference.
        subpixel_refine: Whether peak coordinates are refined to sub-cell
            precision (log-parabolic fit) instead of raw lattice argmax.
        image_size_hw: Input size of the checkpoint's training; ``None`` for a
            model that was not restored from a checkpoint.
    """

    def __init__(
        self,
        model_io: BoundModelIO[Tensor, Tensor, Tensor],
        device: torch.device,
        *,
        subpixel_refine: bool,
        image_normalization: BallImageNormalization = IDENTITY_NORMALIZATION,
        image_size_hw: tuple[int, int] | None = None,
    ) -> None:
        if not isinstance(model_io.adapter, BallModelIOAdapter):
            raise BallModelIOError(
                "BallDetectionPredictor requires a ball model-I/O adapter."
            )
        self.model_io = model_io
        self.model = model_io.model
        self.adapter = model_io.adapter
        self.device = device
        self.subpixel_refine = subpixel_refine
        self.image_normalization = image_normalization
        self.image_size_hw = image_size_hw

        self.adapter.validate_model_pair(self.model)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path | Iterable[str | Path],
        *,
        resolver: PathResolver,
        device: str | torch.device,
        subpixel_refine: bool,
        strict: bool,
        weights_only: bool,
        checkpoint_role: PathRole = PathRole.CHECKPOINT,
        **kwargs: Any,
    ) -> Self:
        """Restore one checkpoint's model and adapter without training state."""
        if kwargs:
            raise TypeError(f"Unsupported Ball checkpoint options: {sorted(kwargs)}")
        checkpoints = cls._ensure_checkpoint(checkpoint_path, resolver=resolver, role=checkpoint_role)
        if len(checkpoints) != 1:
            raise ValueError(
                f"{cls.__name__} expects a single checkpoint, got {len(checkpoints)} checkpoints."
            )
        resolved_device = resolve_device(device)
        loaded = load_ball_checkpoint(checkpoints[0], strict=strict, weights_only=weights_only, resolver=resolver)
        return cls(
            model_io=loaded.model_io,
            device=resolved_device,
            subpixel_refine=subpixel_refine,
            image_normalization=loaded.image_normalization,
            image_size_hw=loaded.image_size_hw,
        )

    def predict(
        self,
        images: Tensor,
        *,
        candidate_config: BallCandidateConfig = DEFAULT_CANDIDATE_CONFIG,
    ) -> BallPrediction:
        """Run inference on a batch of frame sequences.

        Args:
            images: Input frames of shape ``(B, T, 3, H, W)`` as float32 in
                ``[0, 1]``. Already resized and scaled from raw RGB values.
                The checkpoint's saved normalization is applied internally.
        Returns:
            Typed coordinates, confidence, dense probability heatmaps and
            unthresholded local candidate evidence on CPU.
        """
        if not isinstance(images, Tensor):
            raise BallModelIOError("Ball detector input must be a Tensor.")
        with torch.no_grad():
            with span("transfer", model="Ball"):
                transferred = images.to(self.device)
            with span("preprocess", model="Ball", device=str(self.device)):
                call = self.adapter.prepare_model_call(
                    transferred, image_normalization=self.image_normalization,
                )
            del transferred
            with span("inference", model="Ball", batch_shape=list(call.model_input.shape)):
                logits = self.model(*call.model_args)
            with span("postprocess", model="Ball"):
                return self.adapter.prediction(
                    logits,
                    call,
                    subpixel_refine=self.subpixel_refine,
                    candidate_config=candidate_config,
                )

    @property
    def configured_frames(self) -> int:
        """Return the checkpoint's declared sequence length contract."""
        return int(self.adapter.spec.configured_frames)
