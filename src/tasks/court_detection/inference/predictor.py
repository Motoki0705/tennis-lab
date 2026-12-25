"""One checkpoint, one forward, raw Court heads and optional hybrid geometry."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Self, TypeAlias, cast

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor

from src.tasks.base.inference.predictor import BasePredictor
from src.tasks.court_detection.data.contracts import CourtTargetKind
from src.tasks.court_detection.geometry.homography import (
    COURT_HOMOGRAPHY_EDGES,
    court_template_xy,
)
from src.tasks.court_detection.geometry.hybrid_homography import (
    DEFAULT_HYBRID_CONFIG,
    HybridHomographyConfig,
    HybridHomographyResult,
    estimate_hybrid_homography,
)
from src.tasks.court_detection.inference.checkpoint import load_court_checkpoint
from src.tasks.court_detection.inference.contracts import (
    CourtPrediction,
    validate_hybrid_inference_config,
)
from src.tasks.court_detection.model_io.adapters import CourtModelIOAdapter
from src.tasks.court_detection.model_io.contracts import (
    CourtDecodedPrediction,
    CourtKeypointPrediction,
    CourtLinePrediction,
    CourtLogits,
    CourtModelIOError,
    CourtModelOutput,
    CourtSegmentationPrediction,
)
from src.tasks.court_detection.model_io.factory import CourtDetectionBoundModelIO
from src.tasks.court_detection.model_io.images import (
    PreparedCourtImage,
    prepare_court_input,
)
from src.tasks.court_detection.model_io.keypoint_decoder import (
    CourtKeypointDecoderConfig,
    decode_court_keypoint_logits,
)
from src.utils.configuration import PathResolver, PathRole
from src.utils.device import resolve_device
from src.utils.geometry.image_size import ResizeMapping, resize_short_side_aligned
from src.utils.inference_recording import measured, span
from src.utils.schema.court import GROUND_COURT_KP_NAMES

CourtImage: TypeAlias = np.ndarray | Image.Image | Tensor
CourtBoundModelIO: TypeAlias = CourtDetectionBoundModelIO


@dataclass(frozen=True)
class HybridFit:
    """The court fit of one forward, as arrays that another process can receive."""

    points: NDArray[np.float64]
    scores: NDArray[np.float32]
    line_probability: NDArray[np.float32]
    image_size_hw: tuple[int, int]
    image_from_line: ResizeMapping
    config: HybridHomographyConfig

    def run(self) -> HybridHomographyResult:
        with span("postprocess", model="Court", operation="hybrid_homography"):
            return estimate_hybrid_homography(
                court_template_xy(14),
                self.points,
                self.scores,
                self.line_probability,
                edges=np.asarray(COURT_HOMOGRAPHY_EDGES),
                image_size_hw=self.image_size_hw,
                image_from_line=self.image_from_line,
                config=self.config,
            )


class CourtPredictor(BasePredictor[CourtPrediction]):
    """Shared execution path for multi-head and explicitly head-only consumers."""

    def __init__(
        self,
        model_io: CourtBoundModelIO,
        device: torch.device,
        *,
        subpixel_refine: bool = True,
        peak_threshold: float = 0.05,
        nms_kernel: int = 7,
        max_peaks: int = 1,
        hybrid_config: HybridHomographyConfig = DEFAULT_HYBRID_CONFIG,
        checkpoint_identity: dict[str, Any] | None = None,
    ) -> None:
        validate_hybrid_inference_config(hybrid_config)
        if not isinstance(model_io.adapter, CourtModelIOAdapter):
            raise CourtModelIOError("CourtPredictor requires CourtModelIOAdapter")
        self.model_io = model_io
        self.model = model_io.model
        self.adapter = model_io.adapter
        self.device = device
        self.subpixel_refine = subpixel_refine
        self._decoder_config = CourtKeypointDecoderConfig(
            threshold=peak_threshold, nms_kernel=nms_kernel, max_peaks=max_peaks
        )
        self.hybrid_config = hybrid_config
        self.checkpoint_identity = checkpoint_identity or {
            "schema": "provided_court_model_io"
        }
        self.adapter.validate_model_pair(self.model)
        self.model.to(device)
        self.model.eval()

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path | Iterable[str | Path],
        *,
        device: str | torch.device,
        resolver: PathResolver | None = None,
        checkpoint_role: PathRole = PathRole.CHECKPOINT,
        subpixel_refine: bool = True,
        peak_threshold: float = 0.05,
        nms_kernel: int = 7,
        max_peaks: int = 1,
        hybrid_config: HybridHomographyConfig = DEFAULT_HYBRID_CONFIG,
        strict: bool = True,
        weights_only: bool = False,
    ) -> Self:
        validate_hybrid_inference_config(hybrid_config)
        if resolver is not None:
            paths = cls._ensure_checkpoint(
                checkpoint_path, resolver=resolver, role=checkpoint_role
            )
        else:
            if checkpoint_role != PathRole.CHECKPOINT:
                raise CourtModelIOError(
                    "Artifact checkpoint inputs require an explicit PathResolver"
                )
            paths = (
                [Path(checkpoint_path)]
                if isinstance(checkpoint_path, (str, Path))
                else [Path(p) for p in checkpoint_path]
            )
            if any(not p.is_absolute() for p in paths):
                raise CourtModelIOError(
                    "Relative checkpoints require an explicit PathResolver"
                )
        if len(paths) != 1:
            raise CourtModelIOError("CourtPredictor requires exactly one checkpoint")
        loaded = load_court_checkpoint(
            paths[0], resolver=resolver, strict=strict, weights_only=weights_only
        )
        return cls(
            loaded.model_io,
            resolve_device(device),
            subpixel_refine=subpixel_refine,
            peak_threshold=peak_threshold,
            nms_kernel=nms_kernel,
            max_peaks=max_peaks,
            hybrid_config=hybrid_config,
            checkpoint_identity=loaded.identity,
        )

    def predict(
        self,
        image: CourtImage,
        *,
        postprocess: Literal["hybrid", "none"] = "hybrid",
        heads: Iterable[CourtTargetKind] | None = None,
    ) -> CourtPrediction:
        requested = self._requested_heads(heads, postprocess)
        prediction = self._predict_prepared((self._prepare_image(image),), requested, postprocess)[0]
        if isinstance(prediction, ValueError):
            raise prediction
        return prediction

    def batch_image_size(self, height: int, width: int) -> tuple[int, int]:
        """Padded model input size for the checkpoint's validation geometry."""
        spec = self.adapter.spec
        if not spec.pose_long_side:
            resized_width, resized_height = resize_short_side_aligned(width, height, spec.short_side)
            return resized_height, resized_width
        scale = spec.short_side / max(height, width)
        content = max(1, round(height * scale)), max(1, round(width * scale))
        return (content[0] + (-content[0]) % spec.patch_size,
                content[1] + (-content[1]) % spec.patch_size)

    def prepare_batch_image(self, image: CourtImage) -> PreparedCourtImage:
        """Prepare one image on the host for a later compatible batch."""
        return self._prepare_image(image, device=torch.device("cpu"))

    def predict_prepared(
        self, prepared: Sequence[PreparedCourtImage], *,
        postprocess: Literal["hybrid", "none"] = "hybrid",
        heads: Iterable[CourtTargetKind] | None = None,
    ) -> list[CourtPrediction | ValueError]:
        """Return a prediction or row-local output error for each prepared image."""
        return self._predict_prepared(prepared, self._requested_heads(heads, postprocess), postprocess)

    def _requested_heads(self, heads: Iterable[CourtTargetKind] | None,
                         postprocess: Literal["hybrid", "none"]) -> tuple[CourtTargetKind, ...]:
        if postprocess not in {"hybrid", "none"}:
            raise CourtModelIOError("postprocess must be 'hybrid' or 'none'")
        requested = (
            self.adapter.spec.target_bundle.kinds if heads is None else tuple(heads)
        )
        if not requested or len(set(requested)) != len(requested):
            raise CourtModelIOError("Requested Court heads must be nonempty and unique")
        if set(requested) - set(self.adapter.spec.target_bundle.kinds):
            raise CourtModelIOError(
                f"Checkpoint has no requested head(s): {set(requested) - set(self.adapter.spec.target_bundle.kinds)}"
            )
        if postprocess == "hybrid":
            if not {"kp", "line"}.issubset(requested):
                raise CourtModelIOError(
                    "Hybrid postprocess requires both KP and LINE heads"
                )
            spec = self.adapter.spec.target_bundle.targets["kp"]
            if (
                tuple(spec.channel_names) != GROUND_COURT_KP_NAMES
                or self.max_peaks != 1
            ):
                raise CourtModelIOError(
                    "Hybrid postprocess requires ordered KP14 and max_peaks=1"
                )
        return requested

    def _predict_prepared(
        self, prepared: Sequence[PreparedCourtImage], requested: tuple[CourtTargetKind, ...],
        postprocess: Literal["hybrid", "none"],
    ) -> list[CourtPrediction | ValueError]:
        if not prepared:
            return []
        tensors = [item.images for item in prepared]
        if any(tensor.shape != tensors[0].shape or tensor.device != tensors[0].device for tensor in tensors):
            raise CourtModelIOError("Court batch images must have the same prepared shape and device")
        images = tensors[0] if len(tensors) == 1 else torch.cat(tensors)
        if images.device != self.device:
            with span("transfer", model="Court"):
                images = images.to(self.device)
        with torch.no_grad():
            call = self.adapter.prepare_images(
                images, content_size_hw=torch.tensor([item.content_size_hw for item in prepared], device=images.device),
            )
            with span("inference", model="Court", batch_shape=list(images.shape)):
                output = cast(CourtLogits | CourtModelOutput, self.model(*call.model_args))
            with span("postprocess", model="Court"):
                errors = self.adapter.prediction_row_errors(output, call)
                logits = output.dense_logits if isinstance(output, CourtModelOutput) else output
                predictions: list[CourtPrediction | ValueError] = []
                for index, item in enumerate(prepared):
                    if index in errors:
                        predictions.append(errors[index])
                        continue
                    try:
                        predictions.append(self._decode_prediction(logits, index, item, requested, postprocess))
                    except ValueError as error:
                        predictions.append(error)
                return predictions

    def _decode_prediction(
        self, logits: CourtLogits, index: int, prepared: PreparedCourtImage,
        requested: tuple[CourtTargetKind, ...], postprocess: Literal["hybrid", "none"],
    ) -> CourtPrediction:
        original_size = prepared.original_size_hw
        content_height, content_width = prepared.content_size_hw
        decoded: dict[CourtTargetKind, CourtDecodedPrediction] = {}
        for kind in requested:
            content_logits = logits[kind][index:index + 1, :, :content_height, :content_width]
            if kind == "kp":
                prediction = decode_court_keypoint_logits(
                    content_logits,
                    original_size_hw=prepared.content_size_hw,
                    subpixel_refine=self.subpixel_refine,
                    config=self.decoder_config,
                )
                points = prediction.keypoints * prediction.keypoints.new_tensor(
                    prepared.source_from_model.scale_xy
                ) + prediction.keypoints.new_tensor(prepared.source_from_model.offset_xy)
                valid = (
                    prediction.valid
                    & (points[..., 0] >= 0)
                    & (points[..., 0] < original_size[1])
                    & (points[..., 1] >= 0)
                    & (points[..., 1] < original_size[0])
                )
                decoded[kind] = CourtKeypointPrediction(
                    points,
                    prediction.scores.masked_fill(~valid, 0),
                    valid,
                    prediction.heatmaps,
                )
            else:
                decoded[kind] = self.adapter.decode_prediction(
                    kind,
                    content_logits,
                    original_size_hw=original_size,
                    subpixel_refine=False,
                )
        result = CourtPrediction(
            decoded,
            original_size,
            prepared.content_size_hw,
            prepared.source_from_model,
            None,
            self.adapter.spec.target_bundle.targets["kp"].schema
            if "kp" in decoded
            else None,
        )
        if postprocess == "hybrid":
            result = replace(result, homography=self.hybrid_fit(result).run())
        return result

    def hybrid_fit(self, prediction: CourtPrediction) -> HybridFit:
        """What ``postprocess="hybrid"`` fits at once, for a caller that runs it elsewhere."""
        self._requested_heads(prediction.raw_heads, "hybrid")
        kp, line = prediction.raw_heads["kp"], prediction.raw_heads["line"]
        if not isinstance(kp, CourtKeypointPrediction) or not isinstance(
            line, CourtLinePrediction
        ):
            raise CourtModelIOError("Unexpected decoded KP/LINE types")
        observed = kp.keypoints[:, 0].numpy().astype(np.float64)
        observed[~kp.valid[:, 0].numpy()] = np.nan
        return HybridFit(
            observed,
            kp.scores[:, 0].numpy(),
            line.probability.numpy(),
            prediction.original_size_hw,
            prediction.source_from_model,
            self.hybrid_config,
        )

    @measured("preprocess")
    def _prepare_image(self, image: CourtImage, *, device: torch.device | None = None) -> PreparedCourtImage:
        destination = self.device if device is None else device
        if isinstance(image, Tensor):
            if image.ndim not in {3, 4}:
                raise CourtModelIOError(
                    "Court predictor tensors must have shape (C,H,W) or (1,C,H,W)"
                )
            images = image.unsqueeze(0) if image.ndim == 3 else image
            if images.shape[0] != 1:
                raise CourtModelIOError("Court predictors accept exactly one image")
            size = (image.shape[-2], image.shape[-1])
            with span("transfer", model="Court"):
                images = images.to(destination)
            return PreparedCourtImage(images, size, ResizeMapping((1.0, 1.0)), size)
        return prepare_court_input(image, spec=self.adapter.spec, device=destination)

    @property
    def decoder_config(self) -> CourtKeypointDecoderConfig:
        return self._decoder_config

    @property
    def peak_threshold(self) -> float:
        return float(self.decoder_config.threshold)

    @property
    def nms_kernel(self) -> int:
        return int(self.decoder_config.nms_kernel)

    @property
    def max_peaks(self) -> int:
        return int(self.decoder_config.max_peaks)

    @property
    def short_side(self) -> int:
        return int(self.adapter.spec.short_side)


class _CourtHeadPredictor:
    """Compatibility view for explicitly raw head-only inference."""

    target_kind: CourtTargetKind

    def __init__(
        self, model_io: CourtBoundModelIO, device: torch.device, **kwargs: Any
    ) -> None:
        if (
            not isinstance(model_io.adapter, CourtModelIOAdapter)
            or self.target_kind not in model_io.adapter.spec.target_bundle.targets
        ):
            raise CourtModelIOError(
                f"Court predictor requires a checkpoint with a {self.target_kind} head"
            )
        self.predictor = CourtPredictor(model_io, device, **kwargs)
        self.model_io = self.predictor.model_io
        self.model = self.predictor.model
        self.adapter = self.predictor.adapter
        self.device = self.predictor.device

    @classmethod
    def load_from_checkpoint(
        cls, checkpoint_path: str | Path | Iterable[str | Path], **kwargs: Any
    ) -> Self:
        predictor = CourtPredictor.load_from_checkpoint(checkpoint_path, **kwargs)
        return cls(
            predictor.model_io,
            predictor.device,
            subpixel_refine=predictor.subpixel_refine,
            peak_threshold=predictor.peak_threshold,
            nms_kernel=predictor.nms_kernel,
            max_peaks=predictor.max_peaks,
            checkpoint_identity=predictor.checkpoint_identity,
        )

    @property
    def checkpoint_identity(self) -> dict[str, Any]:
        return self.predictor.checkpoint_identity

    @property
    def task(self) -> CourtTargetKind:
        return self.target_kind

    def _predict_head(self, image: CourtImage) -> CourtDecodedPrediction:
        return cast(
            CourtDecodedPrediction,
            self.predictor.predict(
                image, postprocess="none", heads=(self.target_kind,)
            ).raw_heads[self.target_kind],
        )


class CourtKeypointPredictor(
    _CourtHeadPredictor, BasePredictor[CourtKeypointPrediction]
):
    """Raw KP view; downstream geometry consumers use CourtPredictor instead."""

    target_kind: CourtTargetKind = "kp"

    def predict(self, image: CourtImage) -> CourtKeypointPrediction:
        return cast(CourtKeypointPrediction, self._predict_head(image))

    @property
    def short_side(self) -> int:
        return self.predictor.short_side

    @property
    def decoder_config(self) -> CourtKeypointDecoderConfig:
        return self.predictor.decoder_config

    @property
    def peak_threshold(self) -> float:
        return self.predictor.peak_threshold

    @property
    def nms_kernel(self) -> int:
        return self.predictor.nms_kernel

    @property
    def max_peaks(self) -> int:
        return self.predictor.max_peaks

    @property
    def subpixel_refine(self) -> bool:
        return self.predictor.subpixel_refine


class CourtLinePredictor(_CourtHeadPredictor, BasePredictor[CourtLinePrediction]):
    target_kind: CourtTargetKind = "line"

    def predict(self, image: CourtImage) -> CourtLinePrediction:
        return cast(CourtLinePrediction, self._predict_head(image))


class CourtSegPredictor(
    _CourtHeadPredictor, BasePredictor[CourtSegmentationPrediction]
):
    target_kind: CourtTargetKind = "seg"

    def predict(self, image: CourtImage) -> CourtSegmentationPrediction:
        return cast(CourtSegmentationPrediction, self._predict_head(image))


class CourtSemanticLinePredictor(CourtSegPredictor):
    target_kind: CourtTargetKind = "semantic_line"


__all__ = [
    "CourtPredictor",
    "CourtPrediction",
    "CourtKeypointPredictor",
    "CourtLinePredictor",
    "CourtSegPredictor",
    "CourtSemanticLinePredictor",
]
