"""Per-camera ball detection for the tennis scene pipeline."""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from torch import Tensor

from src.tasks.ball_detection.inference import BallDetectionPredictor
from src.tasks.ball_detection.inference.trajectory_gate import (
    TrajectoryGateConfig,
    apply_trajectory_gate,
)
from src.tasks.ball_detection.inference.x3d_dpt import X3DDPTPredictor
from src.tasks.ball_detection.model_io.contracts import (
    BallCandidateConfig,
    BallPrediction,
)
from src.tasks.ball_detection.preprocessing.rgb_mdd import rgb_mdd_working_bytes
from src.tennis_scene.pipeline.components.ball.ball_evidence import (
    BallHeatmapEvidence,
    BallWindowEvidence,
)
from src.tennis_scene.pipeline.contracts import ComponentIO, SourceVideo
from src.tennis_scene.pipeline.runtime.batching import (
    BatchAdapter,
    BatchAddress,
    BatchSource,
    BatchUnit,
    SourceMemory,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelBorrower,
    ModelSpec,
)
from src.utils.configuration import PathResolver
from src.utils.geometry.keypoints import denormalize_grid_keypoints
from src.utils.video import (
    BgrToRgbUint8Transform,
    BgrToTensorTransform,
    FramePacket,
    OpenCVVideoFrameReader,
    PrefetchIterator,
    iter_temporal_batches,
    iter_temporal_windows,
)
from src.utils.video.types import TemporalWindow

if TYPE_CHECKING:
    from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class BallDetectionInput:
    video: SourceVideo


@dataclass(frozen=True)
class BallDetectionOutput:
    camera_id: str
    frame_indices: NDArray[np.int64]
    uv_px: NDArray[np.float32]
    confidence: NDArray[np.float32]
    observed: NDArray[np.bool_]
    point_kind: NDArray[np.uint8]  # 0 absent, 1 observed, 2 interpolated, 3 occlusion estimate
    score_semantics: str
    evidence: BallHeatmapEvidence | None

    def __post_init__(self) -> None:
        count = len(self.frame_indices)
        if not self.camera_id or self.frame_indices.dtype != np.int64 or not np.array_equal(self.frame_indices, np.arange(count)):
            raise ValueError("Ball artifact must preserve the complete source timeline")
        if self.uv_px.shape != (count, 2) or any(x.shape != (count,) for x in (self.confidence, self.observed, self.point_kind)):
            raise ValueError("Invalid ball artifact shapes")
        if self.uv_px.dtype != np.float32 or self.confidence.dtype != np.float32 or self.observed.dtype != np.bool_ or self.point_kind.dtype != np.uint8:
            raise TypeError("Invalid ball artifact dtypes")
        if not np.isfinite(self.uv_px).all() or not np.isfinite(self.confidence).all() or (self.confidence < 0).any() or (self.confidence > 1).any():
            raise ValueError("Invalid ball coordinates or acceptance weights")
        if not np.array_equal(self.observed, self.point_kind == 1):
            raise ValueError("Only directly observed ball points may be observations")
        if (self.point_kind > 3).any():
            raise ValueError("Unknown ball point provenance")
        if self.score_semantics not in {"model_score", "annotation_acceptance_not_probability", "disabled"}:
            raise ValueError("Unknown ball score semantics")
        if (self.evidence is not None) != (self.score_semantics == "model_score"):
            raise ValueError("Only model ball detections must carry heatmap evidence")
        if self.evidence is not None and len(self.evidence.heatmaps) != count:
            raise ValueError("Ball evidence must cover the complete source timeline")


@dataclass(frozen=True, slots=True)
class BallDetectionConfig:
    """Configuration for the scene ball-detection module.

    Attributes:
        checkpoint: Path to the explicitly selected model's checkpoint.
        model_type: ``conv_next_unet`` or ``x3d_csn_dpt``; never inferred from a filename.
        input_channels: Expected model channels (2 MDD or 5 RGB+MDD).
        num_frames: Expected checkpoint sequence length.
        precision: Explicit fp32 or bf16 inference, without automatic fallback.
        batch_size: Batch size for inference.
        device: Inference device.
        image_size: Model input size as ``(height, width)``.
        normalize_imagenet: Expected checkpoint normalization flag; checked on load.
        score_threshold: Minimum peak confidence for visible detections.
        subpixel_refine: Whether peak coordinates are refined to sub-cell
            precision instead of raw heatmap-lattice argmax.
        prefetch_batches: Number of preprocessed inference batches to queue.
        window_stride: Temporal window stride. Defaults to model sequence length.
        tail_policy: Final-window policy for partial tails.
        overlap_aggregation: How duplicate frame predictions are resolved.
        pin_memory: Whether to pin preprocessed batch tensors before inference.
        trajectory_gate: Local trajectory-consistency postprocess gate.

    """

    checkpoint: Path
    model_type: str
    input_channels: int
    num_frames: int
    precision: str
    compile_mode: str
    batch_size: int
    device: str
    image_size: tuple[int, int]
    normalize_imagenet: bool
    score_threshold: float
    subpixel_refine: bool
    checkpoint_strict: bool
    checkpoint_weights_only: bool
    prefetch_batches: int
    window_stride: int | None
    tail_policy: str
    overlap_aggregation: str
    pin_memory: bool
    trajectory_gate: TrajectoryGateConfig
    candidates: BallCandidateConfig
    resolver: PathResolver

    def __post_init__(self) -> None:
        if self.model_type not in {"conv_next_unet", "x3d_csn_dpt"}:
            raise ValueError("ball_detection.model_type must explicitly select conv_next_unet or x3d_csn_dpt")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("ball_detection.precision must be fp32 or bf16")
        if self.compile_mode not in {"off", "default"}:
            raise ValueError("ball_detection.compile_mode must be off or default")
        if type(self.num_frames) is not int or self.num_frames < 1:
            raise ValueError("ball_detection.num_frames must be a positive integer")
        if self.model_type == "conv_next_unet":
            if self.input_channels != 2 or self.precision != "fp32" or self.compile_mode != "off":
                raise ValueError("ConvNeXt requires two MDD channels, fp32 inference and compile_mode=off")
        elif (self.input_channels != 5 or self.num_frames != 32 or self.image_size != (720, 1280)
              or self.normalize_imagenet or self.window_stride != 16 or self.tail_policy != "backfill"
              or self.overlap_aggregation != "nearest_window_centre_then_earlier_start"
              or not self.checkpoint_strict or not self.checkpoint_weights_only):
            raise ValueError("X3D/CSN + DPT requires 5ch, T32, 720x1280, divide_255 only, stride16, backfill, centre owners and strict weights-only loading")


class BallDetectionModule(InferenceComponent[BallDetectionInput, BallDetectionOutput]):
    """Detect one unidentified ball observation stream for one camera video."""

    io = ComponentIO("ball_detection", BallDetectionInput, BallDetectionOutput, {}, "ball_detections", version=2)
    batch_model = "ball"
    batch_alias = "ball"

    def __init__(self, config: BallDetectionConfig, *, enabled: bool = True) -> None:
        self.config = config
        self.enabled = enabled

    def model_specs(self) -> dict[str, ModelSpec[BallDetectionPredictor | X3DDPTPredictor]]:
        from dataclasses import fields

        settings = {f.name: getattr(self.config, f.name) for f in fields(self.config)
                    if f.name not in {"checkpoint", "device", "resolver"}}
        return {} if not self.enabled else {"ball": ModelSpec("ball", {"checkpoint": self.config.checkpoint},
            self.config.model_type, self.config.device, "float32" if self.config.precision == "fp32" else "bfloat16", settings, self._load_predictor)}

    def _load_predictor(self) -> BallDetectionPredictor | X3DDPTPredictor:
        LOGGER.info(f"Loading ball detection model from {self.config.checkpoint}")
        if self.config.model_type == "x3d_csn_dpt":
            return X3DDPTPredictor.load_from_checkpoint(
                self.config.checkpoint, device=self.config.device, image_size=self.config.image_size,
                frames=self.config.num_frames, input_channels=self.config.input_channels,
                normalize_imagenet=self.config.normalize_imagenet, precision=self.config.precision,
                subpixel_refine=self.config.subpixel_refine,
                compile_mode=self.config.compile_mode,
            )
        predictor = BallDetectionPredictor.load_from_checkpoint(
            self.config.checkpoint,
            resolver=self.config.resolver,
            device=self.config.device,
            subpixel_refine=self.config.subpixel_refine,
            strict=self.config.checkpoint_strict,
            weights_only=self.config.checkpoint_weights_only,
        )
        if self.config.normalize_imagenet != predictor.image_normalization.enabled:
            raise ValueError(
                "ball_detection.normalize_imagenet does not match the saved "
                f"checkpoint preprocessing ({predictor.image_normalization.enabled})."
            )
        if predictor.image_size_hw != self.config.image_size:
            raise ValueError(
                f"ball_detection.image_size {self.config.image_size} does not match the "
                f"input size of the checkpoint's training {predictor.image_size_hw}."
            )
        if (predictor.configured_frames, predictor.adapter.spec.in_channels) != (self.config.num_frames, self.config.input_channels):
            raise ValueError("Ball checkpoint channels/T do not match the explicit scene configuration")
        if predictor.adapter.spec.model_name != self.config.model_type:
            raise ValueError("Ball checkpoint model type does not match the explicit scene configuration")
        return predictor

    def process_with_models(self, inputs: BallDetectionInput, models: ModelBorrower) -> BallDetectionOutput:
        video = inputs.video
        frames: NDArray[np.int64] = np.arange(video.num_frames, dtype=np.int64)
        if not self.enabled:
            return BallDetectionOutput(video.camera_id, frames, np.zeros((video.num_frames, 2), np.float32),
                np.zeros(video.num_frames, np.float32), np.zeros(video.num_frames, bool), np.zeros(video.num_frames, np.uint8), "disabled", None)
        ball_uv, score, evidence = self._predict_video(video, models.borrow("ball"))
        return self._result(video, frames, ball_uv, score, evidence)

    def _result(self, video: SourceVideo, frames: NDArray[np.int64], ball_uv: NDArray[np.float32],
                score: NDArray[np.float32], evidence: BallHeatmapEvidence) -> BallDetectionOutput:
        uv_px, score, observed = self._accept_detections(denormalize_grid_keypoints(ball_uv, video.width, video.height), score)
        return BallDetectionOutput(video.camera_id, frames, uv_px, score, observed, observed.astype(np.uint8), "model_score", evidence)

    def batch_adapter(self) -> BatchAdapter | None:
        return self if self.enabled else None

    def open_batch(self, clip_id: str, inputs: BallDetectionInput, models: ModelBorrower,
                   memory: SourceMemory) -> BatchSource:
        video = inputs.video
        config = self.config
        length = config.num_frames
        height, width = config.image_size
        is_dpt = config.model_type == "x3d_csn_dpt"
        sample_bytes = height * width * 3 * (1 if is_dpt else 4)
        # Reader rolling window, one new transformed frame, decoded RGB
        # workspace and the evidence metadata. The output grid is charged on
        # first write, once its shape is validated by the predictor.
        memory.reserve((length + 2) * sample_bytes + video.width * video.height * 6)
        grid_pixels = ((height + 3) // 4) * ((width + 3) // 4) if is_dpt else height * width
        candidates = config.candidates
        item_bytes = length * (sample_bytes * (3 + int(config.pin_memory)) + grid_pixels * 4 * 3
                               + candidates.max_candidates * (32 + candidates.patch_size**2 * 5))
        if is_dpt:
            item_bytes += rgb_mdd_working_bytes(length, height, width)
        output = BallWindowEvidence(video, aggregation=config.overlap_aggregation, tail_policy=config.tail_policy, memory=memory)

        def units() -> Generator[BatchUnit, None, None]:
            for window in self._windows(video, length):
                yield BatchUnit(BatchAddress(clip_id, video.camera_id, window.start_index,
                                             window_end=window.frame_indices[-1] + 1),
                                (config.model_type, length, config.image_size), window, item_bytes)

        def write(unit: BatchUnit, result: tuple[BallPrediction, int]) -> None:
            window: TemporalWindow[Tensor] = unit.payload
            if (window.start_index != unit.address.source_frame
                    or window.frame_indices[-1] + 1 != unit.address.window_end):
                raise ValueError("Ball window does not match its source address")
            output.add(window.frame_indices, window.start_index, *result)

        def finish() -> BallDetectionOutput:
            frames: NDArray[np.int64] = np.arange(video.num_frames, dtype=np.int64)
            return self._result(video, frames, *output.finish())

        return BatchSource(units(), partial(self._infer, models=models), write, finish)

    def _infer(self, units: Sequence[BatchUnit], models: ModelBorrower) -> Sequence[Any]:
        predictor: BallDetectionPredictor | X3DDPTPredictor = models.borrow(self.batch_alias)
        if predictor.configured_frames != self.config.num_frames:
            raise ValueError("Ball checkpoint window length does not match its declaration")
        batch = next(iter_temporal_batches([unit.payload for unit in units], batch_size=len(units),
                                          pin_memory=self.config.pin_memory))
        prediction: BallPrediction = predictor.predict(batch.tensor, candidate_config=self.config.candidates)
        if len(prediction.coords) != len(units):
            raise ValueError("Ball model changed the window batch axis")
        return [(prediction, index) for index in range(len(units))]

    def _accept_detections(
        self, uv_px: NDArray[np.float32], score: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
        """Threshold, apply the trajectory gate and zero every rejected frame."""
        observed = np.isfinite(uv_px).all(axis=-1) & np.isfinite(score) & (score >= float(self.config.score_threshold))
        gate = self.config.trajectory_gate
        if gate.enabled:
            gated, diagnostics = apply_trajectory_gate(
                positions_px=np.where(observed[:, None], uv_px, 0.0).astype(np.float32),
                visibility=observed,
                score=np.where(observed, score, 0.0).astype(np.float32),
                max_residual_px=gate.max_residual_px,
                k_support=gate.k_support,
                max_support_gap=gate.max_support_gap,
                max_passes=gate.max_passes,
            )
            LOGGER.info("Ball trajectory gate rejected %d frame(s): %s", len(diagnostics.rejected_indices), diagnostics.rejected_indices)
            observed = gated
        uv_px = np.where(observed[:, None], uv_px, 0.0).astype(np.float32)
        score = np.where(observed, score, 0.0).astype(np.float32)
        return uv_px, score, observed.astype(np.bool_)

    def _predict_video(
        self,
        video: SourceVideo,
        predictor: BallDetectionPredictor | X3DDPTPredictor,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], BallHeatmapEvidence]:
        """Stream video windows through the predictor."""
        batches = iter_temporal_batches(self._windows(video, predictor.configured_frames),
            batch_size=int(self.config.batch_size), pin_memory=bool(self.config.pin_memory))
        prefetched_batches = PrefetchIterator(batches, max_prefetch=int(self.config.prefetch_batches))
        output = BallWindowEvidence(video, aggregation=self.config.overlap_aggregation, tail_policy=self.config.tail_policy)
        with closing(iter(prefetched_batches)) as stream:
            for batch in stream:
                prediction = predictor.predict(batch.tensor, candidate_config=self.config.candidates)
                for index, window in enumerate(batch.windows):
                    output.add(window.frame_indices, window.start_index, prediction, index)
        uv, confidence, evidence = output.finish()
        return uv, confidence, evidence

    def _windows(self, video: SourceVideo, sequence_length: int) -> Iterator[TemporalWindow[Tensor]]:
        stride = (
            sequence_length
            if self.config.window_stride is None
            else int(self.config.window_stride)
        )
        if not 1 <= stride <= sequence_length:
            raise ValueError(f"window_stride must be in [1, {sequence_length}] to cover every frame, got {stride}")
        centre_policy = self.config.overlap_aggregation == "nearest_window_centre_then_earlier_start"
        if self.config.overlap_aggregation not in {"last_window_wins", "max_score", "nearest_window_centre_then_earlier_start"}:
            raise ValueError("Unknown ball overlap_aggregation policy")
        if centre_policy and (video.num_frames < sequence_length or self.config.tail_policy != "backfill"):
            raise ValueError("Centre selection requires backfill with real frames; short-clip padding is forbidden")

        transform = (BgrToRgbUint8Transform(image_size=self.config.image_size)
                     if self.config.model_type == "x3d_csn_dpt" else
                     BgrToTensorTransform(image_size=self.config.image_size, normalize_imagenet=False))
        packets = iter(OpenCVVideoFrameReader(video.path, max_frames=video.num_frames))
        frame_stream = (
            FramePacket(packet.index, transform(packet.frame), packet.original_size)
            for packet in packets
        )
        with closing(frame_stream):
            yield from iter_temporal_windows(frame_stream, sequence_length=sequence_length,
                                             stride=stride, tail_policy=self.config.tail_policy)
