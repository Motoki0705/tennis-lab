"""Frozen ConvNeXt inputs and unreviewed per-frame heatmap evidence."""

from __future__ import annotations

import struct
from typing import Literal

from pydantic import Field

from src.tasks.base.annotation.artifacts import read_document
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    Digest,
    Document,
    ModelRef,
    PositiveInt,
)
from src.tasks.base.annotation.paths import AnnotationLayout

Decoder = Literal["pyav_rgb24_native", "opencv_jpeg_rgb24_native"]
Device = Literal["cuda", "cpu"]


class ConvNeXtCheckpointSpec(Document):
    schema_version: Literal["ball.convnext-checkpoint.v1"] = (
        "ball.convnext-checkpoint.v1"
    )
    model_type: Literal["conv_next_unet"]
    input_channels: Literal[2]
    num_frames: PositiveInt
    image_size: tuple[PositiveInt, PositiveInt]
    normalize_imagenet: bool
    checkpoint_weights_only: bool


class InferenceConfig(Document):
    schema_version: Literal["ball.convnext-inference.v1"] = "ball.convnext-inference.v1"
    stride: PositiveInt
    overlap_policy: Literal["nearest_window_centre_then_earlier_start"] = (
        "nearest_window_centre_then_earlier_start"
    )
    tail_policy: Literal["backfill"] = "backfill"
    coordinates: Literal["native_pixel_endpoint"] = "native_pixel_endpoint"
    decode: Decoder
    device: Device
    precision: Literal["fp32"] = "fp32"
    score_threshold: float = Field(ge=0, le=1)
    subpixel_refine: bool

    def presence(self, score: float) -> Literal["present", "absent"]:
        # Match the scene's FP32 peak comparison, including threshold ties.
        threshold = struct.unpack("f", struct.pack("f", self.score_threshold))[0]
        return "present" if score >= threshold else "absent"


class BallProposal(Document):
    frame_index: int = Field(ge=0)
    source_frame_index: int = Field(ge=0)
    source_pts: int
    clip_pts: int
    window_start: int = Field(ge=0)
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    score: float = Field(ge=0, le=1)
    presence: Literal["present", "absent"]

    @property
    def center(self) -> tuple[float, float] | None:
        """Only peaks meeting the threshold may be drawn or confirmed."""
        return (self.x, self.y) if self.presence == "present" else None

    def summary(self) -> str:
        return f"prediction={self.presence}_unreviewed score={self.score:.5g} x={self.x:.2f} y={self.y:.2f}"


class BallPredictions(Document):
    schema_version: Literal["ball.convnext-prediction.v1"] = (
        "ball.convnext-prediction.v1"
    )
    context_digest: Digest
    output_kind: Literal["heatmap_peak_unreviewed"] = "heatmap_peak_unreviewed"
    rows: tuple[BallProposal, ...] = Field(min_length=1)


def read_settings(
    layout: AnnotationLayout, model: ModelRef, inference: ArtifactRef, *, jpeg: bool
) -> tuple[ConvNeXtCheckpointSpec, InferenceConfig]:
    """Check the same frozen inputs at registration, inference and review."""
    spec = read_document(layout, model.configuration, ConvNeXtCheckpointSpec)
    config = read_document(layout, inference, InferenceConfig)
    if config.stride > spec.num_frames:
        raise ValueError("Ball inference stride exceeds the checkpoint window")
    if jpeg and config.decode != "opencv_jpeg_rgb24_native":
        raise ValueError(
            "JPEG preparation requires the explicit JPEG inference decoder"
        )
    if not jpeg and config.decode != "pyav_rgb24_native":
        raise ValueError(
            "Video preparation requires the explicit video inference decoder"
        )
    if (
        not spec.checkpoint_weights_only
        and model.inference_weights.role != "checkpoint"
    ):
        raise ValueError("Full Lightning loading requires the trusted checkpoint root")
    return spec, config


def read_predictions(
    layout: AnnotationLayout, reference: ArtifactRef
) -> BallPredictions:
    predictions: BallPredictions = read_document(layout, reference, BallPredictions)
    return predictions
