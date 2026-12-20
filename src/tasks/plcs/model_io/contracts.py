"""Typed PLCS model input, output, and inference contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

import numpy as np
from torch import Tensor

from src.tasks.base.generate_dataset import CourtReferenceFrameProvenance
from src.tasks.base.model_io import ModelCall


class PLCSInputProfile(StrEnum):
    """Resolved PLCS tensor layout selected at composition time."""

    MULTIVIEW = "multiview"
    MONOCULAR = "monocular"


@dataclass(frozen=True, slots=True)
class PLCSReprojectionTarget:
    """Clean 2D pose targets and fixed cameras for reprojection supervision."""

    target_uv: Tensor
    target_vis: Tensor
    padding_mask: Tensor
    camera_R: Tensor
    camera_C: Tensor
    camera_f: Tensor
    camera_cx: Tensor
    camera_cy: Tensor
    camera_w: Tensor
    camera_h: Tensor


@dataclass(frozen=True, slots=True)
class PLCSPreparedBatch:
    """Validated model call plus the output layout required by its consumer."""

    call: ModelCall
    target_position: Tensor | None = None
    target_rotation: Tensor | None = None
    target_human_kp_3d: Tensor | None = None
    target_padding_mask: Tensor | None = None
    reprojection_target: PLCSReprojectionTarget | None = None
    court_reference_provenance: tuple[CourtReferenceFrameProvenance, ...] | None = None
    frame_rate_hz: Tensor | None = None
    frame_observed: Tensor | None = None


@dataclass(frozen=True, slots=True)
class PLCSDecodedPrediction:
    """Canonical decoded PLCS model output."""

    position: Tensor
    rotation: Tensor
    canonical_pose: Tensor | None = None
    auxiliary_position: Tensor | None = None
    world_kp_3d: Tensor | None = None
    pred_cam: Tensor | None = None
    pred_vel_3d: Tensor | None = None
    pred_acc_3d: Tensor | None = None
    static_contact_logits: Tensor | None = None
    court_reference_provenance: tuple[CourtReferenceFrameProvenance, ...] | None = None


Float32Array: TypeAlias = np.ndarray


@dataclass(frozen=True, slots=True)
class PLCSPhysicalPrediction:
    """CPU NumPy prediction used by integrated inference consumers."""

    position_meters: Float32Array
    yaw_radians: Float32Array
    canonical_pose: Float32Array | None = None
    world_kp_3d_meters: Float32Array | None = None
    pred_vel_3d_mps: Float32Array | None = None
    pred_acc_3d_mps2: Float32Array | None = None
    static_contact_logits: Float32Array | None = None
    valid_frame_mask: np.ndarray | None = None
    court_reference_provenance: tuple[CourtReferenceFrameProvenance, ...] | None = None


__all__ = [
    "Float32Array",
    "PLCSDecodedPrediction",
    "PLCSInputProfile",
    "PLCSPhysicalPrediction",
    "PLCSPreparedBatch",
    "PLCSReprojectionTarget",
]
