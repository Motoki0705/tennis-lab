"""Per-head metrics for composable Court detection training.

``compute()`` leaves a metric out when nothing was evaluated for it: 0 px would
read as a perfect result. The reported counts tell why a metric is absent.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from typing import Protocol, cast

import torch
from torch import Tensor, nn

from src.tasks.court_detection.data.contracts import CourtTargetKind
from src.tasks.court_detection.geometry.pose import (
    CourtDecodedPose,
    canonical_semantic_court_points_batched,
    project_predicted_canonical_points,
)
from src.tasks.court_detection.model_io.contracts import CourtConsistencyResult
from src.tasks.court_detection.training.losses import rotation_geodesic_radians
from src.utils.data.heatmaps import heatmaps_to_peaks

COURT_RESULT_METRIC_NAMES = (
    "kp_mean_distance_px",
    "kp_median_distance_px",
    "pose_reprojection_mean_distance_px",
    "pose_translation_l2_m",
    "pose_rotation_geodesic_deg",
    "pose_focal_relative_error",
    "line_dice",
    "seg_miou",
    "semantic_line_miou",
    "kp_pose_consistency_distance_px",
    "invalid_depth_rate",
    "visible_point_count",
)
COURT_TRAIN_DIAGNOSTIC_NAMES = (
    "kp_gradient_finite",
    "seg_gradient_finite",
    "line_gradient_finite",
    "semantic_line_gradient_finite",
    "pose_gradient_finite",
    "train_step_time_ms",
    "cuda_peak_memory_bytes",
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


class CourtDetectionMetrics:
    """Accumulate one metric under one resolved target-head contract."""

    def __init__(
        self,
        kind: CourtTargetKind,
        output_channels: int,
    ) -> None:
        if output_channels <= 0:
            raise ValueError("Court metric output_channels must be positive.")
        self.kind = kind
        self.output_channels = output_channels
        self.reset()

    def update(
        self,
        logits: Tensor,
        target: object,
        *,
        image_size: Tensor,
    ) -> None:
        if logits.ndim != 4 or logits.shape[1] != self.output_channels:
            raise ValueError("Court metric logits disagree with the target head.")
        if image_size.shape != (logits.shape[0], 2) or image_size.dtype != torch.long:
            raise ValueError("Court metric image_size must be int64 [B,2].")
        if self.kind in {"seg", "semantic_line"}:
            self._update_seg(logits, cast(Tensor, target), image_size=image_size)
        elif self.kind == "kp":
            self._update_kp(
                logits,
                cast(Mapping[str, Tensor], target),
                image_size=image_size,
            )
        elif self.kind == "line":
            self._update_line(logits, cast(Tensor, target), image_size=image_size)
        else:  # pragma: no cover - typed construction rejects this
            raise ValueError(f"Unsupported Court metric target {self.kind!r}.")

    def _update_seg(
        self,
        logits: Tensor,
        target: Tensor,
        *,
        image_size: Tensor,
    ) -> None:
        predictions = logits.argmax(dim=1)
        for sample_index, size in enumerate(image_size.tolist()):
            height, width = (int(value) for value in size)
            prediction = predictions[sample_index, :height, :width]
            for class_index in range(self.output_channels):
                predicted = (prediction == class_index).float()
                expected = (
                    target[sample_index, class_index, :height, :width]
                    if target.ndim == 4
                    else (target[sample_index, :height, :width] == class_index).float()
                )
                intersection = float((predicted * expected).sum().item())
                self._intersection[class_index] += intersection
                self._union[class_index] += (
                    float(predicted.sum().item() + expected.sum().item()) - intersection
                )

    def _update_kp(
        self,
        logits: Tensor,
        target: Mapping[str, Tensor],
        *,
        image_size: Tensor,
    ) -> None:
        points = target["points_xy"]
        visible = target["point_visible"]
        if points.ndim != 4 or visible.shape != points.shape[:-1]:
            raise ValueError("Court KP metric target geometry is invalid.")
        if points.shape[2] == 1:
            self._update_singleton_kp(
                logits,
                points=points,
                visible=visible,
                image_size=image_size,
            )
            return
        max_peaks = points.shape[2]
        coordinates, _, predicted_valid = heatmaps_to_peaks(
            torch.sigmoid(logits),
            threshold=0.05,
            nms_kernel=7,
            max_peaks=max_peaks,
        )
        padded_height, padded_width = logits.shape[-2:]
        prediction_scale = logits.new_tensor(
            [
                float(max(padded_width - 1, 0)),
                float(max(padded_height - 1, 0)),
            ]
        )
        predicted_pixels = coordinates * prediction_scale
        for sample_index, size in enumerate(image_size.tolist()):
            height, width = (int(value) for value in size)
            target_scale = points.new_tensor(
                [
                    float(max(width - 1, 0)),
                    float(max(height - 1, 0)),
                ]
            )
            target_pixels = points[sample_index] * target_scale
            missing_penalty = float(torch.linalg.vector_norm(target_scale).item())
            for channel_index in range(self.output_channels):
                expected = target_pixels[channel_index][
                    visible[sample_index, channel_index]
                ]
                if expected.numel() == 0:
                    continue
                accepted = predicted_pixels[sample_index, channel_index][
                    predicted_valid[sample_index, channel_index]
                ]
                if accepted.numel() == 0:
                    self._kp_distances.extend(
                        [missing_penalty] * int(expected.shape[0])
                    )
                    continue
                pairwise = torch.cdist(
                    expected.to(dtype=torch.float32).unsqueeze(0),
                    accepted.to(dtype=torch.float32).unsqueeze(0),
                )[0]
                self._kp_distances.extend(pairwise.amin(dim=1).detach().cpu().tolist())

    def _update_singleton_kp(
        self,
        logits: Tensor,
        *,
        points: Tensor,
        visible: Tensor,
        image_size: Tensor,
    ) -> None:
        if points.shape != (logits.shape[0], self.output_channels, 1, 2):
            raise ValueError(
                "Singleton Court KP metric requires exact target shape (B,C,1,2)."
            )
        for sample_index, size in enumerate(image_size.tolist()):
            height, width = (int(value) for value in size)
            if (
                height <= 0
                or width <= 0
                or height > logits.shape[-2]
                or width > logits.shape[-1]
            ):
                raise ValueError(
                    "Singleton Court KP metric image_size is outside logits bounds."
                )
            valid_logits = logits[sample_index, :, :height, :width]
            flat_index = valid_logits.flatten(1).argmax(dim=-1)
            predicted_pixels = torch.stack(
                (
                    (flat_index % width).to(dtype=points.dtype),
                    torch.div(flat_index, width, rounding_mode="floor").to(
                        dtype=points.dtype
                    ),
                ),
                dim=-1,
            )
            target_scale = points.new_tensor(
                [float(max(width - 1, 0)), float(max(height - 1, 0))]
            )
            target_pixels = points[sample_index, :, 0] * target_scale
            accepted = visible[sample_index, :, 0]
            distances = torch.linalg.vector_norm(
                predicted_pixels - target_pixels,
                dim=-1,
            )
            self._kp_distances.extend(distances[accepted].detach().cpu().tolist())

    def _update_line(
        self,
        logits: Tensor,
        target: Tensor,
        *,
        image_size: Tensor,
    ) -> None:
        predictions = torch.sigmoid(logits) > 0.5
        expected = target
        for sample_index, size in enumerate(image_size.tolist()):
            height, width = (int(value) for value in size)
            prediction = predictions[sample_index, :, :height, :width]
            label = expected[sample_index, :, :height, :width]
            intersection = float((prediction * label).sum().item())
            union = float(prediction.sum().item() + label.sum().item())
            self._line_dice_sum += (2.0 * intersection + 1.0) / (union + 1.0)
            self._line_dice_count += 1

    def compute(self) -> dict[str, float]:
        if self.kind in {"seg", "semantic_line"}:
            if not any(self._union):
                return {}
            values = [
                intersection / (union + 1.0e-8)
                for intersection, union in zip(
                    self._intersection,
                    self._union,
                    strict=True,
                )
            ]
            return {"miou": sum(values) / len(values)}
        if self.kind == "kp":
            result = {"visible_point_count": float(len(self._kp_distances))}
            if self._kp_distances:
                mean_distance = _mean(self._kp_distances)
                result["mean_dist"] = mean_distance
                result["mean_distance_px"] = mean_distance
                result["median_distance_px"] = statistics.median(self._kp_distances)
            return result
        if not self._line_dice_count:
            return {}
        return {"dice": self._line_dice_sum / self._line_dice_count}

    def reset(self) -> None:
        self._intersection = [0.0] * self.output_channels
        self._union = [0.0] * self.output_channels
        self._kp_distances: list[float] = []
        self._line_dice_sum = 0.0
        self._line_dice_count = 0


class _PoseMetricTarget(Protocol):
    @property
    def translation_m(self) -> Tensor: ...

    @property
    def rotation(self) -> Tensor: ...

    @property
    def log_focal(self) -> Tensor: ...


class _PoseProjectionTarget(_PoseMetricTarget, Protocol):
    @property
    def intrinsics(self) -> Tensor: ...

    @property
    def semantic_to_physical(self) -> Tensor: ...


class CourtPoseMetrics:
    """Accumulate explicit camera-pose metrics for the hierarchy."""

    def __init__(self) -> None:
        self.reset()

    def update(
        self,
        prediction: CourtDecodedPose,
        target: _PoseMetricTarget,
    ) -> None:
        target_translation = target.translation_m.to(
            device=prediction.translation_m.device,
            dtype=prediction.translation_m.dtype,
        )
        target_rotation = target.rotation.to(
            device=prediction.rotation.device,
            dtype=prediction.rotation.dtype,
        )
        target_log = target.log_focal.to(
            device=prediction.log_focal.device,
            dtype=prediction.log_focal.dtype,
        )
        translation = torch.linalg.vector_norm(
            prediction.translation_m - target_translation,
            dim=-1,
        )
        rotation_deg = rotation_geodesic_radians(
            prediction.rotation,
            target_rotation,
        ) * (180.0 / math.pi)
        log_error = torch.abs(prediction.log_focal - target_log)
        target_focal = torch.exp(target_log)
        relative_focal = torch.abs(prediction.focal_px - target_focal) / target_focal
        self._translation.extend(translation.detach().cpu().tolist())
        self._rotation_deg.extend(rotation_deg.detach().cpu().tolist())
        self._focal_relative.extend(relative_focal.detach().cpu().tolist())
        self._log_focal.extend(log_error.detach().cpu().tolist())

    def compute(self) -> dict[str, float]:
        result = {"sample_count": float(len(self._translation))}
        if self._translation:
            result["translation_l2_m"] = _mean(self._translation)
            result["rotation_geodesic_deg"] = _mean(self._rotation_deg)
            result["focal_relative_error"] = _mean(self._focal_relative)
            result["log_focal_abs_error"] = _mean(self._log_focal)
        return result

    def reset(self) -> None:
        self._translation: list[float] = []
        self._rotation_deg: list[float] = []
        self._focal_relative: list[float] = []
        self._log_focal: list[float] = []


class CourtPoseGeometryMetrics:
    """Accumulate pose-only and cross-branch pixel diagnostics."""

    def __init__(self, *, min_depth_m: float) -> None:
        if not math.isfinite(min_depth_m) or min_depth_m <= 0.0:
            raise ValueError("min_depth_m must be finite and positive.")
        self.min_depth_m = float(min_depth_m)
        self.reset()

    def update(
        self,
        consistency: CourtConsistencyResult,
        *,
        ground_truth_points_normalized: Tensor,
        point_visible: Tensor,
        image_size: Tensor,
    ) -> None:
        dense = consistency.dense_points_xy
        pose = consistency.pose_points_xy
        depth = consistency.pose_depth_m
        if dense.shape != pose.shape or dense.ndim != 3 or dense.shape[1:] != (14, 2):
            raise ValueError("Court pose metric points must share shape (B,14,2).")
        batch_size = dense.shape[0]
        if ground_truth_points_normalized.shape != (batch_size, 14, 2):
            raise ValueError("Court pose GT metric points must have shape (B,14,2).")
        if point_visible.shape != (batch_size, 14) or point_visible.dtype != torch.bool:
            raise ValueError("Court pose GT metric visibility must be bool (B,14).")
        if image_size.shape != (batch_size, 2) or image_size.dtype != torch.long:
            raise ValueError("Court pose metric image_size must be int64 (B,2).")
        if depth.shape != (batch_size, 14):
            raise ValueError("Court pose metric depth must have shape (B,14).")
        tensors = (
            pose,
            depth,
            ground_truth_points_normalized,
            point_visible,
            image_size,
        )
        if any(value.device != dense.device for value in tensors):
            raise ValueError("Court pose metric tensors must share one device.")
        if bool(torch.any(image_size <= 0)):
            raise ValueError("Court pose metric image_size must be positive.")
        scale = torch.stack(
            (
                image_size[:, 1] - 1,
                image_size[:, 0] - 1,
            ),
            dim=-1,
        ).to(dtype=dense.dtype)
        ground_truth_pixels = (
            ground_truth_points_normalized.to(dtype=dense.dtype) * scale[:, None, :]
        )
        pose_distance = torch.linalg.vector_norm(
            pose - ground_truth_pixels,
            dim=-1,
        )
        consistency_distance = torch.linalg.vector_norm(dense - pose, dim=-1)
        self._record_pose_distances(
            pose_distance,
            depth,
            point_visible,
        )
        self._consistency_distance.extend(
            consistency_distance[point_visible].detach().cpu().tolist()
        )

    def update_pose_prediction(
        self,
        prediction: CourtDecodedPose,
        target: _PoseProjectionTarget,
        *,
        ground_truth_points_normalized: Tensor,
        point_visible: Tensor,
        image_size: Tensor,
    ) -> None:
        """Record independent GT reprojection metrics for pose-only runs.

        Pose-only supervision deliberately disables the KP--pose consistency
        objective, but it still needs a pixel-space metric against the fixed
        target-court geometry.  This path computes that metric directly from
        the decoded pose and therefore does not manufacture a consistency
        loss or depend on a dense prediction branch.
        """
        canonical_points = canonical_semantic_court_points_batched(
            target.semantic_to_physical,
            dtype=prediction.translation_m.dtype,
            device=prediction.translation_m.device,
        )
        projection = project_predicted_canonical_points(
            prediction,
            canonical_points,
            target.intrinsics[:, :2, 2],
        )
        self._validate_metric_inputs(
            projection.points_xy,
            projection.depth_m,
            ground_truth_points_normalized,
            point_visible,
            image_size,
        )
        scale = torch.stack(
            (
                image_size[:, 1] - 1,
                image_size[:, 0] - 1,
            ),
            dim=-1,
        ).to(dtype=projection.points_xy.dtype)
        ground_truth_pixels = (
            ground_truth_points_normalized.to(dtype=projection.points_xy.dtype)
            * scale[:, None, :]
        )
        pose_distance = torch.linalg.vector_norm(
            projection.points_xy - ground_truth_pixels,
            dim=-1,
        )
        self._record_pose_distances(
            pose_distance,
            projection.depth_m,
            point_visible,
        )

    def _record_pose_distances(
        self,
        pose_distance: Tensor,
        depth: Tensor,
        point_visible: Tensor,
    ) -> None:
        accepted_pose = pose_distance[point_visible].detach().cpu().tolist()
        self._pose_reprojection.extend(accepted_pose)
        self._invalid_depth_count += int(
            ((depth <= self.min_depth_m) & point_visible).sum().item()
        )
        self._visible_point_count += int(point_visible.sum().item())

    @staticmethod
    def _validate_metric_inputs(
        pose_points: Tensor,
        depth: Tensor,
        ground_truth_points_normalized: Tensor,
        point_visible: Tensor,
        image_size: Tensor,
    ) -> None:
        batch_size = pose_points.shape[0]
        if pose_points.shape != (batch_size, 14, 2):
            raise ValueError("Court pose metric points must have shape (B,14,2).")
        if depth.shape != (batch_size, 14):
            raise ValueError("Court pose metric depth must have shape (B,14).")
        if ground_truth_points_normalized.shape != (batch_size, 14, 2):
            raise ValueError("Court pose GT metric points must have shape (B,14,2).")
        if point_visible.shape != (batch_size, 14) or point_visible.dtype != torch.bool:
            raise ValueError("Court pose GT metric visibility must be bool (B,14).")
        if image_size.shape != (batch_size, 2) or image_size.dtype != torch.long:
            raise ValueError("Court pose metric image_size must be int64 (B,2).")
        if any(
            value.device != pose_points.device
            for value in (
                depth,
                ground_truth_points_normalized,
                point_visible,
                image_size,
            )
        ):
            raise ValueError("Court pose metric tensors must share one device.")
        if bool(torch.any(image_size <= 0)):
            raise ValueError("Court pose metric image_size must be positive.")

    def compute(self) -> dict[str, float]:
        result = {"visible_point_count": float(self._visible_point_count)}
        if self._visible_point_count:
            result["pose_reprojection_mean_distance_px"] = _mean(
                self._pose_reprojection
            )
            result["invalid_depth_rate"] = (
                self._invalid_depth_count / self._visible_point_count
            )
        # Filled only while the KP--pose consistency objective is enabled.
        if self._consistency_distance:
            result["kp_pose_consistency_distance_px"] = _mean(
                self._consistency_distance
            )
        return result

    def reset(self) -> None:
        self._pose_reprojection: list[float] = []
        self._consistency_distance: list[float] = []
        self._invalid_depth_count = 0
        self._visible_point_count = 0


def gradient_finite_status(parameters: Iterable[nn.Parameter]) -> float:
    """Return 1 only when a branch has gradients and all of them are finite."""
    trainable = [parameter for parameter in parameters if parameter.requires_grad]
    if not trainable or any(parameter.grad is None for parameter in trainable):
        return 0.0
    gradients = [cast(Tensor, parameter.grad) for parameter in trainable]
    return float(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))


# Deprecated source alias; both names resolve to the same unified tracker.
CourtQueryGeometryMetrics = CourtPoseGeometryMetrics


__all__ = [
    "COURT_RESULT_METRIC_NAMES",
    "COURT_TRAIN_DIAGNOSTIC_NAMES",
    "CourtDetectionMetrics",
    "CourtPoseMetrics",
    "CourtPoseGeometryMetrics",
    "CourtQueryGeometryMetrics",
    "gradient_finite_status",
]
