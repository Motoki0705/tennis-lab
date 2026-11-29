"""Decode and encode COCO17-prompted crops for the high-occlusion profile."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from src.tasks.person_tracking.features import FeatureConfig, pose_boxes
from src.tasks.player_association.appearance.kpr import KprEncoder
from src.tasks.player_association.appearance.sampling import (
    TrackSamples,
    crop,
    iter_sampled_frames,
)
from src.tennis_scene.pipeline.components.people.player_identity_features import (
    MIN_CROP_HEIGHT,
    SAMPLES_PER_CAMERA,
    IdentityCameraInput,
    IdentityFeaturesInput,
    box_weights,
    equally_spaced,
    identity_features_io,
    join_detection_rows,
    scene_track_ids,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelBorrower,
    ModelSpec,
)
from src.tennis_scene.player_identity.descriptors import (
    ClipAppearance,
    aggregate_samples,
)
from src.tennis_scene.player_identity.linking_config import KPR_PROMPTED

KPR_CHECKPOINT = "player_association/kpr/kpr_market_SOLIDER_93.25_96.59_41453430.pth.tar"
KPR_PARTS = 6
KPR_DIMENSION = 512
KPR_IDENTITY_SAMPLING = "keypoint_crop_coco17_selected_v2"
_BATCH_SIZE = 32
_NEGATIVE_PEOPLE = 3


def keypoint_crop_boxes(
    poses: NDArray[np.float32], visible: NDArray[np.bool_],
    squares: NDArray[np.float32], size: tuple[int, int],
) -> NDArray[np.float32]:
    """Joint-extents crop with the pose-box envelope for sparse keypoints (#2746)."""
    boxes: NDArray[np.float32] = np.empty((len(poses), 4), np.float32)
    for index, ((cx, cy, scale), points, mask) in enumerate(zip(squares, poses, visible, strict=True)):
        pts = points[mask & (points[:, :2] > 0).all(axis=1), :2]
        if len(pts) >= 4:
            x1, y1 = pts.min(axis=0).astype(float)
            x2, y2 = pts.max(axis=0).astype(float)
            width, height = max(x2 - x1, float(scale) * 0.22), max(y2 - y1, float(scale) * 0.50)
            pad_x = max(width * 0.25, 8.0)
            x1, y1, x2, y2 = x1 - pad_x, y1 - max(height * 0.22, 10.0), x2 + pad_x, y2 + max(height * 0.14, 8.0)
        else:
            cx, cy, scale = float(cx), float(cy), float(scale)
            x1, y1, x2, y2 = cx - scale * 0.30, cy - scale * 0.50, cx + scale * 0.30, cy + scale * 0.50
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        width, height = max(x2 - x1, 8.0), max(y2 - y1, MIN_CROP_HEIGHT)
        if width < height * 0.38:
            width = height * 0.45
        elif width > height * 0.95:
            height = width / 0.85
        boxes[index] = (max(0.0, center_x - width / 2), max(0.0, center_y - height / 2),
                        min(size[0], center_x + width / 2), min(size[1], center_y + height / 2))
    return boxes


def crop_prompts(
    poses: NDArray[np.float32], target: int, visible: NDArray[np.bool_], bounds: NDArray[np.int64],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """One positive and up to three other-person prompts in crop coordinates."""
    normalized = poses.copy()
    normalized[..., :2] -= bounds[:2]
    normalized[..., :2] /= bounds[2:] - bounds[:2]
    normalized[..., 2] = np.clip(normalized[..., 2], 0.0, 1.0)
    inside = ((normalized[..., :2] >= 0) & (normalized[..., :2] < 1)).all(axis=-1)
    others = ((normalized[..., 2] > 0.3) & inside).any(axis=-1)
    others[target] = False
    negative: NDArray[np.float32] = np.zeros((_NEGATIVE_PEOPLE, 17, 3), np.float32)
    chosen = normalized[others][:_NEGATIVE_PEOPLE]
    negative[:len(chosen)] = chosen
    positive = normalized[target].copy()
    positive[~visible, 2] = 0
    return positive, negative


def _camera_crops(
    camera: IdentityCameraInput, offsets: NDArray[np.int64], scene_vis: NDArray[np.bool_],
    track_order: NDArray[np.int64],
    feature_config: FeatureConfig, input_size: tuple[int, int],
) -> Iterator[tuple[int, int, NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], np.float32]]:
    video, det, poses = camera.video, camera.detections, camera.poses.keypoints
    size = video.width, video.height
    squares = pose_boxes(det.boxes_xyxy, feature_config).numpy()
    geometry = []
    requests = []
    for p, player in enumerate(offsets):
        observed = np.flatnonzero(player >= 0)
        boxes = keypoint_crop_boxes(poses[player[observed]], scene_vis[p, observed], squares[player[observed]], size)
        enough = ((boxes[:, 3] - boxes[:, 1]) >= MIN_CROP_HEIGHT) & ((boxes[:, 2] - boxes[:, 0]) >= 6.0)
        frames = equally_spaced(observed[enough])
        picked = boxes[np.searchsorted(observed, frames)]
        requests.append(TrackSamples(frames))
        geometry.append({int(frame): (k, box) for k, (frame, box) in enumerate(zip(frames, picked, strict=True))})
    for packet, players in iter_sampled_frames(video.path, requests):
        image, frame = packet.frame, packet.index
        if image.shape != (video.height, video.width, 3) or image.dtype != np.uint8:
            raise ValueError(f"{video.camera_id}: KPR decoded frame disagrees with source media geometry")
        rows = offsets[track_order, frame]
        rows = rows[rows >= 0]
        others = poses[rows]
        other_boxes = keypoint_crop_boxes(others, others[..., 2] > 0.2, squares[rows], size)
        for p in players:
            k, box = geometry[p][frame]
            bounds = np.round(box).astype(np.int64)
            x1, y1, x2, y2 = bounds
            other = rows != offsets[p, frame]
            target = int(np.flatnonzero(~other).item())
            positive, negative = crop_prompts(others, target, scene_vis[p, frame], bounds)
            gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            sharpness = float(np.clip(np.sqrt(max(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1.0) / 150.0), 0.25, 1.0))
            quality = box_weights(box, other_boxes[other], video, float(scene_vis[p, frame].mean()), sharpness=sharpness)
            yield p, k, crop(image, box, input_size), positive, negative, quality


class KprIdentityFeatures(InferenceComponent[IdentityFeaturesInput, ClipAppearance]):
    def __init__(self, camera_ids: tuple[str, ...], scene_version: int, *,
                 checkpoint: Path, device: str, feature_config: FeatureConfig) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"kpr_2d_prompted requires checkpoint: {checkpoint}")
        self.io = identity_features_io(camera_ids, scene_version, cached_clip=False)
        self.feature_config = feature_config
        self.spec = ModelSpec(
            "KPR", {"checkpoint": checkpoint}, "market_solider_coco17_prompts", device, "float32",
            {"input_size_hw": KprEncoder.input_size, "crop_bbox_enlarge": feature_config.bbox_enlarge},
            partial(KprEncoder, checkpoint, device=device),
        )

    def model_specs(self) -> Mapping[str, ModelSpec[KprEncoder]]:
        return {"encoder": self.spec}

    def estimate_working_bytes(self, inputs: IdentityFeaturesInput) -> int:
        # One inference batch plus bounded crop, prompt and compact descriptor buffers.
        return _BATCH_SIZE * 3 * 384 * 128 * 4 * 3 + len(inputs.cameras) * len(inputs.scene.player_position) * 200_000

    def process_with_models(self, inputs: IdentityFeaturesInput, models: ModelBorrower) -> ClipAppearance:
        ids = scene_track_ids(inputs)
        shape = (len(ids), len(inputs.cameras), SAMPLES_PER_CAMERA)
        vectors: NDArray[np.float32] = np.zeros((*shape, KPR_PARTS, KPR_DIMENSION), np.float32)
        valid: NDArray[np.bool_] = np.zeros((*shape, KPR_PARTS), bool)
        weights: NDArray[np.float32] = np.zeros(shape, np.float32)
        encoder: KprEncoder | None = None
        scene_conf = inputs.scene.human_kp_vis
        assert scene_conf is not None
        # In the frozen observations the raw axis is ordered by selected track ID.
        track_order = np.argsort(ids)
        for v, camera in enumerate(inputs.cameras):
            offsets = join_detection_rows(inputs, v, ids)
            crops = _camera_crops(camera, offsets, scene_conf[:, v] > 0, track_order, self.feature_config, KprEncoder.input_size)
            while batch := list(islice(crops, _BATCH_SIZE)):
                p, k, pixels, positive, negative, quality = zip(*batch, strict=True)
                if encoder is None:
                    encoder = models.borrow("encoder")
                embedded, visible, _ = encoder.extract(torch.from_numpy(np.stack(pixels)), np.stack(positive), np.stack(negative))
                vectors[p, v, k] = embedded.numpy()
                valid[p, v, k] = visible.numpy()
                weights[p, v, k] = quality
        identity = document_digest({"model": models.identity("encoder"), "sampling": KPR_IDENTITY_SAMPLING})
        return aggregate_samples(ids, inputs.source.camera_ids, KPR_PROMPTED, identity, vectors, valid, weights)

    def validate_artifact(self, document: Mapping[str, Any], settings: Mapping[str, Any]) -> None:
        if document["payload"].get("encoder") != KPR_PROMPTED:
            raise ValueError("kpr_2d_prompted requires prompted features from the planned KPR component")
