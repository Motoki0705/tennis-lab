"""Join published P rows to exact detector rows and build cross-clip descriptors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.people.identity import (
    IDENTITIES_PORT,
    PlayerIdentitiesOutput,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    APPEARANCE_FEATURES_PORT,
    CLIP_DIMENSION,
    PersonAppearanceFeaturesOutput,
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionOutput,
)
from src.tennis_scene.pipeline.contracts import (
    AssemblyContext,
    ClipSource,
    ComponentIO,
    InputPort,
    SourceVideo,
)
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.player_identity.descriptors import (
    ClipAppearance,
    aggregate_samples,
    crop_quality,
)
from src.tennis_scene.player_identity.linking_config import CLIP_CACHED
from src.tennis_scene.player_identity.sidecars import IDENTITY_FEATURES_NODE
from src.tennis_scene.schema import SceneResult
from src.utils.geometry.bbox import pairwise_iou
from src.utils.geometry.keypoints import normalize_keypoints

CLIP_IDENTITY_SAMPLING = "detection_box_spaced4_visibility_v2"
SAMPLES_PER_CAMERA = 4
BORDER_PX = 4.0
MIN_CROP_HEIGHT = 16.0


@dataclass(frozen=True)
class IdentityCameraInput:
    video: SourceVideo
    detections: PersonDetectionOutput
    poses: PersonPoseFeaturesOutput
    selection: PlayerSelectionOutput
    appearance: PersonAppearanceFeaturesOutput | None


@dataclass(frozen=True)
class IdentityFeaturesInput:
    source: ClipSource
    scene: SceneResult
    identities: PlayerIdentitiesOutput
    cameras: tuple[IdentityCameraInput, ...]


@dataclass(frozen=True)
class IdentityFeaturesAssembler:
    cached_clip: bool
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> IdentityFeaturesInput:
        cameras = []
        for video in context.source.videos:
            c = video.camera_id
            cameras.append(IdentityCameraInput(
                video, artifacts[f"detections_{c}"], artifacts[f"poses_{c}"], artifacts[f"tracks_{c}"],
                artifacts[f"appearance_{c}"] if self.cached_clip else None,
            ))
        return IdentityFeaturesInput(context.source, artifacts["scene"], artifacts["identities"], tuple(cameras))


def identity_features_io(camera_ids: tuple[str, ...], scene_version: int, *,
                         cached_clip: bool) -> ComponentIO[IdentityFeaturesInput, ClipAppearance]:
    ports = {"scene": InputPort("scene_result", scene_version), "identities": IDENTITIES_PORT}
    for c in camera_ids:
        ports[f"detections_{c}"] = InputPort("person_detections", 2)
        ports[f"poses_{c}"] = InputPort("person_pose_features", 2)
        ports[f"tracks_{c}"] = InputPort("selected_player_tracks", 3)
        if cached_clip:
            ports[f"appearance_{c}"] = APPEARANCE_FEATURES_PORT
    return ComponentIO(IDENTITY_FEATURES_NODE, IdentityFeaturesInput, ClipAppearance, ports, "clip_player_identity_features")


def equally_spaced(frames: NDArray[np.int64]) -> NDArray[np.int64]:
    if len(frames) <= SAMPLES_PER_CAMERA:
        return frames
    positions = np.linspace(0, len(frames) - 1, SAMPLES_PER_CAMERA).round().astype(np.int64)
    return frames[positions]


def box_weights(
    box: NDArray[np.float32], others: NDArray[np.float32], video: SourceVideo, visibility: float,
    *, sharpness: float = 1.0,
) -> np.float32:
    x1, y1, x2, y2 = box
    truncated = min(x1, y1, video.width - x2, video.height - y2) < BORDER_PX
    overlap = pairwise_iou(box[None], others).max(initial=0.0)
    return np.float32(crop_quality(np.asarray(y2 - y1), np.asarray(truncated), np.asarray(overlap),
                                   np.asarray(visibility), sharpness=sharpness))


def scene_track_ids(inputs: IdentityFeaturesInput) -> NDArray[np.int32]:
    scene, source = inputs.scene, inputs.source
    ids = scene.player_track_ids
    if (
        scene.metadata.get("dataset_clip_id") != source.clip_id
        or scene.metadata.get("camera_ids") != list(source.camera_ids)
        or (scene.num_frames, scene.width, scene.height) != (source.num_frames, *source.size)
        or scene.fps != source.fps
        or tuple(camera.video for camera in inputs.cameras) != source.videos
        or not set(inputs.identities.camera_ids) <= set(source.camera_ids)
        or ids is None or ids.dtype != np.int32 or ids.shape != (scene.player_position.shape[0],)
        or not len(ids) or len(np.unique(ids)) != len(ids)
        or scene.human_kp_2d is None or scene.human_kp_vis is None
    ):
        raise ValueError(f"{source.clip_id}: scene/source P, camera, timeline or pose provenance disagrees")
    return ids


def join_detection_rows(
    inputs: IdentityFeaturesInput, v: int, ids: NDArray[np.int32],
) -> NDArray[np.int64]:
    """Return compact detector offsets (P,T), with -1 for an absent scene observation."""
    camera = inputs.cameras[v]
    video, detections, poses, appearance = camera.video, camera.detections, camera.poses, camera.appearance
    name = video.camera_id
    tracks = camera.selection.tracks
    identities = inputs.identities
    result = np.full((len(ids), video.num_frames), -1, np.int64)
    scene_uv, scene_conf = inputs.scene.human_kp_2d, inputs.scene.human_kp_vis
    assert scene_uv is not None and scene_conf is not None
    observed = scene_conf[:, v].any(axis=-1)
    if name not in identities.camera_ids:
        if observed.any():
            raise ValueError(f"{name}: scene observations have no player association")
        return result
    rows = require_alignment(video, detections, poses, *(() if appearance is None else (appearance,)))
    index = identities.camera_ids.index(name)
    carriers = identities.local_track_ids[index]
    assigned = identities.player_ids[index]
    existing = carriers >= 0
    if (
        tracks.camera_id != name or assigned.shape[1] != video.num_frames
        or not np.array_equal(carriers[existing], tracks.track_ids)
        or tracks.observed.shape[1] != video.num_frames
        or ((assigned[existing] >= 0) & ~tracks.observed).any()
    ):
        raise ValueError(f"{name}: player association disagrees with selected track evidence")
    if not observed.any():
        return result
    evidence = tracks.evidence
    if evidence is None:
        raise ValueError(f"{name}: selected tracks have no source detection rows")
    if appearance is not None and (appearance.encoder, appearance.encoder_identity) != (evidence.encoder, evidence.encoder_identity):
        raise ValueError(f"{name}: stored features disagree with the track encoder identity")
    p, frame = np.nonzero(observed)
    matches = assigned[existing][:, frame] == ids[p]
    if not (matches.sum(axis=0) == 1).all():
        raise ValueError(f"{name}: a scene player/frame has no unique observed carrier")
    carrier = matches.argmax(axis=0)
    row_ids = evidence.detection_rows[carrier, frame]
    offsets = np.asarray(np.searchsorted(rows, row_ids), dtype=np.int64)
    if (
        (offsets < detections.frame_offsets[frame]).any()
        or (offsets >= detections.frame_offsets[frame + 1]).any()
        or not np.array_equal(rows[offsets], row_ids)
        or len(np.unique(offsets)) != len(offsets)
    ):
        raise ValueError(f"{name}: a source detection row is missing, out of frame or reused")
    boxes = detections.boxes_xyxy[offsets]
    if (boxes[:, 2:] <= boxes[:, :2]).any() or not np.array_equal(boxes, tracks.boxes_xyxy[carrier, frame]):
        raise ValueError(f"{name}: selected track boxes disagree with source detection rows")
    keypoints = poses.keypoints[offsets]
    visible = scene_conf[p, v, frame] > 0
    if (
        not np.array_equal(evidence.require_poses()[carrier, frame], keypoints)
        or not np.array_equal(scene_conf[p, v, frame][visible], np.clip(keypoints[..., 2][visible], 0.0, 1.0))
        or not np.array_equal(scene_uv[p, v, frame][visible], normalize_keypoints(keypoints[..., :2], video.width, video.height)[visible])
    ):
        raise ValueError(f"{name}: scene keypoints disagree with source detection rows")
    if appearance is not None and (
        not np.array_equal(appearance.appearance_valid[offsets], evidence.appearance_valid[carrier, frame])
        or not np.array_equal(appearance.embeddings[offsets], evidence.embeddings[carrier, frame])
    ):
        raise ValueError(f"{name}: stored appearance values disagree with source detection rows")
    result[p, frame] = offsets
    return result


@dataclass(frozen=True)
class CachedIdentityCamera:
    video: SourceVideo
    detections: PersonDetectionOutput
    features: PersonAppearanceFeaturesOutput
    source_rows: NDArray[np.int64]


def cached_clip_appearance(
    ids: NDArray[np.int32],
    visibility: NDArray[np.float32],
    cameras: tuple[CachedIdentityCamera, ...],
    *,
    sampling: str = CLIP_IDENTITY_SAMPLING,
) -> ClipAppearance:
    """Sample verified detector rows and aggregate their cached crop features."""
    shape = (len(ids), len(cameras), SAMPLES_PER_CAMERA)
    vectors = np.zeros((*shape, 1, CLIP_DIMENSION), np.float32)
    valid: NDArray[np.bool_] = np.zeros((*shape, 1), bool)
    weights: NDArray[np.float32] = np.zeros(shape, np.float32)
    identities = set()
    for v, camera in enumerate(cameras):
        features, detections = camera.features, camera.detections
        identities.add((features.encoder, features.encoder_identity, features.preprocessing_identity))
        for p, player in enumerate(camera.source_rows):
            frames = np.flatnonzero((player >= 0) & np.any(visibility[p, v] > 0, axis=-1))
            frames = equally_spaced(frames[features.appearance_valid[player[frames]]])
            for k, frame in enumerate(frames):
                offset = player[frame]
                start, stop = detections.frame_offsets[frame:frame + 2]
                other = np.arange(start, stop) != offset
                weights[p, v, k] = box_weights(
                    detections.boxes_xyxy[offset], detections.boxes_xyxy[start:stop][other],
                    camera.video, float((visibility[p, v, frame] > 0).mean()),
                )
                vectors[p, v, k, 0] = features.embeddings[offset]
                valid[p, v, k, 0] = True
    if len(identities) != 1:
        raise ValueError("Stored CLIP encoder and preprocessing identities must agree across cameras")
    identity = document_digest({"appearance": identities.pop(), "sampling": sampling})
    return aggregate_samples(
        ids, tuple(camera.video.camera_id for camera in cameras), CLIP_CACHED,
        identity, vectors, valid, weights,
    )


class CachedClipIdentityFeatures:
    def __init__(self, camera_ids: tuple[str, ...], scene_version: int) -> None:
        self.io = identity_features_io(camera_ids, scene_version, cached_clip=True)

    def process(self, inputs: IdentityFeaturesInput) -> ClipAppearance:
        ids = scene_track_ids(inputs)
        cameras = []
        for v, camera in enumerate(inputs.cameras):
            if camera.appearance is None:
                raise ValueError(f"{camera.video.camera_id}: clip_reid_cached requires person_appearance_features")
            cameras.append(
                CachedIdentityCamera(
                    camera.video, camera.detections, camera.appearance,
                    join_detection_rows(inputs, v, ids),
                )
            )
        visibility = inputs.scene.human_kp_vis
        assert visibility is not None
        return cached_clip_appearance(ids, visibility, tuple(cameras))
