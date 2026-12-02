"""Prepare identity linker descriptors for frozen tracked-observation releases."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonAppearanceFeaturesOutput,
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.components.people.player_identity_features import (
    CachedIdentityCamera,
    cached_clip_appearance,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.observation_types import inside_image
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import (
    ArtifactCodec,
    restore_type,
    unpack_value,
)
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.player_identity.linking import ClipDescriptors
from src.tennis_scene.player_identity.remap_tracking import SelectedTrackRows
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import json_value

T = TypeVar("T")


def _component(
    directory: Path,
    ref: dict[str, Any],
    node: str,
    pin: str,
    output_type: type[T],
) -> tuple[T, dict[str, Any]]:
    desc = read_component_descriptor(directory, ref, node=node, source_sha256=pin)
    return ArtifactCodec(output_type).load(
        desc["payload"],
        (directory / ref["path"]).resolve().parent,
        desc["arrays"],
    ), desc


def tracked_release_descriptors(
    root: Path,
    tracking_root: Path,
    row: dict[str, Any],
    ids: NDArray[np.int32],
    visibility: NDArray[np.float32],
) -> tuple[ClipDescriptors, dict[str, Any]]:
    """Join frozen tracked observations to the matching cached detector rows."""
    clip_id = row["clip_id"]
    video_id, name = clip_id.split("/")
    index_ref = row["scene"]
    index_path = (root / index_ref["path"]).resolve()
    index = read_pinned_json(index_path, index_ref["sha256"])
    pin = index["source_sha256"]
    ref = index["artifacts"]["multiview_scene_inputs"]
    tracked = read_component_descriptor(
        index_path.parent, ref, node="multiview_scene_inputs", source_sha256=pin
    )
    people = tracked["payload"]["people"]
    track_evidence = unpack_value(
        {"rows": people["source_rows"], "ids": people["grouped"]["identities"]},
        (index_path.parent / ref["path"]).parent,
        tracked["arrays"],
    )
    cached = (
        tracking_root
        / "videos"
        / video_id
        / "clips"
        / name
        / "annotations"
        / "tennis_scene"
    ).resolve()
    observations = StoreReader(cached / "scene.json")
    if (
        observations.source_sha256 != pin
        or observations.source["clip_id"] != clip_id
        or observations.references["multiview_scene_inputs"] != ref
    ):
        raise ValueError(f"{clip_id}: cached tracking differs from the pinned release")
    source: ClipSource = restore_type(index["source"], ClipSource)
    rows = track_evidence["rows"]
    if not np.array_equal(ids, track_evidence["ids"]) or rows.shape != (
        len(ids),
        len(source.videos),
        row["frames"],
    ):
        raise ValueError(
            f"{clip_id}: tracked source rows differ from the observed scene"
        )
    clip = read_pinned_json(root / row["clip_json"]["path"], row["clip_json"]["sha256"])
    return tracked_observation_descriptors(
        source,
        SelectedTrackRows(source.camera_ids, ids, rows, (rows >= 0).any(axis=1)),
        observations,
        tracked["payload"]["pins"]["observations"],
        start_sec=clip["global_start_sec"],
        tracking_sha256=ref["sha256"],
        visibility=visibility,
    )


def tracked_observation_descriptors(
    source: ClipSource,
    tracks: SelectedTrackRows,
    observations: StoreReader,
    pins: dict[str, Any],
    *,
    start_sec: float,
    tracking_sha256: str,
    visibility: NDArray[np.float32] | None = None,
    visibility_threshold: float | None = None,
) -> tuple[ClipDescriptors, dict[str, Any]]:
    """Describe any selected P axis using pinned detector, pose and CLIP rows."""
    ids, rows = tracks.track_ids, tracks.source_rows
    clip_id = source.clip_id
    if (
        tracks.camera_ids != source.camera_ids
        or rows.shape != (len(ids), len(source.videos), source.num_frames)
        or rows.dtype != np.int64
        or (rows < -1).any()
        or observations.source != json_value(source)
        or observations.source_sha256 != document_digest(source)
    ):
        raise ValueError(f"{clip_id}: selected track and observation axes disagree")
    shape = (*rows.shape, 17)
    derive_visibility = visibility is None
    if visibility is None:
        if visibility_threshold is None or not 0 <= visibility_threshold <= 1:
            raise ValueError("Tracking rows require a pose visibility threshold")
        visibility = np.zeros(shape, dtype=np.float32)
    elif (
        visibility_threshold is not None
        or visibility.shape != shape
        or (visibility[rows < 0] != 0).any()
    ):
        raise ValueError(
            f"{clip_id}: tracked source rows differ from the observed scene"
        )

    cameras = []
    evidence: dict[str, Any] = {
        "clip_id": clip_id,
        "tracking_sha256": tracking_sha256,
        "cameras": {},
    }
    pin = observations.source_sha256
    cached = observations.root
    for v, video in enumerate(source.videos):
        camera = video.camera_id
        det_node = f"person_detection/{camera}"
        pose_node = f"person_pose_features/{camera}"
        feat_node = f"person_appearance_features/{camera}"
        det_ref, pose_ref = pins[det_node], pins[pose_node]
        feat_ref = observations.references[feat_node]
        if (feat_ref["schema"], feat_ref["version"]) != (
            "person_appearance_features",
            4,
        ):
            raise ValueError(
                f"{clip_id}/{camera}: expected pinned CLIP-ReID features v4"
            )
        detections, _ = _component(
            cached, det_ref, det_node, pin, PersonDetectionOutput
        )
        poses, pose_descriptor = _component(
            cached, pose_ref, pose_node, pin, PersonPoseFeaturesOutput
        )
        appearance, descriptor = _component(
            cached, feat_ref, feat_node, pin, PersonAppearanceFeaturesOutput
        )
        if (
            descriptor["dependencies"].get("detections") != det_ref
            or pose_descriptor["dependencies"].get("detections") != det_ref
        ):
            raise ValueError(
                f"{clip_id}/{camera}: CLIP rows use a different detector generation"
            )
        source_rows = require_alignment(video, detections, poses, appearance)
        frames, players = np.nonzero(rows[:, v, :].T >= 0)
        offsets = rows[players, v, frames]
        if (
            len(np.unique(offsets)) != len(offsets)
            or (offsets < detections.frame_offsets[frames]).any()
            or (offsets >= detections.frame_offsets[frames + 1]).any()
            or not np.array_equal(source_rows[offsets], offsets)
        ):
            raise ValueError(
                f"{clip_id}/{camera}: a selected detector row is reused or out of frame"
            )
        if derive_visibility:
            assert visibility_threshold is not None
            joints = poses.keypoints[offsets]
            confidence = np.clip(joints[..., 2], 0, 1)
            visible = inside_image(joints[..., :2], (video.width, video.height))
            visible &= confidence >= visibility_threshold
            visibility[players, v, frames] = np.where(visible, confidence, 0.0)
        cameras.append(
            CachedIdentityCamera(video, detections, appearance, rows[:, v, :])
        )
        evidence["cameras"][camera] = {
            node: item["sha256"]
            for node, item in (
                (det_node, det_ref),
                (pose_node, pose_ref),
                (feat_node, feat_ref),
            )
        }
    appearance_result = cached_clip_appearance(
        ids, visibility, tuple(cameras), sampling="tracked_detection_rows_spaced4_v1"
    )
    observations.assert_unchanged()
    return ClipDescriptors(clip_id, start_sec, appearance_result), evidence
