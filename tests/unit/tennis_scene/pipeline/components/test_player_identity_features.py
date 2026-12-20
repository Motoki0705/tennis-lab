"""Exact per-detection cache alignment and prompted crop construction."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.tennis_scene.pipeline.components.people.player_identity_features import (
    CachedClipIdentityFeatures,
    IdentityFeaturesInput,
)
from tests.support.tennis_scene.pipeline.components.player_identity_features_fixtures import (
    input_clip as input_clip,
)


def test_clip_features_use_the_observed_source_row_and_quality(input_clip: IdentityFeaturesInput) -> None:
    result = CachedClipIdentityFeatures(input_clip.source.camera_ids, 4).process(input_clip)
    np.testing.assert_array_equal(result.track_ids, [301, 204])
    np.testing.assert_array_equal(result.embeddings[:, 0, 0, :3], [[0, 1, 0], [1, 0, 0]])
    iou = (18 * 88) / (35 * 90 + 30 * 100 - 18 * 88)
    base = np.exp(-3 * iou)
    np.testing.assert_allclose(result.quality, [100 / 120 * base, 90 / 120 * 0.35 * base], rtol=1e-6)


def test_clip_quality_is_equal_for_the_same_visible_joints_at_different_confidence(input_clip: IdentityFeaturesInput) -> None:
    (camera,) = input_clip.cameras
    tracks = camera.selection.tracks
    assert tracks.evidence is not None and input_clip.scene.human_kp_vis is not None
    poses = camera.poses.keypoints.copy()
    poses[..., 2] = 0.5
    evidence_poses = tracks.evidence.require_poses().copy()
    evidence_poses[..., 2] = 0.5
    softened_tracks = replace(tracks, evidence=replace(tracks.evidence, poses=evidence_poses))
    softened = replace(input_clip, cameras=(replace(
        camera, poses=replace(camera.poses, keypoints=poses),
        selection=replace(camera.selection, tracks=softened_tracks),
    ),), scene=replace(input_clip.scene, human_kp_vis=np.full_like(input_clip.scene.human_kp_vis, 0.5)))
    component = CachedClipIdentityFeatures(input_clip.source.camera_ids, 4)
    np.testing.assert_array_equal(component.process(softened).quality, component.process(input_clip).quality)


@pytest.mark.parametrize("tampered,reason", [
    ("encoder", "track encoder identity"),
    ("box", "boxes disagree"),
    ("row", "out of frame"),
    ("features", "appearance values disagree"),
])
def test_cached_adapter_refuses_unproven_correspondence(input_clip: IdentityFeaturesInput, tampered: str, reason: str) -> None:
    camera = input_clip.cameras[0]
    app, tracks = camera.appearance, camera.selection.tracks
    assert app is not None and tracks.evidence is not None
    if tampered == "encoder":
        camera = replace(camera, appearance=replace(app, encoder_identity="0" * 64))
    elif tampered == "box":
        camera = replace(camera, detections=replace(camera.detections, boxes_xyxy=camera.detections.boxes_xyxy + 1))
    elif tampered == "row":
        wrong = tracks.evidence.detection_rows.copy()
        wrong[0, 0] = wrong[1, 1]
        track = replace(tracks, evidence=replace(tracks.evidence, detection_rows=wrong))
        camera = replace(camera, selection=replace(camera.selection, tracks=track))
    else:
        camera = replace(camera, appearance=replace(app, embeddings=app.embeddings[:, ::-1]))
    with pytest.raises(ValueError, match=reason):
        CachedClipIdentityFeatures(input_clip.source.camera_ids, 4).process(replace(input_clip, cameras=(camera,)))
