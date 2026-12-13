"""Verified readers. Missing optional provenance stays explicitly unavailable."""

from __future__ import annotations

import numpy as np

from src.tasks.ball_detection.data.datasets.contracts import (
    ExternalClip,
    MeijiClip,
    WebClip,
)
from src.tasks.ball_detection.data.datasets.observations import annotation_states
from src.tasks.ball_detection.data.datasets.reader import CameraClip
from src.tasks.ball_detection.data.windows.intervals import PlayIntervalConfig
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore

from .contracts import AnnotationDetails, ClipInput, PoseInput


def annotation_details(clip: CameraClip) -> AnnotationDetails:
    meta = clip.metadata
    if meta.dataset == "tracknet":
        return AnnotationDetails(
            "unsupported_source",
            "TrackNet does not record notes or interpolation support",
        )
    if isinstance(meta, ExternalClip):
        return AnnotationDetails(
            "unsupported_source",
            f"{meta.dataset} does not record notes or interpolation support",
        )
    issues = meta.annotation_issues if isinstance(meta, WebClip) else ()
    source_notes = meta.annotation_notes if isinstance(meta, MeijiClip) else ()
    notes: dict[int, str] = {}
    endpoints: dict[int, tuple[int, int]] = {}
    for i, sample in enumerate(clip):
        if sample.notes:
            notes[i] = sample.notes
        if len(sample.balls) != 1:
            continue
        point = sample.balls[0]
        if point.kind == "interpolated" and point.support_frames is not None:
            offset = 0
            if isinstance(meta, WebClip) and meta.camera_id is not None:
                assert sample.source_frame_index is not None
                offset = sample.source_frame_index - i
            left, right = (k - offset for k in point.support_frames)
            if 0 <= left < i < right < len(clip):
                endpoints[i] = (left, right)
    return AnnotationDetails(
        "available",
        None,
        issues,
        notes,
        endpoints,
        meta.annotation_sha256,
        all(frame.notes is not None for frame in clip),
        source_notes or (),
    )


def read_pose(
    reader: PlayerPoseStore | None, clip_id: str
) -> tuple[PoseInput | None, str | None]:
    if reader is None:
        return (
            None,
            "pose_not_selected: select the pose-approved dataset to measure poses",
        )
    arrays = reader.read_clip(clip_id)
    if arrays is None:
        return None, "pose_skipped"
    ids = tuple(str(x) for x in arrays["player_ids"])
    observed = arrays["observed"]
    if (
        observed.dtype != np.bool_
        or len(ids) != len(set(ids))
        or any(not value for value in ids)
    ):
        raise ValueError("Pose observed mask/player IDs are invalid")
    if (arrays["raw_track_ids"][observed] < 0).any() or (
        arrays["detection_rows"][observed] < 0
    ).any():
        raise ValueError("Observed pose lacks its tracking/detection identity")
    boxes = arrays["boxes_xyxy"].astype(np.float64)
    if ((boxes[..., 2:] - boxes[..., :2])[observed] <= 0).any():
        raise ValueError("Observed pose has an invalid box")
    return PoseInput(
        arrays["keypoints"][..., :2].astype(np.float64),
        arrays["keypoints"][..., 2].astype(np.float64),
        observed,
        boxes,
        ids,
        arrays["raw_track_ids"].astype(np.int64),
    ), None


def read_clip(clip: CameraClip, pose_reader: PlayerPoseStore | None = None) -> ClipInput:
    states = annotation_states(clip)
    delta = np.diff(states.times)
    nominal = 1.0 / float(clip.fps)
    typical = float(np.median(delta)) if len(delta) else nominal
    jumps = delta > PlayIntervalConfig().timestamp_gap_factor * typical
    # There is no per-frame duration in the store. At timestamp jumps and the
    # terminal frame use nominal FPS rather than assigning the intervening gap.
    durations = np.r_[np.where(jumps, nominal, delta), nominal].astype(np.float64)
    breaks = states.boundaries.copy() | np.isin(states.events, [1, 2])
    breaks[0] = True
    breaks[1:] |= jumps
    # A target/reference transition is also a continuity boundary.
    breaks[1:] |= states.target[1:] != states.target[:-1]
    pose, reason = read_pose(pose_reader, clip.metadata.clip_id)
    return ClipInput(
        clip.metadata,
        clip.split,
        states,
        durations,
        breaks,
        annotation_details(clip),
        pose,
        reason,
    )
