"""Hand-built postures and SceneResult slots for shot pose tests."""

from __future__ import annotations

from math import cos, radians, sin

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.shot_pose import ShotPoseScene
from src.tennis_scene.analytics.statistics_attribution import Row
from src.utils.schema.player import COCO_KP_IDX
from tests.support.tennis_scene.analytics_statistics import MatchFixture

REGISTRY = ("player_01", "player_02", "player_03", "player_04")


def posture(trunk_deg: float, knee_deg: float) -> NDArray[np.float64]:
    """COCO17 joints whose trunk lean and both knee flexions are the given angles.

    The trunk leans toward +x and the shins bend toward +x.
    """
    joints = np.zeros((17, 3))
    hip_mid = np.array([0.0, 0.0, 0.95])
    lean = radians(trunk_deg)
    shoulder_mid = hip_mid + 0.5 * np.array([sin(lean), 0.0, cos(lean)])
    bend = radians(knee_deg)
    for side, y in (("left", 0.12), ("right", -0.12)):
        hip = hip_mid + (0.0, y, 0.0)
        knee = hip - (0.0, 0.0, 0.45)
        joints[COCO_KP_IDX[f"{side}_hip"]] = hip
        joints[COCO_KP_IDX[f"{side}_knee"]] = knee
        joints[COCO_KP_IDX[f"{side}_ankle"]] = knee + 0.42 * np.array([sin(bend), 0.0, -cos(bend)])
        shoulder = shoulder_mid + (0.0, 1.5 * y, 0.0)
        joints[COCO_KP_IDX[f"{side}_shoulder"]] = shoulder
        joints[COCO_KP_IDX[f"{side}_elbow"]] = shoulder + (0.1, 0.1 * np.sign(y), -0.25)
        joints[COCO_KP_IDX[f"{side}_wrist"]] = shoulder + (0.3, 0.1 * np.sign(y), -0.3)
        joints[COCO_KP_IDX[f"{side}_eye"]] = shoulder_mid + (0.05, 0.3 * y, 0.25)
        joints[COCO_KP_IDX[f"{side}_ear"]] = shoulder_mid + (0.0, 0.6 * y, 0.22)
    joints[COCO_KP_IDX["nose"]] = shoulder_mid + (0.1, 0.0, 0.2)
    return joints


def posture_scene(
    trunk: NDArray[np.float64] | float = 30.0,
    knee: NDArray[np.float64] | float = 45.0,
    *,
    frames: int = 120,
    fps: float = 59.94,
    tracks: tuple[int, int, int, int] = (11, 12, 21, 22),
    registry: tuple[str, ...] = REGISTRY,
) -> ShotPoseScene:
    """Four fully supported players; slot ``p`` stands 3 m along +y from slot 0.

    The ball is valid on every frame and moves 1 cm per frame along each axis.
    """
    trunk = np.broadcast_to(trunk, (frames,))
    knee = np.broadcast_to(knee, (frames,))
    hitter = np.stack([posture(t, k) for t, k in zip(trunk, knee, strict=True)])
    return ShotPoseScene(
        fps=fps,
        tracks=np.array(tracks, np.int32),
        observed=np.ones((4, frames), np.bool_),
        identity=np.repeat(np.arange(4, dtype=np.int32)[:, None], frames, axis=1),
        joints=np.stack([hitter + (0.0, 3.0 * slot, 0.0) for slot in range(4)]),
        joints_valid=np.ones((4, frames, 17), np.bool_),
        support=np.full((4, frames, 17), 4),
        ball=np.tile(np.array([1.0, 2.0, 1.2]), (frames, 1)) + np.arange(frames)[:, None] * 0.01,
        ball_valid=np.ones(frames, np.bool_),
        registry_ids=registry,
    )


def shot_pose_match() -> tuple[MatchFixture, list[Row]]:
    """A point with a serve (unresolved hitter), a B forehand and an A backhand.

    A bounce and a shot outside the point are not shot pose contacts.
    """
    fixture = MatchFixture()
    clip = fixture.clip()
    fixture.mappings(clip)
    point = fixture.point(clip, winner="A")
    events = [
        fixture.event(point, 10, "serve_overhead", -1, event_source="annotation", frame_uncertainty=1),
        fixture.event(point, 40, "groundstroke_forehand", 1, event_source="annotation", frame_uncertainty=2),
        fixture.event(point, 70, "groundstroke_backhand", -1, event_source="annotation", frame_uncertainty=2),
    ]
    fixture.event(point, 55, "bounce", kind="bounce", event_source="annotation")
    fixture.event(point, 90, "groundstroke_forehand", 1, event_source="annotation", in_point=False)
    fixture.attempt(point, events[0], 1, "in")
    for event, team, slot, status in zip(events, "ABA", (0, 2, 1), ("ambiguous", "resolved", "resolved"), strict=True):
        estimate = fixture.add(
            "shot_hitter_estimates", ball_event_id=event["id"], resolution_status=status,
            local_player_index=slot, local_player_id=(11, 12, 21, 22)[slot], evidence_json={},
        )
        fixture.attribution(
            event, scoring_team=team, pair_key=f"pair-{team}", global_player_id=f"{team}1",
            hitter_estimate_id=estimate["id"],
        )
    return fixture, events
