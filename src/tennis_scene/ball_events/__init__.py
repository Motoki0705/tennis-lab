"""Offline ball-event candidates from a scene with reconstruction masks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.ball_events import rules
from src.tennis_scene.ball_events.observations import PlayerEvidence

if TYPE_CHECKING:
    from src.tennis_scene.schema import SceneResult


def detect_scene_events(
    scene: SceneResult, *, thresholds: rules.RuleThresholds = rules.DEFAULT_THRESHOLDS
) -> list[rules.BallEvent]:
    """Apply the court-space rules to ball, root and wrist observations."""
    return analyze_scene_events(scene, thresholds=thresholds)[0]


def analyze_scene_events(
    scene: SceneResult, *, thresholds: rules.RuleThresholds = rules.DEFAULT_THRESHOLDS
) -> tuple[list[rules.BallEvent], NDArray[np.bool_]]:
    """Return rule predictions with coverage on the original timeline."""
    if (
        scene.schema_version < 2
        or scene.ball_3d is None
        or scene.ball_3d_valid is None
        or scene.player_valid is None
        or scene.player_kp_3d is None
        or scene.player_kp_3d_vis is None
    ):
        raise ValueError(
            "Event detection requires SceneResult v2 or later with ball, player and validity arrays"
        )
    if scene.ball_3d.shape != (scene.num_frames, 3):
        raise ValueError("Ball positions disagree with the SceneResult frame count")
    players = PlayerEvidence.from_pose(
        scene.player_position,
        scene.player_valid,
        scene.player_kp_3d,
        scene.player_kp_3d_vis,
        scene.player_track_ids,
    )
    events, coverage = rules.analyze_ball_events(
        scene.ball_3d,
        scene.ball_3d_valid,
        scene.fps,
        players=players,
        thresholds=thresholds,
    )
    return list(events), np.asarray(coverage, dtype=np.bool_)


__all__ = [
    "analyze_scene_events",
    "detect_scene_events",
]
