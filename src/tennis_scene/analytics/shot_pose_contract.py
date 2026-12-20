"""Names, versions and gates of shot_pose.v1 shared by analytics storage and the Web contract."""

from typing import Final, Literal

SHOT_POSE_VERSION: Final = "shot_pose.v1"
SHOT_POSE_TABLE: Final = "shot_pose_samples"

ShotPoseFeature = Literal["trunk_lean_deg", "knee_flexion_deg"]
SHOT_POSE_FEATURES: Final[tuple[ShotPoseFeature, ...]] = ("trunk_lean_deg", "knee_flexion_deg")
ShotPoseOutcome = Literal["success", "miss", "held"]
ShotPoseMissKind = Literal["net_error", "out_long", "out_wide", "out_both", "serve_fault"]
ShotPoseBasis = Literal[
    "continued_play", "reviewed_unreturned", "reviewed_serve_in",
    "reviewed_terminal_error", "reviewed_serve_fault",
]

# Measurement gates selected by the V6 study (knowledge/runs/run-meiji-v6-shot-pose).
FEATURE_WINDOW_S: Final = (-0.05, 0.05)
MIN_WINDOW_COVERAGE: Final = 0.80
MIN_CONFIDENCE: Final = 0.30
MAX_RESIDUAL_1080P_PX: Final = 20.0
MIN_SUPPORTING_VIEWS: Final = 2
MIN_TORSO_M: Final = 0.20
MIN_LEG_BONE_M: Final = 0.10
TIMING_GATES_DEG: Final[dict[ShotPoseFeature, float]] = {
    "trunk_lean_deg": 8.0, "knee_flexion_deg": 12.0,
}
# The stored skeleton covers the take-back before the contact and the follow-through.
SKELETON_WINDOW_S: Final = (-0.40, 0.20)
SKELETON_DECIMALS: Final = 4
# A group shows its distribution only with at least this many shots and points.
MIN_DISTRIBUTION_SHOTS: Final = 5
MIN_DISTRIBUTION_POINTS: Final = 5
