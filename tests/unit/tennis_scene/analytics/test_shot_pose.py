"""Shot pose v1: posture features, gates, skeleton windows, labels and group summaries."""

from __future__ import annotations

from math import cos, radians, sin
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.shot_pose import (
    ShotPoseScene,
    hitter_slot,
    measure_pose,
    outcome_label,
    shot_pose_coverage,
    shot_pose_groups,
    shot_pose_rows,
    window_frames,
)
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_inputs import statistics_input
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.player import COCO_KP_IDX
from tests.support.tennis_scene.analytics_shot_pose import (
    REGISTRY,
    posture,
    posture_scene,
    shot_pose_match,
)

FPS = 59.94
CONTACT = 60
def _scene(
    trunk: NDArray[np.float64] | float = 30.0, knee: NDArray[np.float64] | float = 45.0, frames: int = 120,
) -> ShotPoseScene:
    scene = posture_scene(trunk, knee, frames=frames, fps=FPS)
    scene.ball_valid[CONTACT] = False
    return scene


def _values(scene: ShotPoseScene, uncertainty: int | None = 2, frame: int = CONTACT) -> dict[str, Any]:
    pose = measure_pose(scene, 0, frame, uncertainty)
    return {
        name: (result.value, result.missing_reason) for name, result in pose.features.items()
    }


def test_window_offsets_follow_the_frame_rate() -> None:
    assert window_frames(100, FPS, (-0.05, 0.05)).tolist() == [98, 99, 100, 101, 102]
    skeleton = window_frames(100, FPS, (-0.40, 0.20))
    assert (skeleton[0], skeleton[-1], len(skeleton)) == (77, 111, 35)
    assert window_frames(100, 60.0, (-0.05, 0.05)).tolist() == [97, 98, 99, 100, 101, 102, 103]


def test_features_measure_the_hand_built_posture() -> None:
    pose = measure_pose(_scene(), 0, CONTACT, 2)
    trunk, knee = pose.features["trunk_lean_deg"], pose.features["knee_flexion_deg"]
    assert trunk.value == pytest.approx(30.0, abs=1e-9) and trunk.missing_reason is None
    assert knee.value == pytest.approx(45.0, abs=1e-9) and knee.missing_reason is None
    assert trunk.quality == {
        "annotation_value_deg": trunk.value, "window_coverage": 1.0,
        "timing_anchors": 5, "timing_anchors_available": 5, "timing_spread_deg": pytest.approx(0.0, abs=1e-9),
    }
    assert pose.missing_reason is None and pose.scene_player_id == "player_01"
    assert measure_pose(_scene(), 2, CONTACT, 2).scene_player_id == "player_03"


def test_feature_is_the_window_median_not_the_contact_frame() -> None:
    trunk = np.full(120, 30.0)
    trunk[CONTACT - 2 : CONTACT + 3] = [10.0, 10.0, 20.0, 40.0, 41.0]
    trunk[CONTACT] = 35.0
    value, reason = _values(_scene(trunk=trunk), uncertainty=0)["trunk_lean_deg"]
    assert reason is None and value == pytest.approx(35.0)
    trunk[CONTACT] = 12.0
    value, _ = _values(_scene(trunk=trunk), uncertainty=0)["trunk_lean_deg"]
    assert value == pytest.approx(12.0)
    trunk[CONTACT - 1] = 50.0
    value, _ = _values(_scene(trunk=trunk), uncertainty=0)["trunk_lean_deg"]
    assert value == pytest.approx(40.0)


def test_a_missing_ankle_holds_only_knee_flexion() -> None:
    scene = _scene()
    scene.joints_valid[0, CONTACT, COCO_KP_IDX["left_ankle"]] = False
    pose = measure_pose(scene, 0, CONTACT, 2)
    assert pose.features["knee_flexion_deg"].value is None
    assert pose.features["knee_flexion_deg"].missing_reason == "contact_input_missing"
    assert pose.features["trunk_lean_deg"].value == pytest.approx(30.0)
    assert pose.skeleton is not None
    contact = pose.skeleton["frames"][CONTACT - pose.skeleton["start_frame"]]
    assert contact[COCO_KP_IDX["left_ankle"]] is None
    assert sum(joint is None for joint in contact) == 1


def test_degenerate_torso_is_not_measured() -> None:
    scene = _scene()
    hips = [COCO_KP_IDX["left_hip"], COCO_KP_IDX["right_hip"]]
    shoulders = [COCO_KP_IDX["left_shoulder"], COCO_KP_IDX["right_shoulder"]]
    # A 0.19 m torso at the contact frame is below the 0.20 m floor.
    scene.joints[0, CONTACT, shoulders] = scene.joints[0, CONTACT, hips] + (0.0, 0.0, 0.19)
    assert _values(scene)["trunk_lean_deg"] == (None, "contact_input_missing")


def test_joints_need_two_supporting_views() -> None:
    scene = _scene()
    scene.support[0, :, COCO_KP_IDX["left_shoulder"]] = 1
    pose = measure_pose(scene, 0, CONTACT, 2)
    assert pose.features["trunk_lean_deg"].missing_reason == "weak_views"
    assert pose.features["knee_flexion_deg"].value == pytest.approx(45.0)
    assert pose.skeleton is not None
    assert all(frame[COCO_KP_IDX["left_shoulder"]] is None for frame in pose.skeleton["frames"])
    scene.support[0, :, COCO_KP_IDX["left_shoulder"]] = 2
    assert _values(scene)["trunk_lean_deg"][1] is None


@pytest.mark.parametrize(("missing", "reason"), [(1, None), (2, "window_input_missing")])
def test_window_coverage_of_eighty_percent_is_enough(missing: int, reason: str | None) -> None:
    scene = _scene()
    for offset in (-2, 2)[:missing]:
        scene.joints_valid[0, CONTACT + offset, COCO_KP_IDX["right_hip"]] = False
    pose = measure_pose(scene, 0, CONTACT, 0)
    trunk = pose.features["trunk_lean_deg"]
    assert trunk.missing_reason == reason
    assert trunk.quality["window_coverage"] == pytest.approx(1 - missing / 5)


@pytest.mark.parametrize(("frame", "reason"), [(1, None), (0, "window_input_missing")])
def test_frames_outside_the_clip_count_against_the_window(frame: int, reason: str | None) -> None:
    assert _values(_scene(), uncertainty=0, frame=frame)["trunk_lean_deg"][1] == reason


@pytest.mark.parametrize(
    ("uncertainty", "trunk_reason", "knee_reason"),
    [(5, None, None), (6, "timing_sensitivity_exceeded", None), (7, "timing_sensitivity_exceeded", "timing_sensitivity_exceeded")],
)
def test_timing_gate_bounds_the_change_over_candidate_contact_frames(
    uncertainty: int, trunk_reason: str | None, knee_reason: str | None,
) -> None:
    offset = np.clip(np.arange(120) - CONTACT, -12, 12)
    # Linear in time: the window median at each candidate frame moves by the slope per frame.
    pose = measure_pose(_scene(trunk=50 + 1.5 * offset, knee=40 + 1.9 * offset), 0, CONTACT, uncertainty)
    trunk, knee = pose.features["trunk_lean_deg"], pose.features["knee_flexion_deg"]
    assert (trunk.missing_reason, knee.missing_reason) == (trunk_reason, knee_reason)
    assert trunk.quality["timing_spread_deg"] == pytest.approx(1.5 * uncertainty)
    assert knee.quality["timing_spread_deg"] == pytest.approx(1.9 * uncertainty)
    assert trunk.quality["annotation_value_deg"] == pytest.approx(50.0)
    assert trunk.quality["timing_anchors"] == 2 * uncertainty + 1
    assert (trunk.value is None) == (trunk_reason is not None)


def test_every_candidate_contact_frame_must_be_measurable() -> None:
    scene = _scene()
    scene.joints_valid[0, CONTACT + 3, COCO_KP_IDX["left_knee"]] = False
    pose = measure_pose(scene, 0, CONTACT, 3)
    knee = pose.features["knee_flexion_deg"]
    assert knee.missing_reason == "timing_window_incomplete"
    assert (knee.quality["timing_anchors"], knee.quality["timing_anchors_available"]) == (7, 6)
    assert knee.quality["annotation_value_deg"] == pytest.approx(45.0)
    assert pose.features["trunk_lean_deg"].missing_reason is None
    assert measure_pose(scene, 0, CONTACT, 2).features["knee_flexion_deg"].missing_reason is None


def test_skeleton_window_is_clipped_to_the_timeline_and_keeps_its_start() -> None:
    pose = measure_pose(_scene(), 0, CONTACT, 2)
    assert pose.skeleton is not None
    assert pose.skeleton["start_frame"] == CONTACT - 23
    assert len(pose.skeleton["frames"]) == len(pose.skeleton["ball"]) == 35
    assert pose.skeleton["ball"][23] is None
    assert pose.skeleton["ball"][0] == [1.37, 2.37, 1.57]
    nose = pose.skeleton["frames"][23][COCO_KP_IDX["nose"]]
    assert nose == [round(0.5 * sin(radians(30)) + 0.1, 4), 0.0, round(0.95 + 0.5 * cos(radians(30)) + 0.2, 4)]
    early = measure_pose(_scene(), 0, 10, 2).skeleton
    late = measure_pose(_scene(), 0, 115, 2).skeleton
    assert early is not None and late is not None
    assert (early["start_frame"], len(early["frames"])) == (0, 22)
    assert (late["start_frame"], len(late["frames"])) == (92, 28)


def test_frames_of_another_person_in_the_slot_are_not_the_hitter() -> None:
    scene = _scene()
    scene.identity[0, : CONTACT - 10] = 2
    scene.observed[0, CONTACT + 5] = False
    pose = measure_pose(scene, 0, CONTACT, 2)
    assert pose.skeleton is not None
    frames = pose.skeleton["frames"]
    start = pose.skeleton["start_frame"]
    shown = [any(joint is not None for joint in frame) for frame in frames]
    assert shown == [start + index >= CONTACT - 10 and start + index != CONTACT + 5 for index in range(35)]
    assert pose.features["trunk_lean_deg"].value == pytest.approx(30.0)
    scene.identity[0, CONTACT] = -1
    unknown = measure_pose(scene, 0, CONTACT, 2)
    assert unknown.skeleton is None and unknown.missing_reason == "scene_identity_unknown"
    assert {result.missing_reason for result in unknown.features.values()} == {"scene_identity_unknown"}


def test_annotation_uncertainty_is_required_for_features_only() -> None:
    pose = measure_pose(_scene(), 0, CONTACT, None)
    assert pose.skeleton is not None and pose.missing_reason is None
    assert {result.missing_reason for result in pose.features.values()} == {"contact_timing_uncertainty_missing"}
    with pytest.raises(ValueError, match="non-negative"):
        measure_pose(_scene(), 0, CONTACT, -1)
    with pytest.raises(ValueError, match="outside the SceneResult"):
        measure_pose(_scene(), 0, 120, 0)


def _look_at(name: str, center: tuple[float, float, float], target: tuple[float, float, float]) -> PinholeCamera:
    forward = np.subtract(target, center) / np.linalg.norm(np.subtract(target, center))
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    intrinsic = np.array([[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]])
    return PinholeCamera(name, intrinsic, rotation, -rotation @ np.asarray(center))


def _arrays(width: int = 1920, height: int = 1080) -> tuple[dict[str, Any], dict[str, Any], list[PinholeCamera]]:
    frames, players = 6, 4
    names = ["cam0", "cam1", "cam2", "cam3"]
    cameras = [
        _look_at(name, center, (0.0, 0.0, 1.0))
        for name, center in zip(names, [(-15.0, 0.0, 4.0), (15.0, 0.0, 4.0), (0.0, -18.0, 5.0), (0.0, 18.0, 5.0)], strict=True)
    ]
    joints = np.stack([np.stack([posture(30, 45) + (0.0, 0.8 * slot - 1.2, 0.0)] * frames) for slot in range(players)])
    pixels = np.stack([np.stack([camera.project(joints[slot])[0] for camera in cameras]) for slot in range(players)])
    arrays = {
        "player_track_ids": np.array([11, 12, 21, 22], np.int32),
        "player_observed": np.ones((players, frames), np.bool_),
        "player_frame_global_id_index": np.repeat(np.arange(players, dtype=np.int32)[:, None], frames, 1),
        "player_kp_3d": joints.astype(np.float32),
        "player_kp_3d_vis": np.ones((players, frames, 17), np.bool_),
        "human_kp_2d": (pixels / (1920, 1080)).astype(np.float32),
        "human_kp_vis": np.full((players, 4, frames, 17), 0.9, np.float32),
        "ball_3d": np.zeros((frames, 3), np.float32),
        "ball_3d_valid": np.zeros(frames, np.bool_),
        "width": np.array(width),
        "height": np.array(height),
    }
    metadata = {
        "camera_ids": names,
        "normalization": "image_width_height",
        "court_reference": {
            "camera_ids": names,
            "camera_fits": [
                {"K": camera.intrinsic.tolist(), "R": camera.rotation.tolist(), "t": camera.translation.tolist()}
                for camera in cameras
            ],
        },
        "player_identities": {"registry_ids": list(REGISTRY)},
    }
    return arrays, metadata, cameras


def test_view_support_comes_from_the_scene_calibration_and_observations() -> None:
    arrays, metadata, _ = _arrays()
    wrist = COCO_KP_IDX["right_wrist"]
    arrays["human_kp_2d"][0, 1, 2, wrist] += np.array([25.0 / 1920, 0.0], np.float32)
    arrays["human_kp_vis"][0, 2, 2, wrist] = 0.2
    scene = ShotPoseScene.from_arrays(FPS, arrays, metadata)
    assert scene.support[0, 2, wrist] == 2
    assert int((scene.support == 4).sum()) == scene.support.size - 1
    assert scene.registry_ids == REGISTRY


def test_residual_limit_scales_with_the_image_height() -> None:
    arrays, metadata, _ = _arrays(width=1920, height=2160)
    wrist = COCO_KP_IDX["right_wrist"]
    # Normalized by the declared 1920 x 2160 image, 25 px shifts stay inside the 40 px limit.
    arrays["human_kp_2d"][..., 1] *= 1080 / 2160
    arrays["human_kp_2d"][0, 1, 2, wrist] += np.array([25.0 / 1920, 0.0], np.float32)
    assert ShotPoseScene.from_arrays(FPS, arrays, metadata).support[0, 2, wrist] == 4


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda arrays, metadata: metadata.update(normalization="pixels"), "normalized"),
        (lambda arrays, metadata: metadata["court_reference"].update(camera_ids=["cam1", "cam0", "cam2", "cam3"]), "different views"),
        (lambda arrays, metadata: arrays["player_frame_global_id_index"].__setitem__((0, 0), 4), "registry"),
        (lambda arrays, metadata: arrays.update(player_kp_3d=arrays["player_kp_3d"].astype(np.float64)), "player_kp_3d"),
        (lambda arrays, metadata: arrays.update(player_track_ids=np.array([1, 1, 2, 3], np.int32)), "unique"),
    ],
)
def test_scene_contract_violations_are_rejected(change: Any, message: str) -> None:
    arrays, metadata, _ = _arrays()
    change(arrays, metadata)
    with pytest.raises(ValueError, match=message):
        ShotPoseScene.from_arrays(FPS, arrays, metadata)


def _contact(
    routes: tuple[str, ...], sources: tuple[str | None, ...], immediate: str | None,
    *, exclusion: str | None = None, eligibility: str | None = None,
) -> Any:
    return SimpleNamespace(
        immediate_routes=routes, views=tuple(SimpleNamespace(immediate_source=source) for source in sources),
        immediate=immediate, outcome_gt=(SimpleNamespace(label_id=7),), exclusion=exclusion,
        eligibility_reason=eligibility,
    )


@pytest.mark.parametrize(
    ("subtype", "routes", "sources", "immediate", "label"),
    [
        ("groundstroke_forehand", ("continued_play",), ("derived_annotation_score",), "legal", ("success", "continued_play", None, None)),
        ("groundstroke_forehand", ("continued_play", "estimated_reply"), ("human_reviewed",), "legal", ("held", None, None, "outcome_unconfirmed")),
        ("volley_backhand", ("outcome_gt_terminal_cause",), ("human_reviewed",), "legal", ("success", "reviewed_unreturned", None, None)),
        ("groundstroke_backhand", ("outcome_gt_terminal_cause",), ("human_corrected",), "net_error", ("miss", "reviewed_terminal_error", "net_error", None)),
        ("smash", ("outcome_gt_terminal_cause",), ("human_reviewed",), "out_wide", ("miss", "reviewed_terminal_error", "out_wide", None)),
        ("groundstroke_forehand", ("outcome_gt_terminal_cause",), ("ai_draft",), "out_long", ("held", None, None, "outcome_unconfirmed")),
        ("groundstroke_forehand", ("outcome_gt_terminal_cause",), ("human_reviewed", "ai_draft"), "out_long", ("held", None, None, "outcome_unconfirmed")),
        ("serve_overhead", ("outcome_gt_serve_by_return",), ("human_reviewed",), "in", ("success", "reviewed_serve_in", None, None)),
        ("serve_overhead", ("outcome_gt_serve_net_fault",), ("human_reviewed",), "fault", ("miss", "reviewed_serve_fault", "serve_fault", None)),
        ("serve_overhead", ("reviewed_serve_outcome",), ("manual_confirmed",), "in", ("held", None, None, "outcome_unconfirmed")),
        ("serve_underhand", ("continued_play",), ("derived_annotation_score",), "legal", ("held", None, None, "outcome_unconfirmed")),
    ],
)
def test_outcome_labels_follow_the_study_rule(
    subtype: str, routes: tuple[str, ...], sources: tuple[str, ...], immediate: str,
    label: tuple[str, str | None, str | None, str | None],
) -> None:
    result = outcome_label(_contact(routes, sources, immediate), {"subtype": subtype, "status": "certain"})
    assert (result.outcome, result.basis, result.miss_kind, result.held_reason) == label
    assert result.evidence["routes"] == sorted(routes) and result.evidence["outcome_gt_label_ids"] == ["7"]


def test_uncertain_or_excluded_contacts_are_held() -> None:
    legal = ("continued_play",), ("human_reviewed",), "legal"
    event = {"subtype": "groundstroke_forehand", "status": "certain"}
    assert outcome_label(_contact(*legal), {**event, "status": "probable"}).held_reason == "contact_not_certain"
    assert outcome_label(_contact(*legal, exclusion="service_let"), event).held_reason == "service_let"
    assert outcome_label(_contact(*legal, eligibility="outcome_gt_serve_conflict"), event).held_reason == (
        "outcome_gt_serve_conflict"
    )
    missing = outcome_label(None, event)
    assert (missing.outcome, missing.held_reason) == ("held", "canonical_contact_missing")


@pytest.mark.parametrize(
    ("attribution", "hitter", "expected"),
    [
        (None, None, (None, None, "hitter_estimate_missing")),
        ({"identity_missing_reason": None}, None, (None, None, "hitter_estimate_missing")),
        ({"identity_missing_reason": "hitter_scene_lineage_mismatch"},
         {"id": 3, "resolution_status": "resolved", "local_player_index": 1, "local_player_id": 12},
         (None, None, "hitter_scene_lineage_mismatch")),
        ({"identity_missing_reason": None},
         {"id": 3, "resolution_status": "ambiguous", "local_player_index": 1, "local_player_id": 12},
         (None, None, "hitter_unresolved")),
        ({"identity_missing_reason": None},
         {"id": 3, "resolution_status": "resolved", "local_player_index": None, "local_player_id": None},
         (None, None, "hitter_track_missing")),
        ({"identity_missing_reason": "hitter_track_missing"},
         {"id": 3, "resolution_status": "resolved", "local_player_index": 1, "local_player_id": 12},
         (1, 12, None)),
    ],
)
def test_hitter_slot(attribution: Row | None, hitter: Row | None, expected: tuple[Any, ...]) -> None:
    result = hitter_slot(attribution, hitter)
    assert (result.slot, result.track, result.reason) == expected


def test_rows_cover_each_canonical_shot_contact() -> None:
    fixture, (serve, forehand, backhand) = shot_pose_match()
    clips: list[str] = []

    def scenes(clip: Row) -> ShotPoseScene:
        clips.append(clip["clip_id"])
        return _scene()

    rows, secondary = shot_pose_rows(fixture.tables, statistics_input(fixture.tables).contacts, scenes)
    assert clips == ["video/clip01"] and secondary == 0
    assert [row["ball_event_id"] for row in rows] == [serve["id"], forehand["id"], backhand["id"]]
    first, second, third = rows
    assert (first["stroke"], first["hitter_slot"], first["pose_missing_reason"]) == (
        "serve_overhead", None, "hitter_unresolved",
    )
    assert first["skeleton_json"] is None and first["trunk_lean_missing_reason"] == "hitter_unresolved"
    assert (first["outcome"], first["outcome_held_reason"]) == ("held", "outcome_unconfirmed")
    assert (second["player_id"], second["side"], second["stroke"]) == ("B1", "B", "forehand")
    assert (second["hitter_slot"], second["local_track_id"]) == (2, 21)
    assert (second["outcome"], second["outcome_basis"]) == ("success", "continued_play")
    assert second["trunk_lean_deg"] == pytest.approx(30.0) and second["knee_flexion_deg"] == pytest.approx(45.0)
    assert second["evidence_json"]["scene_player_id"] == "player_03"
    assert second["evidence_json"]["outcome"]["routes"] == ["continued_play"]
    assert second["skeleton_json"]["start_frame"] == 40 - 23
    assert (third["stroke"], third["outcome"], third["outcome_held_reason"]) == ("backhand", "held", "outcome_unconfirmed")
    assert third["hitter_slot"] == 1 and third["trunk_lean_deg"] is not None


def test_a_hitter_track_that_disagrees_with_the_scene_is_an_error() -> None:
    fixture, _ = shot_pose_match()
    fixture.tables["shot_hitter_estimates"][1]["local_player_id"] = 99
    with pytest.raises(ValueError, match="disagree"):
        shot_pose_rows(fixture.tables, statistics_input(fixture.tables).contacts, lambda _: _scene())


def _row(event: int, value: float | None, *, point: int | None = None, **values: Any) -> Row:
    return {
        "ball_event_id": event, "clip_id": 1, "point_id": event if point is None else point,
        "player_id": "a1", "stroke": "forehand", "outcome": "success", "miss_kind": None,
        "outcome_held_reason": None, "pose_missing_reason": None,
        "trunk_lean_deg": value, "trunk_lean_missing_reason": None if value is not None else "weak_views",
        "knee_flexion_deg": None, "knee_flexion_missing_reason": "timing_sensitivity_exceeded",
        **values,
    }


def test_group_distribution_needs_five_shots_from_five_points() -> None:
    rows = [_row(event, value) for event, value in zip(range(1, 6), [18.0, 10.0, 14.0, 16.0, 12.0], strict=True)]
    rows.append(_row(6, None))
    misses = [
        _row(10, 30.0, outcome="miss", miss_kind="net_error"),
        _row(11, 20.0, outcome="miss", miss_kind="out_long"),
        _row(12, 24.0, outcome="miss", miss_kind="net_error"),
    ]
    held = [_row(20, 50.0, outcome="held", outcome_held_reason="outcome_unconfirmed"), _row(21, 40.0, player_id=None)]
    groups = shot_pose_groups([*rows, *misses, *held])
    assert [(group["outcome"], group["miss_kind"], group["shot_count"]) for group in groups] == [
        ("success", None, 6), ("miss", None, 3), ("miss", "net_error", 2), ("miss", "out_long", 1),
    ]
    success = groups[0]["features"]["trunk_lean_deg"]
    assert success["distribution"] == {"q1": 12.0, "median": 14.0, "q3": 16.0}
    assert (success["count"], success["point_count"], success["distribution_hold_reason"]) == (5, 5, None)
    assert success["missing_by_reason"] == {"weak_views": 1}
    assert success["example_ball_event_id"] == 3
    miss = groups[1]["features"]["trunk_lean_deg"]
    assert miss["distribution"] is None and miss["distribution_hold_reason"] == "fewer_than_min_shots"
    assert miss["example_ball_event_id"] == 12
    assert groups[0]["features"]["knee_flexion_deg"]["example_ball_event_id"] is None


def test_shots_from_too_few_points_hold_the_distribution() -> None:
    rows = [_row(event, 10.0 + event, point=1 + event % 4) for event in range(1, 6)]
    rows[2]["pose_missing_reason"] = "scene_identity_unknown"
    [group] = shot_pose_groups(rows)
    summary = group["features"]["trunk_lean_deg"]
    assert (summary["count"], summary["point_count"]) == (5, 4)
    assert summary["distribution"] is None and summary["distribution_hold_reason"] == "fewer_than_min_points"
    # The median shot has no skeleton, so the nearest drawable shot is chosen, ties to the lower ID.
    assert summary["example_ball_event_id"] == 2


def test_coverage_counts_every_row() -> None:
    rows = [
        _row(1, 10.0),
        _row(2, None, outcome="held", outcome_held_reason="contact_not_certain"),
        _row(3, None, pose_missing_reason="hitter_unresolved", trunk_lean_missing_reason="hitter_unresolved"),
    ]
    coverage = shot_pose_coverage(rows)
    assert coverage["shots"] == 3
    assert coverage["by_outcome"] == {"held": 1, "success": 2}
    assert coverage["outcome_held_by_reason"] == {"contact_not_certain": 1}
    assert coverage["pose_missing_by_reason"] == {"hitter_unresolved": 1}
    assert coverage["features"]["trunk_lean_deg"] == {
        "with_value": 1, "missing_by_reason": {"hitter_unresolved": 1, "weak_views": 1},
    }
