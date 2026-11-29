import importlib.util
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.person_tracking.features import FeatureConfig
from src.tasks.person_tracking.sequence import CLIP_ENCODER
from src.tennis_scene.multiview_pose.schema import FramePoseCandidates, RowRejection
from src.tennis_scene.multiview_scene.inputs import assemble_players
from src.tennis_scene.multiview_tracking import slot_assignment, tracking
from src.tennis_scene.multiview_tracking.appearance import (
    Calibration,
    CameraAppearance,
    CandidateAppearance,
    PoolingConfig,
)
from src.tennis_scene.multiview_tracking.association import Association
from src.tennis_scene.multiview_tracking.reassignment import ReprojectionViews
from src.tennis_scene.multiview_tracking.schema import (
    SampleEvent,
    TrackEnd,
    TrackingConfig,
)
from src.tennis_scene.multiview_tracking.storage import publish_tracks, read_tracks
from src.tennis_scene.multiview_tracking.tracking import (
    prepare_reassignment,
    prepare_tracking,
    solve_tracking,
    track,
    track_with_diagnostics,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    CLIP_DIMENSION,
    PersonAppearanceFeaturesOutput,
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.utils.geometry.triangulation import PinholeCamera, PointRejection
from src.utils.io import json_value
from src.utils.paths import PROJECT_ROOT


@dataclass(frozen=True)
class Person:
    x: float
    y: float
    cameras: tuple[bool, ...] = (True, True, True)
    nose: bool = True
    ambiguous: bool = False
    build: float = 1.0


def candidates(timeline: list[list[Person]]) -> FramePoseCandidates:
    people = [p for frame in timeline for p in frame]
    count = len(people)
    views = len(people[0].cameras) if people else 3
    camera_ids = ("cam2", "cam5", "cam0", "cam7")[:views]
    offsets = np.cumsum([0, *(len(frame) for frame in timeline)], dtype=np.int64)
    positions: NDArray[np.float32] = np.zeros((count, 17, 3), np.float32)
    valid: NDArray[np.bool_] = np.zeros((count, 17), bool)
    support: NDArray[np.bool_] = np.asarray([p.cameras for p in people], bool).reshape(
        count, views
    )
    for i, p in enumerate(people):
        valid[i, [5, 6, 11, 12]] = True
        positions[i, [5, 6, 11, 12]] = [
            [p.x - 0.2 * p.build, p.y, 1.25 + 0.25 * p.build],
            [p.x + 0.2 * p.build, p.y, 1.25 + 0.25 * p.build],
            [p.x - 0.15 * p.build, p.y, 1.25 - 0.25 * p.build],
            [p.x + 0.15 * p.build, p.y, 1.25 - 0.25 * p.build],
        ]
        if p.nose:
            valid[i, 0] = True
            positions[i, 0] = [p.x, p.y + 0.08, 1.7]
    ambiguous: NDArray[np.bool_] = np.asarray([p.ambiguous for p in people], bool)
    inliers = valid[:, None] & support[..., None]
    return FramePoseCandidates(
        camera_ids,
        offsets,
        np.where(support, np.arange(count)[:, None], -1),
        positions,
        valid,
        np.where(valid, PointRejection.VALID, PointRejection.INSUFFICIENT_VIEWS).astype(
            np.uint8
        ),
        inliers,
        np.zeros(inliers.shape, np.float32),
        inliers,
        np.where(support.sum(axis=1) == 3, 2.9, 0.95).astype(np.float32),
        ambiguous,
        np.where(ambiguous, 0.01, 0).astype(np.float32),
        ambiguous,
        (offsets,) * views,
        tuple(
            np.where(
                rows, RowRejection.ASSIGNED, RowRejection.INSUFFICIENT_VIEWS
            ).astype(np.uint8)
            for rows in support.T
        ),
    )


def test_countermoving_people_keep_ids_across_windows():
    timeline = []
    for frame in range(30):
        first = Person(-1.05 + frame * 0.10, -3)
        second = Person(1.05 - frame * 0.10, -2.90)
        timeline.append([first, second] if frame % 2 == 0 else [second, first])
    result = track(candidates(timeline), fps=20, config=TrackingConfig(2))
    order = np.argsort(result.candidate_indices)
    expected = np.tile([0, 1, 1, 0], 15)
    np.testing.assert_array_equal(result.track_ids[order], expected)
    assert result.velocity_valid.all()
    speed = result.velocity_mps[order, 0]
    np.testing.assert_allclose(speed[expected == 0], 2.0, atol=1e-5)
    np.testing.assert_allclose(speed[expected == 1], -2.0, atol=1e-5)


def test_identical_assignments_expose_temporal_tie_and_original_ambiguity():
    first, second = Person(0, -3, ambiguous=True), Person(0, -3, ambiguous=True)
    result = track(
        candidates([[first, second], [first, second]]), fps=10, config=TrackingConfig(2)
    )
    np.testing.assert_array_equal(result.track_ids, [0, 1, 0, 1])
    np.testing.assert_array_equal(
        result.event, [SampleEvent.BORN] * 2 + [SampleEvent.OBSERVED] * 2
    )
    np.testing.assert_array_equal(result.id_ambiguous, [False, False, True, True])
    np.testing.assert_allclose(result.temporal_margin, [-1, -1, 0, 0])
    np.testing.assert_allclose(result.frame_gap, [0.01] * 4)
    assert result.frame_ambiguous.all()


def test_a_support_change_keeps_one_id_without_fabricating_views():
    timeline = [
        [
            Person(
                frame * 0.02, 12 + (0 if frame < 10 else 0.26), (True, True, frame < 10)
            )
        ]
        for frame in range(20)
    ]
    inputs = candidates(timeline)
    result = track(inputs, fps=60, config=TrackingConfig(1))
    np.testing.assert_array_equal(result.track_ids, [0] * len(timeline))
    np.testing.assert_array_equal(result.source_rows[9:11], [[9, 9, 9], [10, 10, -1]])
    np.testing.assert_array_equal(result.positions_m, inputs.positions_m)
    assert result.selection.selected_track_ids == (0,)


def test_only_bracketed_short_gap_has_predicted_joints_and_same_id():
    timeline = [
        [Person(-0.3 + frame * 0.05, -3, nose=frame != 6)]
        if frame in (0, 1, 2, 3, 6, 12)
        else []
        for frame in range(13)
    ]
    inputs = candidates(timeline)
    result = track(inputs, fps=10, config=TrackingConfig(1))
    np.testing.assert_array_equal(
        np.flatnonzero(np.diff(result.frame_offsets)), [0, 1, 2, 3, 4, 5, 6, 12]
    )
    np.testing.assert_array_equal(result.track_ids, [0] * 7 + [1])
    np.testing.assert_array_equal(
        result.event,
        [
            SampleEvent.BORN,
            *[SampleEvent.OBSERVED] * 3,
            SampleEvent.OCCLUDED,
            SampleEvent.OCCLUDED,
            SampleEvent.REAPPEARED,
            SampleEvent.BORN,
        ],
    )
    np.testing.assert_array_equal(result.end_frames, [7, 13])
    np.testing.assert_array_equal(
        result.end_reasons, [TrackEnd.DISAPPEARED, TrackEnd.CLIP_BOUNDARY]
    )
    np.testing.assert_array_equal(
        result.positions_m[result.observed], inputs.positions_m
    )
    assert (result.source_rows[4:6] == -1).all()
    assert not result.measured_joints[4:6].any()
    assert result.predicted_joints[4:6].sum() == 8
    assert not result.predicted_joints[4:6, 0].any()
    np.testing.assert_allclose(result.positions_m[4:6, 5, 0], [-0.3, -0.25], atol=1e-6)
    assert result.selection.decisions[0].court_frames == 5


def test_selection_combines_residence_and_motion_with_doubles_width():
    timeline = []
    for frame in range(20):
        people = [Person(0.2, -5), Person(0.0, 6)]
        if frame < 5:
            people.extend([Person(5.485, -16.885), Person(5.49, 12)])
        if frame in (3, 4, 7, 8):
            people.append(Person(4.9, 15))
        people.append(Person(-4.7 + 0.06 * frame, 9))
        timeline.append(people)
    inputs = candidates(timeline)
    doubles = track(inputs, fps=10, config=TrackingConfig(players_per_side=2))
    singles = track(inputs, fps=10, config=TrackingConfig(players_per_side=1))
    # At equal residence, the moving trajectory outranks the stationary one.
    assert singles.selection.selected_track_ids == (0, 4)
    assert doubles.selection.selected_track_ids == (0, 1, 2, 4)
    assert doubles.selection.missing_per_side == (0, 0)
    evidence = doubles.selection.decisions
    assert evidence[2].court_frames == evidence[2].alley_frames == 5
    assert evidence[3].court_frames == 0
    assert (
        evidence[5].court_frames == 4 and evidence[5].reason == "insufficient_residence"
    )
    assert (
        (doubles.track_ids == 5) & (doubles.event == SampleEvent.OCCLUDED)
    ).sum() == 2


def test_empty_clip_reports_shortfall_and_invalid_mode_fails():
    result = track(candidates([[], [], []]), fps=29.97, config=TrackingConfig(2))
    np.testing.assert_array_equal(result.frame_offsets, [0, 0, 0, 0])
    assert result.selection.missing_per_side == (2, 2)
    with pytest.raises(ValueError, match="tracking settings"):
        TrackingConfig(3)


def test_player_residence_combines_fragments_and_marks_the_long_gap():
    original = Person(1.0, 7.0)
    candidate = Person(1.1, 7.0, ambiguous=True)
    timeline = [
        [original] if frame < 5 else [candidate, candidate] if 12 <= frame < 17 else []
        for frame in range(32)
    ]
    inputs = candidates(timeline)
    window_only = track(
        inputs, fps=10, config=TrackingConfig(1, fragment_integration=None)
    )
    assert window_only.selection.selected_track_ids == ()
    result, diagnostics = track_with_diagnostics(
        inputs, fps=10, config=TrackingConfig(1)
    )
    assert diagnostics is not None
    (slot,) = diagnostics.slots
    (join,) = slot.joins
    assert (join.last_observed_frame, join.first_observed_frame, join.gap_frames) == (
        4,
        12,
        7,
    )
    assert (
        join.long_gap and join.ambiguous and join.objective_margin == pytest.approx(0)
    )
    assert join.confidence > 0
    player = result.track_ids == slot.track_id
    assert result.selection.selected_track_ids == (slot.track_id,)
    assert result.selection.decisions[slot.track_id].court_frames == 10
    occluded = player & ~result.observed
    assert occluded.sum() == 7
    assert result.predicted_joints[occluded].sum() == 7 * 5
    assert not result.measured_joints[occluded].any()
    assert (result.source_rows[occluded] == -1).all()
    assert result.id_ambiguous[occluded].all()
    np.testing.assert_allclose(
        result.torso_m[occluded, 0], 1 + 0.1 * np.arange(1, 8) / 8, atol=1e-6
    )
    observed = result.candidate_indices[result.observed]
    np.testing.assert_array_equal(
        result.positions_m[result.observed], inputs.positions_m[observed]
    )
    # The other fragment overlaps the joined interval and keeps its own ID.
    assert len(result.end_frames) == 2
    assert result.observed.sum() == 15


@pytest.mark.parametrize(
    "include_partner", [True, False], ids=["two-players", "one-player"]
)
def test_compatible_fragments_share_one_doubles_slot(include_partner: bool) -> None:
    first = Person(-3.0, -7.0)
    partner = Person(3.0, -7.0)
    opposite = [Person(-2.0, 7.0), Person(2.0, 7.0)]
    timeline = []
    for frame in range(40):
        people = list(opposite)
        if frame < 12 or 20 <= frame < 32:
            people.append(first)
        if include_partner and (frame < 7 or 20 <= frame < 27):
            people.append(partner)
        timeline.append(people)
    inputs = candidates(timeline)
    before = track(inputs, fps=10, config=TrackingConfig(2, fragment_integration=None))
    assert [
        decision.court_frames
        for decision in before.selection.decisions
        if decision.side == -1 and decision.reason == "selected"
    ] == [12, 12]

    result, integration = track_with_diagnostics(
        inputs, fps=10, config=TrackingConfig(2)
    )
    assert integration is not None and integration.reassignment is not None
    sections = integration.reassignment["sections"]
    roster = [(first, 24), (partner, 14)] if include_partner else [(first, 24)]
    assert result.selection.minimum_residence_frames == 10
    assert result.selection.missing_per_side == (2 - len(roster), 0)
    slots = {slot.track_id: slot for slot in integration.slots if slot.side == -1}
    assert len(slots) == len(roster)
    for person, residence in roster:
        rows = result.observed & np.isclose(result.torso_m[:, 0], person.x)
        person_ids = np.unique(result.track_ids[rows])
        assert len(person_ids) == 1
        track_id = int(person_ids[0])
        assert track_id in result.selection.selected_track_ids
        assert result.selection.decisions[track_id].court_frames == residence
        slot = slots[track_id]
        assert len({sections[i]["original_tracklet"] for i in slot.fragments}) == 2
        external = [
            join
            for join in slot.joins
            if sections[join.before_fragment]["original_tracklet"]
            != sections[join.after_fragment]["original_tracklet"]
        ]
        assert len(external) == 1

    measured_players = (
        result.observed
        & (result.torso_m[:, 1] < 0)
        & np.isin(result.track_ids, result.selection.selected_track_ids)
    )
    frames: NDArray[np.int64] = np.repeat(
        np.arange(len(timeline), dtype=np.int64), np.diff(result.frame_offsets)
    )
    assert np.bincount(frames[measured_players]).max() == len(roster)


@pytest.mark.parametrize("other", [Person(0.0, 0.2, build=1.8), Person(0.0, -0.2)])
def test_fragments_require_compatible_body_size_and_court_side(other: Person):
    timeline = [
        [Person(0.0, 0.2)] if frame < 6 else [other] if 13 <= frame < 19 else []
        for frame in range(32)
    ]
    result, diagnostics = track_with_diagnostics(
        candidates(timeline), fps=10, config=TrackingConfig(1)
    )
    assert diagnostics is not None
    assert all(not slot.joins for slot in diagnostics.slots)
    assert result.selection.selected_track_ids == ()
    assert result.observed.all()
    assert len(result.end_frames) == 2


def _projected_source_rows(
    inputs: FramePoseCandidates,
    cameras: tuple[PinholeCamera, ...] | None = None,
) -> ReprojectionViews:
    intrinsic = np.array([[1000.0, 0.0, 600.0], [0.0, 1000.0, 400.0], [0.0, 0.0, 1.0]])
    if cameras is None:
        cameras = tuple(
            PinholeCamera(cid, intrinsic, np.eye(3), np.array([0.0, 0.0, 10.0]))
            for cid in inputs.camera_ids
        )
    boxes = []
    poses = []
    for cam in cameras:
        uv, _ = cam.project(inputs.positions_m)
        poses.append(
            np.concatenate((uv, inputs.joint_valid[..., None]), axis=-1).astype(
                np.float32
            )
        )
        xy = uv[:, [5, 6, 11, 12]].mean(axis=1)
        boxes.append(
            np.concatenate((xy - [29, 50], xy + [29, 50]), axis=-1).astype(np.float32)
        )
    return ReprojectionViews(cameras, tuple(boxes), tuple(poses), "4" * 64)


def _fixed_stage_one(monkeypatch: pytest.MonkeyPatch, ids: list[int]) -> None:
    # Freeze the deliberately fragmented geometry result while retaining the
    # ordinary Stage-2 and public artifact code.
    predecessors: NDArray[np.int64] = np.full(len(ids), -1, dtype=np.int64)
    last: dict[int, int] = {}
    for i, identity in enumerate(ids):
        predecessors[i] = last.get(identity, -1)
        last[identity] = i
    margins: NDArray[np.float64] = np.where(predecessors < 0, -1.0, 0.25)
    assoc = Association(predecessors, margins, 4, 2)
    monkeypatch.setattr(tracking, "associate", lambda *_: assoc)


def test_reassigned_tail_keeps_raw_rows_and_frozen_core(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = []
    identity = []
    for frame in range(20):
        people = []
        if frame <= 10:
            people.append(Person(0, -6))
            identity.append(0)
        if 10 <= frame <= 17 and frame != 12:
            people.append(Person(0.03, -6))
            identity.append(1)
        timeline.append(people)
    inputs = candidates(timeline)
    _fixed_stage_one(monkeypatch, identity)
    stage = prepare_tracking(inputs, fps=10, config=TrackingConfig(1))
    assert stage.graphs[0].cores == (0,)
    views = _projected_source_rows(inputs)
    baseline, _ = track_with_diagnostics(
        inputs, fps=10, config=stage.config, reassign_overlaps=False
    )
    plan = prepare_reassignment(stage, views)
    (hypothesis,) = plan.hypotheses
    assert (hypothesis.status, hypothesis.frame) == ("duplicate", 10)
    assert plan.rows[1].tolist() == [11]
    assert plan.rows[2].tolist() == list(range(12, 18))
    assert plan.graph.exclusive_groups == ((0, 1),)

    # Seven tail observations originally receive one nonlinear dwell reward.
    # Transforming the entire tail into its two sections must preserve its gain.
    assert len(plan.graph.rewards) == 3
    assert plan.graph.rewards[1] == pytest.approx(stage.graphs[0].rewards[1] / 7)
    assert plan.graph.rewards[1] + plan.graph.rewards[2] == pytest.approx(
        stage.graphs[0].rewards[1]
    )
    continuation = next(edge for edge in plan.graph.links if edge.split_continuation)
    assert (continuation.before, continuation.after, continuation.cost) == (1, 2, 0)
    assert plan.max_split_objective_difference == pytest.approx(0)

    result, diagnostics = track_with_diagnostics(
        inputs, fps=10, config=stage.config, views=views
    )
    assert diagnostics is not None and diagnostics.reassignment is not None
    assert baseline.selection.decisions[0].observed_frames == 11
    assert result.selection.selected_track_ids == (0,)
    selected = result.track_ids == 0
    assert result.candidate_indices[selected & result.observed].tolist() == [
        *range(11),
        *range(12, 18),
    ]
    assert result.candidate_indices[selected & ~result.observed].tolist() == [-1]
    assert result.predicted_joints[selected & ~result.observed].sum() == 5
    assert not result.measured_joints[selected & ~result.observed].any()
    original = result.candidate_indices[result.observed]
    np.testing.assert_array_equal(np.sort(original), np.arange(18))
    np.testing.assert_array_equal(
        result.source_rows[result.observed], inputs.source_rows[original]
    )
    np.testing.assert_array_equal(
        result.positions_m[result.observed], inputs.positions_m[original]
    )

    missing = CandidateAppearance(
        tuple(
            CameraAppearance(
                None,
                np.zeros(18, np.float64),
                {"status": "artifact_absent", "camera": camera},
            )
            for camera in inputs.camera_ids
        )
    )
    matching, with_appearance = solve_tracking(
        stage,
        reassignment=plan,
        appearance=missing,
        calibration=Calibration((4.0, -2.0), (2.0, -1.0), 0.2),
        pooling=PoolingConfig(),
    )
    assert with_appearance is not None and with_appearance.reassignment is not None
    assert (
        with_appearance.reassignment["graph_sha256"]
        == diagnostics.reassignment["graph_sha256"]
    )
    data = with_appearance.appearance
    assert data is not None
    assert data["links"][0]["applied"] == 0
    assert data["links"][0]["missing_prototype"] == 1
    assert sum(view["artifact_absent"] for view in data["views"]) == 54
    np.testing.assert_array_equal(matching.track_ids, result.track_ids)
    np.testing.assert_array_equal(matching.candidate_indices, result.candidate_indices)

    rows: NDArray[np.int64] = np.arange(18, dtype=np.int64)
    vectors: NDArray[np.float32] = np.zeros((18, CLIP_DIMENSION), np.float32)
    vectors[:, 0] = 1
    valid: NDArray[np.bool_] = np.ones(18, bool)
    full = CandidateAppearance(
        tuple(
            CameraAppearance(
                PersonAppearanceFeaturesOutput(
                    camera,
                    offsets,
                    rows,
                    vectors,
                    valid,
                    CLIP_ENCODER,
                    "6" * 64,
                    "7" * 64,
                    np.zeros((20, 32), np.uint8),
                ),
                np.ones(18, np.float64),
                {"source": camera, "artifact": "8" * 64},
            )
            for camera, offsets in zip(
                inputs.camera_ids, inputs.detection_offsets, strict=True
            )
        )
    )
    _, scored = solve_tracking(
        stage,
        reassignment=plan,
        appearance=full,
        calibration=Calibration((4.0, -2.0), (2.0, -1.0), 0.2),
        pooling=PoolingConfig(),
    )
    assert scored is not None and scored.reassignment is not None
    assert (
        scored.reassignment["graph_sha256"] == diagnostics.reassignment["graph_sha256"]
    )
    assert scored.slots[0].joins[0].appearance_cost < 0

    source = ClipSource(
        "video_000/clip_000",
        tuple(
            SourceVideo(c, tmp_path / f"{c}.mp4", "2" * 64, 20, 10.0, 1200, 800)
            for c in inputs.camera_ids
        ),
    )
    candidate_ref = ArtifactRef(
        "3" * 64, "4" * 64, "components/raw.json", "frame_pose_candidates", "5" * 64, 1
    )
    first = publish_tracks(
        tmp_path / "T2", source, candidate_ref, stage.config, result, diagnostics
    )
    second = publish_tracks(
        tmp_path / "T3", source, candidate_ref, stage.config, matching, with_appearance
    )
    assert first.artifact_id != second.artifact_id
    restored = read_tracks(tmp_path / "T3", expected_artifact_id=second.artifact_id)
    np.testing.assert_array_equal(restored.candidate_indices, result.candidate_indices)
    np.testing.assert_array_equal(restored.measured_joints, result.measured_joints)
    np.testing.assert_array_equal(restored.predicted_joints, result.predicted_joints)


@pytest.mark.parametrize("offset,is_conflict", [(0.03, True), (0.39, False)])
def test_core_conflict_is_distinct_from_two_close_people(
    offset: float,
    is_conflict: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = candidates([[Person(0, -4), Person(offset, -4)] for _ in range(10)])
    _fixed_stage_one(monkeypatch, [0, 1] * 10)
    stage = prepare_tracking(inputs, fps=10, config=TrackingConfig(2))
    plan = prepare_reassignment(stage, _projected_source_rows(inputs))
    assert len(plan.pieces) == 2
    assert plan.graph.cores == (0, 1)
    result, diagnostics = solve_tracking(stage, reassignment=plan)
    assert diagnostics is not None
    if is_conflict:
        assert diagnostics.solver[0].status == "anchor_conflict"
        assert diagnostics.solver[0].anchor_conflicts == ((0, 1),)
        assert result.selection.selected_track_ids == ()
    else:
        assert {hyp.reason for hyp in plan.hypotheses} == {
            "different_support_in_shared_view"
        }
        assert diagnostics.solver[0].status == "optimal"
        assert result.selection.selected_track_ids == (0, 1)
    assert result.observed.all()
    assert len(result.candidate_indices) == 20


def test_close_people_with_disjoint_support_keep_both_fixed_cores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = Person(0, -4, (True, True, False, False))
    second = Person(0.40, -4, (False, False, True, True))
    inputs = candidates([[first, second]] * 3)
    _fixed_stage_one(monkeypatch, [0, 1] * 3)
    stage = prepare_tracking(inputs, fps=10, config=TrackingConfig(2))
    intrinsic = np.array([[1000.0, 0.0, 600.0], [0.0, 1000.0, 400.0], [0.0, 0.0, 1.0]])
    rotations = np.array(
        [
            [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
            [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
            [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
            [[-1, 0, 0], [0, 0, -1], [0, -1, 0]],
        ],
        dtype=float,
    )
    centre = np.array([0.2, -4.0, 1.25])
    cameras = tuple(
        PinholeCamera(
            name, intrinsic, rotation, np.array([0, 0, 16]) - rotation @ centre
        )
        for name, rotation in zip(inputs.camera_ids, rotations, strict=True)
    )
    evidence = _projected_source_rows(inputs, cameras)
    measured_errors = []
    for view, (support, other) in enumerate(((0, 1), (0, 1), (1, 0), (1, 0))):
        valid = inputs.joint_valid[other]
        uv, _ = cameras[view].project(inputs.positions_m[other, valid])
        errors = np.linalg.norm(uv - evidence.poses[view][support, valid, :2], axis=1)
        box = evidence.boxes[view][support]
        measured_errors.append(float(np.median(errors) / (box[3] - box[1])))
    assert max(measured_errors[::2]) < 0.10 < min(measured_errors[1::2])

    plan = prepare_reassignment(stage, evidence)
    assert plan.graph.cores == (0, 1)
    assert not plan.graph.exclusive_groups
    assert [(item.status, item.reason) for item in plan.hypotheses] == [
        ("uncertain", "reprojection_disagreement")
    ] * 3
    tracks, diagnostics = solve_tracking(stage, reassignment=plan)
    assert diagnostics is not None
    assert diagnostics.solver[0].status == "optimal"
    assert tracks.selection.selected_track_ids == (0, 1)


@pytest.mark.parametrize(
    ("timeout_call", "primary_status"),
    [(1, "time_limit_feasible"), (2, "optimal")],
    ids=["primary-timeout", "edge-exclusion-timeout"],
)
def test_unproven_join_ambiguity_survives_readback_scoring_and_scene(
    timeout_call: int,
    primary_status: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = []
    identities = []
    for frame in range(32):
        row = []
        if frame < 5 or 12 <= frame < 17:
            row.append(Person(1, -3))
            identities.append(0 if frame < 5 else 2)
        timeline.append([*row, Person(0, 3)])
        identities.append(1)
    inputs = candidates(timeline)
    _fixed_stage_one(monkeypatch, identities)
    settings = TrackingConfig(1)
    views = _projected_source_rows(inputs)
    original = slot_assignment.milp
    calls = 0

    def limited(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        assert result.success
        if calls == timeout_call:
            result.status = 1
            result.success = False
        return result

    monkeypatch.setattr(slot_assignment, "milp", limited)
    tracks, diagnostics = track_with_diagnostics(
        inputs, fps=10, config=settings, views=views
    )
    assert diagnostics is not None
    source = ClipSource(
        "video_000/clip_000",
        tuple(
            SourceVideo(cam, tmp_path / f"{cam}.mp4", "2" * 64, 32, 10.0, 1200, 800)
            for cam in inputs.camera_ids
        ),
    )
    upstream = ArtifactRef(
        "3" * 64, "4" * 64, "components/raw.json", "frame_pose_candidates", "5" * 64, 1
    )
    ref = publish_tracks(tmp_path, source, upstream, settings, tracks, diagnostics)
    restored = read_tracks(tmp_path, expected_artifact_id=ref.artifact_id)
    provenance = ClipStore(tmp_path, json_value(source)).descriptor(ref)["provenance"]
    solver = provenance["slot_solver"][0]
    assert solver["status"] == primary_status
    assert solver["margin_calls"] == timeout_call - 1
    assert solver["unresolved_margins"] == 1
    slot = provenance["fragment_integration"]["slots"][0]
    (join,) = slot["joins"]
    assert join["objective_margin"] is None and join["ambiguous"]
    assert not join["split_continuation"]
    assert (join["last_observed_frame"], join["first_observed_frame"]) == (4, 12)

    track_id = slot["track_id"]
    frames: NDArray[np.int64] = np.repeat(np.arange(32), np.diff(restored.frame_offsets))
    joined = (restored.track_ids == track_id) & (frames >= 5) & (frames <= 12)
    assert joined.sum() == 8 and restored.observed[joined].sum() == 1
    assert (restored.temporal_margin[joined] == -1).all()
    assert restored.id_ambiguous[joined].all()
    assert not restored.id_ambiguous[
        (restored.track_ids == track_id) & (frames == 0)
    ].any()

    run = PROJECT_ROOT / "knowledge/runs/run-i2749-multiview-tracking-ablation"
    spec = importlib.util.spec_from_file_location("benchmark", run / "benchmark.py")
    assert spec is not None and spec.loader is not None
    benchmark = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "benchmark", benchmark)
    spec.loader.exec_module(benchmark)
    evaluate = runpy.run_path(str(run / "evaluate.py"))
    trial = evaluate["TrialFrame"]
    selected = ("A", "B")
    metrics = evaluate["score"](
        selected,
        [
            trial(
                frame,
                selected,
                dict(
                    zip(
                        range(*inputs.frame_offsets[frame : frame + 2]),
                        selected,
                        strict=True,
                    )
                ),
                {},
                frozenset(selected),
            )
            for frame in (4, 12)
        ],
        restored,
    )
    assert metrics["precision_coverage"]["all"]["count"] == 4
    assert metrics["precision_coverage"]["unambiguous"]["count"] == 3

    rows: NDArray[np.int64] = np.arange(len(identities), dtype=np.int64)
    scene = assemble_players(
        source,
        restored,
        inputs,
        tuple(
            PersonDetectionOutput(
                cam, offsets, boxes, np.ones(len(rows), np.float32), rows
            )
            for cam, offsets, boxes in zip(
                inputs.camera_ids, inputs.detection_offsets, views.boxes, strict=True
            )
        ),
        tuple(
            PersonPoseFeaturesOutput(cam, offsets, rows, poses, "a" * 64, "b" * 64)
            for cam, offsets, poses in zip(
                inputs.camera_ids, inputs.detection_offsets, views.poses, strict=True
            )
        ),
        players_per_side=1,
        threshold=0.25,
        crops=FeatureConfig(),
    )
    side = restored.selection.selected_track_ids.index(track_id)
    np.testing.assert_array_equal(
        np.flatnonzero(scene.id_ambiguous[side]), np.arange(5, 13)
    )
