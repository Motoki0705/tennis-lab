
import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.multiview_tracking.schema import (
    PlayerSelection,
    SampleEvent,
    TrackEnd,
    TrackingConfig,
)
from src.tennis_scene.multiview_tracking.tracking import (
    prepare_reassignment,
    prepare_tracking,
    solve_tracking,
    track,
    track_with_diagnostics,
)
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import json_value
from tests.support.tennis_scene.multiview_tracking.tracking_fixtures import (
    Person,
    _fixed_stage_one,
    _projected_source_rows,
    candidates,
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
    for players in (3, True, (1, 2, 1), (0, 1)):
        with pytest.raises(ValueError, match="1 or 2 players"):
            TrackingConfig(players)


def test_each_side_of_a_drill_keeps_its_own_number_of_players():
    # Two people stay at y < 0 and two at y > 0. The drill has one player at one side.
    people = [Person(-1.5, -6), Person(2.0, -9), Person(-2.0, 5), Person(1.5, 8)]
    # The first person of each side leaves early and ranks second there.
    timeline = [people if frame < 12 else people[1::2] for frame in range(20)]

    def drill(players):
        result = track(candidates(timeline), fps=10, config=TrackingConfig(players))
        return result.selection

    assert drill(2).selected_track_ids == (0, 1, 2, 3)
    assert drill((1, 2)).selected_track_ids == (1, 2, 3)
    assert drill((2, 1)).selected_track_ids == (0, 1, 3)
    assert drill([1, 1]) == drill(1)
    selection = drill((1, 2))
    assert (selection.sides, selection.missing_per_side) == ((1, 2), (0, 0))
    # A missing player counts against the side that wants one.
    alone = track(
        candidates([[Person(0, 6)]] * 20), fps=10, config=TrackingConfig((1, 2))
    )
    assert alone.selection.missing_per_side == (1, 1)


def test_saved_selections_from_before_uneven_sides_stay_readable():
    selection = track(
        candidates([[Person(0, 6)]] * 20), fps=10, config=TrackingConfig((1, 2))
    ).selection
    saved = json_value(selection)
    assert restore_type(saved, PlayerSelection) == selection
    del saved["uneven_sides"]
    assert restore_type(saved, PlayerSelection).sides == (2, 2)
    for uneven in ([2, 2], [1, 1]):
        with pytest.raises(ValueError, match="Uneven sides"):
            restore_type({**saved, "uneven_sides": uneven}, PlayerSelection)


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
