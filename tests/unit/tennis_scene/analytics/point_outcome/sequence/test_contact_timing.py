from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.comparison.contact_alignment import AlignedContact
from src.tennis_scene.analytics.comparison.contact_edits import EditedContacts
from src.tennis_scene.analytics.events import StreamEvent
from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.ingest.annotation import AnnotatedClip, AnnotatedEvent
from src.tennis_scene.analytics.point_outcome import contact_timing
from src.tennis_scene.analytics.point_outcome.contact_timing import (
    CONTACT_TIME_ORDER_UNRESOLVED,
    ContactProposal,
    contact_timings,
)
from src.tennis_scene.analytics.point_outcome.evidence import FlightEvidence
from src.tennis_scene.analytics.point_outcome.flight_bounds import GAP_CONTACT_POSSIBLE
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip
from src.tennis_scene.analytics.point_outcome.rules import (
    DETAILED_ANNOTATIONS,
    predict_point,
)
from src.tennis_scene.analytics.point_outcome.sequence import perturbations
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    resolve_clip_timing,
)
from src.tennis_scene.analytics.point_outcome.sequence.opening import first_server_as_a
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import (
    project_sequence,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from src.tennis_scene.ball_events.rules import BallEvent
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from tests.unit.tennis_scene.analytics.point_outcome.sequence.test_baseline import (
    BOUNCE,
    LEGAL,
    OPENING,
    ORIGIN,
    _clip,
    _match,
)


def _bounce_track() -> BallTrajectory:
    frames = np.arange(60)
    return BallTrajectory(
        np.column_stack(
            (2.0 + frames * 0, -2.0 - frames * 0.1, 0.04 + 0.09 * abs(frames - 30))
        ),
        np.ones(60, dtype=np.bool_),
        30,
    )


def test_remeasure_uses_the_inclusive_window_and_covered_same_kind_motion() -> None:
    track = _bounce_track()
    bounce = GeometryEvent("bounce", 33, "bounce")
    [match] = contact_timings(track, (ContactProposal(bounce),), 3)
    assert match.measured_frame == 30
    assert match.hold_reason is None
    clip = ClipObservation("bounce", 0.0, 2.0, track, (bounce,))
    # The measured frame has a one-frame uncertainty and the flight check
    # protects one more frame on each side.
    assert resolve_clip_timing(clip).flight_contact_windows() == ((28, 32),)

    [too_far] = contact_timings(track, (ContactProposal(bounce),), 2)
    assert too_far.admissible == (31, 35)
    assert too_far.hold_reason == "contact_time_discontinuity_unobserved"

    shot = replace(bounce, kind="shot")
    [wrong_kind] = contact_timings(track, (ContactProposal(shot),), 3)
    assert wrong_kind.hold_reason == "contact_time_kind_mismatch"

    valid = track.valid.copy()
    valid[35] = False
    [gap] = contact_timings(replace(track, valid=valid), (ContactProposal(bounce),), 3)
    assert gap.admissible == (30, 36)
    assert gap.hold_reason == "contact_time_window_unmeasured"


def test_candidate_uses_retimed_contact_ids_at_its_start_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    second = replace(OPENING, source_event_id="second", frame=50)
    terminal = GeometryEvent("net", 64, "net", "net_fault", status="certain")
    clip = _clip(
        0, (OPENING, BOUNCE, second, terminal),
        {20: ORIGIN, 32: LEGAL, 50: ORIGIN, 64: (0.0, 0.0, 0.9)},
    )
    observed = [
        BallEvent("shot", 20, 1.0, 1.0, {}, ()),
        BallEvent("bounce", 32, 1.6, 1.0, {}, ()),
        BallEvent("shot", 51, 2.55, 1.0, {}, ()),
        BallEvent("net", 64, 3.2, 1.0, {}, ()),
    ]
    monkeypatch.setattr(contact_timing, "analyze_ball_events", lambda *_: (observed, {}))
    result = project_sequence(
        _match(clip), PlayerEvidence({}, {}, {}),
        terminal_mode="unconstrained", sequence_rules="bounded_single_point",
    )
    following = [
        row["evidence"] for row in result.options
        if row["start_frame"] == 51 and row["evidence"]["serves"]
    ]
    previous = [
        row["evidence"] for row in result.options
        if row["start_frame"] == 0 and row["stop_frame"] == 51
    ]
    assert following and previous
    for row in following:
        assert row["source_event_ids"] == ["second", "net"]
        timing, = [item for item in row["contact_timing"] if item["source_event_id"] == "second"]
        assert (timing["nominal_frame"], timing["measured_frame"]) == (50, 51)
    assert all(row["source_event_ids"] == ["serve", "first_bounce"] for row in previous)


def test_remeasure_cannot_share_a_discontinuity_between_proposals() -> None:
    proposals = tuple(
        ContactProposal(GeometryEvent(name, frame, "bounce"))
        for name, frame in (("first", 29), ("second", 33))
    )
    timings = contact_timings(_bounce_track(), proposals, 3)
    assert all(timing.measured_frame is None for timing in timings)
    assert {timing.hold_reason for timing in timings} == {
        "contact_time_shared_discontinuity"
    }


def test_distinct_neighbor_already_has_an_independent_contact_assignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def observed(*_args: object) -> tuple[list[BallEvent], np.ndarray]:
        return [
            BallEvent("bounce", 30, 1.0, 1.0, {}, ()),
            BallEvent("shot", 34, 34 / 30, 1.0, {}, ()),
        ], np.ones(60, dtype=np.bool_)

    monkeypatch.setattr(contact_timing, "analyze_ball_events", observed)
    bounce = ContactProposal(GeometryEvent("bounce", 30, "bounce"))
    shot = ContactProposal(GeometryEvent("shot", 33, "shot"))
    [unassigned] = contact_timings(_bounce_track(), (shot,), 3)
    assert unassigned.hold_reason == "contact_time_multiple_discontinuities"
    measured_bounce, measured_shot = contact_timings(_bounce_track(), (bounce, shot), 3)
    assert measured_bounce.measured_frame == 30
    assert measured_shot.measured_frame == 34
    assert measured_shot.measurement_method == "distinct_measured_contacts"


@pytest.mark.parametrize(
    ("nominal", "observed", "expected"),
    [
        # A half volley: the bounce and the shot lie in each other's window.
        ({"bounce": 30, "shot": 33}, [("bounce", 30), ("shot", 33)], (30, 33)),
        ({"bounce": 31, "shot": 32}, [("bounce", 29), ("shot", 34)], (29, 34)),
        # The annotated order contradicts the measured one.
        ({"bounce": 33, "shot": 30}, [("bounce", 30), ("shot", 33)], (None, None)),
        # A discontinuity that no proposal explains.
        ({"bounce": 30, "shot": 33}, [("bounce", 30), ("net", 32), ("shot", 33)], (None, None)),
        # Two candidates of one kind leave the other window ambiguous as well.
        ({"bounce": 30, "shot": 33}, [("bounce", 30), ("bounce", 32), ("shot", 33)], (None, None)),
    ],
)
def test_close_contacts_of_two_kinds_explain_each_other(
    nominal: dict[str, int],
    observed: list[tuple[str, int]],
    expected: tuple[int | None, int | None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [BallEvent(kind, frame, frame / 30, 1.0, {}, ()) for kind, frame in observed]
    monkeypatch.setattr(contact_timing, "analyze_ball_events", lambda *_: (events, {}))
    proposals = [
        ContactProposal(GeometryEvent(kind, frame, kind)) for kind, frame in nominal.items()
    ]
    for ordered in (proposals, proposals[::-1]):
        timings = {row.source_event_id: row for row in contact_timings(_bounce_track(), ordered, 3)}
        assert (timings["bounce"].measured_frame, timings["shot"].measured_frame) == expected
        assert {row.hold_reason for row in timings.values()} == {
            None if expected[0] else "contact_time_multiple_discontinuities"
        }


def test_a_contested_discontinuity_does_not_explain_its_neighbor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [BallEvent(kind, frame, frame / 30, 1.0, {}, ()) for kind, frame in (("net", 34), ("shot", 39))]
    monkeypatch.setattr(contact_timing, "analyze_ball_events", lambda *_: (events, {}))
    # Three shots compete for the only measured one, so it belongs to none of them.
    proposals = [
        ContactProposal(GeometryEvent(f"{kind}{frame}", frame, kind))
        for frame, kind in ((36, "net"), (37, "shot"), (38, "shot"), (39, "shot"))
    ]
    timings = contact_timings(_bounce_track(), proposals, 3)
    assert [row.measured_frame for row in timings] == [None] * 4


def test_measured_rebound_before_gap_requires_an_uninterrupted_ascent() -> None:
    track = _bounce_track()
    valid = track.valid.copy()
    valid[32:] = False
    positions = track.positions.copy()
    positions[31, 2] = 0.24  # 6.0 m/s upward over the first 30 FPS frame.
    track = replace(track, positions=positions, valid=valid)
    bounce = ContactProposal(GeometryEvent("bounce", 30, "bounce"))
    [isolated] = contact_timings(track, (bounce,), 3)
    assert isolated.measured_frame == 30
    assert isolated.measurement_method == "measured_bounce_before_gap"

    disrupter = ContactProposal(GeometryEvent("next-shot", 32, "shot"))
    [interrupted, _] = contact_timings(track, (bounce, disrupter), 3)
    assert interrupted.hold_reason == "contact_time_window_unmeasured"

    slow_positions = track.positions.copy()
    # At 3.6 m/s the rebound clears the old 2g bound over three frames,
    # but the fitted bound allows enough deceleration to end the ascent.
    slow_positions[31, 2] = 0.16
    [slow_rebound] = contact_timings(
        replace(track, positions=slow_positions), (bounce,), 3
    )
    assert slow_rebound.hold_reason == "contact_time_window_unmeasured"


@pytest.mark.parametrize(
    ("heights", "measured"),
    [((0.10, 0.18, 0.50), 30), ((0.10, 0.18, 0.40), None), ((0.10, 0.60, 0.55), None)],
    ids=["ground-between-the-first-frames", "slow-rebound", "falling-again"],
)
def test_the_ascent_before_a_gap_is_measured_over_every_covered_frame(
    heights: tuple[float, ...], measured: int | None
) -> None:
    # In the first two, the ball met the ground within the first step: it rises at 2.4 m/s.
    track = _bounce_track()
    valid = track.valid.copy()
    valid[33:] = False
    positions = track.positions.copy()
    positions[30:33, 2] = heights
    bounce = ContactProposal(GeometryEvent("bounce", 30, "bounce"))
    [timing] = contact_timings(replace(track, positions=positions, valid=valid), (bounce,), 3)
    assert timing.measured_frame == measured


def test_a_degraded_ball_keeps_the_end_of_the_shared_footage() -> None:
    track = _bounce_track()
    track = replace(track, positions=track.positions.astype(np.float32), shared_frames=57)
    edited, _ = perturbations.edit_ball(track, perturbations.Condition("B5", 0.1, 42), 0)
    assert not edited.valid.all() and edited.shared_frames == 57


def test_e4_keeps_rejected_proposals_without_using_original_time_or_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    track = _bounce_track()
    session = ObservationClip("video/clip", 60, 30, "1" * 64, {})
    original = AnnotatedEvent(
        "bounce", 33, "bounce", "bounce", "certain", 1, 0, True, True, None, {}
    )
    manifest = ClipManifest(
        Path("clip"), "match_001/clip_000", "match_001", "clip_000", 30, 60, 1, 1, (), (), ()
    )
    clip = AnnotatedClip(manifest, "train", 0, 2, (original,), track.valid, {})
    case = perturbations.Condition("E4", 1, 42)

    def reject_at_exact_time(
        observed: ObservationClip, edited: EditedContacts
    ) -> tuple[tuple[()], tuple[StreamEvent, ...]]:
        return (), tuple(
            StreamEvent(
                GeometryEvent("replayed", frame, kind),
                False,
                evidence={"flags": ["contact_kind_unsupported"]},
            )
            for frame, kind in edited.selection
        )

    monkeypatch.setattr(perturbations, "check_edited_contacts", reject_at_exact_time)
    results = []
    for label in (
        original,
        replace(
            original,
            evidence={"comparison_contact": {"original_frame": 9}, "winner_team": "B"},
        ),
    ):
        # Supply frame 32 as the aligned input so the edited time is 31 or 33.
        aligned = (AlignedContact(33, "bounce", 32, None, "2" * 64),)
        retained, audit, proposals = perturbations.edit_labels(
            clip, session, {(33, "bounce"): label}, aligned, case, 0
        )
        assert not retained.events
        [proposal] = proposals
        assert proposal.event.frame == audit["destinations"][0]["frame"]
        assert proposal.exact_supported is False
        assert proposal.exact_flags == ("contact_kind_unsupported",)
        results.append((proposals, contact_timings(track, proposals, 3)))
    assert results[0] == results[1]
    assert results[0][1][0].measured_frame == 30


def test_covered_nominal_flight_does_not_hide_missing_interval_endpoint() -> None:
    track = _bounce_track()
    measured = track.valid.copy()
    measured[18] = False
    track = replace(track, valid=measured, event_coverage=np.ones(60, dtype=bool))
    serve = GeometryEvent("serve", 20, "shot", "serve_overhead", 3, 1, "certain")
    bounce = GeometryEvent("bounce", 30, "bounce", frame_uncertainty=3)
    interval = FlightEvidence(
        track,
        (serve, bounce),
        SOFT_TENNIS_STANDARD,
        corroborate=False,
        interval_timing=True,
    )
    assert interval.link_hold(serve, bounce) == "tracking_gap"
    bounded_interval = FlightEvidence(
        track,
        (serve, bounce),
        SOFT_TENNIS_STANDARD,
        corroborate=False,
        flight_error_m=0.12,
        interval_timing=True,
    )
    assert bounded_interval.link_hold(serve, bounce) == GAP_CONTACT_POSSIBLE
    measured[18] = True
    assert (
        FlightEvidence(
            track,
            (serve, bounce),
            SOFT_TENNIS_STANDARD,
            corroborate=False,
            interval_timing=True,
        ).link_hold(serve, bounce)
        is None
    )


def test_flight_envelope_keeps_possible_contacts_outside_its_local_segment() -> None:
    positions = np.tile([0.0, -3.0, 2.0], (60, 1))
    measured: NDArray[np.bool_] = np.ones(60, dtype=bool)
    measured[[18, 43]] = False
    track = BallTrajectory(positions, measured, 60, np.ones(60, dtype=bool))
    bounce = GeometryEvent("bounce-proposal", 22, "bounce")
    clip = ClipObservation(
        "gap", 0.0, 1.0, track, (bounce,), excluded_contact_windows=((42, 45),)
    )
    resolved = resolve_clip_timing(clip)
    assert resolved.timing[bounce.source_event_id].measured_frame is None
    evidence = FlightEvidence(
        track,
        (),
        SOFT_TENNIS_STANDARD,
        corroborate=False,
        flight_error_m=0.12,
        excluded_contact_windows=resolved.flight_contact_windows(),
    )
    assert evidence.tracking_hold(18, 18) == GAP_CONTACT_POSSIBLE
    assert evidence.tracking_hold(43, 43) == GAP_CONTACT_POSSIBLE


def test_an_interior_frame_changes_the_service_call_even_when_endpoints_agree() -> None:
    bounce = replace(BOUNCE, frame_uncertainty=3)
    second = replace(BOUNCE, source_event_id="second", frame=44)
    clip = _clip(0, (OPENING, bounce, second), {20: ORIGIN, 29: LEGAL, 44: LEGAL})
    clean = predict_point(
        clip.track,
        clip.events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        bounded_contacts=True,
    )
    assert clean.serve_attempts[0].result == "in"
    positions = clip.track.positions.copy()
    positions[31, 1] = -20
    perturbed = predict_point(
        replace(clip.track, positions=positions),
        clip.events,
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        bounded_contacts=True,
    )
    assert perturbed.serve_attempts[0].result == "unknown"
    assert perturbed.serve_attempts[0].hold_reason == "uncertain_landing"


def test_probable_tape_contact_needs_one_measured_interaction_in_window() -> None:
    positions = np.zeros((40, 3))
    positions[:, 2] = 1.7
    positions[18:24, 1] = [0.60, 0.30, 0.04, -0.04, -0.12, -0.20]
    tape_z = SOFT_TENNIS_STANDARD.net_height_at_x(0.0)
    positions[20, 2] = tape_z
    contact = GeometryEvent("tape", 20, "net", "service_let", 2, status="probable")
    serve = replace(OPENING, frame=8)
    valid: NDArray[np.bool_] = np.ones(len(positions), dtype=np.bool_)
    trajectory = BallTrajectory(positions, valid, 30)
    evidence = FlightEvidence(
        trajectory,
        (serve, contact),
        SOFT_TENNIS_STANDARD,
        corroborate=False,
        interval_timing=True,
    )
    assert evidence._touches_tape(serve, contact)
    positions[21, 2] = tape_z
    assert not evidence._touches_tape(serve, contact)


def test_service_line_call_holds_without_a_measured_serve_or_bounce() -> None:
    frames = np.arange(60)
    trajectory = BallTrajectory(
        np.column_stack((12 - 0.46 * frames, 28 - frames, np.full(60, 0.25))),
        np.ones(60, dtype=np.bool_),
        30,
    )
    prediction = predict_point(
        trajectory,
        (OPENING, BOUNCE),
        mode=DETAILED_ANNOTATIONS,
        profile=SOFT_TENNIS_STANDARD,
        match_format="doubles",
        bounded_contacts=True,
    )
    assert prediction.serve_attempts[0].result == "unknown"
    assert prediction.serve_attempts[0].hold_reason == "service_contacts_uncorroborated"


def test_research_opening_holds_when_contact_intervals_can_change_the_order() -> None:
    serve = GeometryEvent(
        "serve", 25, "shot", "serve_overhead", court_side=1, status="certain"
    )
    bounce = GeometryEvent("bounce", 28, "bounce", status="certain")
    clip = _clip(0, (serve, bounce), {0: (2.0, 11.0, 2.0)})
    research, opening = first_server_as_a(
        _match(clip), sequence_rules="bounded_single_point"
    )
    assert opening is not None
    assert opening.end is None
    assert opening.hold_reason == CONTACT_TIME_ORDER_UNRESOLVED
    assert research.setup.initial[0].team_a_end is None


def test_research_opening_checks_the_proposal_at_its_remeasured_time() -> None:
    serve = replace(OPENING, frame=22)
    clip = _clip(0, (), {20: ORIGIN, 37: LEGAL})
    clip = replace(
        clip, contact_proposals=(ContactProposal(serve, exact_supported=False),)
    )
    research, opening = first_server_as_a(
        _match(clip), sequence_rules="bounded_single_point"
    )
    assert opening is not None
    assert opening.source_event_id == serve.source_event_id
    assert opening.end == 1
    assert research.setup.initial[0].team_a_end == 1
