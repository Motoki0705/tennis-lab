"""Shared automatic point inference: segmentation, stream replay and merging."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.tennis_scene.analytics.events import StreamEvent, stream_coverage
from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.point_outcome import auto_point
from src.tennis_scene.analytics.point_outcome.auto_point import (
    POINT_OPENING_GAP_S,
    AutoPointInference,
    BoundaryKind,
    PointSegment,
    infer_points,
    refined_rule_stream,
    replay_contacts,
    rule_contacts,
    rule_stream,
    segment_points,
)
from src.tennis_scene.analytics.point_outcome.auto_score import stops_on_point_hold
from src.tennis_scene.analytics.point_outcome.inputs import (
    ObservationClip,
    _decode_observations,
    detect_events,
    digest_json,
)
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, ServeAttempt
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.ball_events.rules import EventKind
from src.tennis_scene.camera_clock import CameraClock, ClockStatus
from src.tennis_scene.pipeline.storage.codec import encode_value
from tests.support.tennis_scene.auto_scene import (
    FPS,
    FRAMES,
    LANDING,
    SECOND_BOUNCE,
    SERVE,
    ace_arrays,
)

_GAP = int(POINT_OPENING_GAP_S * FPS)
_PROFILE = resolve_profile(dataset_id="meiji_4cam", sport_type="soft_tennis")


def _clip() -> ObservationClip:
    return ObservationClip("video_000/clip_000", FRAMES, FPS, "a" * 64, ace_arrays())


def test_direct_ball_support_counts_only_used_and_observed_views(tmp_path: Path) -> None:
    # Frame 1 has an estimated view and frame 2 has an observed position outside the image.
    arrays: dict[str, Any] = {}
    payload = encode_value(
        {
            "ball_3d": np.zeros((3, 3), dtype=np.float32),
            "ball_vis": np.array([[True, True, True], [True, True, False]]),
            "metadata": {
                "external_ball": {
                    "status_labels": ["observed", "estimated"],
                    "status_codes": [[0, 0, 0], [0, 1, 0]],
                },
            },
        },
        tmp_path,
        arrays,
    )
    observed = _decode_observations(
        tmp_path,
        {"artifacts": {"scene_assembly": {"sha256": "a" * 64, "path": "artifact.json"}}},
        {"payload": payload, "arrays": arrays},
        {"clip_id": "synthetic/clip", "frames": 3, "fps": FPS},
        ("ball_3d",),
        read_ball_support=True,
    )
    assert observed.ball_direct_support is not None
    assert observed.ball_direct_support.tolist() == [True, False, False]


@pytest.mark.parametrize(("status", "shared"), [("applied", 58), ("insufficient_data", 60), (None, None)])
def test_saved_camera_clock_marks_the_end_of_the_shared_footage(
    tmp_path: Path, status: ClockStatus | None, shared: int | None
) -> None:
    external: dict[str, Any] = {}
    if status is not None:
        delay = 1.5 / 60 if status == "applied" else 0.0
        timing = {
            "clip_id": "synthetic/clip", "camera_ids": ["a", "b"], "num_frames": 60, "fps": 60.0,
            "global_start_sec": 0.0,
            "cameras": [
                {"camera_id": name, "offset_sec": 0.0, "source_fps": 60.0,
                 "source_frame_start": 0, "source_frame_end": 59}
                for name in ("a", "b")
            ],
        }
        clock = CameraClock(("a", "b"), status, (0.0, delay), (0.0, 0.0), {})
        external["camera_clock"] = clock.for_clip(timing).document
    arrays: dict[str, Any] = {}
    payload = encode_value(
        {
            "ball_3d": np.zeros((60, 3), dtype=np.float32),
            "ball_3d_valid": np.ones(60, dtype=np.bool_),
            "ball_vis": np.ones((2, 60), dtype=np.bool_),
            "metadata": {"external_ball": external},
        },
        tmp_path,
        arrays,
    )
    observed = _decode_observations(
        tmp_path,
        {"artifacts": {"scene_assembly": {"sha256": "a" * 64, "path": "artifact.json"}}},
        {"payload": payload, "arrays": arrays},
        {"clip_id": "synthetic/clip", "frames": 60, "fps": 60.0},
        ("ball_3d", "ball_3d_valid"),
    )
    track = observed.trajectory(np.ones(60, dtype=np.bool_))
    assert track.shared_frames == shared
    assert track.last_shared_frame == (shared or 60) - 1


def test_segments_open_only_at_serves_after_a_pause_in_play() -> None:
    shots = [30, 60, 60 + _GAP, 60 + _GAP + 30, 60 + 3 * _GAP]
    openings = [(30, 1), (60 + _GAP, -1), (60 + _GAP + 30, -1), (60 + 3 * _GAP, 1)]
    segments = segment_points(600, shots, openings, FPS)
    # The serve exactly one gap after the last shot opens a segment. The
    # serve shortly after it does not, and a later serve opens the next one.
    assert segments == (
        PointSegment(0, 60 + _GAP, "clip_start", 30, 1),
        PointSegment(60 + _GAP, 60 + 3 * _GAP, "serve_after_gap", 60 + _GAP, -1),
        PointSegment(60 + 3 * _GAP, 600, "serve_after_gap", 60 + 3 * _GAP, 1),
    )
    early = segment_points(400, [30, 29 + _GAP], [(29 + _GAP, -1)], FPS)
    assert early == (PointSegment(0, 400, "clip_start"),)
    assert segment_points(400, [], [], FPS) == ()


@pytest.mark.parametrize(
    ("shots", "openings"),
    [([30], [(31, 1)]), ([400], [])],
)
def test_segments_require_serves_among_the_clip_shots(
    shots: list[int], openings: list[tuple[int, int]]
) -> None:
    with pytest.raises(ValueError, match="serve candidate"):
        segment_points(400, shots, openings, FPS)


def test_stored_rule_stream_replays_the_detector_output() -> None:
    clip = _clip()
    stream = rule_stream(clip)
    assert rule_contacts(stream, FPS) == detect_events(clip.hitter_scene()).events
    with pytest.raises(ValueError, match="V3 rule stream"):
        rule_contacts(replace(stream, producer="other-detector"), FPS)
    first = stream.events[0]
    for broken in (
        replace(first, evidence={"features": {}}),
        replace(first, confidence=None),
        replace(first, contact=replace(first.contact, source_event_id="hit")),
    ):
        with pytest.raises(ValueError, match="lacks its detector evidence"):
            rule_contacts(replace(stream, events=(broken, *stream.events[1:])), FPS)


def test_auto_point_can_hold_for_an_unconfirmed_interior_fit() -> None:
    clip = _clip()
    baseline = refined_rule_stream(clip, _PROFILE, match_format="singles")
    gaps = [{"source_event_id": "candidate:43", "start": 41, "stop": 46,
             "reason": "trajectory_residual_too_large"}]
    stream = replace(baseline, provenance={**baseline.provenance, "unconfirmed_refinement": gaps})
    trajectory = clip.trajectory(stream_coverage(stream))
    assert trajectory.valid[41:46].all()
    [before] = infer_points(clip.hitter_scene(), trajectory, baseline, profile=_PROFILE,
                            match_format="singles", boundaries="oracle_clip")
    [after] = infer_points(clip.hitter_scene(), trajectory, stream, profile=_PROFILE,
                           match_format="singles", boundaries="oracle_clip")
    assert before.outcome.winner_side == 1
    assert after.outcome.winner_side is None
    assert after.outcome.hold_reason == "trajectory_residual_too_large"
    assert not stops_on_point_hold(after.outcome.hold_reason)
    assert after.provenance["unconfirmed_refinement"] == gaps


def _infer_replayed(
    clip: ObservationClip,
    selection: list[tuple[int, EventKind]],
    boundaries: BoundaryKind = "oracle_clip",
) -> AutoPointInference:
    stream = replay_contacts(clip, selection)
    [inference] = infer_points(
        clip.hitter_scene(),
        clip.trajectory(stream_coverage(stream)),
        stream,
        profile=_PROFILE,
        match_format="singles",
        boundaries=boundaries,
    )
    return inference


def test_replay_does_not_restore_a_removed_serve_from_labels_or_score() -> None:
    clip = _clip()
    native = rule_stream(clip)
    assert replay_contacts(clip, None) == native
    kept = [
        (row.contact.frame, cast(EventKind, row.contact.kind))
        for row in native.events
        if row.contact.frame != SERVE
    ]
    inferred = _infer_replayed(clip, kept)
    assert inferred.outcome.winner_side is None
    assert not inferred.outcome.serve_attempts
    evaluated = replace(
        clip,
        arrays={
            **clip.arrays,
            "ball_events": [{"frame": SERVE, "subtype": "serve_overhead", "side": 1}],
            "projects": {"score": [1, 0], "winner": "A"},
        },
    )
    assert _infer_replayed(evaluated, kept) == inferred


def test_replay_remeasures_motion_at_shifted_frames_and_preserves_gaps() -> None:
    clip = _clip()
    target = SERVE + 1
    alternate = replay_contacts(clip, [(target, "shot")])
    [event] = alternate.events
    assert event.contact.source_event_id == f"rule:{target}:shot"
    assert event.contact.subtype is None and event.contact.court_side == 0
    assert event.statistical_eligible
    assert event.confidence is None
    assert event.evidence["features"]["ball_position_m"] == pytest.approx(
        clip.arrays["ball_3d"][target].tolist()
    )
    assert event.evidence["features"]["ball_position_m"] != clip.arrays["ball_3d"][SERVE].tolist()
    with pytest.raises(ValueError, match="selection disagrees"):
        rule_contacts(replace(alternate, events=()), FPS)

    clip.arrays["ball_3d_valid"][target] = False
    unsupported = replay_contacts(clip, [(target, "shot")]).events[0]
    assert unsupported.evidence == {"features": {}, "flags": ["motion_unobserved"]}
    assert not unsupported.statistical_eligible
    outcome = _infer_replayed(clip, [(target, "shot")]).outcome
    assert not outcome.serve_attempts and outcome.winner_side is None


@pytest.mark.parametrize("boundaries", ["oracle_clip", "observed"])
def test_replay_cannot_decide_with_an_airborne_bounce(boundaries: BoundaryKind) -> None:
    clip = _clip()
    airborne = 60
    ball = clip.arrays["ball_3d"]
    assert ball[airborne, 2] == pytest.approx(0.47, abs=0.01)
    assert ball[airborne - 1, 2] < ball[airborne, 2] < ball[airborne + 1, 2]
    first_landing: list[tuple[int, EventKind]] = [(SERVE, "shot"), (LANDING, "bounce")]
    baseline = _infer_replayed(clip, first_landing, boundaries).outcome
    assert baseline.winner_side is None and baseline.terminal_frame is None

    selected = [*first_landing, (airborne, "bounce")]
    rejected = _infer_replayed(clip, selected, boundaries)
    assert (rejected.outcome.winner_side, rejected.outcome.terminal_frame) == (None, None)
    assert rejected.outcome.terminal_cause == "unknown"
    assert rejected.outcome.hold_reason == "unknown_contact"
    [contact] = [event for event in rejected.events if event.frame == airborne]
    assert contact.status == "uncertain" and not contact.in_point
    [row] = [
        event for event in replay_contacts(clip, selected).events
        if event.contact.frame == airborne
    ]
    assert not row.statistical_eligible

    observed = _infer_replayed(
        clip, [*first_landing, (SECOND_BOUNCE, "bounce")], boundaries
    )
    assert observed.outcome.winner_side == 1
    assert observed.outcome.terminal_frame == SECOND_BOUNCE
    assert observed.outcome.terminal_cause == "unreturned"


@pytest.mark.parametrize(
    ("boundaries", "key", "segment"),
    [
        ("oracle_clip", "point", PointSegment(0, FRAMES, "oracle_clip")),
        ("observed", "segment:0", PointSegment(0, FRAMES, "clip_start", SERVE, 1)),
    ],
)
def test_both_boundary_sources_decide_the_observed_ace(
    boundaries: Any, key: str, segment: PointSegment
) -> None:
    clip = _clip()
    stream = rule_stream(clip)
    [inference] = infer_points(
        clip.hitter_scene(),
        clip.trajectory(stream_coverage(stream)),
        stream,
        profile=_PROFILE,
        match_format="singles",
        boundaries=boundaries,
    )
    outcome = inference.outcome
    assert (inference.point_key, inference.segment) == (key, segment)
    assert (outcome.terminal_cause, outcome.cause_detail) == ("unreturned", "serve_ace")
    assert (outcome.server_side, outcome.winner_side) == (1, 1)
    assert outcome.terminal_frame == SECOND_BOUNCE
    [attempt] = outcome.serve_attempts
    assert (attempt.serve_number, attempt.result) == (1, "in")
    provenance = inference.provenance
    assert provenance["boundaries"] == boundaries
    assert provenance["segment"] == segment.to_record()
    assert provenance["stream_input_sha256"] == stream.input_sha256
    assert inference.input_sha256 == digest_json(provenance)


def _contact(frame: int, x: float) -> StreamEvent:
    return StreamEvent(
        GeometryEvent(f"rule:{frame}:shot", frame, "shot", status="probable"),
        True,
        confidence=0.5,
        evidence={"features": {"ball_position_m": [x, 11.5, 2.4]}, "flags": []},
    )


@pytest.mark.parametrize(
    ("next_side", "next_x", "winner", "served", "merged"),
    [
        # A second serve after a fault and a dead-ball return.
        (1, -2.5, None, True, True),
        # The next point is served from the other service court.
        (1, 2.5, None, True, False),
        (-1, -2.5, None, True, False),
        # A decided point has ended whatever follows.
        (1, -2.5, -1, True, False),
        # A segment whose serve went undetected is not a point by itself.
        (1, 2.5, None, False, True),
    ],
    ids=["same-court", "other-court", "other-end", "decided", "no-serve"],
)
def test_observed_segments_continue_an_undecided_point_served_again_from_its_court(
    monkeypatch: pytest.MonkeyPatch,
    next_side: int,
    next_x: float,
    winner: Any,
    served: bool,
    merged: bool,
) -> None:
    segments = (
        PointSegment(0, 200, "clip_start", 30, 1),
        PointSegment(200, 400, "serve_after_gap", 200, next_side),
        PointSegment(400, 600, "serve_after_gap", 400, -1),
    )
    calls: list[tuple[PointSegment, str]] = []

    def infer(*args: Any) -> AutoPointInference:
        segment, key = args[3], args[4]
        calls.append((segment, key))
        attempt = ServeAttempt(1, 0, "fault", "long", "rule:30:shot", None)
        first = segment.end == 200
        outcome = PointOutcome(
            server_side=1 if served or not first else None,
            winner_side=winner if first else None,
            serve_attempts=(attempt,) if served or not first else (),
        )
        return AutoPointInference(key, segment, outcome, (), frozenset(), "b" * 64, {})

    monkeypatch.setattr(auto_point, "segment_points", lambda *_: segments)
    monkeypatch.setattr(auto_point, "serve_candidates", lambda *_: ())
    monkeypatch.setattr(auto_point, "_infer_segment", infer)
    stream = replace(
        rule_stream(_clip()),
        frames=600,
        coverage=((0, 600),),
        events=(_contact(30, -2.0), _contact(200, next_x), _contact(400, 2.0)),
    )
    result = infer_points(
        _clip().hitter_scene(),
        None,  # type: ignore[arg-type]
        stream,
        profile=_PROFILE,
        match_format="singles",
        boundaries="observed",
    )
    keys = [item.point_key for item in result]
    if merged:
        # Both segments are re-inferred as one point; the next point starts
        # from the other end and stays separate.
        whole = PointSegment(0, 400, "clip_start", 30, 1, merged_segments=2)
        assert [item.segment for item in result] == [whole, segments[2]]
        assert calls[1] == (whole, "segment:0")
        assert keys == ["segment:0", "segment:1"]
    else:
        assert [item.segment for item in result] == list(segments)
        assert keys == ["segment:0", "segment:1", "segment:2"]
