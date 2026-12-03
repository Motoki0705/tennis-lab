from __future__ import annotations

from collections.abc import Sequence

import pytest

from src.tennis_scene.analytics.comparison import contact_alignment
from src.tennis_scene.analytics.comparison.contact_alignment import (
    Contact,
    align_contact_hypotheses,
)
from src.tennis_scene.analytics.events import EventStream, StreamEvent
from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.point_outcome.inputs import ObservationClip
from tests.support.tennis_scene.auto_scene import (
    FPS,
    FRAMES,
    LANDING,
    SERVE,
    ace_arrays,
)


def _observation() -> ObservationClip:
    return ObservationClip("video_000/clip_000", FRAMES, FPS, "a" * 64, ace_arrays())


def _support(monkeypatch: pytest.MonkeyPatch, allowed: set[Contact]) -> list[Contact]:
    queried: list[Contact] = []

    def replay(observed: ObservationClip, contacts: Sequence[Contact]) -> EventStream:
        assert list(contacts) == sorted(set(contacts))
        queried.extend(contacts)
        return EventStream(
            "rule",
            "fixture",
            "v1",
            observed.observation_sha256,
            observed.frames,
            ((0, observed.frames),),
            tuple(
                StreamEvent(
                    GeometryEvent(
                        f"rule:{frame}:{kind}", frame, kind, status="probable"
                    ),
                    (frame, kind) in allowed,
                    evidence={"frame": frame, "kind": kind},
                )
                for frame, kind in contacts
            ),
        )

    monkeypatch.setattr(contact_alignment, "replay_contacts", replay)
    return queried


def test_exact_support_has_priority_over_an_earlier_hypothesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _support(monkeypatch, {(12, "shot")})
    held, exact = align_contact_hypotheses(_observation(), [(12, "shot"), (10, "shot")])

    assert exact.selected_frame == 12
    assert exact.offset_frames == 0
    assert held.selected_frame is None
    assert held.hold_reason == "support_already_assigned"
    assert held.base == (10, "shot")


def test_ties_use_earlier_frames_and_a_collision_can_use_another_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _support(monkeypatch, {(9, "net"), (11, "net"), (14, "shot"), (17, "shot")})
    rows = align_contact_hypotheses(
        _observation(), [(15, "shot"), (10, "net"), (13, "shot")]
    )

    assert [row.selected_frame for row in rows] == [9, 14, 17]
    assert [row.offset_frames for row in rows] == [-1, 1, 2]


def test_search_includes_two_frames_and_clips_the_window_to_the_native_axis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = _support(monkeypatch, {(2, "bounce"), (FRAMES - 3, "shot"), (43, "net")})
    rows = align_contact_hypotheses(
        _observation(), [(FRAMES - 1, "shot"), (40, "net"), (0, "bounce")]
    )

    assert [row.selected_frame for row in rows] == [2, None, FRAMES - 3]
    assert rows[1].hold_reason == "no_observed_support"
    assert [frame for frame, kind in keys if kind == "net"] == [38, 39, 40, 41, 42]
    assert min(frame for frame, _ in keys) == 0
    assert max(frame for frame, _ in keys) == FRAMES - 1
    assert all(len(row.evidence_sha256) == 64 for row in rows)


def test_alignment_reads_real_motion_and_is_independent_of_scoring_labels() -> None:
    observed = _observation()
    contacts: list[Contact] = [
        (LANDING + 2, "bounce"),
        (SERVE + 1, "shot"),
        (65, "bounce"),
    ]
    rows = align_contact_hypotheses(observed, contacts)
    observed.arrays["projects"] = {"winner": "B", "score": [0, 1]}
    observed.arrays["ball_events"] = [
        {"frame": 65, "subtype": "bounce_out", "side": -1}
    ]

    assert [(row.kind, row.selected_frame) for row in rows] == [
        ("shot", SERVE + 1),
        ("bounce", LANDING),
        ("bounce", None),
    ]
    assert align_contact_hypotheses(observed, contacts) == rows


def test_duplicate_coarse_hypotheses_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique in-clip"):
        align_contact_hypotheses(_observation(), [(SERVE, "shot"), (SERVE, "shot")])
