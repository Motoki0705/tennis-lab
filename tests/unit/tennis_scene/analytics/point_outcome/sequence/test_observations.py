from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import BallTrajectory, GeometryEvent
from src.tennis_scene.analytics.identity.benchmark import IdentityBenchmark
from src.tennis_scene.analytics.ingest.annotation import AnnotatedEvent
from src.tennis_scene.analytics.point_outcome.contact_timing import ContactTiming
from src.tennis_scene.analytics.point_outcome.sequence.observations import (
    ClipObservation,
    CourtRoster,
    annotation_events,
    court_rosters,
    excluded_contact_windows,
    measured_service_court,
    opening_pair_end,
)
from src.tennis_scene.analytics.profiles import SOFT_TENNIS_STANDARD
from tests.support.tennis_scene.analytics_identity import make_identity_fixture
from tests.support.tennis_scene.analytics_ingest import digest, make_ingest_fixture


def test_sequence_roster_covers_a_serve_window_through_a_short_gap(tmp_path: Path) -> None:
    root = make_identity_fixture(make_ingest_fixture(tmp_path), court_gap=True)
    benchmark = IdentityBenchmark.load(root, digest(root / "manifest.json"))
    clip_id = "match_001/clip_012"
    scene, _ = benchmark.clips[clip_id].read_scene(benchmark.sidecars)
    valid: NDArray[np.bool_] = np.ones(36, dtype=np.bool_)
    ball: NDArray[np.float32] = np.zeros((36, 3), dtype=np.float32)
    serve = GeometryEvent("serve", 18, "shot", "serve_underhand", 1, -1, "certain")
    timing = ContactTiming("serve", 18, 17, 19, 1, None, "unmeasured", None, ())
    observation = ClipObservation(
        clip_id, 0, 1.2, BallTrajectory(ball, valid, scene.fps, valid), (serve,),
        court_rosters(clip_id, scene, benchmark.sidecars), timing={"serve": timing},
    )
    assert observation.contact_roster(serve) == CourtRoster(0, 36, (("p2", "p4"), ("p1", "p3")))


def test_annotation_adapter_uses_contact_observations_only() -> None:
    events = (
        AnnotatedEvent(
            "serve",
            20,
            "shot",
            "serve_underhand",
            "certain",
            1,
            -1,
            True,
            True,
            None,
            {},
        ),
        AnnotatedEvent("let", 40, "net", "service_let", "certain", 0, 0, True, True, None, {}),
        AnnotatedEvent(
            "bounce", 42, "bounce", "bounce", "certain", 2, 0, True, True, None, {}
        ),
        AnnotatedEvent(
            "excluded",
            44,
            "shot",
            None,
            None,
            None,
            None,
            False,
            False,
            "first service fault",
            {},
        ),
        AnnotatedEvent(
            "replay",
            60,
            "shot",
            "serve_overhead",
            "certain",
            0,
            -1,
            True,
            True,
            None,
            {},
        ),
        AnnotatedEvent(
            "excluded_bounce",
            70,
            "bounce",
            None,
            None,
            None,
            None,
            False,
            False,
            "uncertain landing",
            {},
        ),
        AnnotatedEvent(
            "landing", 75, "bounce", "bounce", "probable", 3, 0, True, True, None, {}
        ),
    )
    result = annotation_events(events)
    assert [
        (event.source_event_id, event.subtype, event.in_point) for event in result
    ] == [
        ("serve", "serve_underhand", True),
        ("let", "service_let", True),
        ("bounce", "bounce", False),
        ("replay", "serve_overhead", True),
        ("landing", "bounce", True),
    ]
    assert (result[0].court_side, result[-1].frame_uncertainty, result[-1].status) == (
        -1,
        3,
        "probable",
    )
    enriched = (
        replace(
            event,
            evidence={"score_after": [5, 0], "terminal_cause": "double_fault"},
            in_point=False,
            excluded_reason="annotator wrote a different point winner",
        )
        for event in events
    )
    assert annotation_events(enriched) == result
    assert all(event.excluded_reason is None for event in result)
    assert excluded_contact_windows(events, num_frames=80) == ((42, 60), (60, 75))


def test_excluded_contacts_without_two_anchors_extend_to_clip_edges() -> None:
    serve = AnnotatedEvent(
        "serve",
        30,
        "shot",
        "serve_underhand",
        "certain",
        1,
        -1,
        True,
        True,
        None,
        {},
    )
    excluded = AnnotatedEvent(
        "left",
        10,
        "bounce",
        None,
        None,
        None,
        None,
        False,
        False,
        "outside the point",
        {},
    )
    last = replace(excluded, source_event_id="right", frame=59)
    assert excluded_contact_windows((excluded, serve, last), num_frames=60) == (
        (0, 30),
        (30, 59),
    )


@pytest.mark.parametrize(
    ("x", "side", "expected"), [(-2.0, 1, "right"), (-2.0, -1, "left"), (0.0, 1, None)]
)
def test_service_court_rotates_the_server_view_and_requires_the_whole_window(
    x: float,
    side: int,
    expected: str | None,
) -> None:
    positions = np.array([(x, 11.0 * side, 1.5)] * 5)
    coverage: NDArray[np.bool_] = np.ones(5, dtype=np.bool_)
    track = BallTrajectory(positions, coverage.copy(), 30, coverage)
    serve = GeometryEvent("serve", 2, "shot", "serve_overhead", 1, side, "certain")
    assert measured_service_court(track, serve, SOFT_TENNIS_STANDARD) == expected
    coverage[3] = False
    assert measured_service_court(track, serve, SOFT_TENNIS_STANDARD) is None


def test_automatic_roster_follows_the_opening_pair_after_end_change() -> None:
    first = CourtRoster(0, 99, (("p1", "p2"), ("p3", "p4")))
    switched = replace(first, members=(("p3", "p4"), ("p1", "p2")))
    conflicted = replace(first, members=(("p1", "p4"), ("p2", "p3")))
    assert opening_pair_end(first, switched, 1) == -1
    assert opening_pair_end(first, conflicted, 1) is None
