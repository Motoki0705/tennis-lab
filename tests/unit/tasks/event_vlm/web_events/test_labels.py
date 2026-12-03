"""V4 semantics, high-density alignment and clip-local PTS validation."""

from fractions import Fraction
from types import SimpleNamespace
from typing import cast

import pytest

from src.tasks.event_vlm.web_events.inventory import InputClip
from src.tasks.event_vlm.web_events.labels import (
    ObservedEvent,
    Review,
    Unlabelable,
    compare_reviews,
    read_labels,
    to_labels,
    validate_review,
)


def event(frame: int, kind: str, subtype: str) -> ObservedEvent:
    return ObservedEvent(
        frame=frame,
        kind=kind,
        subtype=subtype,
        status="certain",
        frame_uncertainty=1,
        confidence="high",
        ambiguous=False,
        player_hint=None,
        evidence="Visible contact and outgoing trajectory",
        frame_window_checked=[frame - 1, frame + 1],
    )


def review(*events: ObservedEvent) -> Review:
    return Review(
        clip_id="clip-a",
        events=list(events),
        excluded_events=[],
        unlabelable=[],
        notes="",
    )


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ([event(9, "shot", "unknown")], "invalid V4"),
        ([event(9, "net", "volley_center")], "invalid V4"),
        ([event(9, "bounce", "bounce")] * 2, "duplicate adopted"),
        ([event(12, "bounce", "bounce")], "inside the clip"),
    ],
)
def test_rejects_invalid_v4_contacts(events: list[ObservedEvent], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_review(review(*events), "clip-a", 12)


def test_unlabelable_coverage_can_abut_but_cannot_cover_an_adopted_event() -> None:
    annotated = review(event(7, "unknown", "unknown"))
    annotated.unlabelable = [Unlabelable(start=1, end=6, reason="Camera cut")]
    validate_review(annotated, "clip-a", 12)
    annotated.unlabelable[0].end = 7
    with pytest.raises(ValueError, match="conflicting adoption or coverage"):
        validate_review(annotated, "clip-a", 12)


def test_aligns_close_bounce_and_shot_without_hiding_other_differences() -> None:
    primary = review(
        event(9, "bounce", "bounce"),
        event(11, "shot", "groundstroke_forehand"),
        event(18, "net", "net_in"),
    )
    audit = review(
        event(8, "bounce", "bounce"),
        event(10, "shot", "groundstroke_backhand"),
        event(28, "shot", "smash"),
    )
    alignment = compare_reviews(primary, audit, [Fraction(i, 40) for i in range(31)])
    assert alignment.matched == [
        {
            "primary_frame": 9,
            "audit_frame": 8,
            "delta_seconds": -0.025,
            "differences": ["frame"],
        },
        {
            "primary_frame": 11,
            "audit_frame": 10,
            "delta_seconds": -0.025,
            "differences": ["frame", "subtype"],
        },
    ]
    assert alignment.primary_only == [18]
    assert alignment.audit_only == [28]
    assert alignment.needs_adjudication


def test_uses_source_pts_on_vfr_clip_and_rejects_tampering() -> None:
    clip = cast(
        InputClip,
        SimpleNamespace(
            clip_id="clip-a",
            time_base=Fraction(1, 1000),
            youtube_id="video-origin",
            ball_sha256="a" * 64,
            store_record=SimpleNamespace(split="test"),
            manifest=SimpleNamespace(
                nominal_fps="25",
                time_base="1/1000",
                frames=[
                    SimpleNamespace(
                        clip_pts=pts, source_frame_index=144 + i, source_pts=4000 + pts
                    )
                    for i, pts in enumerate([0, 32, 91, 119])
                ],
            ),
        ),
    )
    result = to_labels(
        clip, review(event(2, "shot", "smash")), model="fixture", adjudicated=True
    )
    row = result.events[0]
    assert (
        row.frame,
        row.source_frame,
        row.clip_pts,
        row.source_pts,
        row.time_seconds,
    ) == (2, 146, 91, 4091, 0.091)
    assert row.sport == "tennis"
    payload = result.model_dump(by_alias=True)
    assert read_labels(payload, clip).events == [row]
    payload["events"][0]["time_seconds"] = 0.08
    with pytest.raises(ValueError, match="source PTS"):
        read_labels(payload, clip)
