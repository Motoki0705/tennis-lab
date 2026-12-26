"""Dead-ball evidence, consecutive serves, and audited release boundaries."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.mono_scene_fm.generate_dataset.contacts import (
    OVERRIDES,
    ContactOverrides,
    Release,
    Releases,
    Run,
    audit_spans,
    contact_arrays,
    contact_runs,
    read_overrides,
    validate_releases,
)
from src.tennis_scene.analytics.ingest.annotation import (
    AnnotatedEvent,
    decode_annotation_events,
)


def _contacts() -> tuple[AnnotatedEvent, ...]:
    labels = dict(
        classes=["shot", "net", "bounce"],
        subtypes=["serve_overhead", "service_let", "bounce"],
        statuses=["certain"],
    )
    frames = [78, 124, 659, 700, 741, 840, 910, 1465]
    codes = [0, 2, 0, 1, 2, 0, 0, 2]
    arrays = dict(
        ball_event_frame=np.array(frames),
        ball_event_kind=np.array(codes),
        ball_event_subtype=np.array(codes),
        ball_event_status=np.zeros(8, int),
        ball_event_frame_uncertainty=np.ones(8, int),
        ball_event_side=np.zeros(8, int),
    )
    events = [
        dict(
            source_event_id=f"e{f}",
            frame=f,
            kind=labels["classes"][code],
            subtype=labels["subtypes"][code],
            old_in_point=True,
            status="certain",
            frame_uncertainty=1,
        )
        for f, code in zip(frames, codes, strict=True)
    ]
    evidence = dict(
        player_hint_reference={},
        events=events,
        excluded_events=[
            dict(
                source_event_id="dead",
                frame=150,
                old_in_point=True,
                old_kind="shot",
                reason="fault return",
            )
        ],
    )
    rows: tuple[AnnotatedEvent, ...] = decode_annotation_events(
        arrays, labels, evidence, 1516
    )
    return rows


def test_exclusions_and_let_bounce_close_runs_and_each_new_serve_opens_one() -> None:
    contacts = _contacts()
    assert [e.frame for e in contacts if not e.in_point] == [150, 741]
    assert [(r.first.frame, r.end) for r in contact_runs("clip_002", contacts)] == [
        (78, 124),
        (659, 700),
        (840, 840),
        (910, 1465),
    ]
    adopted = replace(contacts[1], in_point=False)
    assert contact_runs("clip_002", (contacts[0], adopted))[0].end == 78


def _other_ball() -> tuple[AnnotatedEvent, ...]:
    serve, bounce, excluded = _contacts()[:3]
    return (
        replace(serve, source_event_id="e015", frame=479),
        replace(excluded, source_event_id="e016", frame=480, kind="bounce"),
        replace(bounce, source_event_id="e017", frame=530),
        replace(
            bounce, source_event_id="e022", frame=707, kind="net", subtype="net_fault"
        ),
    )


def _overrides(**changes: object) -> dict[str, Any]:
    item = dict(
        clip="clip_058",
        event_id="e016",
        frame=480,
        action="ignore_for_runs",
        reason="Bounce of the first ball",
        decided_by="本人",
        timestamp="2026-12-21T12:00:00+09:00",
    )
    return dict(
        schema_version=1, version="test", created_by="test", items=[{**item, **changes}]
    )


def test_other_ball_does_not_split_or_extend_a_run() -> None:
    events = _other_ball()
    document = ContactOverrides.model_validate_json(json.dumps(_overrides()))
    ignored = document.ignored_for("clip_058", events)
    assert ignored == {"e016"} and not document.ignored_for("clip_000", events)
    assert [r.end for r in audit_spans(events)] == [479, 707]
    with pytest.raises(ValueError, match="without serve"):
        contact_runs("clip_058", events)
    assert contact_runs("clip_058", events, ignored) == [Run(events[0], 707)]
    assert audit_spans(events[:2], ignored) == [Run(events[0], 479)]
    assert audit_spans((*events[:2], replace(events[2], in_point=False)), ignored) == [
        Run(events[0], 479)
    ]
    assert not events[1].in_point


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (dict(event_id="missing"), "unknown contact"),
        (dict(frame=481), "frame mismatch"),
        (dict(event_id="e015", frame=479), "in_point"),
    ],
)
def test_contact_override_must_match_one_excluded_contact(
    changes: dict[str, object], message: str
) -> None:
    document = ContactOverrides.model_validate_json(json.dumps(_overrides(**changes)))
    with pytest.raises(ValueError, match=message):
        document.ignored_for("clip_058", _other_ball())


@pytest.mark.parametrize(
    "record",
    [
        dict(_overrides(), unexpected=True),
        dict(_overrides(), schema_version=2),
        dict(_overrides(), schema_version=True),
        dict(_overrides(), created_by=" "),
        dict(_overrides(), version=""),
        dict(_overrides(), items=_overrides()["items"] * 2),
        _overrides(extra="x"),
        _overrides(decided_by=""),
        _overrides(reason=" "),
        _overrides(action="drop"),
        _overrides(frame=-1),
        _overrides(frame=True),
        _overrides(timestamp="2026-12-21T12:00:00"),
        _overrides(timestamp="1234567890"),
        _overrides(timestamp="yesterday"),
    ],
)
def test_strict_contact_override_schema(record: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ContactOverrides.model_validate_json(json.dumps(record))


def test_override_file_required_even_when_empty_and_scoped_to_split(
    tmp_path: Path,
) -> None:
    path = tmp_path / OVERRIDES
    selected = {"clip_058"}
    with pytest.raises(ValueError, match=OVERRIDES):
        read_overrides(tmp_path, selected)
    path.write_text(json.dumps(_overrides(clip="clip_013")))
    with pytest.raises(ValueError, match="Unselected"):
        read_overrides(tmp_path, selected)
    path.write_text(
        json.dumps(_overrides()).replace('"frame":', '"frame": 480, "frame":')
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_overrides(tmp_path, selected)
    path.write_text(json.dumps(dict(_overrides(), items=[])))
    document, _ = read_overrides(tmp_path, selected)
    assert not document.ignored_for("clip_058", _other_ball())


def _release(frame: int, toss: int) -> Release:
    return Release(
        clip="clip_002",
        serve_id=f"e{frame}",
        serve_frame=frame,
        release_frame=toss,
        release_before_clip=False,
        provenance="ai_proposed",
        ai_proposal=toss,
        confidence=0.8,
        evidence="ball separates from palm",
        reviewer=None,
        timestamp=datetime(2026, 12, 21, tzinfo=UTC),
    )


def _validate(items: list[Release], *, draft: bool = False) -> np.ndarray:
    document = Releases(
        schema_version=2, version="v1", created_by="A2", test_only=False, items=items
    )
    intervals: np.ndarray = validate_releases(
        document,
        {"clip_002": contact_runs("clip_002", _contacts())[:2]},
        allow_unreviewed_release=draft,
        test_only=False,
    )["clip_002"]
    return intervals


def test_intervals_use_source_rows_include_edges_and_leave_the_gap_unsupervised() -> (
    None
):
    first, second = _release(78, 42), _release(659, 600)
    with pytest.raises(ValueError, match="unreviewed"):
        _validate([first, second])
    intervals = _validate([first, second], draft=True)
    np.testing.assert_array_equal(intervals, [[42, 124], [600, 700]])
    result = contact_arrays(
        _contacts(),
        intervals,
        np.array([41, 42, 78, 124, 125, 598, 600, 700, 702], np.int32),
    )
    np.testing.assert_array_equal(result["ball_weight"], [0, 1, 1, 1, 0, 0, 1, 1, 0])
    reviewed = first.model_copy(
        update=dict(provenance="human_reviewed", reviewer="reviewer")
    )
    corrected = second.model_copy(
        update=dict(
            provenance="human_corrected", reviewer="reviewer", release_frame=607
        )
    )
    assert _validate([corrected, reviewed])[1, 0] == 607


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"release_frame": 123}, "frame"),
        ({"release_frame": 660}, "frame"),
        ({"serve_frame": 657}, "frame"),
        ({"serve_id": "wrong"}, "Missing"),
        ({"provenance": "human_reviewed"}, "review"),
        ({"reviewer": "name"}, "review"),
        ({"release_frame": 608}, "review"),
    ],
)
def test_release_identity_bounds_and_review_consistency(
    change: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _validate(
            [_release(78, 42), _release(659, 600).model_copy(update=change)], draft=True
        )


def test_rejects_missing_duplicate_test_only_and_nonserve_starts() -> None:
    item = _release(78, 42)
    with pytest.raises(ValueError, match="Missing"):
        _validate([item], draft=True)
    with pytest.raises(ValueError, match="Duplicate"):
        _validate([item, item], draft=True)
    doc = Releases(
        schema_version=2, version="s5", created_by="test", test_only=True, items=[item]
    )
    with pytest.raises(ValueError, match="Test-only"):
        validate_releases(doc, {}, allow_unreviewed_release=True, test_only=False)
    with pytest.raises(ValueError, match="without serve"):
        validate_releases(
            doc,
            {"clip_002": [Run(_contacts()[1], 124)]},
            allow_unreviewed_release=True,
            test_only=True,
        )


@pytest.mark.parametrize(
    "invalid",
    [
        {"confidence": 1.1},
        {"release_frame": True},
        {"timestamp": "yesterday"},
        {"evidence": " "},
        {"provenance": "verified"},
    ],
)
def test_strict_json_record(invalid: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Release.model_validate({**_release(78, 42).model_dump(), **invalid})


@pytest.mark.parametrize(
    ("provenance", "proposal"),
    [
        ("ai_proposed", 0),
        ("human_reviewed", 0),
        ("human_corrected", 12),
        ("human_annotated", None),
    ],
)
def test_before_clip_and_observed_zero_have_same_interval(
    provenance: str,
    proposal: int | None,
) -> None:
    for before in (True, False):
        first = _release(78, 0).model_copy(
            update=dict(
                provenance=provenance,
                ai_proposal=proposal,
                reviewer=None if provenance == "ai_proposed" else "reviewer",
                release_before_clip=before,
            )
        )
        second = _release(659, 600).model_copy(
            update=dict(
                provenance="human_annotated", ai_proposal=None, reviewer="reviewer"
            )
        )
        assert _validate(
            [first, second], draft=provenance == "ai_proposed"
        ).tolist() == [[0, 124], [600, 700]]


@pytest.mark.parametrize(
    ("provenance", "proposal", "reviewer"),
    [
        ("ai_proposed", None, None),
        ("ai_proposed", 1, None),
        ("human_reviewed", None, "reviewer"),
        ("human_reviewed", 1, "reviewer"),
        ("human_corrected", None, "reviewer"),
        ("human_corrected", 0, "reviewer"),
        ("human_annotated", 0, "reviewer"),
        ("human_annotated", None, None),
    ],
)
def test_before_clip_does_not_relax_review_requirements(
    provenance: str,
    proposal: int | None,
    reviewer: str | None,
) -> None:
    first = _release(78, 0).model_copy(
        update=dict(
            provenance=provenance,
            ai_proposal=proposal,
            reviewer=reviewer,
            release_before_clip=True,
        )
    )
    with pytest.raises(ValueError, match="inconsistent review"):
        _validate([first, _release(659, 600)], draft=True)


def test_before_clip_requires_first_run_even_if_previous_end_is_zero() -> None:
    first = _release(78, 1).model_copy(update={"release_before_clip": True})
    with pytest.raises(ValueError, match="before_clip"):
        _validate([first, _release(659, 600)], draft=True)
    runs = contact_runs("clip_002", _contacts())[:2]
    runs[0] = Run(replace(runs[0].first, frame=0, source_event_id="e0"), 0)
    doc = Releases(
        schema_version=2,
        version="test",
        created_by="test",
        test_only=False,
        items=[
            _release(0, 0),
            _release(659, 0).model_copy(update={"release_before_clip": True}),
        ],
    )
    with pytest.raises(ValueError, match="before_clip"):
        validate_releases(
            doc, {"clip_002": runs}, allow_unreviewed_release=True, test_only=False
        )
    with pytest.raises(ValueError, match="schema_version"):
        Releases.model_validate({**doc.model_dump(), "schema_version": 1})
