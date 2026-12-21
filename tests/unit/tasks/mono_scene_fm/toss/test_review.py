"""Cross-check independent A2 identities, proposal metadata and human decisions."""

from typing import Any

import pytest

from src.tasks.mono_scene_fm.toss.review import Decisions, _join, _proposals


def _decision(**changes: Any) -> dict[str, Any]:
    row = dict(
        task_id="T001",
        clip="clip_008",
        serve_id="e001",
        serve_frame=64,
        ai_proposal="out",
        ai_conf=0,
        decision="before_clip",
        frame=None,
        reviewed_at="2026-12-21T12:00:00Z",
    )
    return {**row, **changes}


def _convert(items: list[dict[str, Any]]) -> None:
    task = dict(
        task_id="T001",
        clip="clip_008",
        serve_id="e001",
        serve_frame=64,
        batch="batch_01",
    )
    row = dict(
        **task,
        proposal="out",
        conf=0,
        special=False,
        attempts=[dict(frame="out", conf=0)],
    )
    decisions = Decisions.model_validate(
        dict(
            schema_version=1,
            version="test",
            reviewer="tester",
            source="test",
            review_run="test",
            decisions_meaning={},
            items=items,
        )
    )
    _join([task], dict(items=[row], summary=dict(tasks=1)), decisions, {}, {})


def test_out_and_before_clip_match_the_same_a2_entry() -> None:
    _convert([_decision()])


@pytest.mark.parametrize(
    "items",
    [
        [],
        [_decision(), _decision()],
        [_decision(task_id="T002")],
        [_decision(clip="clip_009")],
        [_decision(serve_id="e002")],
        [_decision(serve_frame=63)],
        [_decision(ai_proposal=0)],
        [_decision(ai_conf=1)],
        [_decision(decision="accept", frame=0)],
        [_decision(decision="frame")],
        [_decision(frame=0)],
        [_decision(decision=None)],
        [_decision(reviewed_at="2026-12-21T12:00:00")],
    ],
)
def test_decisions_must_cover_exactly_the_reviewed_tasks(
    items: list[dict[str, Any]],
) -> None:
    with pytest.raises(ValueError):
        _convert(items)


def test_only_partial_may_be_migrated_from_v1() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        _proposals(
            dict(
                schema_version=1,
                version="test",
                created_by="test",
                test_only=False,
                items=[],
            ),
            "toss_releases.json",
            "test",
        )
