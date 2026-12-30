"""What is said of the drawings, from differences that are known."""

from __future__ import annotations

from typing import Any

import pytest

from src.tasks.mono_scene_fm.selfcorrect import visual
from src.tasks.mono_scene_fm.selfcorrect.score import GEOMETRY_ONLY


def sets(**changes: tuple[float, tuple[float, float]]) -> dict[str, Any]:
    """Both sets as expected, but for ``changes`` in the first one."""
    usual = dict(
        ball_m=(-0.02, (-0.05, 0.01)),
        pelvis_m=(-0.006, (-0.02, 0.01)),
        mpjpe_mm=(0.5, (-0.5, 1.5)),
    )
    found = {}
    for part, own in dict(match_001=usual | changes, match_006=usual).items():
        gaps = {k: dict(mean=mean, ci95=span) for k, (mean, span) in own.items()}
        found[part] = dict(
            scores={GEOMETRY_ONLY.name: dict(pelvis_m=dict(mean=0.2))},
            differences=dict(scores={visual.TOGETHER: gaps}),
        )
    return found


@pytest.mark.parametrize(
    ("changes", "right"),
    [
        ({}, [True, True, True]),
        (dict(pelvis_m=(-0.011, (-0.02, -0.01))), [False, True, True]),
        (dict(pelvis_m=(0.001, (-0.02, 0.01))), [False, True, True]),
        (dict(ball_m=(-0.02, (-0.03, -0.01))), [True, False, True]),
        (dict(mpjpe_mm=(-1.1, (-2.0, 0.5))), [True, True, False]),
    ],
)
def test_what_was_expected_of_the_drawings(
    changes: dict[str, tuple[float, tuple[float, float]]], right: list[bool]
) -> None:
    found = visual.expected(sets(**changes))
    assert [x["right"] for x in found] == [*right, True, True, True]
    text = visual.in_one_line(found)
    assert text.count("合わない") == right.count(False) and "\n" not in text
    assert "006 は +3.0% で合う" in text


def test_only_a_sure_difference_says_that_the_drawings_help() -> None:
    assert not visual.verdict(sets())["works"]
    found = visual.verdict(sets(ball_m=(-0.02, (-0.03, -0.01))))
    assert found["works"] and not found["worse"]
    text = "\n".join(visual.said(found))
    assert "match_001 の球" in text and "14%" in text
