"""What E036.md has promised to write beside the generation that was chosen with C."""

from __future__ import annotations

from typing import Any

import pytest

from src.tasks.mono_scene_fm.events import chosen, report
from src.tasks.mono_scene_fm.events.compare import LETTERS
from src.tasks.mono_scene_fm.selfcorrect.score import LASTING, Sampler
from src.tasks.mono_scene_fm.selfcorrect.summary import ERRORS

A, _, C, D, _ = LETTERS
CARRIED, DRAWN, MOVING, SHORT = LASTING


def errors(x: float) -> dict[str, Any]:
    cell = dict(mean=x, ci95=[x - 0.1, x + 0.1], rallies=2)
    return {key: cell for _, key, _ in ERRORS}


def result(sampler: Sampler, heads: bool = True) -> dict[str, Any]:
    sides = dict(main=errors(5), chosen=errors(4), gain=errors(-1))
    part = dict(
        clips=2,
        scores={A: dict(main=errors(6)), C: sides, D: sides},
        differences={"C − A": dict(main=errors(-1), chosen=errors(-2))},
    )
    return dict(
        letters=LETTERS,
        thresholds={D: {}} if heads else {},
        chosen=dict(generation=sampler.name),
        beside_main=dict(match_001=part),
    )


@pytest.mark.parametrize("sampler", LASTING)
def test_the_differences_say_what_else_is_in_them(sampler: Sampler) -> None:
    known = chosen.beside_the_pairs(result(sampler))
    assert "A は主の生成のまま" in known["C − A"] and "C に有利" in known["C − A"]
    assert ("描いた時のまま止める" in known["C − A"]) == (sampler == DRAWN)
    assert "001 では C に有利" in known["D − C"]
    assert known.keys() <= {*report.SEEN}
    # Two of them move the acceleration of the ball by themselves.
    assert ("E − D" in known) == (sampler in (CARRIED, SHORT))
    top = "\n".join(report.pairs({}, known))
    assert all(text in top for text in known.values())
    assert top.count("下の表にある") == len(report.SEEN)


@pytest.mark.parametrize("sampler", LASTING)
def test_the_registered_generation_stands_beside_the_chosen_one(
    sampler: Sampler,
) -> None:
    text = "\n".join(chosen.markdown(result(sampler)))
    assert text.startswith("**主の値ではない。**") and sampler.name in text
    lines = {x.split("|")[1].strip(): x for x in text.splitlines() if x[:1] == "|"}
    for name, value in {
        "A、主": "6.000 [5.900, 6.100]",
        "C、主": "5.000 [4.900, 5.100]",
        "C、選んだ生成": "4.000 [3.900, 4.100]",
        "D、選んだ生成 − 主": "-1.000 [-1.100, -0.900]",
        "C − A、主": "-1.000",
        "C − A、選んだ生成（A は主のまま）": "-2.000",
    }.items():
        assert value in lines[name]
    assert "A、選んだ生成" not in lines  # it draws nothing
    # The heads are read in the last step, which has read a drawing in all but one.
    assert ("主と同じ値" in text) == (sampler == CARRIED)
    assert ("絵を読んだ値" in text) == (sampler != CARRIED)
    assert ("学習で見ていない組" in text) == (sampler == MOVING)
    assert ("s = 0.75" in text) == (sampler == SHORT)
    assert "ヘッド" not in "\n".join(chosen.markdown(result(sampler, heads=False)))


def test_the_registered_generation_alone_has_nothing_to_add() -> None:
    usual = dict(letters=LETTERS)
    assert chosen.letters(usual) == LETTERS and chosen.beside_the_pairs(usual) == {}
    assert chosen.letters(result(DRAWN)) == LETTERS | {A: "A、主の生成"}
