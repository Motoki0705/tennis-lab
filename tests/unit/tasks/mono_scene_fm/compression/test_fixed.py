"""The names of a job, and the lines that its differences have to hold."""

import pytest
import torch

from src.tasks.mono_scene_fm.compression import fixed_tables
from src.tasks.mono_scene_fm.compression.fixed import Plan, steps_from
from src.tasks.mono_scene_fm.compression.fixed_tables import LINES, PLACES

CLIPS = 11


def test_a_plan_has_the_stored_features_twice_and_no_lossless_generation() -> None:
    plan = Plan(["Q1", "QL-zstd1-bytes-channel", "Qf"])
    assert plan.generated == {"Q0": "Q0", "Q0-again": "Q0", "Q1": "Q1", "Qf": "Qf"}
    assert [*plan.generated][:2] == ["Q0", "Q0-again"]
    assert plan.lossless == ["QL-zstd1-bytes-channel"]
    assert "Qc" in Plan(["Qc"], torch.ones(768)).generated


def test_match_006_is_for_the_one_scheme_that_was_chosen() -> None:
    plan = Plan(["Q1"], part="match_006")
    assert plan.generated == {"Q0": "Q0", "Q1": "Q1"} and plan.watched == "Q1"
    runs = [(x, first) for x in ("Q0", "Q1") for first in (True, False)]
    assert [plan.runs(*x) for x in runs] == [True, False, True, True]
    usual = Plan(["Q1"])
    assert usual.watched == "Q0" and all(usual.runs(*x) for x in runs)
    for names in (["Q1", "Q2"], ["QL-zstd1-bytes-channel"], []):
        with pytest.raises(ValueError, match="the one scheme that was chosen"):
            Plan(names, part="match_006")


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (["q1"], "q1 is not a scheme"),
        (["Q1", "QL-zstd2-bytes-token"], "is not a scheme"),
        (["Q1", "Qc"], "needs its steps"),
        (["Q0", "Q1"], "comes by itself"),
        (["Q1", "Q1"], "Every scheme once"),
        (["Q1", "Qf", "Q2"], "At most 2"),
    ],
)
def test_a_wrong_name_stops_before_anything_is_read(
    names: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Plan(names)


def test_other_steps_than_those_of_the_comparison_stop(tmp_path) -> None:
    file = tmp_path / "steps.safetensors"
    file.write_bytes(b"other")
    with pytest.raises(ValueError):
        steps_from(file)


def cells(high: dict[str, float], clips: int = CLIPS) -> dict[str, dict]:
    return {k: dict(mean=v / 2, ci95=[0.0, v], rallies=clips) for k, v in high.items()}


def test_the_upper_end_of_every_interval_decides() -> None:
    errors, gains = dict(LINES), dict.fromkeys(PLACES, 0.004)
    assert (errors["ball_m"], errors["pelvis_m"], errors["mpjpe_mm"]) == (
        0.005,
        0.005,
        0.5,
    )
    decided = fixed_tables.decided(cells(errors), cells(gains), CLIPS)
    assert decided["passed"] and len(decided["lines"]) == 5
    for key in errors:
        worse = errors | {key: errors[key] * 1.001}
        found = fixed_tables.decided(cells(worse), cells(gains), CLIPS)
        assert not found["passed"]
        assert [k for k, v in found["lines"].items() if not v["passed"]] == [
            f"error/{key}"
        ]
    for key in gains:
        found = fixed_tables.decided(cells(errors), cells(gains | {key: 0.0041}), CLIPS)
        assert not found["passed"] and not found["lines"][f"gain/{key}"]["passed"]
    with pytest.raises(ValueError, match="over all clips"):
        fixed_tables.decided(cells(errors, CLIPS - 1), cells(gains), CLIPS)
