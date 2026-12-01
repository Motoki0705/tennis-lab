import json

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_scene.evaluation.ball3d.coverage import BallSamples
from tests.support.knowledge_runs import RUNS, _load_run_module


@pytest.mark.parametrize("placement", ["before", "after", "random"])
def test_recorded_gap_eligibility_uses_longest_gap_at_every_strength(
    monkeypatch: pytest.MonkeyPatch, placement: str
) -> None:
    run = "run-i3033-auto-ball-degradation"
    replay = _load_run_module("conditions", run, monkeypatch)
    plan = json.loads((RUNS / run / "conditions.json").read_text(encoding="utf-8"))
    specs = [
        spec
        for spec in replay.conditions(plan)
        if spec.family == "gap" and spec.placement == placement
    ]
    assert {spec.value for spec in specs} == {1, 3, 6, 12}
    valid: NDArray[np.bool_] = np.ones(30, dtype=bool)
    ball = BallSamples(np.ones((30, 3), dtype=np.float32), valid, valid)
    short_support = replay.ClipBalls(0, ball, {}, {"serve": (5,)})
    full_support = replay.ClipBalls(1, ball, {}, {"serve": (13,)})
    max_gap = max(plan["gap_length_frames"])

    for spec in specs:
        unchanged, placed = replay.apply_condition(
            short_support, spec, max_gap=max_gap, outlier_m=10.0
        )
        assert placed == 0, spec.name
        assert unchanged.observed.all(), spec.name
        changed, placed = replay.apply_condition(
            full_support, spec, max_gap=max_gap, outlier_m=10.0
        )
        assert placed == 1, spec.name
        assert np.count_nonzero(~changed.observed) == spec.value, spec.name
