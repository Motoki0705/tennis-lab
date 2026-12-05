from __future__ import annotations

from src.tennis_scene.analytics.point_outcome.sequence.observation_conflicts import _Fit
from src.utils.tennis_scoring import ScoreCount


def test_disagreeing_source_may_exclude_the_value_without_choosing_one_alternative() -> (
    None
):
    field = "score_after"
    baseline = {field: ScoreCount(points=(2, 0))}
    fit = _Fit()
    fit.observe(baseline, {field: ScoreCount(points=(0, 2))}, 0, True)
    fit.observe(baseline, {field: ScoreCount(points=(1, 1))}, 0, True)
    fit.observe(baseline, baseline, 1, True)
    assert fit.refutes(field)
    assert not fit.supports(field)


def test_source_requires_a_measurement_and_concrete_value_on_all_its_cheapest_paths() -> (
    None
):
    baseline = {"winner_team": "A"}
    fit = _Fit()
    fit.observe(baseline, {"winner_team": "B"}, 1, True)
    fit.observe(baseline, {}, 1, True)
    assert not fit.refutes("winner_team")
    fit.observe(baseline, baseline, 0, False)
    fit.observe(baseline, baseline, 0, True)
    assert not fit.supports("winner_team")
