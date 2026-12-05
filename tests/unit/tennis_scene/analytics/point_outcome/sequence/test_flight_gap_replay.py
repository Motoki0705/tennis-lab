from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

import pytest

from src.tennis_scene.analytics.point_outcome.sequence import flight_gap_replay


def test_replay_returns_both_child_process_wall_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = flight_gap_replay.evaluation

    def measured_run(target: Callable[..., None], label: str, *values: object) -> float:
        if label == "inference":
            assert target is flight_gap_replay._infer_with_bounds
            assert values == (None, None, "inference input")
            return 2.5
        assert label == "scoring"
        assert target is evaluator._score_condition
        assert values == ("scoring input",)
        return 1.75

    def main(argv: Sequence[str]) -> int:
        assert list(argv) == ["evaluate", "--split", "train"]
        assert (
            evaluator._run_isolated(
                evaluator._infer_condition, "inference", "inference input"
            )
            == 2.5
        )
        assert (
            evaluator._run_isolated(
                evaluator._score_condition, "scoring", "scoring input"
            )
            == 1.75
        )
        return 0

    monkeypatch.setattr(
        sys, "argv", ["flight_gap_replay", "evaluate", "--split", "train"]
    )
    monkeypatch.setattr(evaluator, "_run_isolated", measured_run)
    monkeypatch.setattr(flight_gap_replay, "main", main)
    assert flight_gap_replay.replay() == 0
