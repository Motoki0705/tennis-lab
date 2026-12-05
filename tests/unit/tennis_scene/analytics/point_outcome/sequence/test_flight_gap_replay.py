from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

import pytest

from src.tennis_scene.analytics.point_outcome.sequence import flight_gap_replay


def test_replay_preserves_child_times_and_records_both_measurement_allowances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = flight_gap_replay.evaluation
    cli = flight_gap_replay.confirmation_cli

    def measured_run(target: Callable[..., None], label: str, *values: object) -> float:
        if label == "inference":
            assert target is flight_gap_replay._infer_with_bounds
            assert values == (0.18, None, "inference input")
            return 2.5
        assert label == "scoring"
        assert target is evaluator._score_condition
        assert values == ("scoring input",)
        return 1.75

    def evaluate(*, clip_policy: str) -> dict[str, object]:
        return {"clip_policy": clip_policy}

    def main(argv: Sequence[str]) -> int:
        assert list(argv) == [
            "evaluate",
            "--split",
            "train",
            "--clip-policy",
            "one_point_per_clip",
        ]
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
        assert cli.run_evaluation(clip_policy="one_point_per_clip") == {
            "clip_policy": "one_point_per_clip",
            "experimental_settings": {
                "flight_measurement_error_m": 0.18,
                "detailed_service_line_error_m": 0.12,
            },
        }
        return 0

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flight_gap_replay",
            "--meiji-train-flight-bounds",
            "--error-scale",
            "1.5",
            "evaluate",
            "--split",
            "train",
            "--clip-policy",
            "one_point_per_clip",
        ],
    )
    monkeypatch.setattr(evaluator, "_run_isolated", measured_run)
    monkeypatch.setattr(cli, "run_evaluation", evaluate)
    monkeypatch.setattr(cli, "main", main)
    assert flight_gap_replay.replay() == 0
