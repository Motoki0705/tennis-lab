from __future__ import annotations

import sys
from collections.abc import Callable, Sequence

import pytest

from src.tennis_scene.analytics.point_outcome.sequence import flight_gap_replay
from src.tennis_scene.analytics.point_outcome.sequence.perturbations import Condition


@pytest.mark.parametrize("ablation", [False, True], ids=["full", "ablation-stress"])
def test_replay_preserves_child_times_and_records_both_measurement_allowances(
    monkeypatch: pytest.MonkeyPatch,
    ablation: bool,
) -> None:
    evaluator = flight_gap_replay.evaluation
    cli = flight_gap_replay.confirmation_cli

    def measured_run(target: Callable[..., None], label: str, *values: object) -> float:
        if label == "inference":
            assert target is flight_gap_replay._infer_with_bounds
            settings, panel, argument = values
            assert settings == flight_gap_replay.ReplayEvidence(
                0.18, not ablation, not ablation
            )
            if ablation:
                assert isinstance(panel, tuple)
                assert len(panel) == 11
                assert {case.label for case in panel[:2]} == {"B-control", "E-control"}
                assert {case.strength for case in panel[2:] if case.axis == "E4"} == {
                    3,
                    4,
                }
                assert {case.strength for case in panel[2:] if case.axis == "B5"} == {
                    0.01
                }
            else:
                assert panel is None
            assert argument == "inference input"
            return 2.5
        assert label == "scoring"
        assert target is (
            flight_gap_replay._score_with_point_status
            if ablation
            else evaluator._score_condition
        )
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
                "flight_residual_acceleration_mps2": 800.0,
                "detailed_service_line_error_m": None if ablation else 0.12,
                "contact_time_radius_frames": None if ablation else 3,
                "post_bounce_max_vertical_deceleration_mps2": None
                if ablation
                else 54.0,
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
            *(
                [
                    "--no-contact-timing",
                    "--no-detailed-service-line",
                    "--point-status",
                    "--combined-stress",
                ]
                if ablation
                else []
            ),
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


def test_stress_retention_uses_the_matching_control() -> None:
    case = Condition("E4", 3, 42)
    controls = {}
    for label, winners in {
        "B-control": {"first": "B"},
        "E-control": {"first": "A", "second": "B"},
        case.label: {"first": "A"},
    }.items():
        controls[label] = {
            "splits": {
                "train": {
                    "confirmed_winners": {"winner_team": winners, "winner_side": {}}
                }
            }
        }
    report = flight_gap_replay._retention_summary(
        controls, ("train",), cases=(case,), key="stress_retention"
    )
    assert report["train"]["stress_retention"][case.label]["winner_team"] == {
        "retained": 1,
        "control_confirmed": 2,
        "rate": 0.5,
    }
