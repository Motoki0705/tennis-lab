from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from src.tennis_scene.analytics.point_outcome.sequence.confirmation_metrics import (
    ADOPTION_RULE,
    compare_reports,
    summarize,
    winner_retention,
)
from src.tennis_scene.analytics.point_outcome.sequence.contracts import TERMINAL_MODES
from src.tennis_scene.analytics.point_outcome.sequence.perturbations import CONDITIONS

Row = dict[str, Any]


@pytest.fixture
def report() -> Row:
    winners = {str(i): "A" for i in range(20)}
    end = {str(i): -1 for i in range(10)}
    confirmed = {"correct": 1, "eligible": 20, "correct_points": ["0"]}
    condition_scores = {
        case.label: {
            "splits": {
                split: {
                    **{name: deepcopy(confirmed) for name in ("M1", "M2", "M3")},
                    "confirmed_winners": {
                        "winner_team": {
                            point: winner
                            for i, (point, winner) in enumerate(winners.items())
                            if case.seed is None or i < 10
                        },
                        "winner_side": end,
                    },
                    "facts": {"winner_team": {"wrong": 0}, "winner_side": {"wrong": 0}},
                    "serve_attempts": {"result": {"wrong": 0}},
                    "score_after_inclusion": {"included": 20, "eligible": 20},
                    "score_path_included": True,
                }
                for split in ("train", "val", "overall")
            },
            "resources": {"wall_seconds": 10, "peak_rss_kib": 50},
        }
        for case in CONDITIONS
    }
    return {
        "schema_version": 1,
        "adoption_rule": ADOPTION_RULE,
        "inputs": {"terminal_gt_sha256": "pinned"},
        "modes": {
            mode: deepcopy({
                "splits": summarize(condition_scores, ("train", "val")),
                "conditions": condition_scores,
            })
            for mode in TERMINAL_MODES
        },
    }


def test_retention_compares_confirmed_values_on_the_same_points() -> None:
    control = {"same": "B", "changed": "A", "held": "B"}
    edited = {"same": "B", "changed": "B", "new": "A"}
    assert winner_retention(control, edited) == {
        "retained": 1,
        "control_confirmed": 3,
        "rate": 1 / 3,
    }
    assert winner_retention({}, edited) == {
        "retained": 0,
        "control_confirmed": 0,
        "rate": None,
    }


def test_m4_uses_each_axis_control_and_reports_winner_ends(report: Row) -> None:
    summaries = report["modes"]["unconstrained"]["splits"]["val"]["M4"]
    assert len(summaries) == 12
    assert summaries["B5-0.001-s42"] == {
        "retained": 10,
        "control_confirmed": 20,
        "rate": 0.5,
        "control": "B-control",
        "winner_end": {"retained": 10, "control_confirmed": 10, "rate": 1},
    }
    assert summaries["E4-2-s44"]["control"] == "E-control"


def test_retention_improves_only_when_all_seeds_improve_on_a_level(report: Row) -> None:
    candidate = deepcopy(report)
    summary = candidate["modes"]["match_complete"]["splits"]["val"]["M4"]
    for seed in (42, 43):
        summary[f"E4-1-s{seed}"]["retained"] = 11
    result = compare_reports(report, candidate)["splits"]["val"]
    assert not result["adopt"]
    assert not result["modes"]["match_complete"]["improved"]
    summary["E4-1-s44"]["retained"] = 11
    assert compare_reports(report, candidate)["splits"]["val"]["adopt"]


def test_comparison_rejects_loss_at_the_five_point_margin(report: Row) -> None:
    candidate = deepcopy(report)
    new = candidate["modes"]["match_complete"]["splits"]["val"]
    new["M1"].update(correct=2, correct_points=["0", "1"])
    legacy_m4 = candidate["modes"]["unconstrained"]["splits"]["val"]["M4"]
    for seed in (42, 43):
        legacy_m4[f"B5-0.0025-s{seed}"]["retained"] = 9
    assert compare_reports(report, candidate)["splits"]["val"]["adopt"]
    legacy_m4["B5-0.0025-s44"]["retained"] = 9
    outcome = compare_reports(report, candidate)["splits"]["val"]
    assert not outcome["adopt"]
    level = outcome["modes"]["unconstrained"]["metrics"]["M4"]["levels"]["B5-0.0025"]
    assert level["mean_change_percentage_points"] == -5
    assert not level["noninferior"]


@pytest.mark.parametrize("mode", TERMINAL_MODES)
def test_comparison_requires_a_shared_path_for_the_requested_splits(
    report: Row, mode: str,
) -> None:
    candidate = deepcopy(report)
    new = candidate["modes"]["match_complete"]["splits"]
    for summary in new.values():
        summary["M1"].update(correct=2, correct_points=["0", "1"])
    comparison = compare_reports(report, candidate)
    assert all(result["adopt"] for result in comparison["splits"].values())
    case = "B5-0.001-s42"
    union = candidate["modes"][mode]["conditions"][case]["splits"]["overall"]
    union["score_path_included"] = False
    for result in compare_reports(report, candidate)["splits"].values():
        assert not result["adopt"]
        safety = result["modes"][mode]["safety"]
        assert safety["disconnected_paths"] == []
        assert safety["disconnected_requested_paths"] == [case]


def test_improved_metric_may_lose_correct_points_only_in_match_complete(report: Row) -> None:
    candidate = deepcopy(report)
    new = candidate["modes"]["match_complete"]["splits"]["val"]
    new["M1"].update(correct=2, correct_points=["1", "2"])
    outcome = compare_reports(report, candidate)["splits"]["val"]
    assert outcome["adopt"]
    assert outcome["modes"]["match_complete"]["metrics"]["M1"] == {
        "change": 1,
        "lost_points": ["0"],
        "improved": True,
        "noninferior": False,
    }
    new["M2"].update(correct=1, correct_points=["1"])
    assert not compare_reports(report, candidate)["splits"]["val"]["adopt"]
    new["M2"] = deepcopy(report["modes"]["match_complete"]["splits"]["val"]["M2"])
    candidate["modes"]["unconstrained"]["splits"]["val"]["M1"] = new["M1"]
    outcome = compare_reports(report, candidate)["splits"]["val"]
    assert not outcome["adopt"]
    assert outcome["modes"]["unconstrained"]["metrics"]["M1"]["lost_points"] == ["0"]


def test_comparison_checks_safety_in_both_modes(report: Row) -> None:
    candidate = deepcopy(report)
    new = candidate["modes"]["match_complete"]["splits"]["val"]
    new["M1"].update(correct=2, correct_points=["0", "1"])
    old = candidate["modes"]["unconstrained"]["splits"]["val"]
    changed = old["conditions"]["B5-0.001-s42"]
    changed["wrong"]["serve_attempts.result"] = 1
    changed["score_after_inclusion"]["included"] = 19
    changed["score_path_included"] = False
    changed["resources"]["peak_rss_kib"] = 2 * 1024**2 + 1
    old["conditions"]["E4-1-s42"]["resources"]["wall_seconds"] = 120.1
    old["conditions"]["E4-1-s43"]["resources"]["wall_seconds"] = 120
    outcome = compare_reports(report, candidate)["splits"]["val"]
    assert not outcome["adopt"]
    assert outcome["modes"]["unconstrained"]["safety"] == {
        "wrong_confirmations": [
            {
                "condition": "B5-0.001-s42",
                "field": "serve_attempts.result",
                "count": 1,
                "limit": 0,
            },
        ],
        "omitted_scores": ["B5-0.001-s42"],
        "disconnected_paths": ["B5-0.001-s42"],
        "disconnected_requested_paths": [],
        "resource_overruns": ["B5-0.001-s42", "E4-1-s42"],
    }
