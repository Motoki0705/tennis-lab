from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.utils.paths import PROJECT_ROOT

RUNS = PROJECT_ROOT / "knowledge/runs"
BUNDLE = "run-i3449-sequence-error-propagation"


@pytest.fixture
def assessment(monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("sqlalchemy")
    for version in (
        "run-meiji-v6-error-propagation-pilot",
        "run-meiji-v6-error-propagation",
        BUNDLE,
    ):
        monkeypatch.syspath_prepend(str(RUNS / version))
    return importlib.import_module("assessment_compare")


def test_sequence_grades_court_end_and_keeps_unconfirmed_team_inapplicable(
    assessment: Any,
) -> None:
    scope = importlib.import_module("assessment_scope")

    truth = {
        "first": scope.Reference("val", "A", None, "ai_draft", {}, 3, 45, 1, "high"),
        "second": scope.Reference(
            "val", "B", None, "human_reviewed", {}, 5, 61, -1, "high"
        ),
    }
    cells: dict[str, Any] = {"val": dict.fromkeys(assessment.CELL_RULES, {})}

    def point(side: int | None, team: str | None) -> dict[str, Any]:
        return {
            "aligned": {
                "winner_side": side,
                "winner": team,
                "cause": None,
                "score_after": None,
                "after_candidates": [],
                "holds": {},
            },
            "unmatched": [],
            "hold_reason": None,
            "score_stop_reasons": [],
            "ends_before_reference_terminal": None,
        }

    control = scope.AssessmentScope(
        cells, {"first": point(1, None), "second": point(-1, None)}, {}
    )
    trial = scope.AssessmentScope(
        cells, {"first": point(-1, "B"), "second": point(None, None)}, {}
    )
    result = assessment.compare_scopes(control, trial, "val", truth)
    side = result["point_scores"]["winner_side"]
    assert side["coverage_relative"] == {"numerator": 1, "denominator": 2, "pct": 50.0}
    assert side["absolute_trial_accuracy"]["pct"] == 0.0
    assert side["introduced_wrong"]["pct"] == 100.0
    assert side["one_control_confirmation_pp"] == 50.0
    assert result["point_scores"]["winner"]["absolute_trial"]["numerator"] == 1
    team_checks = [
        check for check in result["checks"] if check["metric"] == "winner_team"
    ]
    assert assessment.status_code(team_checks) == "N"
    assert {check["reason"] for check in team_checks} == {
        "no_confirmed_control_winner_team"
    }
    assert [
        check["status"]
        for check in result["checks"]
        if check["metric"] == "winner_side"
    ] == [
        "fail",
        "fail",
    ]


def test_point_anchor_must_have_one_supported_projection(assessment: Any) -> None:
    scope = importlib.import_module("assessment_scope")

    truth = scope.Reference("val", "B", None, "ai_draft", {}, 27, 54, -1, "high")
    facts: dict[str, dict[str, Any]] = {
        field: {"confirmed": None, "candidates": [], "hold_reason": "ambiguous"}
        for field in (*scope.POINT_FIELDS.values(), "point_end")
    }
    facts["winner_side"]["confirmed"] = -1
    windows = {
        3: {"start_frame": 5, "stop_frame": 28},
        5: {"start_frame": 15, "stop_frame": 48},
    }
    first = {
        "projection_key": "one",
        "facts": facts,
        "evidence": {"same_point": True, "option_indices": [3, 5]},
    }
    second = {
        "projection_key": "two",
        "facts": facts,
        "evidence": {"same_point": True, "option_indices": [5]},
    }
    assert scope.align_point(truth, [first], windows)["aligned"]["winner_side"] == -1
    assert (
        scope.align_point(truth, [first, second], windows)["hold_reason"]
        == "multiple_observed_points"
    )
    windows[3]["stop_frame"] = 27
    result = scope.align_point(truth, [first, second], windows)
    assert result["aligned"]["projection_key"] == "two"
    assert [row["projection_key"] for row in result["unmatched"]] == ["one"]


def test_development_reference_queries_scope_to_train_and_val(
    assessment: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    scope = importlib.import_module("assessment_scope")

    (tmp_path / "gt-ingest.json").write_text(
        '{"match_context_id": 4, "ingest_run_id": 7}'
    )

    def ledger(_db: object, _directory: Path, _settings: object, splits: Any) -> Any:
        assert splits == {"train": 47, "val": 11}
        return {
            "one": scope.ReferencePoint("val", "A", None, "human_reviewed", {}, 8, 71)
        }

    def execute(statement: str, params: tuple[Any, ...]) -> Any:
        assert "c.split = ANY(%s)" in statement
        assert params[1] == ["train", "val"]
        rows = [
            {
                "clip_id": "one",
                "split": "val",
                "winner_team": "A",
                "winner_side": -1,
                "label_source_kind": "human_reviewed",
                "confidence": "high",
            }
        ]
        return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: rows))

    monkeypatch.setattr(scope, "read_reference", ledger)
    refs, receipt = scope.scoring_reference(
        SimpleNamespace(exec_driver_sql=execute),
        tmp_path,
        {"terminal_gt_policy": {"gt_sha256": "fixed"}, "projects_sha256": "fixed"},
        phase="development",
    )
    assert refs["one"].winner_side == -1
    assert "test" not in receipt["splits"]


def test_selection_uses_all_seeds_and_confirms_the_union(assessment: Any) -> None:
    levels, seeds = [1, 2, 3, 4], [42, 43, 44]
    cases = [
        assessment.Condition(axis, strength, seed)
        for axis, strengths in (("B-control", [0]), ("B4", levels))
        for strength in strengths
        for seed in seeds
    ]
    dp, old = assessment.METHODS
    results = {
        (case.label, method, "development"): {
            "checks": [
                {
                    "family": "landing",
                    "applicable": True,
                    "status": "fail"
                    if method == old and case.strength == 1 and case.seed == 44
                    else "pass",
                }
            ]
        }
        for case in cases
        for method in (dp, old)
    }
    result = assessment.select_development(
        results, cases, {"B4": levels}, seeds, ["development"]
    )
    assert result["by_method"][old]["B4"]["first_fail"] == 1
    assert result["by_method"][old]["B4"]["other_passing_levels"] == [2, 3, 4]
    assert result["by_method"][dp]["B4"]["selected"] == [3, 4]
    assert result["union_by_axis"] == {"B4": levels}
    assert len(result["conditions"]) == 15
    assert result["inapplicable"]["E2"]["status"] == "N"


def test_shift_counts_supported_destinations_and_retains_same_contact_ids(
    assessment: Any,
) -> None:
    edits = {
        "one": {
            "alignment": [
                {"source_event_id": "a", "selected_frame": 15},
                {"source_event_id": "b", "selected_frame": 86},
                {"source_event_id": "c", "selected_frame": None},
            ],
            "edits": [{"action": "shifted"}] * 3,
            "destinations": [
                {"source_event_id": "a", "supported": True, "offset_ms": 17},
                {"source_event_id": "b", "supported": False, "offset_ms": 200},
                {"source_event_id": "c", "supported": True, "offset_ms": -37},
            ],
        },
    }
    result = assessment.measured_edits(
        assessment.Condition("E4", 5, 44), edits, ["one"]
    )
    assert result["edits"] == {"shifted": 3}
    assert result["supported_contacts_retained"]["pct"] == 50.0
    assert result["newly_supported_contacts"] == 1
    assert result["supported_offset_p90_ms"] == 35.0
