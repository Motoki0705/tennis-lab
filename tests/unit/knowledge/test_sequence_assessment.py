from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from src.utils.paths import PROJECT_ROOT
from tests.support.knowledge_runs import c23_run_imports

RUNS = PROJECT_ROOT / "knowledge/runs"
BUNDLE = "run-i3449-sequence-error-propagation"


@pytest.fixture
def assessment() -> Iterator[ModuleType]:
    pytest.importorskip("sqlalchemy")
    with c23_run_imports():
        yield importlib.import_module("assessment_compare")


def test_assessment_imports_restore_other_runs_summarize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sqlalchemy")
    other_run = ModuleType("summarize")
    monkeypatch.setitem(sys.modules, "summarize", other_run)
    previous_assessment = sys.modules.get("assessment_compare")
    with c23_run_imports():
        importlib.import_module("assessment_compare")
        assert sys.modules["summarize"] is not other_run
        source = sys.modules["summarize"].__file__
        assert source is not None
        assert Path(source).parent.name == (
            "run-meiji-v6-error-propagation-pilot"
        )
    assert sys.modules["summarize"] is other_run
    assert sys.modules.get("assessment_compare") is previous_assessment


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


@pytest.mark.parametrize(
    ("phase", "splits"),
    [
        ("development", {"train": 47, "val": 11}),
        ("confirmation", {"test": 11}),
    ],
)
def test_reference_reads_only_the_requested_population_in_one_batch(
    assessment: Any,
    tmp_path: Path,
    phase: str,
    splits: dict[str, int],
) -> None:
    scope = importlib.import_module("assessment_scope")

    (tmp_path / "gt-ingest.json").write_text(
        '{"match_context_id": 4, "ingest_run_id": 7}'
    )

    calls: list[tuple[Any, ...]] = []

    def execute(statement: str, params: tuple[Any, ...]) -> Any:
        assert "c.split = ANY(%s)" in statement
        calls.append(params)
        assert params[1] == list(splits)
        rows = [
            {
                "clip_id": f"{split}/{index}",
                "split": split,
                "score_source": "projects_json",
                "score_after_json": {"games": [0, 0], "points": [1, 0]},
                "winner_team": "A",
                "label_winner_team": "A",
                "winner_side": -1,
                "label_source_kind": "human_reviewed",
                "confidence": "low" if index == 0 else "high",
                "terminal_cause": "out_long",
                "opening_frame": 8,
                "terminal_frame": 71,
            }
            for split, count in splits.items()
            for index in range(count)
        ]
        return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: rows))

    refs, receipt = scope.scoring_reference(
        SimpleNamespace(exec_driver_sql=execute),
        tmp_path,
        {
            "terminal_gt_policy": {
                "gt_sha256": "1" * 64,
                "sources": ["human_reviewed"],
                "min_confidence": "high",
            },
            "projects_sha256": "2" * 64,
        },
        phase=phase,
    )
    assert len(calls) == 1
    assert receipt["splits"] == splits
    for split in splits:
        assert refs[f"{split}/0"].winner_side == -1
        assert refs[f"{split}/0"].cause is None
        assert refs[f"{split}/1"].cause == "out_long"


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
    confirm = importlib.import_module("confirm_sequence")
    assert confirm.selected_cases(result, cases) == tuple(cases)
    result["conditions"][-1] = result["conditions"][1]
    with pytest.raises(ValueError, match="two estimators' union"):
        confirm.selected_cases(result, cases)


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


def test_confirmation_claim_forbids_a_second_reference_read(
    assessment: Any,
    tmp_path: Path,
) -> None:
    confirm = importlib.import_module("confirm_sequence")
    claim = tmp_path / "confirmation-attempt.json"
    confirm.claim_reference(claim, {"split": {"test": 11}, "conditions": 48})
    initial = claim.read_bytes()
    with pytest.raises(FileExistsError):
        confirm.claim_reference(claim, {"split": {"test": 11}, "conditions": 49})
    assert claim.read_bytes() == initial


def test_confirmation_archive_pin_binds_receipts_and_schema_but_not_physical_growth(
    assessment: Any,
) -> None:
    confirm = importlib.import_module("confirm_sequence")
    database: dict[str, int | str] = {"database_bytes": 1024, "migration": "0009"}
    condition = {"edits_sha256": "1" * 64, "archive": "one"}
    inventory = {
        "databases": {"one": database},
        "conditions": {"E4-5-s44": condition},
    }
    pinned = confirm.inventory_pin(inventory)
    database["database_bytes"] = 2048
    assert confirm.inventory_pin(inventory) == pinned
    database["migration"] = "0010"
    assert confirm.inventory_pin(inventory) != pinned
    database["migration"] = "0009"
    condition["edits_sha256"] = "2" * 64
    assert confirm.inventory_pin(inventory) != pinned
