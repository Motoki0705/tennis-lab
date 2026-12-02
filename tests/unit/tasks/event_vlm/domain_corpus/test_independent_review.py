"""Contracts for a pinned sample, blind judgments, and version comparison."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.tasks.event_vlm.domain_corpus.curation_jobs import check_token_budget
from src.tasks.event_vlm.domain_corpus.review_judges import (
    AXES,
    GATES,
    Vote,
    agreement,
    judge_cost,
)
from src.tasks.event_vlm.domain_corpus.review_release import (
    MANIFESTS,
    REQUIRED_CELLS,
    Release,
    _coverage_cells,
    load_release,
)
from src.tasks.event_vlm.domain_corpus.review_results import (
    Decision,
    _accuracy,
    _filter_errors,
    _inventory,
)
from src.tasks.event_vlm.domain_corpus.review_samples import Claim, align_fixed, pick
from src.tasks.event_vlm.domain_corpus.schemas import Citation


def _claim() -> Claim:
    return Claim(
        "original",
        "synthetic",
        "tennis",
        "en",
        "Contact was before the bounce.",
        (Citation(source_id="manual", locator="#page=2"),),
        "lesson",
        knowledge_ids=("volley",),
        mixtures=("M",),
    )


def _vote(key: str, support: str = "pass") -> dict[str, Any]:
    case = _claim()
    return {
        "id": key,
        "gates": dict.fromkeys(GATES, "pass") | {"source_support": support},
        "scores": dict.fromkeys(AXES, 2),
        "source_facts": [
            {
                "kind": "conditions",
                "citation": case.citations[0].model_dump(),
                "statement": "Confirm contact before the first bounce.",
                "retained": "pass",
            }
        ],
        "source_inventory_complete": True,
        "alignment": "same_claim",
        "reason": "The manual defines the order of the two events.",
        "critical_reason": None,
    }


def _decision(vote: dict[str, Any], eligible: str = "eligible") -> Decision:
    decision: Decision = Decision.model_validate(
        {
            "vote": vote,
            "reason": "Checked the classification and the first-bounce condition in the manual.",
            "eligibility": eligible,
            "ledger_checks": [{"status": "absent", "ids": []}],
        }
    )
    return decision


def test_release_checks_external_manifest_pin_before_reading_payload(
    tmp_path: Path,
) -> None:
    visible = tmp_path / "version"
    visible.mkdir()
    pins = {}
    for name in MANIFESTS:
        path = visible / name
        text = '{"version":"version"}'
        path.write_text(text)
        pins[name] = sha256(text.encode()).hexdigest()
    (visible / "training-manifest.json").write_text('{"version":"variant"}')

    with pytest.raises(ValueError, match="training-manifest.json"):
        load_release(tmp_path, "version", pins)


def test_census_preserves_thin_strata_and_seed_is_order_independent() -> None:
    frames = {
        "a": ("ja", "rare"),
        "b": ("ja", "common"),
        "c": ("ja", "common"),
        "d": ("en", "common"),
        "e": ("en", "common"),
        "f": ("en", "common"),
        "g": ("en", "common"),
        "h": ("en", "common"),
    }
    sample, details = pick(frames, 5, 13)

    assert {"a", "b", "c"} <= set(sample)
    assert details["selected_by_stratum"] == {"common": 4, "en": 2, "ja": 3, "rare": 1}
    assert pick(dict(reversed(list(frames.items()))), 5, 13)[0] == sample


def test_fixed_claim_alignment_survives_reordering_and_rejects_different_sources() -> (
    None
):
    case = _claim()
    moved = replace(case, id="reordered", row="another-lesson")
    changed = replace(moved, text="The racket met the ball in the air.")
    different_source = replace(
        moved, citations=(Citation(source_id="manual", locator="#page=3"),)
    )
    anchor = case.anchor()

    assert align_fixed(anchor, {moved.id: moved}) == ("unchanged", moved)
    assert align_fixed(anchor, {changed.id: changed}) == ("changed", changed)
    assert align_fixed(anchor, {moved.id: different_source}) == ("missing", None)
    with pytest.raises(ValueError, match="share a source locator"):
        align_fixed(anchor, {moved.id: different_source}, explicit=moved.id)


def test_accuracy_preserves_missing_and_unverified_fixed_cases() -> None:
    case = _claim()
    anchor = case.anchor()
    records: list[dict[str, Any]] = [
        {"baseline": anchor, "current": anchor, "alignment": "unchanged"},
        {"baseline": anchor | {"id": "b"}, "current": None, "alignment": "missing"},
        {"baseline": anchor | {"id": "c"}, "current": anchor, "alignment": "changed"},
        {"baseline": anchor | {"id": "d"}, "current": anchor, "alignment": "unchanged"},
    ]
    missing_condition = _vote("c")
    missing_condition["source_facts"][0]["retained"] = "fail"
    decisions = {
        case.id: _decision(_vote(case.id)),
        "c": _decision(missing_condition),
    }

    result = _accuracy(records, decisions, "M")
    assert result["fraction"] == 0.25
    assert result["counts"] == {"pass": 1, "fail": 1, "missing": 1, "unverified": 1}
    assert _accuracy(records, decisions, "N")["fraction"] is None


def test_audit_reports_both_error_directions_and_unknown_ledger_scope() -> None:
    anchors = {
        "a": {"disposition": "admitted"},
        "b": {"disposition": "excluded"},
        "c": {"disposition": "held"},
        "d": {"disposition": "composition"},
    }
    decisions = {
        "a": _decision(_vote("a", "fail"), "ineligible"),
        "b": _decision(_vote("b")),
    }
    result = _filter_errors(anchors, decisions)
    assert result["false_negative"]["cases"] == ["a"]
    assert result["false_positive"]["cases"] == ["b"]
    assert result["unverified"]["cases"] == ["c"]
    assert result["composition_controls"]["cases"] == ["d"]

    facts = _inventory(
        {key: {"citations": [_claim().citations[0].model_dump()]} for key in anchors},
        decisions,
    )
    assert facts["case_locator_pairs_in_scope"] == 4
    assert facts["unique_locators_in_scope"] == 1
    assert facts["case_locator_pairs_unchecked"] == 2
    assert facts["case_fact_occurrences"]["conditions"] == {
        "present": 0,
        "absent": 2,
        "unverified": 0,
    }


def test_paired_agreement_keeps_unverified_distinct_from_passing() -> None:
    a = Vote.model_validate(_vote("a", "unverified"))
    b = Vote.model_validate(_vote("a"))
    compare = agreement({"a": a}, {"a": b})
    assert compare["gate_agreement"]["source_support"] == {
        "numerator": 0,
        "denominator": 1,
        "pairs": {"unverified:pass": 1},
    }
    assert compare["any_gate_disagreements"] == 1
    assert compare["score_agreement"]["temporal_sequence"]["numerator"] == 1


def test_rule_coverage_does_not_inherit_qualification_from_same_group() -> None:
    cells = []
    for sport, cell in sorted(REQUIRED_CELLS):
        is_let = (sport, cell) == ("tennis", "service_let")
        cells.append(
            {
                "sport": sport,
                "cell": cell,
                "status": "met" if is_let else "insufficient",
                "minimum_independent_sources": 1,
                "official_scope_required": is_let,
                "source_groups": ["federation"] if is_let else [],
                "official_scope_source_ids": ["general"] if is_let else [],
            }
        )
    release = cast(
        Release,
        SimpleNamespace(
            collection={"coverage": cells},
            sources={
                key: SimpleNamespace(id=key, sport="tennis")
                for key in ("general", "league")
            },
            selection={
                key: {
                    "group_id": "federation",
                    "evidence": {
                        "service_let": {
                            "rule_qualification": qualification,
                            "official_scope": "Scope for this source",
                            "locators": ["rules"],
                        }
                    },
                }
                for key, qualification in (
                    ("general", "target_rules"),
                    ("league", "competition_limited"),
                )
            },
        ),
    )
    only_league = _coverage_cells(
        release, {Citation(source_id="league", locator="rules")}
    )
    with_general = _coverage_cells(
        release, {Citation(source_id="general", locator="rules")}
    )
    assert only_league["collection_status_counts"]["met"] == 1
    assert only_league["training_linked_source_floor"]["numerator"] == 0
    assert with_general["training_linked_source_floor"]["numerator"] == 1


def test_budget_reserves_both_judges_before_starting(tmp_path: Path) -> None:
    status = tmp_path / "budget.json"
    with pytest.raises(RuntimeError, match="limit reached"):
        check_token_budget(
            status, {"input": 11}, {"input": 6}, {"input": 3}, invocations=2
        )
    assert '"reservation"' in status.read_text()
    check_token_budget(status, {"input": 12}, {"input": 6}, {"input": 3}, invocations=2)


def test_partial_report_excludes_running_usage_but_budget_requires_terminal_evidence(
    tmp_path: Path,
) -> None:
    receipt = tmp_path / "judges" / "batch-01" / "judge-1" / "result.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        '{"schema_version":1,"result":"running","contract":{"settings":{"agent":"codex"}}}'
    )
    snapshot = judge_cost(tmp_path, snapshot=True)
    assert snapshot["running_receipts"] == 1
    assert snapshot["invocation_count"] == 0
    with pytest.raises(ValueError, match="expected a terminal"):
        judge_cost(tmp_path)
