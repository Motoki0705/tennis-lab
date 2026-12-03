"""Contracts for a pinned sample, blind judgments, and version comparison."""

from __future__ import annotations

import json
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
    RUBRIC,
    RUBRIC_V2,
    Vote,
    _prepare_batch,
    agreement,
    judge_cost,
    load_rubric,
    planned_batches,
    rubric_pins,
)
from src.tasks.event_vlm.domain_corpus.review_release import (
    MANIFESTS,
    REQUIRED_CELLS,
    Release,
    _coverage_cells,
    _load_mixture,
    load_release,
)
from src.tasks.event_vlm.domain_corpus.review_results import (
    Decision,
    _accuracy,
    _filter_errors,
    _inventory,
    compare_reviews,
)
from src.tasks.event_vlm.domain_corpus.review_samples import (
    Claim,
    align_fixed,
    pick,
    synthetic_census,
)
from src.tasks.event_vlm.domain_corpus.schemas import (
    Citation,
    TrainingManifest,
    TrainingRow,
)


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
        "e": {"disposition": "excluded", "reason": "synthetic_parent_example_limit"},
    }
    decisions = {
        "a": _decision(_vote("a", "fail"), "ineligible"),
        "b": _decision(_vote("b")),
        "e": _decision(_vote("e")),
    }
    result = _filter_errors(anchors, decisions)
    assert result["false_negative"]["cases"] == ["a"]
    assert result["false_positive"]["cases"] == ["b"]
    assert result["unverified"]["cases"] == ["c"]
    assert result["composition_controls"]["cases"] == ["d", "e"]

    facts = _inventory(
        {key: {"citations": [_claim().citations[0].model_dump()]} for key in anchors},
        decisions,
    )
    assert facts["case_locator_pairs_in_scope"] == 5
    assert facts["unique_locators_in_scope"] == 1
    assert facts["case_locator_pairs_unchecked"] == 2
    assert facts["case_fact_occurrences"]["conditions"] == {
        "present": 0,
        "absent": 3,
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


def test_pinned_v2_cell_reference_is_shared_without_prior_scores(
    tmp_path: Path,
) -> None:
    project = Path(__file__).resolve().parents[5]
    bundle = project / "knowledge/runs/run-i3149-domain-corpus-review"
    frozen = tmp_path / "frozen-design.md"
    frozen.write_text("A historical design retained by its hash.\n")
    lock_data = json.loads((bundle / "rubric-v2-lock.json").read_text())
    lock_data["design_sha256"] = sha256(frozen.read_bytes()).hexdigest()
    lock = tmp_path / "rubric-v2-lock.json"
    lock.write_text(json.dumps(lock_data))
    for member in ("addendum", "cell_reference"):
        name = lock_data[member]["name"]
        (tmp_path / name).write_bytes((bundle / name).read_bytes())
    expected = sha256(lock.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="DESIGN.md differs"):
        load_rubric(project, lock, expected)
    rubric = load_rubric(project, lock, expected, design_path=frozen)
    ref = json.loads(rubric.files["CELL_REFERENCE.json"])
    cells = {(row["sport"], row["cell"]): row for row in ref["cells"]}
    assert cells["tennis", "bounce"]["source_floor_met"] == {"N": False, "M": False}
    assert cells["soft_tennis", "volley_center"]["source_floor_met"] == {
        "N": True,
        "M": True,
    }
    evidence = {
        "cases": {"claim": {"citations": [{"source_id": "rules"}]}},
        "primary_source_sections": {"rules": {"section": "example"}},
        "evaluation_reference": {},
        "old_ballots": {"claim": "withheld"},
    }
    batch = _prepare_batch(tmp_path, "pilot", ["claim"], evidence, rubric)
    assert rubric_pins(batch, rubric) == rubric.pins
    assert "old_ballots" not in json.loads((batch / "packet.json").read_text())
    with pytest.raises(ValueError, match="require their pinned rubric lock"):
        rubric_pins(batch)
    (batch / "CELL_REFERENCE.json").write_text("{}")
    with pytest.raises(ValueError, match="does not match its lock"):
        rubric_pins(batch, rubric)


def test_v2_requires_reasons_for_rare_and_exceptional_scores() -> None:
    vote = _vote("case")
    vote["scores"]["abstention"] = "unverified"
    vote["scores"]["temporal_sequence"] = "not_applicable"
    vote["score_reasons"] = {"rare_cell_contribution": "No target cell."}
    with pytest.raises(ValueError, match="score reasons"):
        Vote.model_validate(vote).check_score_reasons()
    vote["score_reasons"].update(
        {
            "abstention": "The cited example is unavailable.",
            "temporal_sequence": "A glossary entry has no sequence to distinguish.",
        }
    )
    Vote.model_validate(vote).check_score_reasons()


def test_fresh_cases_still_get_judged_when_fixed_cases_are_missing() -> None:
    fresh = [f"fresh-{i}" for i in range(24)]
    groups = planned_batches(
        {"pilot": [], "fixed": [], "fresh": [{"id": k} for k in fresh]}
    )
    assert groups == {"pilot": fresh[:12], "batch-01": fresh[12:]}


def test_synthetic_census_reuses_fixed_and_fresh_scores_for_each_family() -> None:
    agreed = _claim()
    shared = replace(agreed, id="shared", knowledge_ids=("volley", "timing"))
    later = replace(agreed, id="additional", knowledge_ids=("timing",))
    admitted = {claim.id: claim for claim in (agreed, shared, later)}
    family_sizes = {"volley": 2, "timing": 2}
    census = synthetic_census(admitted, {"anchor": agreed}, family_sizes)
    assert {claim.id: review_id for claim, review_id in census} == {
        "original": "anchor",
        "shared": "shared",
        "additional": "additional",
    }
    samples = {
        "pilot": ["anchor"],
        "fixed": [{"baseline": {"id": "anchor"}, "current": agreed.anchor()}],
        "fresh": [{"id": "shared"}],
        "synthetic_census": [{"review_id": review_id} for _, review_id in census],
    }
    assert planned_batches(samples) == {
        "pilot": ["anchor", "shared"],
        "batch-01": ["additional"],
    }
    with pytest.raises(ValueError, match="family census"):
        synthetic_census(admitted, {}, {"volley": 2, "timing": 1})


def test_v2_mixture_rejects_shard_admission_from_another_audit_level(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "training"
    directory.mkdir()
    current = []
    shards: dict[str, dict[str, Any]] = {}
    source_text = "The ball reaches the court before contact."
    for kind, layer in (("natural", "verified_knowledge"), ("synthetic", "synthetic")):
        row = TrainingRow.model_validate(
            {
                "id": kind,
                "text": source_text,
                "source_ids": ("source",),
                "sport": "tennis",
                "language": "en",
                "topic_path": ("tennis", "stroke", "bounce"),
                "data_type": kind,
                "license": "fixture",
                "quality_status": "approved",
                "content_hash": sha256(source_text.encode()).hexdigest(),
                "split": "train",
                "admission_layer": layer,
                "audit_level": "full_gate",
            }
        )
        file = directory / f"{kind}.jsonl"
        file.write_text(row.model_dump_json() + "\n")
        shards[file.name] = {
            "sha256": sha256(file.read_bytes()).hexdigest(),
            "split": "train",
            "row_admissions": {
                row.id: {"admission_layer": layer, "audit_level": "full_gate"}
            },
        }
        current.append(row)
    training_manifest = {
        "schema_version": "domain_corpus.training.v2",
        "version": "revision",
        "shards": shards,
        "audit_artifacts_sha256": {"retention-ledger": "0" * 64},
    }
    mixture = {
        "schema_version": "domain_corpus.mixture.v2",
        "mixture": "M",
        "split": "train",
        "shards": {file: row["sha256"] for file, row in shards.items()},
        "row_provenance": {
            row.id: {"content_hash": row.content_hash, "source_ids": ["source"]}
            for row in current
        },
    }
    verified = _load_mixture(
        tmp_path, "M", mixture, TrainingManifest.model_validate(training_manifest)
    )
    assert verified.rows == tuple(current)
    shards["synthetic.jsonl"]["row_admissions"]["synthetic"]["audit_level"] = (
        "group_sampled"
    )
    with pytest.raises(ValueError, match="unexpected row admission"):
        _load_mixture(
            tmp_path, "M", mixture, TrainingManifest.model_validate(training_manifest)
        )


def _comparison_report(version: str, *, before: bool) -> dict[str, Any]:
    scores = {
        "lost": "fail" if before else "missing",
        "kept": "pass" if before else "fail",
    }
    known_gates = dict.fromkeys(GATES, "pass")
    outcomes = {
        "kept": {
            "gates": {**known_gates, "source_support": "pass" if before else "fail"}
        }
    }
    mixture = {
        "total": {"D_m": {}},
        "required_cells": {
            "cells": [
                {
                    "sport": "tennis",
                    "cell": "bounce",
                    "training_linked_source_floor": not before,
                }
            ],
            "training_linked_source_floor": {},
        },
        "redundancy": {},
        "recorded_retention": {},
    }
    return {
        "release": {
            "tokenizer": {"repo_id": "Qwen/Qwen3.5-4B"},
            "manifest_sha256": {"training": version},
            "mixtures": {"N": mixture, "M": mixture},
        },
        "audit": {
            "version": version,
            "rubric": RUBRIC_V2,
            "rubric_sha256": {"RUBRIC.md": "pinned"},
            "samples_sha256": version,
            "fixed_anchors_sha256": "anchors",
            "fresh_case_ids": [f"{version}-{i}" for i in range(24)],
            "fixed_accuracy": dict.fromkeys(
                ("union", "N", "M"),
                {
                    "numerator": int(before),
                    "denominator": 2,
                    "cases": scores,
                },
            ),
            "agreement": {},
            "gates_admitted": {},
            "synthetic_scores": {},
            "unadjudicated_cases": [],
            "case_outcomes": outcomes,
            "critical_admitted_cases": {"lost": {}} if before else {"kept": {}},
        },
    }


def test_revision_comparison_keeps_deleted_critical_and_gate_regressions() -> None:
    before = _comparison_report("old", before=True)
    after = _comparison_report("new", before=False)
    delta = compare_reviews(before, after, kind="revision")
    assert delta["fixed_accuracy"]["union"]["transitions"] == {
        "fail:missing": 1,
        "pass:fail": 1,
    }
    assert delta["critical_admitted"]["unresolved_or_unpaired_prior_cases"] == ["lost"]
    assert delta["critical_admitted"]["verified_fixed_without_critical"] == []
    assert delta["fixed_gate_regressions"] == {"kept": {"source_support": "fail"}}
    assert delta["mixtures"]["N"]["newly_met_cells"] == [("tennis", "bounce")]
    after["audit"]["fresh_case_ids"][0] = before["audit"]["fresh_case_ids"][0]
    with pytest.raises(ValueError, match="disjoint fresh cases"):
        compare_reviews(before, after, kind="revision")


def test_rubric_comparison_requires_the_same_original_sample() -> None:
    before = _comparison_report("old", before=True)
    after = _comparison_report("old", before=False)
    before["audit"]["rubric"] = RUBRIC
    assert compare_reviews(before, after, kind="rubric")["kind"] == "rubric"
    after["audit"]["samples_sha256"] = "other sample"
    with pytest.raises(ValueError, match="same v1 sample"):
        compare_reviews(before, after, kind="rubric")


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
