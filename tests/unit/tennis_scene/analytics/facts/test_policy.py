from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from src.tennis_scene.analytics.export import Record, json_export_bytes
from src.tennis_scene.analytics.facts.audit import (
    Judgment,
    Reference,
    ReferenceStatus,
    Witness,
    summarize,
)
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Chain,
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
    FactSource,
    FactSubject,
    MissingPrediction,
    Scope,
    SourceKind,
)
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    Thresholds,
    derive_policy,
)
from src.tennis_scene.analytics.facts.policy_comparison import compare_readings
from src.tennis_scene.analytics.facts.readings import (
    ReadingMode,
    admissions,
    read_view,
)

SCOPE = {"owner_team_id": 1, "ingest_run_id": 1, "match_context_id": 1}
INPUTS = {"ingest": {"input_mode": "auto", "benchmark_sha256": "a" * 64}}


def _group(
    source: str | None,
    correct: int,
    wrong: int,
    *,
    split: str = "train",
    reason: str = "contact_probable",
) -> Record:
    return {
        "kind": "contact_kind",
        "hold_reason": reason,
        "prediction_source_kind": source,
        "split": split,
        "count": max(correct + wrong, 1),
        "held_prediction_evaluated": correct + wrong,
        "held_prediction_correct": correct,
        "held_prediction_wrong": wrong,
    }


def _audit(*groups: Record) -> bytes:
    payload: bytes = json_export_bytes(
        {
            "scope": SCOPE,
            "scored_splits": ["train", "val"],
            "inputs": INPUTS,
            "held_prediction_groups": groups,
        }
    )
    return payload


def test_policy_uses_only_train_and_separates_source_kinds_at_thresholds() -> None:
    raw = _audit(
        _group("rule", 9, 1),
        _group("rule", 0, 10, split="val"),
        _group("annotation", 6, 4),
        _group("model", 7, 3),
        _group("rule", 1, 8, reason="low_sample"),
        _group("rule", 1, 0, reason="val_only", split="val"),
        _group("annotation", 0, 0, reason="unmeasured"),
        _group(None, 0, 0, reason="no_prediction"),
    )
    payload = derive_policy(raw)
    assert payload == derive_policy(raw)
    document = json.loads(payload)
    assert document["audit_sha256"] == sha256(raw).hexdigest()
    assert document["thresholds"] == {
        "relax_min_accuracy": 0.9,
        "reject_below_accuracy": 0.7,
        "min_comparisons": 10,
    }
    assert FactPolicy.load(payload).decisions == {
        ("contact_kind", "contact_probable", "rule"): "relax",
        ("contact_kind", "contact_probable", "annotation"): "reject",
        ("contact_kind", "contact_probable", "model"): "estimate",
        ("contact_kind", "low_sample", "rule"): "estimate",
        ("contact_kind", "unmeasured", "annotation"): None,
        ("contact_kind", "no_prediction", None): None,
    }
    changed = FactPolicy.load(derive_policy(raw, Thresholds(0.95, 0.5, 9)))
    assert changed.decisions["contact_kind", "contact_probable", "rule"] == "estimate"
    assert changed.decisions["contact_kind", "low_sample", "rule"] == "reject"


def _record(
    row: int,
    source_kind: SourceKind,
    *,
    reason: str = "contact_probable",
    dependencies: tuple[str, ...] = (),
    value: str | None = "shot",
    confirmed: bool = False,
) -> FactRecord:
    source = FactSource("ball_events", row, source_kind, "kind")
    subject = FactSubject(1, 1, "clip_1", "train", f"event/{row}")
    if confirmed:
        return FactRecord(
            FactKind.CONTACT_KIND, subject, source, Decision.CONFIRMED, value=value
        )
    candidates = (Candidate(value, source),) if value is not None else ()
    return FactRecord(
        FactKind.CONTACT_KIND,
        subject,
        source,
        Decision.HELD,
        prediction=candidates[0] if candidates else None,
        candidates=candidates,
        hold_reason=reason,
        hold_origin_missing_reason="source_evidence_unavailable",
        prediction_missing_reason=None
        if candidates
        else MissingPrediction.NO_CANDIDATE,
        dependencies=dependencies,
        blocking_dependencies=dependencies,
        chain=Chain.INHERITED if dependencies else Chain.ROOT,
    )


def test_readings_keep_original_decisions_and_only_adopt_each_held_fact_on_its_own_merits() -> (
    None
):
    strict = _record(1, SourceKind.RULE, value="bounce", confirmed=True)
    relaxed = _record(2, SourceKind.RULE)
    estimated = _record(3, SourceKind.MODEL, dependencies=(relaxed.id,))
    rejected = _record(4, SourceKind.ANNOTATION)
    unmeasured = _record(5, SourceKind.RULE, reason="unmeasured")
    unknown = _record(6, SourceKind.VLM)
    downstream = _record(
        7,
        SourceKind.RULE,
        reason="depends_on_contact",
        dependencies=(relaxed.id,),
        value=None,
    )
    still_blocked = _record(
        8,
        SourceKind.RULE,
        reason="depends_on_contact",
        dependencies=(relaxed.id, unmeasured.id),
        value=None,
    )
    ledger = FactLedger(
        Scope(1, 1, 1),
        (
            strict,
            relaxed,
            estimated,
            rejected,
            unmeasured,
            unknown,
            downstream,
            still_blocked,
        ),
        INPUTS["ingest"],
    )
    policy = FactPolicy.load(
        derive_policy(
            _audit(
                _group("rule", 9, 1),
                _group("model", 7, 3),
                _group("annotation", 6, 4),
                _group("rule", 0, 0, reason="unmeasured"),
                _group(None, 0, 0, reason="depends_on_contact"),
            )
        )
    )

    by_mode = {mode: read_view(ledger, mode, policy) for mode in ReadingMode}
    assert tuple(row.original for row in by_mode[ReadingMode.STRICT].records) == (
        strict,
    )
    teacher = by_mode[ReadingMode.TEACHER].records
    assert tuple(row.original for row in teacher) == (strict, relaxed)
    assert teacher[1].to_record()["decision"] == "held"
    assert teacher[1].to_record()["adopted_value"] == "shot"
    assert teacher[1].admission.adoption_basis == "policy_relax"
    practical = by_mode[ReadingMode.PRACTICAL]
    assert tuple(row.original for row in practical.records) == (
        strict,
        relaxed,
        estimated,
        unmeasured,
    )
    assert tuple(row.admission.adoption_basis for row in practical.records) == (
        "confirmed",
        "policy_relax",
        "estimate",
        "unverified_estimate",
    )
    assert practical.records[-1].to_record()["policy"] == {
        "policy_sha256": policy.sha256,
        "policy_decision": None,
        "adoption_basis": "unverified_estimate",
        "reason": "unmeasured_group",
        "readings": ["practical"],
    }
    assert all(
        row.admission.policy_sha256 == policy.sha256 for row in practical.records
    )
    assert practical.unknown_groups == [
        {
            "split": "train",
            "kind": "contact_kind",
            "hold_reason": "contact_probable",
            "prediction_source_kind": "vlm",
            "count": 1,
        }
    ]
    with pytest.raises(ValueError, match="configuration"):
        read_view(
            replace(ledger, input_configuration={"input_mode": "annotated_sequence"}),
            ReadingMode.TEACHER,
            policy,
        )

    reference = Reference(
        ReferenceStatus.INDEPENDENT, (Witness("shot", "independent", {}),)
    )
    comparison = compare_readings(
        ledger,
        policy,
        admissions(ledger, policy),
        {strict.id: Judgment(reference, False), relaxed.id: Judgment(reference, True)},
        frozenset(("train", "val")),
        "b" * 64,
    )
    assert [
        (row["adopted"], row["evaluated"], row["wrong"]) for row in comparison["groups"]
    ] == [(1, 1, 1), (2, 2, 1), (4, 2, 1)]
    assert {
        row["mode"]: row["record_ids"]
        for row in comparison["downstream_with_adopted_blockers"]
    } == {
        "teacher": [estimated.id, downstream.id],
        "practical": [downstream.id, still_blocked.id],
    }


def test_audit_compares_each_prediction_source_and_deduplicates_copies_within_group() -> (
    None
):
    rule = _record(1, SourceKind.RULE)
    copy = replace(_record(2, SourceKind.RULE), subject=rule.subject)
    annotation = replace(
        _record(3, SourceKind.ANNOTATION, value="bounce"), subject=rule.subject
    )
    confirmed = replace(
        _record(4, SourceKind.MODEL, confirmed=True), subject=rule.subject
    )
    ledger = FactLedger(
        Scope(1, 1, 1), (rule, copy, annotation, confirmed), INPUTS["ingest"]
    )
    reference = Reference(
        ReferenceStatus.INDEPENDENT, (Witness("shot", "independent", {}),)
    )
    report, _ = summarize(
        ledger,
        dict.fromkeys((row.id for row in ledger.records), reference),
        {"train": 1},
    )
    groups = {
        row["prediction_source_kind"]: row for row in report["held_prediction_groups"]
    }
    assert groups["rule"]["held_prediction_correct"] == 1
    assert groups["rule"]["duplicate_score_records"] == 1
    assert groups["annotation"]["held_prediction_wrong"] == 1


def test_policy_rejects_another_identity_configuration_with_the_same_ingest_mode() -> (
    None
):
    raw = json.loads(_audit(_group("rule", 9, 1)))
    measured = {
        "input_mode": "annotated_sequence",
        "identity_condition": "match_default",
        "identity_links_sha256": "a" * 64,
        "derived_inputs_sha256": "b" * 64,
    }
    raw["inputs"]["ingest"] = measured
    policy = FactPolicy.load(derive_policy(json_export_bytes(raw)))
    record = _record(1, SourceKind.RULE)
    ledger = FactLedger(Scope(1, 1, 1), (record,), measured)
    assert len(read_view(ledger, ReadingMode.TEACHER, policy).records) == 1
    with pytest.raises(ValueError, match="configuration"):
        read_view(
            replace(
                ledger, input_configuration={**measured, "identity_condition": "gt_id"}
            ),
            ReadingMode.TEACHER,
            policy,
        )


def test_policy_rejects_another_statistics_view_of_the_same_ingest() -> None:
    raw = json.loads(_audit(_group("rule", 9, 1)))
    raw["inputs"]["statistics_mode"] = "reviewed_sequence"
    policy = FactPolicy.load(derive_policy(json_export_bytes(raw)))
    ledger = FactLedger(Scope(1, 1, 1), (_record(1, SourceKind.RULE),), raw["inputs"]["ingest"], "reviewed_sequence")
    assert read_view(ledger, ReadingMode.PRACTICAL, policy).records
    with pytest.raises(ValueError, match="statistics mode"):
        read_view(replace(ledger, statistics_mode="annotated_sequence"), ReadingMode.PRACTICAL, policy)
