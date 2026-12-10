"""Count independently referenced facts and propagate recorded blocking roots."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from graphlib import TopologicalSorter
from typing import Any

from src.tennis_scene.analytics.facts.contracts import (
    Chain,
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
)
from src.tennis_scene.analytics.facts.policy import GroupKey, group_fields, group_key

DEFAULT_SCORED_SPLITS = frozenset(("train", "val"))
AUDIT_VERSION = "analytics_fact_audit.v1"


class ReferenceStatus(StrEnum):
    INDEPENDENT = "independent"
    MISSING = "reference_missing"
    SAME_SOURCE = "reference_same_source"
    UNRESOLVED = "reference_unresolved"


@dataclass(frozen=True)
class Witness:
    value: Any
    source: str
    evidence: dict[str, Any]


@dataclass(frozen=True)
class Reference:
    status: ReferenceStatus
    witnesses: tuple[Witness, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class Judgment:
    reference: Reference
    correct: bool | None = None


def comparison_value(kind: FactKind, value: Any) -> Any:
    if kind == FactKind.LANDING_RESULT and value in (
        "out_long",
        "out_wide",
        "out_both",
    ):
        return "out"
    return value


def choose_reference(
    kind: FactKind,
    witnesses: Sequence[Witness],
    *,
    same_source: bool,
    interval: bool = False,
    unresolved: str | None = None,
) -> Reference:
    evidence = tuple(witnesses)
    if unresolved:
        return Reference(ReferenceStatus.UNRESOLVED, evidence, unresolved)
    if not evidence:
        return Reference(ReferenceStatus.MISSING)
    first = comparison_value(kind, evidence[0].value)
    if not interval and any(
        comparison_value(kind, item.value) != first for item in evidence
    ):
        return Reference(
            ReferenceStatus.UNRESOLVED, evidence, "conflicting_reference_values"
        )
    status = ReferenceStatus.SAME_SOURCE if same_source else ReferenceStatus.INDEPENDENT
    return Reference(status, evidence)


def judge(
    record: FactRecord,
    reference: Reference,
    normalize: Callable[[FactRecord, Any], Any] | None = None,
) -> Judgment:
    value = record.prediction.value if record.prediction is not None else record.value
    if value is None or reference.status != ReferenceStatus.INDEPENDENT:
        return Judgment(reference)
    normalized = normalize(record, value) if normalize else value
    if normalized is None:
        return Judgment(
            replace(
                reference,
                status=ReferenceStatus.UNRESOLVED,
                reason="anonymous_identity_mapping_unresolved",
            )
        )
    result = comparison_value(record.kind, normalized)
    return Judgment(
        reference,
        all(
            result == comparison_value(record.kind, item.value)
            for item in reference.witnesses
        ),
    )


def _root_impact(ledger: FactLedger) -> list[dict[str, Any]]:
    held = {row.id: row for row in ledger.records if row.decision == Decision.HELD}
    graph = {key: held[key].blocking_dependencies for key in sorted(held)}
    roots_of: dict[str, frozenset[str]] = {}
    reachable: Counter[str] = Counter()
    sole_root: Counter[str] = Counter()
    for key in TopologicalSorter(graph).static_order():
        blockers = graph[key]
        if blockers:
            roots = frozenset().union(*(roots_of[parent] for parent in blockers))
            reachable.update(roots)
            if len(roots) == 1:
                sole_root.update(roots)
        else:
            roots = frozenset((key,))
        roots_of[key] = roots
    return [
        {
            "record_id": key,
            "clip_id": row.subject.clip_id,
            "split": row.subject.split,
            "kind": row.kind,
            "hold_reason": row.hold_reason,
            "downstream_unblocked": sole_root[key],
            "downstream_reachable": reachable[key],
        }
        for key, row in sorted(held.items())
        if row.chain == Chain.ROOT
    ]


def _counts(
    rows: Sequence[FactRecord],
    judgments: Mapping[str, Judgment],
    duplicate_clips: set[str],
    duplicate_scores: set[str],
    *,
    scored: bool,
) -> dict[str, Any]:
    counts: dict[str, Any] = {
        "count": len(rows),
        "root": sum(row.chain == Chain.ROOT for row in rows),
        "inherited": sum(row.chain == Chain.INHERITED for row in rows),
        "duplicate_clip_records": sum(row.id in duplicate_clips for row in rows),
    }
    if not scored:
        return counts
    statuses: Counter[ReferenceStatus] = Counter()
    counts.update(
        {
            "held_prediction_correct": 0,
            "held_prediction_wrong": 0,
            "held_prediction_evaluated": 0,
            "held_without_prediction_with_reference": 0,
            "confirmed_correct": 0,
            "confirmed_wrong": 0,
            "confirmed_evaluated": 0,
            "duplicate_score_records": 0,
        }
    )
    for row in rows:
        result = judgments.get(row.id)
        if result is None:
            continue
        if row.id in duplicate_scores:
            counts["duplicate_score_records"] += 1
            continue
        statuses[result.reference.status] += 1
        if result.reference.status != ReferenceStatus.INDEPENDENT:
            continue
        if result.correct is None:
            counts["held_without_prediction_with_reference"] += 1
        else:
            key = "held_prediction" if row.decision == Decision.HELD else "confirmed"
            counts[f"{key}_evaluated"] += 1
            counts[f"{key}_{'correct' if result.correct else 'wrong'}"] += 1
    counts["reference_available"] = statuses[ReferenceStatus.INDEPENDENT]
    for status in ReferenceStatus:
        if status != ReferenceStatus.INDEPENDENT:
            counts[status] = statuses[status]
    return counts


def _physical_facts(
    records: Sequence[FactRecord], *, by_hold_group: bool = False
) -> dict[tuple[int, FactKind, str, GroupKey | None], list[FactRecord]]:
    physical = defaultdict(list)
    for row in records:
        subject = row.subject
        group = group_key(row) if by_hold_group else None
        physical[subject.match_context_id, row.kind, subject.identity_key, group].append(row)
    return physical


def _clip_order(row: FactRecord) -> tuple[int, str, int]:
    split_order = {"train": 0, "val": 1, "test": 2}
    return (
        split_order.get(row.subject.split, 3),
        row.subject.clip_id,
        row.subject.clip_db_id,
    )


def _score_order(row: FactRecord) -> tuple[int, bool, bool, str, int, str]:
    split, name, clip = _clip_order(row)
    return (
        split,
        row.decision != Decision.CONFIRMED,
        row.value is None and row.prediction is None,
        name,
        clip,
        row.id,
    )


def duplicate_scores(
    records: Sequence[FactRecord],
    judgments: Mapping[str, Judgment],
    *,
    by_hold_group: bool = False,
) -> set[str]:
    duplicates: set[str] = set()
    for copies in _physical_facts(records, by_hold_group=by_hold_group).values():
        eligible = [
            row
            for row in copies
            if row.id in judgments
            and judgments[row.id].reference.status == ReferenceStatus.INDEPENDENT
        ]
        if len(eligible) > 1:
            representative = min(eligible, key=_score_order).id
            duplicates.update(row.id for row in eligible if row.id != representative)
    return duplicates


def _duplicate_clips(ledger: FactLedger) -> set[str]:
    duplicates: set[str] = set()
    for copies in _physical_facts(ledger.records).values():
        if len(copies) > 1:
            canonical = min(copies, key=_clip_order).subject.clip_db_id
            duplicates.update(row.id for row in copies if row.subject.clip_db_id != canonical)
    return duplicates


def _hold_origins(
    held: Sequence[FactRecord],
    judgments: Mapping[str, Judgment],
    clip_dups: set[str],
    scored_splits: frozenset[str],
) -> dict[str, Any]:
    by_cause: dict[tuple[FactKind, str], list[FactRecord]] = defaultdict(list)
    coverage: dict[str, Counter[str]] = defaultdict(Counter)
    for row in held:
        split = row.subject.split
        if row.hold_origin is None:
            assert row.hold_origin_missing_reason is not None
            coverage[split][row.hold_origin_missing_reason] += 1
        else:
            coverage[split]["available"] += 1
            for reason in row.hold_origin.upstream_reason_codes:
                by_cause[row.kind, reason].append(row)
    groups = []
    for (kind, cause), rows in sorted(by_cause.items()):
        duplicates = duplicate_scores(rows, judgments)
        by_split: dict[str, list[FactRecord]] = defaultdict(list)
        for row in rows:
            by_split[row.subject.split].append(row)
        for split, samples in sorted(by_split.items()):
            scored = split in scored_splits
            counts = _counts(samples, judgments, clip_dups, duplicates, scored=scored)
            if scored:
                evaluated = counts["held_prediction_evaluated"]
                counts["held_prediction_accuracy"] = (
                    counts["held_prediction_correct"] / evaluated if evaluated else None
                )
            groups.append({"split": split, "kind": kind, "upstream_reason_code": cause, **counts})
    return {
        "held_origin_groups": groups,
        "hold_origin_coverage": [
            {
                "split": split,
                "held": counts.total(),
                "available": counts["available"],
                "missing_by_reason": {code: count for code, count in sorted(counts.items()) if code != "available"},
            }
            for split, counts in sorted(coverage.items())
        ],
    }


def summarize(
    ledger: FactLedger,
    references: Mapping[str, Reference],
    clip_counts: Mapping[str, int],
    *,
    scored_splits: frozenset[str] = DEFAULT_SCORED_SPLITS,
    qa_exclusions: Mapping[str, Sequence[str]] | None = None,
    normalize: Callable[[FactRecord, Any], Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Judgment]]:
    judgments = {
        row.id: judge(
            row, references.get(row.id, Reference(ReferenceStatus.MISSING)), normalize
        )
        for row in ledger.records
        if row.subject.split in scored_splits
        and row.decision != Decision.NOT_APPLICABLE
    }
    clip_dups = _duplicate_clips(ledger)
    score_dups = duplicate_scores(ledger.records, judgments)
    groups = defaultdict(list)
    qa_groups = defaultdict(list)
    held_groups: dict[tuple[str, GroupKey], list[FactRecord]] = defaultdict(list)
    held = []
    for row in ledger.records:
        split = row.subject.split
        groups[
            split, row.kind, row.decision, row.hold_reason or row.exclusion_reason or ""
        ].append(row)
        if row.decision == Decision.HELD:
            held.append(row)
            held_groups[split, group_key(row)].append(row)
        for reason in (qa_exclusions or {}).get(row.id, ()):
            qa_groups[split, reason].append(row)
    held_dups = duplicate_scores(held, judgments, by_hold_group=True)
    report = {
        "schema_version": AUDIT_VERSION,
        "scope": asdict(ledger.scope),
        "clips_by_split": dict(clip_counts),
        "scored_splits": sorted(scored_splits),
        **_hold_origins(held, judgments, clip_dups, scored_splits),
        "groups": [
            {
                "split": split,
                "kind": kind,
                "decision": decision,
                "reason": reason or None,
                **_counts(
                    rows,
                    judgments,
                    clip_dups,
                    score_dups,
                    scored=split in scored_splits,
                ),
            }
            for (split, kind, decision, reason), rows in sorted(groups.items())
        ],
        "held_prediction_groups": [
            {
                "split": split,
                **group_fields(key),
                **_counts(rows, judgments, clip_dups, held_dups, scored=split in scored_splits),
            }
            for (split, key), rows in sorted(
                held_groups.items(),
                key=lambda item: (item[0][0], *item[0][1][:2], item[0][1][2] or ""),
            )
        ],
        "roots": _root_impact(ledger),
        "qa_exclusions": [
            {
                "split": split,
                "reason": reason,
                **_counts(
                    rows,
                    judgments,
                    clip_dups,
                    score_dups,
                    scored=split in scored_splits,
                ),
            }
            for (split, reason), rows in sorted(qa_groups.items())
        ],
    }
    return report, judgments
