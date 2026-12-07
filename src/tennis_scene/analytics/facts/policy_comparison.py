"""Compare admitted records with the audit's independent references."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict

from src.tennis_scene.analytics.export import Record
from src.tennis_scene.analytics.facts.audit import Judgment, duplicate_scores
from src.tennis_scene.analytics.facts.contracts import FactKind, FactLedger
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.readings import (
    Admission,
    ReadingMode,
    unknown_groups,
)

COMPARISON_VERSION = "analytics_fact_policy_comparison.v1"


def compare_readings(
    ledger: FactLedger,
    policy: FactPolicy,
    assessed: dict[str, Admission],
    judgments: Mapping[str, Judgment],
    scored_splits: frozenset[str],
    audit_sha256: str,
) -> Record:
    splits_and_kinds = sorted({(row.subject.split, row.kind) for row in ledger.records})
    groups = []
    unblocked: list[Record] = []
    for mode in ReadingMode:
        selected = [row for row in ledger.records if assessed[row.id].admits(mode)]
        selected_ids = {row.id for row in selected}
        duplicates = duplicate_scores(selected, judgments)
        counts: Counter[tuple[str, FactKind]] = Counter()
        evaluated: Counter[tuple[str, FactKind]] = Counter()
        wrong: Counter[tuple[str, FactKind]] = Counter()
        for row in selected:
            key = row.subject.split, row.kind
            counts[key] += 1
            judgment = judgments.get(row.id)
            if (
                judgment is not None
                and judgment.correct is not None
                and row.id not in duplicates
            ):
                evaluated[key] += 1
                wrong[key] += not judgment.correct
        for split, kind in splits_and_kinds:
            groups.append(
                {
                    "split": split,
                    "kind": kind,
                    "mode": mode,
                    "adopted": counts[split, kind],
                    **(
                        {
                            "evaluated": evaluated[split, kind],
                            "wrong": wrong[split, kind],
                        }
                        if split in scored_splits
                        else {}
                    ),
                }
            )
        downstream = defaultdict(list)
        for row in ledger.records:
            if (
                row.id not in selected_ids
                and row.blocking_dependencies
                and selected_ids.issuperset(row.blocking_dependencies)
            ):
                downstream[row.subject.split, row.kind].append(row.id)
        unblocked.extend(
            {
                "split": split,
                "kind": kind,
                "mode": mode,
                "count": len(ids),
                "record_ids": sorted(ids),
            }
            for (split, kind), ids in sorted(downstream.items())
        )
    return {
        "schema_version": COMPARISON_VERSION,
        "scope": asdict(ledger.scope),
        "policy_sha256": policy.sha256,
        "audit_sha256": audit_sha256,
        "scored_splits": sorted(scored_splits),
        "groups": groups,
        "downstream_with_adopted_blockers": unblocked,
        "diagnostics": {"unknown_groups": unknown_groups(ledger.records, assessed)},
    }
