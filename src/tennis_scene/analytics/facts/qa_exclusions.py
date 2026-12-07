"""Summarize the actual video question planner's exclusions by fact ID."""

from __future__ import annotations

from collections import defaultdict

from src.tasks.event_vlm.db_qa.questions import plan_questions
from src.tennis_scene.analytics.facts.context import Tables
from src.tennis_scene.analytics.facts.contracts import FactLedger
from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.facts.readings import ReadingMode, read_view


def qa_exclusion_reasons(
    ledger: FactLedger,
    tables: Tables,
    gt_release_id: int | None,
    policy: FactPolicy | None = None,
) -> dict[str, tuple[str, ...]]:
    mode = ReadingMode.TEACHER if policy is not None else ReadingMode.STRICT
    reading = read_view(ledger, mode, policy)
    adopted_ids = {entry.original.id for entry in reading.records}
    plan = plan_questions(tables, ledger, reading, gt_release_id)
    by_fact: dict[str, set[str]] = defaultdict(set)
    for exclusion in plan.exclusions:
        for fact in exclusion.facts:
            reason = exclusion.reason
            if fact.id not in adopted_ids:
                reason = fact.hold_reason or fact.exclusion_reason or reason
            by_fact[fact.id].add(f"{exclusion.key.question_type}/{reason}")
    return {key: tuple(sorted(reasons)) for key, reasons in by_fact.items()}
