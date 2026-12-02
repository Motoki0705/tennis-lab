"""Summarize independent corpus judgments and source-level adjudication."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from src.utils.io import load_json

from .evaluation_exclusion import file_hash
from .retention import FACT_FIELDS
from .review_judges import (
    AXES,
    GATES,
    RUBRIC,
    Vote,
    agreement,
    judge_cost,
    planned_batches,
    read_pair,
    rubric_pins,
)
from .review_release import MIXTURES, Release, digest_text, ratio
from .schemas import Citation, CorpusRecord, NonEmpty

Accuracy = Literal["pass", "fail", "missing", "unverified"]


class LedgerCheck(CorpusRecord):
    status: Literal["present", "absent", "unverified"]
    ids: tuple[NonEmpty, ...]

    def model_post_init(self, context: Any) -> None:
        if (self.status == "present") != bool(self.ids):
            raise ValueError("only present source facts can link to ledger IDs")


class Decision(CorpusRecord):
    vote: Vote
    reason: NonEmpty
    eligibility: Literal["eligible", "ineligible", "unverified"]
    ledger_checks: tuple[LedgerCheck, ...]

    def model_post_init(self, context: Any) -> None:
        if len(self.ledger_checks) != len(self.vote.source_facts):
            raise ValueError("each source fact must have its own ledger check")
        if self.eligibility == "eligible" and any(
            gate != "pass" for gate in self.vote.gates.values()
        ):
            raise ValueError("claim cannot be eligible without passing all gates")


def _ledger_with_text(release: Release) -> dict[str, Any]:
    statements = {
        f"{key}.{field}.{i}": statement
        for key, item in release.knowledge_items.items()
        for field in FACT_FIELDS
        for i, statement in enumerate(getattr(item, field))
    }
    evidence = {}
    for key, entry in release.ledger["facts"].items():
        statement = statements[key]
        if digest_text(statement) != entry["statement_sha256"]:
            raise ValueError(f"ledger statement changed after release: {key}")
        evidence[key] = {**entry, "statement": statement}
    return evidence


def collect_votes(
    release: Release, work: Path, sample: dict[str, Any]
) -> dict[str, Any]:
    first: dict[str, Vote] = {}
    second: dict[str, Vote] = {}
    receipts = {}
    unpaired = {}
    fixed_rubric = None
    for group, ids in planned_batches(sample).items():
        base = work / "judges" / group
        paths = [base / role / "result.json" for role in ("judge-1", "judge-2")]
        if not all(path.is_file() for path in paths):
            unpaired[group] = ids
            continue
        if any(load_json(path)["result"] != "completed" for path in paths):
            unpaired[group] = ids
            continue
        a, b = read_pair(base, ids)
        rubric = rubric_pins(base)
        if fixed_rubric is not None and rubric != fixed_rubric:
            raise ValueError(f"paired batches use different rubrics: {group}")
        fixed_rubric = rubric
        if first.keys() & a.keys():
            raise ValueError(f"audit claim was repeated across paired batches: {group}")
        first.update(a)
        second.update(b)
        receipts[group] = {
            role: {
                "run_sha256": file_hash(base / role / "result.json"),
                "judgment_sha256": file_hash(base / role / "final.md"),
            }
            for role in ("judge-1", "judge-2")
        }
    return {
        "rubric": RUBRIC,
        "rubric_sha256": fixed_rubric,
        "version": release.version,
        "samples_sha256": file_hash(work / "samples.json"),
        "receipts": receipts,
        "unpaired_batches": unpaired,
        "judge_cost": judge_cost(work, snapshot=True),
        "comparison": agreement(first, second),
        "judgments": {
            key: [
                first[key].model_dump(mode="json"),
                second[key].model_dump(mode="json"),
            ]
            for key in first
        },
        "ledger_facts": _ledger_with_text(release),
    }


def load_adjudication(
    path: Path, ballots: dict[str, Any], packets: dict[str, Any], ballot_hash: str
) -> dict[str, Decision]:
    result = load_json(path)
    if result["ballots_sha256"] != ballot_hash:
        raise ValueError("adjudication refers to a different independent ballot set")
    decisions: dict[str, Decision] = {}
    for raw in result["decisions"]:
        decision = Decision.model_validate(raw)
        key = decision.vote.id
        if key in decisions or key not in ballots["judgments"]:
            raise ValueError(f"missing dual votes or duplicate adjudication: {key}")
        for fact, link in zip(
            decision.vote.source_facts, decision.ledger_checks, strict=True
        ):
            primary = packets["primary_source_sections"].get(
                fact.citation.source_id, {}
            )
            if fact.citation.locator not in primary:
                raise ValueError(f"no staged primary evidence for inventory: {key}")
            for ledger_id in link.ids:
                saved = ballots["ledger_facts"][ledger_id]
                if saved["field"] != fact.kind or fact.citation not in {
                    Citation.model_validate(c) for c in saved["citations"]
                }:
                    raise ValueError(
                        f"ledger link uses a different field or location: {key}"
                    )
        decisions[key] = decision
    return decisions


def accuracy(
    record: dict[str, Any], decision: Decision | None, mixture: str | None
) -> Accuracy:
    current = record["current"]
    if record["alignment"] == "ambiguous":
        return "unverified"
    if current is None or (mixture is not None and mixture not in current["mixtures"]):
        return "missing"
    if decision is None:
        return "unverified"
    vote = decision.vote
    if vote.alignment == "different_claim":
        return "missing"
    if vote.alignment == "unverified":
        return "unverified"
    support = vote.gates["source_support"]
    facts = {fact.retained for fact in vote.source_facts}
    if support == "fail" or "fail" in facts:
        return "fail"
    if (
        support == "unverified"
        or "unverified" in facts
        or not vote.source_inventory_complete
    ):
        return "unverified"
    return "pass"


def _accuracy(
    records: Iterable[dict[str, Any]],
    decisions: Mapping[str, Decision],
    mixture: str | None,
) -> dict[str, Any]:
    matching = {
        r["baseline"]["id"]: accuracy(r, decisions.get(r["baseline"]["id"]), mixture)
        for r in records
        if mixture is None or mixture in r["baseline"]["mixtures"]
    }
    counts = Counter(matching.values())
    return {
        **ratio(counts["pass"], len(matching)),
        "counts": dict(counts),
        "cases": matching,
    }


def _inventory(
    cases: Mapping[str, Any], decisions: Mapping[str, Decision]
) -> dict[str, Any]:
    checks = Counter(
        (fact.kind, check.status)
        for decision in decisions.values()
        for fact, check in zip(
            decision.vote.source_facts, decision.ledger_checks, strict=True
        )
    )
    anchored = {
        (key, cite["source_id"], cite["locator"])
        for key, case in cases.items()
        for cite in case["citations"]
    }
    complete = {
        key
        for key, decision in decisions.items()
        if decision.vote.source_inventory_complete
    }
    covered = {key for key, _, _ in anchored if key in complete}
    return {
        "case_locator_pairs_in_scope": len(anchored),
        "unique_locators_in_scope": len({(source, loc) for _, source, loc in anchored}),
        "case_locator_pairs_unchecked": sum(
            key not in complete for key, _, _ in anchored
        ),
        "cases_lacking_a_source_locator": len(
            cases.keys() - {key for key, _, _ in anchored}
        ),
        "cases_with_completed_inventory": len(covered),
        "case_fact_occurrences": {
            field: {
                status: checks[(field, status)]
                for status in ("present", "absent", "unverified")
            }
            for field in FACT_FIELDS
        },
    }


def _filter_errors(
    anchors: Mapping[str, dict[str, Any]], decisions: Mapping[str, Decision]
) -> dict[str, Any]:
    cases: dict[str, list[str]] = {
        "true_positive": [],
        "true_negative": [],
        "false_positive": [],
        "false_negative": [],
        "unverified": [],
        "composition_controls": [],
    }
    for key, record in anchors.items():
        if record["disposition"] == "composition":
            cases["composition_controls"].append(key)
            continue
        decision = decisions.get(key)
        if decision is None or decision.eligibility == "unverified":
            cases["unverified"].append(key)
            continue
        rejected = record["disposition"] != "admitted"
        ineligible = decision.eligibility == "ineligible"
        category = ("true_" if rejected == ineligible else "false_") + (
            "positive" if rejected else "negative"
        )
        cases[category].append(key)
    return {name: {"count": len(ids), "cases": ids} for name, ids in cases.items()}


def summarize_review(
    sample: dict[str, Any],
    packets: dict[str, Any],
    ballots: dict[str, Any],
    decisions: Mapping[str, Decision],
    *,
    adjudication_sha256: str,
) -> dict[str, Any]:
    fixed, fresh = sample["fixed"], sample["fresh"]
    anchors = {
        item["baseline"]["id"]: item["current"] for item in fixed if item["current"]
    } | {item["id"]: item for item in fresh}
    admitted = {
        key for key, anchor in anchors.items() if anchor["disposition"] == "admitted"
    }
    synthetic = {
        key: d
        for key, d in decisions.items()
        if key in admitted and anchors[key]["kind"] == "synthetic"
    }
    outcomes = {
        key: {
            "gate_differences": [
                g for g in GATES if votes[0]["gates"][g] != votes[1]["gates"][g]
            ],
            "score_differences": [
                axis
                for axis in AXES
                if votes[0]["scores"][axis] != votes[1]["scores"][axis]
            ],
            "adjudication": decisions[key].reason if key in decisions else None,
        }
        for key, votes in ballots["judgments"].items()
    }
    return {
        "rubric": RUBRIC,
        "rubric_sha256": ballots["rubric_sha256"],
        "version": sample["version"],
        "samples_sha256": ballots["samples_sha256"],
        "fixed_anchors_sha256": sample["fixed_anchors_sha256"],
        "adjudication_sha256": adjudication_sha256,
        "fixed_accuracy": {
            "union": _accuracy(fixed, decisions, None),
            **{name: _accuracy(fixed, decisions, name) for name in MIXTURES},
        },
        "agreement": ballots["comparison"],
        "adjudication": outcomes,
        "unadjudicated_cases": sorted(anchors.keys() - decisions.keys()),
        "gates_admitted": {
            gate: {
                status: sum(
                    (
                        decisions[key].vote.gates[gate]
                        if key in decisions
                        else "unverified"
                    )
                    == status
                    for key in admitted
                )
                for status in ("pass", "fail", "unverified")
            }
            for gate in GATES
        },
        "critical_admitted_cases": {
            key: {
                "reason": d.vote.critical_reason,
                "citations": anchors[key]["citations"],
                "mixtures": anchors[key]["mixtures"],
            }
            for key, d in decisions.items()
            if key in admitted and d.vote.critical_reason
        },
        "synthetic_scores": {
            "admitted_sampled": sum(
                anchors[key]["kind"] == "synthetic" for key in admitted
            ),
            "adjudicated": len(synthetic),
            "distribution": {
                axis: dict(
                    Counter(str(d.vote.scores[axis]) for d in synthetic.values())
                )
                for axis in AXES
            },
        },
        "corpus_filter_errors": _filter_errors(anchors, decisions),
        "source_ledger_completeness": _inventory(packets["cases"], decisions),
    }
