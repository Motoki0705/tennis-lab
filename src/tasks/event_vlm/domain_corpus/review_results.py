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
    RUBRIC_V2,
    ReviewRubric,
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
        statement = entry["statement"] if release.is_v2 else statements[key]
        if digest_text(statement) != entry["statement_sha256"]:
            raise ValueError(f"ledger statement changed after release: {key}")
        evidence[key] = {**entry, "statement": statement}
    return evidence


def collect_votes(
    release: Release,
    work: Path,
    sample: dict[str, Any],
    rubric: ReviewRubric | None = None,
) -> dict[str, Any]:
    first: dict[str, Vote] = {}
    second: dict[str, Vote] = {}
    receipts = {}
    unpaired = {}
    fixed_rubric = None
    rubric_id = rubric.id if rubric else RUBRIC
    for group, ids in planned_batches(sample).items():
        base = work / "judges" / group
        paths = [base / role / "result.json" for role in ("judge-1", "judge-2")]
        if not all(path.is_file() for path in paths):
            unpaired[group] = ids
            continue
        if any(load_json(path)["result"] != "completed" for path in paths):
            unpaired[group] = ids
            continue
        pins = rubric_pins(base, rubric)
        if fixed_rubric is not None and pins != fixed_rubric:
            raise ValueError(f"paired batches use different rubrics: {group}")
        fixed_rubric = pins
        a, b = read_pair(base, ids, rubric_id=rubric_id)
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
        "rubric": rubric_id,
        "rubric_sha256": rubric.pins if rubric else fixed_rubric,
        "version": release.version,
        "samples_sha256": file_hash(work / "samples.json"),
        "receipts": receipts,
        "unpaired_batches": unpaired,
        "judge_cost": judge_cost(work, snapshot=True),
        "comparison": agreement(first, second),
        "judgments": {
            key: [
                first[key].model_dump(mode="json", exclude_unset=True),
                second[key].model_dump(mode="json", exclude_unset=True),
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
        if ballots["rubric"] == RUBRIC_V2:
            decision.vote.check_score_reasons()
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
        if record["disposition"] == "composition" or record.get("reason") in {
            "synthetic_parent_example_limit",
            "synthetic_parent_family_limit",
        }:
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
    census = {item["review_id"]: item for item in sample.get("synthetic_census", [])}
    all_anchors = census | anchors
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
    supplemental = {}
    if ballots["rubric"] == RUBRIC_V2:
        supplemental = {
            "fresh_case_ids": [item["id"] for item in fresh],
            "case_outcomes": {
                key: {
                    "gates": d.vote.gates,
                    "scores": d.vote.scores,
                    "judge_score_reasons": [
                        vote["score_reasons"] for vote in ballots["judgments"][key]
                    ],
                    "adjudicated_score_reasons": d.vote.score_reasons,
                    "alignment": d.vote.alignment,
                }
                for key, d in decisions.items()
            },
        }
    if "synthetic_census" in sample:
        families: dict[str, set[str]] = {}
        for key, case in census.items():
            for family in case["knowledge_ids"]:
                families.setdefault(family, set()).add(key)
        reviewed = census.keys() & decisions.keys()
        supplemental["synthetic_census"] = {
            "examples": len(census),
            "adjudicated_examples": len(reviewed),
            "families": len(families),
            "adjudicated_families": sum(keys <= reviewed for keys in families.values()),
            "pending_examples": sorted(census.keys() - reviewed),
            "gates": _gate_counts(census, decisions),
            "all_gates_pass": sum(
                all(gate == "pass" for gate in decisions[key].vote.gates.values())
                for key in reviewed
            ),
            "all_source_facts_retained": sum(
                decisions[key].vote.source_inventory_complete
                and all(
                    fact.retained == "pass" for fact in decisions[key].vote.source_facts
                )
                for key in reviewed
            ),
            "score_distribution": {
                axis: dict(
                    Counter(str(decisions[key].vote.scores[axis]) for key in reviewed)
                )
                for axis in AXES
            },
        }
    return {
        "rubric": ballots["rubric"],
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
        "unadjudicated_cases": sorted(all_anchors.keys() - decisions.keys()),
        "gates_admitted": _gate_counts(admitted, decisions),
        "critical_admitted_cases": {
            key: {
                "reason": d.vote.critical_reason,
                "citations": all_anchors[key]["citations"],
                "mixtures": all_anchors[key]["mixtures"],
            }
            for key, d in decisions.items()
            if (key in admitted or key in census) and d.vote.critical_reason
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
        **supplemental,
    }


def _gate_counts(
    cases: Iterable[str], decisions: Mapping[str, Decision]
) -> dict[str, Any]:
    keys = tuple(cases)
    return {
        gate: {
            status: sum(
                (decisions[key].vote.gates[gate] if key in decisions else "unverified")
                == status
                for key in keys
            )
            for status in ("pass", "fail", "unverified")
        }
        for gate in GATES
    }


def compare_reviews(
    previous: dict[str, Any], current: dict[str, Any], *, kind: str
) -> dict[str, Any]:
    """Compare a repeated rubric audit or a later release using the same rubric."""
    before, after = previous["audit"], current["audit"]
    old_release, new_release = previous["release"], current["release"]
    if before["fixed_anchors_sha256"] != after["fixed_anchors_sha256"]:
        raise ValueError("review comparison requires the same fixed anchors")
    if old_release["tokenizer"] != new_release["tokenizer"]:
        raise ValueError("review comparison requires the same Qwen token scope")
    same_release = old_release["manifest_sha256"] == new_release["manifest_sha256"]
    if kind == "rubric":
        if (
            not same_release
            or before["version"] != after["version"]
            or before["samples_sha256"] != after["samples_sha256"]
            or (before["rubric"], after["rubric"]) != (RUBRIC, RUBRIC_V2)
        ):
            raise ValueError("rubric comparison requires rejudging the same v1 sample")
    elif kind == "revision":
        if (
            same_release
            or before["version"] == after["version"]
            or before["rubric"] != RUBRIC_V2
            or after["rubric"] != RUBRIC_V2
            or before["rubric_sha256"] != after["rubric_sha256"]
        ):
            raise ValueError(
                "revision comparison requires different releases and the same v2 rubric"
            )
        old_fresh, new_fresh = (
            set(audit["fresh_case_ids"]) for audit in (before, after)
        )
        if len(old_fresh) != 24 or len(new_fresh) != 24 or old_fresh & new_fresh:
            raise ValueError(
                "revision comparison requires 24 disjoint fresh cases per release"
            )
    else:
        raise ValueError(f"unknown review comparison: {kind}")

    fixed = {}
    for mixture in ("union", *MIXTURES):
        old = before["fixed_accuracy"][mixture]
        new = after["fixed_accuracy"][mixture]
        old_cases, new_cases = old["cases"], new["cases"]
        if old_cases.keys() != new_cases.keys():
            raise ValueError(f"fixed cases do not align for {mixture}")
        transitions = Counter((old_cases[key], new_cases[key]) for key in old_cases)
        fixed[mixture] = {
            "before": ratio(old["numerator"], old["denominator"]),
            "after": ratio(new["numerator"], new["denominator"]),
            "transitions": {f"{a}:{b}": count for (a, b), count in transitions.items()},
            "changed_cases": {
                key: [old_cases[key], new_cases[key]]
                for key in old_cases
                if old_cases[key] != new_cases[key]
            },
        }

    old_critical, new_critical = (
        audit["critical_admitted_cases"].keys() for audit in (before, after)
    )
    current_fixed = after["fixed_accuracy"]["union"]["cases"]
    new_outcomes = after["case_outcomes"]
    verified = {
        key
        for key in old_critical - new_critical
        if current_fixed.get(key) == "pass"
        and all(val == "pass" for val in new_outcomes[key]["gates"].values())
    }
    gate_regressions = {}
    if kind == "revision":
        old_outcomes = before["case_outcomes"]
        for key in sorted(
            current_fixed.keys() & old_outcomes.keys() & new_outcomes.keys()
        ):
            changed = {
                gate: new_outcomes[key]["gates"][gate]
                for gate in GATES
                if old_outcomes[key]["gates"][gate] == "pass"
                and new_outcomes[key]["gates"][gate] != "pass"
            }
            if changed:
                gate_regressions[key] = changed
    mixtures = {}
    for variant in MIXTURES:
        metrics = (old_release["mixtures"][variant], new_release["mixtures"][variant])
        old_met, new_met = (
            {
                (row["sport"], row["cell"])
                for row in value["required_cells"]["cells"]
                if row["training_linked_source_floor"]
            }
            for value in metrics
        )
        mixtures[variant] = {
            "before_after": [
                {
                    "D_m": value["total"]["D_m"],
                    "training_linked_source_floor": value["required_cells"][
                        "training_linked_source_floor"
                    ],
                    "redundancy": value["redundancy"],
                    "recorded_retention": value["recorded_retention"],
                }
                for value in metrics
            ],
            "newly_met_cells": sorted(new_met - old_met),
            "newly_unmet_cells": sorted(old_met - new_met),
        }
    return {
        "kind": kind,
        "review_before_after": [
            {
                key: audit[key]
                for key in (
                    "version",
                    "rubric",
                    "rubric_sha256",
                    "samples_sha256",
                    "agreement",
                    "gates_admitted",
                    "synthetic_scores",
                    "unadjudicated_cases",
                )
            }
            for audit in (before, after)
        ],
        "fixed_accuracy": fixed,
        "fixed_gate_regressions": gate_regressions,
        "critical_admitted": {
            "observed_in_both": sorted(old_critical & new_critical),
            "observed_in_current_only": sorted(new_critical - old_critical),
            "verified_fixed_without_critical": sorted(verified),
            "unresolved_or_unpaired_prior_cases": sorted(
                old_critical - new_critical - verified
            ),
        },
        "mixtures": mixtures,
    }
