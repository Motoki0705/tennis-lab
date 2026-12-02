"""Freeze source-group draws and calculate wide-text audit statistics."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from hashlib import sha256
from math import ceil
from typing import Any, Literal

from scipy.stats import beta

SEED = "3275-wide-text-v1"
STRATA = ("tennis.ja", "tennis.en", "soft_tennis.ja", "soft_tennis.en")
Stage = Literal["comparison", "acceptance"]
_PREREGISTERED_FINDINGS = frozenset(
    {
        "rights_or_provenance",
        "evaluation_overlap",
        "wrong_sport_or_language",
        "edition_or_rule_scope",
        "extraction_or_context",
        "material_factual_error",
        "unnecessary_identifiers",
    }
)


def _sample(keys: Iterable[str], layer: str, purpose: str, size: int) -> list[str]:
    sport, _, language = layer.partition(".")
    return sorted(
        keys,
        key=lambda key: (
            sha256("\0".join((SEED, purpose, sport, language, key)).encode()).digest(),
            key,
        ),
    )[:size]


def _exclusion_eligible(row: Mapping[str, Any]) -> bool:
    reason = row["reason"]
    return (
        row["disposition"] in {"held", "excluded", "archive_only"}
        and not reason.startswith(("evaluation_", "holdout_"))
        and reason
        not in {
            "conflicting_source_split",
            "unnecessary_contact_information",
            "tokenizer_control_or_empty",
            "exact_duplicate",
            "paper_correction_or_retraction",
            "pilot_token_budget",
        }
    )


def audit_draw(
    sections: Iterable[Mapping[str, Any]], population_sha: str, stage: Stage
) -> dict[str, Any]:
    candidates: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    excluded: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    full_review: dict[str, set[str]] = defaultdict(set)
    ids = set()
    for row in sections:
        section_id = row["id"]
        if section_id in ids:
            raise ValueError("population has duplicate section IDs")
        ids.add(section_id)
        layer = f"{row['sport']}.{row['language']}"
        group = row["group_id"]
        if row["disposition"] == "candidate":
            if layer not in STRATA:
                raise ValueError(f"candidate has unknown audit stratum: {section_id}")
            candidates[layer][group].append(section_id)
            if row["risks"]:
                full_review[layer].add(group)
        elif _exclusion_eligible(row):
            excluded[layer if layer in STRATA else "unknown"][group].append(section_id)

    limit = 59 if stage == "comparison" else 86
    layers = {}
    for layer in (*STRATA, "unknown"):
        eligible = candidates[layer]
        omitted = excluded[layer]
        taken = _sample(eligible, layer, stage, limit)
        excluded_sample = _sample(omitted, layer, f"{stage}-excluded", 24)
        review_groups = set(taken) | full_review[layer] | set(excluded_sample)
        independent = _sample(
            review_groups, layer, f"{stage}-recheck", ceil(len(review_groups) * 0.1)
        )
        layers[layer] = {
            "candidate_groups": len(eligible),
            "comparison_groups": taken,
            "required_full_review_groups": sorted(full_review[layer]),
            "excluded_groups": len(omitted),
            "excluded_sample_groups": excluded_sample,
            "recheck_groups": independent,
            "sections": {
                "candidate": {
                    key: sorted(eligible[key])
                    for key in sorted(set(taken) | full_review[layer])
                },
                "excluded": {
                    key: sorted(omitted[key]) for key in sorted(excluded_sample)
                },
            },
        }
    return {
        "schema_version": "domain_corpus.wide_audit_draw.v1",
        "stage": stage,
        "seed": SEED,
        "population_sha256": population_sha,
        "layers": layers,
    }


def upper_bound(events: int, groups: int, alpha: float = 0.05) -> float | None:
    if not 0 <= events <= groups or not 0 < alpha < 1:
        raise ValueError("invalid group counts or confidence level")
    if groups == 0:
        return None
    if events == groups:
        return 1.0
    return float(beta.ppf(1 - alpha, events + 1, groups - events))


def _group_counts(
    group_sections: Mapping[str, list[str]],
    judgments: Mapping[str, Mapping[str, Any]],
    adverse: str,
    *,
    findings: frozenset[str] | None = None,
) -> tuple[int, int, Counter[str]]:
    determinate = 0
    affected = 0
    types: Counter[str] = Counter()
    for sections in group_sections.values():
        group = [judgments[part] for part in sections]
        bad = {
            reason
            for verdict in group
            if verdict["outcome"] == adverse
            for reason in verdict["findings"]
            if findings is None or reason in findings
        }
        has_adverse = (
            any(verdict["outcome"] == adverse for verdict in group)
            if findings is None
            else bool(bad)
        )
        if has_adverse:
            affected += 1
            types.update(bad)
        if has_adverse or all(verdict["outcome"] != "unconfirmed" for verdict in group):
            determinate += 1
    return affected, determinate, types


def comparison_defect_counts(
    draw: Mapping[str, Any], judgments: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, dict[str, int | float | None]]]:
    """Recount a fixed comparison draw under the recorded and narrower definitions."""
    if draw["stage"] != "comparison":
        raise ValueError("recount requires the initial comparison draw")
    definitions = {
        "recorded": None,
        "preregistered": _PREREGISTERED_FINDINGS,
        "parent_analysis": _PREREGISTERED_FINDINGS - {"unnecessary_identifiers"},
    }
    result = {}
    for name in STRATA:
        layer = draw["layers"][name]
        groups = {
            group: layer["sections"]["candidate"][group]
            for group in layer["comparison_groups"]
        }
        counts: dict[str, dict[str, int | float | None]] = {}
        for definition, findings in definitions.items():
            defects, determinate, _ = _group_counts(
                groups, judgments, "major", findings=findings
            )
            counts[definition] = {
                "major_groups": defects,
                "determinate": determinate,
                "major_upper_95": upper_bound(defects, determinate),
            }
        result[name] = counts
    return result


def score_audit(
    draw: Mapping[str, Any],
    judgments: Mapping[str, Mapping[str, Any]],
    rechecks: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    layers = {}
    all_sections: set[str] = set()
    independent_sections: set[str] = set()
    for name, layer in draw["layers"].items():
        included = layer["sections"]["candidate"]
        excluded = layer["sections"]["excluded"]
        expected = {
            section
            for cohort in (included, excluded)
            for rows in cohort.values()
            for section in rows
        }
        recheck = {
            section
            for cohort in (included, excluded)
            for group, rows in cohort.items()
            if group in layer["recheck_groups"]
            for section in rows
        }
        all_sections.update(expected)
        independent_sections.update(recheck)
        if not expected <= judgments.keys() or not recheck <= rechecks.keys():
            raise ValueError(f"missing audit judgments for {name}")
        for cohort, allowed in (
            (included, {"pass", "major", "unconfirmed"}),
            (excluded, {"ineligible", "recoverable", "unconfirmed"}),
        ):
            for section in (part for rows in cohort.values() for part in rows):
                review = [
                    judgments[section],
                    *([rechecks[section]] if section in recheck else []),
                ]
                if any(row["outcome"] not in allowed for row in review):
                    raise ValueError(f"audit outcome is out of scope: {section}")
                if any(
                    row["outcome"] in {"major", "recoverable", "unconfirmed"}
                    and not row["findings"]
                    for row in review
                ):
                    raise ValueError(f"audit finding is missing: {section}")

        samples = {group: included[group] for group in layer["comparison_groups"]}
        mandatory = {
            group: included[group] for group in layer["required_full_review_groups"]
        }
        defects, checked, kinds = _group_counts(samples, judgments, "major")
        risks, risk_checked, risk_kinds = _group_counts(mandatory, judgments, "major")
        rescues, excluded_checked, rescue_kinds = _group_counts(
            excluded, judgments, "recoverable"
        )
        disagreements = sorted(
            section
            for section in recheck
            if judgments[section]["outcome"] != rechecks[section]["outcome"]
        )
        disputed_findings = sorted(
            section
            for section in recheck
            if set(judgments[section]["findings"]) != set(rechecks[section]["findings"])
        )
        disputed = set(disagreements) | set(disputed_findings)
        candidate_disputes = sorted(
            disputed & {section for rows in included.values() for section in rows}
        )
        disagreeing_groups = {
            group
            for cohort in (included, excluded)
            for group, sections in cohort.items()
            if group in layer["recheck_groups"] and disputed.intersection(sections)
        }
        accepted = (
            draw["stage"] == "acceptance"
            and name != "unknown"
            and len(samples) == min(86, layer["candidate_groups"])
            and len(samples) > 0
            and checked == len(samples)
            and defects == 0
            and risk_checked == len(mandatory)
            and risks == 0
            and not candidate_disputes
        )
        layers[name] = {
            "population": layer["candidate_groups"],
            "sampled": len(samples),
            "determinate": checked,
            "major_groups": defects,
            "major_upper_95": upper_bound(defects, checked),
            "major_upper_simultaneous_95": upper_bound(defects, checked, 0.0125),
            "major_types": dict(kinds),
            "required_groups": len(mandatory),
            "required_determinate": risk_checked,
            "required_major_groups": risks,
            "required_major_types": dict(risk_kinds),
            "excluded_population": layer["excluded_groups"],
            "excluded_sampled": len(excluded),
            "excluded_determinate": excluded_checked,
            "excluded_miss_groups": rescues,
            "excluded_miss_rate": rescues / excluded_checked
            if excluded_checked
            else None,
            "excluded_miss_upper_95": upper_bound(rescues, excluded_checked),
            "excluded_miss_types": dict(rescue_kinds),
            "rechecked_sections": len(recheck),
            "rechecked_groups": len(layer["recheck_groups"]),
            "recheck_group_agreement": (
                1 - len(disagreeing_groups) / len(layer["recheck_groups"])
                if layer["recheck_groups"]
                else None
            ),
            "recheck_outcome_disagreements": disagreements,
            "recheck_finding_disagreements": disputed_findings,
            "candidate_disagreements": candidate_disputes,
            "accepted": accepted,
        }
    if all_sections != judgments.keys() or independent_sections != rechecks.keys():
        raise ValueError("judgments contain sections outside the fixed draws")
    return {
        "population_sha256": draw["population_sha256"],
        "stage": draw["stage"],
        "layers": layers,
        "accepted": all(layers[name]["accepted"] for name in STRATA),
    }


def comparison_can_advance(report: Mapping[str, Any], population_sha256: str) -> bool:
    if (
        report["stage"] != "comparison"
        or report["population_sha256"] != population_sha256
    ):
        return False
    layers = (report["layers"][name] for name in STRATA)
    return all(
        layer["population"] > 0
        and layer["sampled"] > 0
        and layer["determinate"] == layer["sampled"]
        and not layer["major_groups"]
        and layer["required_determinate"] == layer["required_groups"]
        and not layer["required_major_groups"]
        and not layer["candidate_disagreements"]
        for layer in layers
    )


def train_yield(
    population: Mapping[str, Any],
    draw: Mapping[str, Any],
    report: Mapping[str, Any],
    judgments: Mapping[str, Mapping[str, Any]],
    rechecks: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Distinguish observed passing groups from layer-level acceptance."""
    candidates: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in population["sections"]:
        if row["disposition"] == "candidate" and row["split"] == "train":
            layer = f"{row['sport']}.{row['language']}"
            candidates[layer][row["group_id"]] += row["tokens"]
    result = {}
    for name in STRATA:
        layer = report["layers"][name]
        pool = candidates[name]
        checked = draw["layers"][name]["sections"]["candidate"]
        passed = {
            group
            for group, sections in checked.items()
            if group in pool
            and all(
                judgments[section]["outcome"] == "pass"
                and rechecks.get(section, {}).get("outcome", "pass") == "pass"
                for section in sections
            )
        }
        total = sum(pool.values())
        result[name] = {
            "candidate_train_groups": len(pool),
            "candidate_train_tokens": total,
            "observed_pass_train_groups": len(passed),
            "observed_pass_train_tokens": sum(pool[group] for group in passed),
            "accepted_train_groups": len(pool) if layer["accepted"] else 0,
            "accepted_train_tokens": total if layer["accepted"] else 0,
        }
    return result
