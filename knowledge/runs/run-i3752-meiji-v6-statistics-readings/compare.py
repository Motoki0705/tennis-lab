"""Compare fixed V6 snapshots and report measured effects of practical policy changes."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum
from pathlib import Path

from src.tennis_scene.analytics.facts.metric_evidence import practical_value

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS

MODES = ("reviewed_sequence", "annotated_sequence", "auto")


def read(path):
    return json.loads(path.read_bytes())


def key(row):
    filters = {
        key: value
        for key, value in row["filters"].items()
        if key
        not in (
            "generation",
            "confirmation_evidence",
            "fact_policy_sha256",
            "fact_policy",
        )
    }
    return (
        row["metric_id"],
        row["subject_type"],
        row["subject_id"],
        json.dumps(filters, sort_keys=True),
    )


def evidence(row):
    return row["filters"]["confirmation_evidence"]["practical_estimate"]


def strict_record(row):
    filters = row["filters"].copy()
    confirmation = filters["confirmation_evidence"].copy()
    confirmation.pop("practical_estimate")
    filters["confirmation_evidence"] = confirmation
    return {**row, "filters": filters}


def compare_strict(old, new, out):
    """Compare complete strict cells and retain every mismatch for diagnosis."""
    from src.tennis_scene.analytics.export import json_export_bytes

    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for mode in MODES:
        before, after = (
            [strict_record(row) for row in read(path / f"{mode}-statistics.json")]
            for path in (old, new)
        )
        a, b = ({key(row): row for row in rows} for rows in (before, after))
        assert len(a) == len(before) and len(b) == len(after), mode
        before_bytes, after_bytes = map(json_export_bytes, (before, after))
        different = [
            {"cell": cell, "before": a.get(cell), "after": b.get(cell)}
            for cell in sorted(a.keys() | b.keys(), key=repr)
            if a.get(cell) != b.get(cell)
        ]
        report[mode] = {
            "before_cells": len(before),
            "after_cells": len(after),
            "sha_before": sha256(before_bytes).hexdigest(),
            "sha_after": sha256(after_bytes).hexdigest(),
            "byte_equal": before_bytes == after_bytes,
            "different_cells": different,
        }
        print(
            mode,
            len(before),
            len(after),
            "strict cells;",
            len(different),
            "differ",
            flush=True,
        )
    (out / "strict-diff.json").write_bytes(json_export_bytes(report))
    return all(result["byte_equal"] for result in report.values())


def classification(before, after):
    if before == after:
        return "same"
    if after is None:
        return "value_to_missing"
    if before is None:
        return "missing_to_value"
    return "changed_value"


def categories(cells):
    def practical_kind(row):
        item = evidence(row)
        if item["value"] is None:
            return "bounds" if item.get("lower_bound") is not None else "unavailable"
        if (
            item["estimated_count"]
            or item["unknown_count"]
            or row["estimate_kind"] != "exact"
            or item["value"] != row["value"]
        ):
            return "reference"
        return "exact"

    return {
        "strict": dict(Counter(row["estimate_kind"] for row in cells)),
        "practical": dict(Counter(practical_kind(row) for row in cells)),
    }


def _population(samples, value_kind, expected):
    adopted = [sample for sample in samples if sample["numerator_ids"] is not None]
    numerator_ids = {row for sample in adopted for row in sample["numerator_ids"]}
    total = (
        fsum(sample["measurement"] for sample in adopted)
        if adopted and value_kind == "mean"
        else None
    )
    assert (len(numerator_ids), len(adopted), total) == (
        expected["numerator"],
        expected["denominator"],
        expected["measurement_sum"],
    )
    assert (
        practical_value(value_kind, len(numerator_ids), len(adopted), total)
        == expected["value"]
    )
    by_id = defaultdict(list)
    for sample in samples:
        by_id[sample["id"]].append(sample)
    return by_id


def _contributions(samples):
    return Counter(
        (tuple(sample["numerator_ids"]), sample["measurement"])
        for sample in samples
        if sample["numerator_ids"] is not None
    )


def _eligibility(samples):
    if not samples:
        return ["not_in_population"]
    return sorted(
        {
            "adopted"
            if row["numerator_ids"] is not None
            else ("excluded:" if row["excluded"] else "held:")
            + (row["reason"] or "unspecified")
            for row in samples
        }
    )


def population_delta(old, new, value_kind, before, after):
    """Compare the samples actually delivered to both reducers."""
    a = _population(old, value_kind, before)
    b = _population(new, value_kind, after)
    entries = []
    for sample_id in sorted(a.keys() | b.keys(), key=lambda item: (item is None, item)):
        before_rows, after_rows = a.get(sample_id, []), b.get(sample_id, [])
        before_values, after_values = (
            _contributions(before_rows),
            _contributions(after_rows),
        )
        if before_values == after_values:
            continue
        assert sample_id is not None
        operation = (
            "denominator_added"
            if not before_values
            else "denominator_removed"
            if not after_values
            else "contribution_changed"
        )
        entries.append(
            {
                "sample_id": sample_id,
                "operation": operation,
                "before_eligibility": _eligibility(before_rows),
                "after_eligibility": _eligibility(after_rows),
                "before": before_rows,
                "after": after_rows,
            }
        )
    assert entries, "The value changed without a different reducer input"
    return entries


def compare(old, new, out):
    out.mkdir(parents=True, exist_ok=True)
    overall = {}
    with (out / "practical-cell-diff.csv").open("w", newline="") as csv_stream:
        csv_rows = csv.writer(csv_stream)
        csv_rows.writerow(
            (
                "mode",
                "metric",
                "subject_type",
                "subject",
                "filters",
                "change",
                "before_value",
                "after_value",
                "before_numerator",
                "after_numerator",
                "before_denominator",
                "after_denominator",
                "before_measurement_sum",
                "after_measurement_sum",
                "fact_groups",
                "interventions",
                "population_delta",
            )
        )
        for mode in MODES:
            before = read(old / f"{mode}-statistics.json")
            after = read(new / f"{mode}-statistics.json")
            measured = read(new / f"{mode}-interventions.json")
            cells = []
            rate_intervals = []
            changes = Counter()
            groups = Counter()
            missing_classifications = Counter()
            membership_cells = Counter()
            membership_samples = Counter()
            with (
                gzip.open(old / f"{mode}-samples.jsonl.gz", "rt") as traces_before,
                gzip.open(new / f"{mode}-samples.jsonl.gz", "rt") as traces_after,
            ):
                for index, (a, b, old_trace, new_trace) in enumerate(
                    zip(before, after, traces_before, traces_after, strict=True)
                ):
                    assert key(a) == key(b)
                    av, bv = evidence(a), evidence(b)
                    change = classification(av["value"], bv["value"])
                    changes[change] += 1
                    interventions = measured.pop(str(index), [])
                    reasons = {
                        tuple(group)
                        for trial in interventions
                        for group in trial["groups"]
                    }
                    delta = []
                    if change == "value_to_missing" or (
                        change != "same" and not reasons
                    ):
                        metric = b["metric_id"]
                        delta = population_delta(
                            json.loads(old_trace),
                            json.loads(new_trace),
                            METRIC_DEFINITIONS[metric].value_kind,
                            av,
                            bv,
                        )
                    if change != "same" and not reasons:
                        missing_classifications[change] += 1
                        transitions = Counter(
                            (
                                change,
                                metric,
                                item["operation"],
                                tuple(item["before_eligibility"]),
                                tuple(item["after_eligibility"]),
                            )
                            for item in delta
                        )
                        membership_cells.update(transitions.keys())
                        membership_samples.update(transitions)
                    for reason in reasons:
                        groups[(change, reason)] += 1
                    if bv.get("lower_bound") is not None:
                        rate_intervals.append(
                            {
                                "cell": key(b),
                                "value": bv["value"],
                                "lower": bv["lower_bound"],
                                "upper": bv["upper_bound"],
                                "unresolved_points": bv["unresolved_point_count"],
                            }
                        )
                    cell = {
                        "cell": key(a),
                        "change": change,
                        "before_value": av["value"],
                        "after_value": bv["value"],
                        "before_numerator": av["numerator"],
                        "after_numerator": bv["numerator"],
                        "before_denominator": av["denominator"],
                        "after_denominator": bv["denominator"],
                        "before_measurement_sum": av["measurement_sum"],
                        "after_measurement_sum": bv["measurement_sum"],
                        "before_sources": av["by_source"],
                        "after_sources": bv["by_source"],
                        "fact_groups": sorted(reasons, key=repr),
                        "has_reject": any(group[-1] == "reject" for group in reasons),
                        "interventions": interventions,
                        "population_delta": delta,
                    }
                    cells.append(cell)
                    csv_rows.writerow(
                        (
                            mode,
                            *cell["cell"],
                            change,
                            av["value"],
                            bv["value"],
                            av["numerator"],
                            bv["numerator"],
                            av["denominator"],
                            bv["denominator"],
                            av["measurement_sum"],
                            bv["measurement_sum"],
                            json.dumps(
                                cell["fact_groups"],
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                            json.dumps(
                                interventions, ensure_ascii=False, separators=(",", ":")
                            ),
                            json.dumps(
                                delta, ensure_ascii=False, separators=(",", ":")
                            ),
                        )
                    )
            assert not measured, mode
            (out / f"{mode}-practical-cells.json").write_text(
                json.dumps(cells, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            overall[mode] = {
                "before": categories(before),
                "after": categories(after),
                "changes": dict(changes),
                "changes_without_measured_policy_cause": dict(missing_classifications),
                "population_changes": [
                    {
                        "change": change,
                        "metric": metric,
                        "operation": operation,
                        "before_eligibility": eligibility_a,
                        "after_eligibility": eligibility_b,
                        "cells": count,
                        "samples": membership_samples[
                            (change, metric, operation, eligibility_a, eligibility_b)
                        ],
                    }
                    for (
                        change,
                        metric,
                        operation,
                        eligibility_a,
                        eligibility_b,
                    ), count in sorted(membership_cells.items())
                ],
                "causes": [
                    {"change": change, "group": group, "cells": count}
                    for (change, group), count in sorted(
                        groups.items(), key=lambda item: repr(item[0])
                    )
                ],
                "value_to_missing_from_reject": sum(
                    cell["change"] == "value_to_missing" and cell["has_reject"]
                    for cell in cells
                ),
                "value_to_missing_cells": [
                    cell for cell in cells if cell["change"] == "value_to_missing"
                ],
                "point_rate_intervals": rate_intervals,
            }
    (out / "practical-summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2) + "\n"
    )
    summary = {
        mode: {
            **{
                name: value
                for name, value in result.items()
                if name not in ("point_rate_intervals", "value_to_missing_cells")
            },
            "point_rate_interval_count": len(result["point_rate_intervals"]),
            "value_to_missing_without_measured_policy_cause": [
                {
                    "cell": row["cell"][:3],
                    "before_numerator": row["before_numerator"],
                    "before_denominator": row["before_denominator"],
                    "after_numerator": row["after_numerator"],
                    "after_denominator": row["after_denominator"],
                    "removed_samples": [
                        sample["sample_id"]
                        for sample in row["population_delta"]
                        if sample["operation"] == "denominator_removed"
                    ],
                }
                for row in result["value_to_missing_cells"]
                if not row["fact_groups"]
            ],
        }
        for mode, result in overall.items()
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    with (out / "disappeared-cells.csv").open("w", newline="") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(
            (
                "mode",
                "metric",
                "subject_type",
                "subject",
                "filters",
                "before_numerator",
                "before_denominator",
                "after_numerator",
                "after_denominator",
                "measured_policy_groups",
                "removed_samples",
            )
        )
        for mode, result in overall.items():
            for cell in result["value_to_missing_cells"]:
                table.writerow(
                    (
                        mode,
                        *cell["cell"],
                        cell["before_numerator"],
                        cell["before_denominator"],
                        cell["after_numerator"],
                        cell["after_denominator"],
                        json.dumps(cell["fact_groups"], ensure_ascii=False),
                        json.dumps(
                            [
                                {
                                    key: sample[key]
                                    for key in ("sample_id", "after_eligibility")
                                }
                                for sample in cell["population_delta"]
                                if sample["operation"] == "denominator_removed"
                            ],
                            ensure_ascii=False,
                        ),
                    )
                )
    files = sorted(out.glob("*.json")) + sorted(out.glob("*.csv"))
    (out / "sha256sums.txt").write_text(
        "".join(
            f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("old", "new", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--strict-only", action="store_true")
    args = parser.parse_args()
    equal = compare_strict(args.old, args.new, args.output)
    if not args.strict_only:
        compare(args.old, args.new, args.output)
    if not equal:
        raise SystemExit(
            "Strict cells differ. See strict-diff.json for all mismatches."
        )
