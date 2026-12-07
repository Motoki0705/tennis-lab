"""Write compact point and strict-cell tables for the knowledge bundle."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
MODES = ("reviewed_sequence", "annotated_sequence", "auto")
BAD_MATCHES = {"wrong", "same_source_disagrees", "reference_same_source_disagrees"}


def read(mode, product):
    return json.loads((ROOT / f"{mode}-{product}.json").read_text())


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write(name, rows):
    path = ROOT / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(rows)


def point_rows(mode):
    yield (
        "split",
        "clip",
        "before_winner",
        "before_hold",
        "after_winner",
        "after_cause",
        "after_hold",
        "winner_reference",
        "winner_comparison",
        "cause_reference",
        "cause_comparison",
        "serve_comparison",
        "prior_determinations_changed",
        "decision",
    )
    for row in read(mode, "local-points"):
        old, new, ref = row["baseline"], row["variant"], row["verification"]
        assert row["split"] in ("train", "val")
        yield (
            row["split"],
            row["clip_id"],
            old["winner_side"],
            old["hold_reason"],
            new["winner_side"],
            new["terminal_cause"],
            new["hold_reason"],
            ref["winner_side"]["reference"],
            ref["winner_side"]["status"],
            ref["terminal_cause"]["reference"],
            ref["terminal_cause"]["status"],
            encoded(
                [
                    {
                        "event": serve["source_event_id"],
                        "number": serve["serve_number"],
                        "result": serve["serve_result"],
                    }
                    for serve in ref["serve_attempts"]
                ]
            ),
            encoded(row.get("previous_determinations_changed", {})),
            encoded(new.get("decision")),
        )


def series_rows(mode):
    yield (
        "split",
        "clip",
        "kind",
        "event",
        "before",
        "after",
        "prediction",
        "hold_reason",
        "status",
        "reference",
        "reference_sources",
        "reference_reason",
        "new_confirmation",
    )
    for row in read(mode, "series-reference")["records"]:
        assert row["split"] in ("train", "val")
        yield (
            row["split"],
            row["clip"],
            row["kind"],
            row["source_event"],
            encoded(row["before"]),
            encoded(row["value"]),
            encoded(row["prediction"]),
            row["hold"],
            row["status"],
            encoded(row["reference_values"]),
            encoded(row["reference_sources"]),
            row["reference_reason"],
            int(row["new_confirmation"]),
        )


def cell_rows(mode):
    yield (
        "metric",
        "subject_type",
        "subject_id",
        "version",
        "conditions",
        "old_value",
        "new_value",
        "old_bounds",
        "new_bounds",
        "old_numerator",
        "new_numerator",
        "old_denominator",
        "new_denominator",
        "old_coverage",
        "new_coverage",
    )
    for row in read(mode, "strict-cells"):
        key = row["cell"]
        before, after = row["before"] or {}, row["after"] or {}
        yield (
            key["metric_id"],
            key["subject_type"],
            key["subject_id"],
            key["bin_version"],
            encoded(key["conditions"]),
            before.get("value"),
            after.get("value"),
            encoded([before.get("lower_bound"), before.get("upper_bound")]),
            encoded([after.get("lower_bound"), after.get("upper_bound")]),
            before.get("numerator"),
            after.get("numerator"),
            before.get("denominator"),
            after.get("denominator"),
            encoded(
                [
                    before.get(field)
                    for field in (
                        "estimate_kind",
                        "candidate_count",
                        "resolved_count",
                        "unknown_count",
                        "status",
                    )
                ]
            ),
            encoded(
                [
                    after.get(field)
                    for field in (
                        "estimate_kind",
                        "candidate_count",
                        "resolved_count",
                        "unknown_count",
                        "status",
                    )
                ]
            ),
        )


def rollup(groups):
    return {
        split: {
            column: sum(row.get(column, 0) for row in kinds.values())
            for column in ("confirmed", "held", "strict", "practical", "teacher")
        }
        for split, kinds in groups.items()
    }


def acceptance():
    result = {}
    for mode in MODES:
        point_mode = "reviewed_sequence" if mode == "annotated_sequence" else mode
        local = read(point_mode, "local-summary")
        series = read(mode, "series-reference")
        downstream = read(mode, "downstream")
        required = ("train", "val")
        split_counts = [local["counts_by_split"][split] for split in required]
        expected_before = [24, 6] if mode == "auto" else [26, 3]
        if [row["baseline_winners"] for row in split_counts] != expected_before or any(
            row["previous_winner_changed"] for row in split_counts
        ):
            raise ValueError(f"{mode}: winner baseline or retention contract failed")
        if mode != "auto" and sum(row["current_winners"] for row in split_counts) < 44:
            raise ValueError(f"{mode}: fewer than 44 local winners")
        local_checks = local["verification_of_new_or_changed_values"]
        for split in required:
            for field, statuses in local_checks[split].items():
                if any(
                    count for status, count in statuses.items() if status in BAD_MATCHES
                ):
                    raise ValueError(
                        f"{mode}/{split}/{field}: local determination mismatch: {statuses}"
                    )
        wrong = [
            (row["clip"], row["kind"], row["status"])
            for row in series["records"]
            if row["new_confirmation"] and row["status"] in BAD_MATCHES
        ]
        if wrong:
            raise ValueError(f"{mode}: series determination mismatch: {wrong}")
        if set(downstream["qa_before"]) != set(required) or set(
            downstream["qa_after"]
        ) != set(required):
            raise ValueError(f"{mode}: QA must only contain train and val")
        result[mode] = {
            "local_counts": local["counts_by_split"],
            "local_new_references": local_checks,
            "local_held_winner_predictions": local["held_winner_predictions"],
            "series_new_references": {
                split: [
                    row
                    for row in entries
                    if row["group"] == "new_or_changed_confirmation"
                ]
                for split, entries in series["counts"].items()
            },
            "series_held_winner_predictions": series["held_winner_predictions"],
            "facts_before": rollup(downstream["facts_before"]),
            "facts_after": rollup(downstream["facts_after"]),
            **{
                key: downstream[key]
                for key in (
                    "qa_before",
                    "qa_after",
                    "strict_cells_before",
                    "strict_cells_after",
                    "strict_cells_changed",
                    "strict_values_changed",
                    "policy_sha256",
                )
            },
        }
    for row in read("reviewed_sequence", "local-points"):
        if (
            row["clip_id"].split("/")[-1] in ("clip_006", "clip_041")
            and row["variant"]["winner_side"] is not None
        ):
            raise ValueError(f"Expected an unresolved winner for {row['clip_id']}")
    return result


if __name__ == "__main__":
    evidence = acceptance()
    for mode in MODES:
        if mode != "annotated_sequence":
            write(f"{mode}-points.csv", point_rows(mode))
        write(f"{mode}-series.csv", series_rows(mode))
        write(f"{mode}-strict-cells.csv", cell_rows(mode))
    (ROOT / "acceptance.json").write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
