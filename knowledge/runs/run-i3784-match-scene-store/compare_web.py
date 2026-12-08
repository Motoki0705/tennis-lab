"""Compare statistics, persisted observations and projection receipts for two builds."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

TABLES = (
    "ball_events", "clips", "match_contexts", "metric_snapshots", "player_identity_maps",
    "player_position_samples", "point_outcome_gt_labels", "point_score_predictions", "points",
    "published_match_summaries", "serve_attempts", "shot_geometry_features",
    "shot_hitter_estimates", "team_pair_assignments",
)


def read(directory: Path, path: str) -> dict:
    return json.loads((directory / path).read_bytes())


def cells(directory: Path, table: str) -> dict[str, dict]:
    with (directory / "tables" / f"{table}.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    identity = "match_context_id" if table == "published_match_summaries" else "id"
    result = {
        row[identity]: {
            field: json.loads(value) if value.startswith(("{", "[")) else value
            for field, value in row.items()
            if field not in ("created_at", "updated_at")
        }
        for row in rows
    }
    if len(rows) != len(result):
        raise ValueError(f"{table}: duplicated row identities")
    return result


def compare_values(before: Any, after: Any, field: str, changes: Counter[str]) -> None:
    if before == after:
        return
    if isinstance(before, dict) and isinstance(after, dict):
        shared = before.keys() & after.keys()
        changes.update(f"{field}.{key} [presence]" for key in before.keys() ^ after.keys())
        for key in shared:
            compare_values(before[key], after[key], f"{field}.{key}", changes)
    elif isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            changes[f"{field} [length]"] += 1
        for left, right in zip(before, after):
            compare_values(left, right, f"{field}[]", changes)
    else:
        changes[field] += 1


def replace_values(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, list):
        return [replace_values(item, replacements) for item in value]
    if isinstance(value, dict):
        return {replacements.get(key, key): replace_values(item, replacements) for key, item in value.items()}
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


def match_timeline(baseline: dict[str, dict], candidate: dict[str, dict]) -> dict[str, str]:
    key = ("global_start_sec", "global_end_sec", "num_frames", "fps", "split")
    if baseline.keys() != candidate.keys():
        raise ValueError("Clip table row IDs changed")
    mapping = {}
    for identity, row in baseline.items():
        current = candidate[identity]
        if tuple(row[k] for k in key) != tuple(current[k] for k in key):
            raise ValueError(f"Clip {identity} changed frame grid, interval or split")
        left, right = row["clip_id"], current["clip_id"]
        if left.split("/")[1] != right.split("/")[1]:
            raise ValueError(f"Clip {identity} changed its clip name")
        mapping[left] = right
    return mapping


def compare_inputs(before: dict, after: dict) -> dict:
    changes = Counter()
    inventories = Counter()
    a, b = before["positioning"], after["positioning"]
    compare_values({k: v for k, v in a.items() if k != "sha256"},
                   {k: v for k, v in b.items() if k != "sha256"}, "positioning", changes)
    compare_values(before["projection"]["inventories"], after["projection"]["inventories"], "row_ids", inventories)
    return {
        "positioning_digest": {"before": a["sha256"], "after": b["sha256"]},
        "positioning_changed_terms": dict(sorted(changes.items())),
        "positioning_byte_identical_tables": sorted(
            name for name, receipt in a["inputs"].items() if b["inputs"].get(name) == receipt
        ),
        "positioning_changed_tables": {
            name: {"before": a["inputs"].get(name), "after": b["inputs"].get(name)}
            for name in sorted(a["inputs"].keys() | b["inputs"].keys())
            if a["inputs"].get(name) != b["inputs"].get(name)
        },
        "projection_row_id_differences": dict(sorted(inventories.items())),
    }


def metrics(before: list[dict], after: list[dict]) -> dict:
    provenance = ("confirmation_evidence", "generation", "input_policy")

    def index(rows: list[dict]) -> dict[tuple, dict]:
        keys = {}
        for row in rows:
            dimensions = {key: value for key, value in row["filters"].items() if key not in provenance}
            key = (
                row["metric_id"], row["subject_type"], str(row["subject_id"]),
                json.dumps(dimensions, sort_keys=True),
            )
            if key in keys:
                raise ValueError(f"Duplicate statistic cell for {row['metric_id']}")
            keys[key] = row
        return keys

    left, right = index(before), index(after)
    common = left.keys() & right.keys()
    numeric = (
        "value", "numerator", "denominator", "status", "lower_bound",
        "upper_bound", "estimate_kind", "bin_version",
    )
    return {
        "common": len(common),
        "removed": len(left.keys() - right.keys()),
        "added": len(right.keys() - left.keys()),
        "changed_snapshot_fields": {
            field: sum(left[key][field] != right[key][field] for key in common)
            for field in numeric
        },
        "changed_filter_provenance": {
            field: sum(left[key]["filters"].get(field) != right[key]["filters"].get(field) for key in common)
            for field in provenance
        },
        "value_changes_by_metric": dict(Counter(key[0] for key in common if left[key]["value"] != right[key]["value"])),
    }


def projection_diff(
    old: dict, new: dict, before: dict | None, after: dict, *, fixed_baseline: bool
) -> dict:
    a, b = old["input_revision"], new["input_revision"]
    if (
        b != after["projection"]["revision"]
        or new["input_fingerprints"] != after["projection"]["fingerprints"]
        or before is not None and (
            a != before["projection"]["revision"]
            or old["input_fingerprints"] != before["projection"]["fingerprints"]
        )
    ):
        raise ValueError("Stored projection receipts differ from the database trace")
    fields = {"epoch": (a["epoch"], b["epoch"]), "scene_versions": (a["scene_versions"], b["scene_versions"])}
    for key in a.keys() ^ b.keys():
        raise ValueError(f"Input-revision field membership differs: {key}")
    tables = {}
    for name in sorted(
        a["tables"].keys() | b["tables"].keys() | old["input_fingerprints"].keys() | new["input_fingerprints"].keys()
    ):
        first, second = (x["tables"].get(name, (None, None)) for x in (a, b))
        tables[name] = {
            "present_before": name in a["tables"], "present_after": name in b["tables"],
            "fingerprint_present_before": name in old["input_fingerprints"],
            "fingerprint_present_after": name in new["input_fingerprints"],
            "physical_row_ids_equal": first[0] == second[0],
            "transaction_row_versions_equal": first[1] == second[1],
            "row_content_fingerprints_equal": old["input_fingerprints"].get(name) == new["input_fingerprints"].get(name),
            "after_row_ids": after["projection"]["inventories"].get(name, []),
            **({} if before is None else {"before_row_ids": before["projection"]["inventories"].get(name, [])}),
        }
    terms = after["projection"]["terms"]
    projection = {
        "before": a["projection"], "after": b["projection"], "after_terms": terms,
        **({} if before is None else {"before_terms": before["projection"]["terms"]}),
    }
    if fixed_baseline:
        projection["baseline_evidence"] = "published SQL revision and input fingerprints"
    return {"fields": fields, "projection_version": projection, "tables": tables}


def compare(baseline: Path, current: Path, *, fixed_baseline: bool) -> dict:
    old, new = (read(root, "statistics.json") for root in (baseline, current))
    before = None if fixed_baseline else read(baseline, "input-trace.json")
    after = read(current, "input-trace.json")
    replacements = match_timeline(cells(baseline, "clips"), cells(current, "clips"))
    for key in ("manifest_sha256", "identity_manifest_sha256", "generation"):
        replacements[old[key]] = new[key]
    replacements[old["outcome_gt_policy"]["gt_sha256"]] = new["outcome_gt_policy"]["gt_sha256"]
    old_position, new_position = (read(root, "positioning.json")["input_sha256"] for root in (baseline, current))
    if new_position != after["positioning"]["sha256"] or before is not None and old_position != before["positioning"]["sha256"]:
        raise ValueError("Stored positioning hash differs from the recomputed fingerprint")
    replacements[old_position] = new_position
    stats = Counter()
    compare_values(replace_values(old, replacements), new, "statistics", stats)
    tables: dict[str, Any] = {}
    for table in TABLES:
        left, right = (cells(root, table) for root in (baseline, current))
        changed = Counter()
        table_report = {
            "rows_before": len(left), "rows_after": len(right),
            "row_ids_removed": sorted(left.keys() - right.keys()),
            "row_ids_added": sorted(right.keys() - left.keys()),
        }
        for row_id in left.keys() & right.keys():
            a, b = left[row_id], right[row_id]
            if table == "published_match_summaries":
                table_report["inputs"] = projection_diff(a, b, before, after, fixed_baseline=fixed_baseline)
                # SQL's row revisions and digests have their own field-level report.
                a = {key: value for key, value in a.items() if key not in ("input_revision", "input_fingerprints")}
                b = {key: value for key, value in b.items() if key not in ("input_revision", "input_fingerprints")}
                for row in (a, b):
                    row["summary"].pop("imported_at")
                    row["summary"]["source"].pop("generated_at")
            compare_values(replace_values(a, replacements), b, table, changed)
        table_report["different_fields"] = dict(sorted(changed.items()))
        tables[table] = table_report
    return {
        "statistics_versions": [old["statistics_version"], new["statistics_version"]],
        "clips": [old["clip_count"], new["clip_count"]],
        "statistics_cells": [len(old["metric_snapshots"]), len(new["metric_snapshots"])],
        "metric_cells": metrics(old["metric_snapshots"], new["metric_snapshots"]),
        "statistics_changed_fields": dict(sorted(stats.items())),
        "tables": tables,
        "inputs": compare_inputs(before, after) if before is not None else {
            "baseline_positioning_sha256": old_position, "current_positioning": after["positioning"],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--fixed-baseline", action="store_true")
    args = parser.parse_args()
    output = compare(args.baseline, args.current, fixed_baseline=args.fixed_baseline)
    print(json.dumps(output, indent=2, sort_keys=True))
    different = bool(output["statistics_changed_fields"]) or any(
        table["different_fields"] or table["row_ids_removed"] or table["row_ids_added"]
        or any(
            row["present_before"] != row["present_after"]
            or row["fingerprint_present_before"] != row["fingerprint_present_after"]
            for row in table.get("inputs", {}).get("tables", {}).values()
        )
        for table in output["tables"].values()
    )
    raise SystemExit(1 if different else 0)
