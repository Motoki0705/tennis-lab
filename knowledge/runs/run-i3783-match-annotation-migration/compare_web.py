"""Compare the original exports with the match-local annotation Web build."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

_REKEYED_DIGESTS = {
    # Existing human scores and outcome labels now use match-local inputs.
    "950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0":
        "202507f5b69b650c63ab240da76a51805bb06e161503bcccd26d41e9db2d3ab1",
    "897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654":
        "75eb7ed7bf7e40d06e5f569708783d1d186022165e45a30b17cf8913c3b47ed6",
    # Positioning inputs include the score digest. The positions are compared below.
    "b22127a9947d0d8396d9e541431e802903435bae3ef8e31285e32956b23b566d":
        "eb0e2c77300511ebc693fcd1dd29dbfa44ffbe332aed6c3f8a8b3781589a539c",
}
_TABLES = (
    "ball_events", "clips", "match_contexts", "metric_snapshots", "player_identity_maps",
    "player_position_samples", "point_outcome_gt_labels", "point_score_predictions", "points",
    "published_match_summaries", "serve_attempts", "shot_geometry_features",
    "shot_hitter_estimates", "team_pair_assignments",
)


def _normalize(value, digests: dict[str, str]):
    if isinstance(value, str):
        return digests.get(value, value)
    if isinstance(value, list):
        return [_normalize(item, digests) for item in value]
    if isinstance(value, dict):
        return {key: _normalize(item, digests) for key, item in value.items()}
    return value


def _rows(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        values = list(reader)
    key = "match_context_id" if path.stem == "published_match_summaries" else "id"
    indexed = {
        row[key]: {
            name: json.loads(value) if value.startswith(("{", "[")) else value
            for name, value in row.items() if name not in ("created_at", "updated_at")
        }
        for row in values
    }
    if key not in columns or len(indexed) != len(values):
        raise ValueError(f"Cannot uniquely identify exported rows: {path.name}")
    return indexed


def _without_regenerated_projection_metadata(row: dict) -> dict:
    summary = dict(row["summary"])
    summary.pop("imported_at")
    source = dict(summary["source"])
    source.pop("generated_at")
    summary["source"] = source
    return {
        **{key: value for key, value in row.items() if key not in ("input_fingerprints", "input_revision")},
        "summary": summary,
    }


def compare(baseline: Path, result: Path) -> bool:
    old = json.loads((baseline / "statistics.json").read_bytes())
    new = json.loads((result / "statistics.json").read_bytes())
    assert _REKEYED_DIGESTS[old["outcome_gt_policy"]["gt_sha256"]] == new["outcome_gt_policy"]["gt_sha256"]
    digests = {**_REKEYED_DIGESTS, old["generation"]: new["generation"]}
    normalized = _normalize(old, digests)
    raw_statistics_diffs = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
    statistics_diffs = sorted(key for key in normalized.keys() | new.keys() if normalized.get(key) != new.get(key))
    table_diffs = {}

    for table in _TABLES:
        a, b = (_rows(root / "tables" / f"{table}.csv") for root in (baseline, result))
        raw_fields: Counter[str] = Counter()
        fields: Counter[str] = Counter()
        for key in a.keys() & b.keys():
            left, right = a[key], b[key]
            raw_fields.update(name for name in left.keys() | right.keys() if left.get(name) != right.get(name))
            if table == "published_match_summaries":
                # The copied DB has different xmin/tableoid values and timestamps.
                left = _without_regenerated_projection_metadata(left)
                right = _without_regenerated_projection_metadata(right)
            left = _normalize(left, digests)
            fields.update(name for name in left.keys() | right.keys() if left.get(name) != right.get(name))
        table_diffs[table] = {
            "old_rows": len(a), "new_rows": len(b), "inventory_diff": len(a.keys() ^ b.keys()),
            "raw_changed_columns": dict(sorted(raw_fields.items())),
            "changed_columns_after_normalization": dict(sorted(fields.items())),
        }

    print(json.dumps({
        "points": len(new["point_outcomes"]), "statistics_cells": len(new["metric_snapshots"]),
        "raw_changed_statistics_sections": raw_statistics_diffs,
        "changed_statistics_sections_after_normalization": statistics_diffs,
        "tables": table_diffs,
    }, indent=2, sort_keys=True))
    return not statistics_diffs and not any(
        row["inventory_diff"] or row["changed_columns_after_normalization"] for row in table_diffs.values()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.baseline, args.result) else 1)
