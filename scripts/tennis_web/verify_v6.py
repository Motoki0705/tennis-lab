"""Development check for every Web API metric cell against the V6 receipt."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.tennis_scene.analytics.metrics import METRIC_DEFINITIONS
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_EXCLUSIONS,
)
from src.tennis_web.backend.app import app

_KINDS = {
    ("complete", "exact"): "confirmed",
    ("complete", "reference"): "reference",
    ("partial", "exact"): "reference",
    ("partial", "reference"): "reference",
    ("complete", "bounds"): "interval",
    ("partial", "bounds"): "interval",
    ("unavailable", "bounds"): "interval",
    ("unavailable", "unavailable"): "unavailable",
}

_EVIDENCE_FIELDS = {
    "subjectType": "subject_type",
    "subjectId": "subject_id",
    "binVersion": "bin_version",
    "status": "status",
    "estimateKind": "estimate_kind",
    "numerator": "numerator",
    "denominator": "denominator",
    "candidateCount": "candidate_count",
    "unknownCount": "unknown_count",
    "unknownByReason": "unknown_by_reason",
    "excludedByReason": "excluded_by_reason",
}


def _compare(cell: dict[str, Any], raw: dict[str, Any]) -> None:
    key = raw["id"]
    evidence = cell["evidence"]
    for api, source in _EVIDENCE_FIELDS.items():
        if evidence[api] != raw[source]:
            raise ValueError(f"Snapshot {key} disagrees on {api}")
    filters = raw["filters"].copy()
    for provenance in (
        "confirmation_evidence",
        "generation",
        "input_policy",
        "mode",
        "comparison_estimator",
    ):
        filters.pop(provenance, None)
    if evidence["filters"] != filters:
        raise ValueError(f"Snapshot {key} disagrees on filters")
    team = raw["subject_type"] == "team"
    expected_condition = {}
    if filters:
        expected_condition["filters"] = filters
    if raw["bin_version"] is not None:
        expected_condition["binVersion"] = raw["bin_version"]
    if not team:
        expected_condition["subject"] = [raw["subject_type"], raw["subject_id"]]
    condition = cell["condition"]
    if cell["side"] != (raw["subject_id"] if team else None) or (
        (json.loads(condition) if condition is not None else None)
        != (expected_condition or None)
    ):
        raise ValueError(f"Snapshot {key} disagrees on scoring side or condition")
    kind = _KINDS[raw["status"], raw["estimate_kind"]]
    unresolved = raw["unknown_count"] + sum(
        raw["excluded_by_reason"].get(reason, 0)
        for reason in OUTCOME_DEPENDENT_EXCLUSIONS
    )
    if kind == "confirmed" and unresolved:
        kind = "reference"
    match kind:
        case "confirmed" | "reference":
            fields = {name: raw[name] for name in ("value", "numerator", "denominator")}
            if kind == "reference":
                fields["unresolved"] = unresolved
        case "interval":
            fields = {
                "low": raw["lower_bound"],
                "high": raw["upper_bound"],
                "reference": raw["value"],
                "denominator": raw["denominator"],
                "unresolved": unresolved,
            }
        case "unavailable":
            reasons = raw["unknown_by_reason"].keys() | raw["excluded_by_reason"].keys()
            fields = {
                "reason": ", ".join(sorted(reasons))
                if reasons
                else "no_resolved_observations"
            }
    if cell["value"] != {"kind": kind, **fields}:
        raise ValueError(f"Snapshot {key} disagrees on the mapped {kind} value")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path)
    args = parser.parse_args()
    token = os.environ.get("TENNIS_WEB_VERIFY_TOKEN")
    if not token:
        parser.error(
            "Set TENNIS_WEB_VERIFY_TOKEN to a fresh token for an approved V6 account"
        )
    report = json.loads(args.statistics.read_text(encoding="utf-8"))
    match_id = f"m-{report['match_context_id']}"
    with TestClient(app) as client:
        client.get("/healthz").raise_for_status()
        client.headers["Authorization"] = f"Bearer {token}"
        listed = client.get("/v0/matches").raise_for_status().json()
        detail = client.get(f"/v0/matches/{match_id}").raise_for_status().json()
    if [row["id"] for row in listed] != [match_id]:
        raise ValueError("Expected the dedicated V6 match in the API list")
    if (
        detail["source"]["generation"] != report["generation"]
        or detail["source"]["manifestSha256"] != report["manifest_sha256"]
        or detail["metricsStatus"] != "current"
    ):
        raise ValueError("API match provenance differs from the statistics receipt")

    snapshots = report["metric_snapshots"]
    cells = {cell["evidence"]["snapshotId"]: cell for cell in detail["metrics"]}
    if len(cells) != len(detail["metrics"]) or cells.keys() != {
        str(row["id"]) for row in snapshots
    }:
        raise ValueError("API snapshot IDs are duplicated or differ from the receipt")
    definitions = {
        item["id"]: (item["scope"], item["definitionVersion"])
        for item in detail["metricDefinitions"]
    }
    keys = {
        (cell["metricId"], cell["side"], cell["condition"]) for cell in cells.values()
    }
    if len(keys) != len(cells):
        raise ValueError("API metric cell keys are duplicated")
    for row in snapshots:
        cell = cells[str(row["id"])]
        metric_id = row["metric_id"]
        scope = "side" if row["subject_type"] == "team" else "match"
        if scope == "match" and "team" in METRIC_DEFINITIONS[metric_id].subject_types:
            metric_id += ":match"
        if cell["metricId"] != metric_id or definitions.get(metric_id) != (
            scope,
            row["definition_version"],
        ):
            raise ValueError(f"Unexpected metric definition for snapshot {row['id']}")
        _compare(cell, row)
    if any(
        (metric, "A", None) not in keys or (metric, "B", None) not in keys
        for metric, _, condition in keys
        if definitions[metric][0] == "side" and condition is None
    ):
        raise ValueError("A V6 comparison metric is missing an unconditioned side")
    shots = [shot for point in detail["points"] for shot in point["shots"]]
    print(
        json.dumps(
            {
                "match_id": match_id,
                "generation": report["generation"],
                "clips": report["clip_count"],
                "metric_definitions": len(definitions),
                "metric_cells": len(snapshots),
                "matching_cells": len(cells),
                "value_kinds": Counter(
                    cell["value"]["kind"] for cell in cells.values()
                ),
                "losses_excluded_points": detail["pointEndings"]["excludedPoints"],
                "shots_with_court_end": sum(
                    shot["courtEndSource"] is not None for shot in shots
                ),
                "court_end_sources": Counter(
                    shot["courtEndSource"]
                    for shot in shots
                    if shot["courtEndSource"] is not None
                ),
                "shots_with_contact": sum(
                    shot["contact"] is not None for shot in shots
                ),
                "contact_missing_reasons": Counter(
                    shot["contactMissingReason"] or "available" for shot in shots
                ),
                "shots_with_landing": sum(
                    shot["landing"] is not None for shot in shots
                ),
                "landing_missing_reasons": Counter(
                    shot["landingMissingReason"] or "available" for shot in shots
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
