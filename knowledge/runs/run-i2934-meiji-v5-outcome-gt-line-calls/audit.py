"""Audit the Meiji multiview-v5 statistics with the point outcome GT (issue 2934)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy import func, insert, select

sys.path.insert(0, str(Path.cwd() / "knowledge/runs/run-i2914-meiji-statistics-shared-inputs"))
from audit import (  # noqa: E402
    PROJECTS_PIN,
    V5_PIN,
    digest,
    metrics_coverage,
    save,
    verify_attributions,
)

from src.tennis_scene.analytics.db.connection import analytics_engine  # noqa: E402
from src.tennis_scene.analytics.db.models import (  # noqa: E402
    Organization,
    PointOutcomeGtLabel,
    Team,
)
from src.tennis_scene.analytics.statistics_confirmation import (  # noqa: E402
    GT_SERVE_ROUTE_REASONS,
    ConfirmationRoute,
)

GT_PIN = "6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02"
ALL_SOURCES = "ai_draft,human_reviewed,human_corrected"
POLICIES = {
    "default": (ALL_SOURCES, "high"),
    "low": (ALL_SOURCES, "low"),
    "no_drafts": ("human_reviewed,human_corrected", "low"),
}
VOLATILE = (
    "generation",
    "confirmation_evidence",
    "serve_number_evidence",
    "outcome_gt_policy",
)
GT_ROUTES = (ConfirmationRoute.GT_TERMINAL, *GT_SERVE_ROUTE_REASONS)


def key(cell: dict[str, Any]) -> str:
    filters = {k: v for k, v in cell["filters"].items() if k not in VOLATILE}
    return json.dumps(
        [cell["metric_id"], cell["subject_type"], cell["subject_id"], filters],
        sort_keys=True,
    )


def state(cell: dict[str, Any]) -> tuple[Any, ...]:
    return (cell["status"], cell["numerator"], cell["denominator"])


def compare(
    before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> dict[str, Any]:
    old = {key(cell): cell for cell in before}
    new = {key(cell): cell for cell in after}
    if len(old) != len(before) or len(new) != len(after):
        raise ValueError("Cell keys are not unique")
    transitions: Counter[str] = Counter()
    by_metric: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name in sorted(set(old) | set(new)):
        a, b = old.get(name), new.get(name)
        if a is None or b is None:
            transitions["only_before" if b is None else "only_after"] += 1
            continue
        if state(a) == state(b):
            transitions["unchanged"] += 1
            continue
        label = f"{a['status']}->{b['status']}"
        transitions[label] += 1
        by_metric[a["metric_id"]][label] += 1
        if len(examples[a["metric_id"]]) < 3:
            examples[a["metric_id"]].append(
                {
                    "key": json.loads(name),
                    "before": dict(zip(("status", "n", "d"), state(a))),
                    "after": dict(zip(("status", "n", "d"), state(b))),
                    "after_unknown_by_reason": b["unknown_by_reason"],
                }
            )
    return {
        "transitions": dict(sorted(transitions.items())),
        "changed_by_metric": {
            metric: dict(sorted(counts.items()))
            for metric, counts in sorted(by_metric.items())
        },
        "examples": dict(sorted(examples.items())),
    }


def gt_route_usage(cells: list[dict[str, Any]]) -> dict[str, Any]:
    usage: dict[str, dict[str, Any]] = {}
    for cell in cells:
        routes = cell["filters"]["confirmation_evidence"]["by_route"]
        for route in GT_ROUTES:
            group = routes.get(route)
            if group is None:
                continue
            row = usage.setdefault(
                f"{cell['metric_id']}|{route}",
                {
                    "cells": 0,
                    "candidates": 0,
                    "adopted": 0,
                    "outcome_dependent": group.get("outcome_dependent"),
                    "excluded_by_reason": Counter(),
                    "label_candidates_by_source": Counter(),
                    "label_adopted_by_source": Counter(),
                    "cells_with_draft_units": 0,
                    "draft_units": 0,
                },
            )
            row["cells"] += 1
            row["candidates"] += group["candidates"]
            row["adopted"] += group["adopted"]
            row["excluded_by_reason"].update(group["excluded_by_reason"])
            for kind, counts in group.get("outcome_gt_sources", {}).items():
                row["label_candidates_by_source"][kind] += counts["candidates"]
                row["label_adopted_by_source"][kind] += counts["adopted"]
            drafts = group.get("draft_unit_ids", [])
            row["draft_units"] += len(drafts)
            row["cells_with_draft_units"] += bool(drafts)
    return {
        name: {
            field: dict(value) if isinstance(value, Counter) else value
            for field, value in row.items()
        }
        for name, row in sorted(usage.items())
    }


def unknown_reasons(cells: list[dict[str, Any]], metric: str) -> dict[str, int]:
    total: Counter[str] = Counter()
    for cell in cells:
        if cell["metric_id"] == metric:
            total.update(cell["unknown_by_reason"])
    return dict(sorted(total.items()))


def candidate_cells(cells: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return sorted(
        (key(cell), *state(cell))
        for cell in cells
        if cell["metric_id"] == "conditional.landing_geometry_out_rate"
    )


def count_gt_labels(release_id: int) -> dict[str, dict[str, int]]:
    labels = PointOutcomeGtLabel.__table__
    engine = analytics_engine()
    try:
        with engine.connect() as connection:
            counts = {}
            for field in ("terminal_cause", "label_source_kind", "confidence"):
                column = labels.c[field]
                statement = (
                    select(column, func.count())
                    .where(labels.c.release_id == release_id)
                    .group_by(column)
                )
                counts[field] = dict(connection.execute(statement).tuples().all())
            return counts
    finally:
        engine.dispose()


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    source_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "src"], check=True)
    data_root = args.data_root.resolve()
    root = data_root / "tennis_multiview/processed/meiji_4cam"
    release = root / "benchmarks/multiview-v5"
    gt_file = root / "point_outcome_gt/terminal_cause_gt.v1.json"
    serve_observations = gt_file.parent / "observations_v1/serves.tsv"
    if digest((release / "manifest.json").read_bytes()) != V5_PIN:
        raise ValueError("Unexpected multiview-v5 manifest SHA-256")
    if digest(gt_file.read_bytes()) != GT_PIN:
        raise ValueError("Unexpected terminal GT SHA-256")
    args.output.mkdir(parents=True)
    timings: dict[str, float] = {}

    def call(label: str, *command: str) -> bytes:
        start = time.monotonic()
        print(f"{label} started", flush=True)
        path = args.output / f"{label}.json"
        with path.open("wb") as stream:
            subprocess.run(
                [sys.executable, "-m", "src.tennis_scene.analytics", *command],
                check=True,
                stdout=stream,
            )
        timings[label] = round(time.monotonic() - start, 3)
        print(f"{label} done in {timings[label]}s", flush=True)
        return path.read_bytes()

    call("db-upgrade", "db", "upgrade")
    call("db-check", "db", "check")
    engine = analytics_engine()
    try:
        with engine.begin() as connection:
            postgres = connection.exec_driver_sql("SHOW server_version").scalar_one()
            revision = connection.exec_driver_sql(
                "SELECT version_num FROM alembic_version"
            ).scalar_one()
            org = connection.scalar(
                insert(Organization)
                .values(slug="v5-gt-audit", name="V5 GT Audit")
                .returning(Organization.id)
            )
            owner = str(
                connection.scalar(
                    insert(Team)
                    .values(organization_id=org, slug="v5-gt-audit", name="V5 GT")
                    .returning(Team.id)
                )
            )
    finally:
        engine.dispose()

    ids = json.loads(
        call(
            "ingest",
            "ingest",
            "--data-root",
            str(data_root),
            "--release-root",
            str(release),
            "--manifest-sha256",
            V5_PIN,
            "--projects",
            str(root / "projects.json"),
            "--projects-sha256",
            PROJECTS_PIN,
            "--owner-team",
            owner,
        )
    )
    ingest = ("--owner-team", owner, "--ingest-run", str(ids["ingest_run_id"]))
    match = ("--owner-team", owner, "--match-context", str(ids["match_context_id"]))
    pinned = ("--benchmark", str(release), "--manifest-sha256", V5_PIN, *ingest)
    call("hitter", "hitter", *pinned)
    geometry = json.loads(call("geometry", "geometry", *pinned))
    if geometry["scene_schema_version"] != 5:
        raise ValueError("Geometry did not use SceneResult v5")
    call("identity", "identity", *pinned)
    attributions = json.loads(call("attributions", "attributions", *ingest))

    store = (
        "outcome-gt", "store", "--terminal-gt", str(gt_file),
        "--serve-observations", str(serve_observations), *pinned,
    )
    stored = json.loads(call("gt-store", *store))
    again = json.loads(call("gt-store-again", *store))
    if not stored["created"] or again["created"]:
        raise ValueError("GT store was not created once and then reused")
    if {k: v for k, v in again.items() if k != "created"} != {
        k: v for k, v in stored.items() if k != "created"
    }:
        raise ValueError("Re-storing the GT changed its report")
    expected = {
        "points": 69,
        "lineage": "base_release",
        "label_source_kinds": {"ai_draft": 68, "human_corrected": 1},
        "confidence": {"high": 58, "low": 11},
    }
    if any(stored[field] != value for field, value in expected.items()):
        raise ValueError("Stored GT counts differ from the frozen file")
    causes = stored["terminal_causes"]
    if (causes.get("out_long"), causes.get("out_wide"), causes.get("unknown")) != (
        14,
        8,
        7,
    ):
        raise ValueError("Stored GT terminal causes differ from the frozen file")
    gt_db_counts = count_gt_labels(stored["point_outcome_gt_release_id"])
    if gt_db_counts != {
        "terminal_cause": causes,
        "label_source_kind": stored["label_source_kinds"],
        "confidence": stored["confidence"],
    }:
        raise ValueError("PostgreSQL GT label counts differ from the store report")

    generate = (
        "metrics",
        "generate",
        "--manifest-sha256",
        V5_PIN,
        "--identity-manifest-sha256",
        V5_PIN,
        *match,
    )
    runs: dict[str, dict[str, Any]] = {}
    replays = {}
    for name, (sources, confidence) in (("none", (None, None)), *POLICIES.items()):
        policy = (
            ()
            if sources is None
            else (
                "--terminal-gt-sha256",
                GT_PIN,
                "--terminal-gt-sources",
                sources,
                "--terminal-gt-min-confidence",
                confidence,
            )
        )
        first = call(f"gen-{name}", *generate, *policy)
        if name in ("none", "default"):
            if call(f"gen-{name}-replay", *generate, *policy) != first:
                raise ValueError(f"Statistics generation {name} changed on replay")
            replays[name] = digest(first)
        runs[name] = json.loads(first)
    for name, report in runs.items():
        if report["clip_count"] != 69:
            raise ValueError("Unexpected clip coverage")
        policies = {
            json.dumps(cell["filters"]["outcome_gt_policy"], sort_keys=True)
            for cell in report["metric_snapshots"]
        }
        expected_policy = report["outcome_gt_policy"]
        if policies != {json.dumps(expected_policy, sort_keys=True)}:
            raise ValueError(f"Cells of {name} do not record the run policy")
    exported = json.loads(call("export", "export", *match))
    if exported["shot_attributions"] != attributions:
        raise ValueError("Export and attributions CLI disagree")
    verify_attributions(attributions, runs["none"]["shot_results"])
    if (
        len(exported["point_outcome_gt_labels"]) != 69
        or len(exported["point_outcome_gt_releases"]) != 1
    ):
        raise ValueError("Export does not carry the stored GT")
    confidence_by_label = {
        label["id"]: label["confidence"] for label in exported["point_outcome_gt_labels"]
    }
    serve_bases_by_confidence: dict[str, Counter[str]] = defaultdict(Counter)
    for attempt in exported["point_outcome_gt_serve_attempts"]:
        confidence = confidence_by_label[attempt["label_id"]]
        serve_bases_by_confidence[confidence][f"{attempt['result_basis']}|{attempt['result']}"] += 1

    cells = {name: report["metric_snapshots"] for name, report in runs.items()}
    gt_cell = max(
        (
            cell
            for cell in cells["default"]
            if cell["metric_id"] == "point.terminal_cause_count"
            and "denominator_support_outcome_gt_label_ids" in cell["source_ids"]
        ),
        key=lambda cell: (cell["denominator"], -cell["id"]),
    )
    evidence = json.loads(
        call(
            "evidence-gt-cell",
            "metrics",
            "evidence",
            "--owner-team",
            owner,
            "--id",
            str(gt_cell["id"]),
        )
    )
    labels = [
        item
        for item in evidence["evidence"]
        if item["group"] == "denominator_support_outcome_gt_label_ids"
    ]
    if [item["id"] for item in labels] != gt_cell["source_ids"][
        "denominator_support_outcome_gt_label_ids"
    ] or any(
        item["record"]["release"]["gt_sha256"] != GT_PIN
        or item["record"]["label"]["label_source_kind"] == "manual_confirmed"
        for item in labels
    ):
        raise ValueError("GT label evidence does not trace to the pinned release")

    line_calls = {}
    for name, (sources, confidence) in (
        ("high", (ALL_SOURCES, "high")),
        ("low", (ALL_SOURCES, "low")),
    ):
        line_calls[name] = json.loads(
            call(
                f"line-calls-{name}",
                "outcome-gt",
                "line-calls",
                *match,
                "--terminal-gt-sha256",
                GT_PIN,
                "--terminal-gt-sources",
                sources,
                "--terminal-gt-min-confidence",
                confidence,
            )
        )

    baseline = json.loads((args.baseline / "gen-first.json").read_bytes())
    candidate = {name: candidate_cells(rows) for name, rows in cells.items()}
    summary = {
        "source_head": source_head,
        "postgres": postgres,
        "alembic_revision": revision,
        "manifest_sha256": V5_PIN,
        "projects_sha256": PROJECTS_PIN,
        "terminal_gt_sha256": GT_PIN,
        "gt_store": stored,
        "gt_db_counts": gt_db_counts,
        "gt_serve_bases_by_confidence": serve_bases_by_confidence,
        "replay_sha256": replays,
        "snapshot_counts": {name: len(rows) for name, rows in cells.items()},
        "cells_by_status": {
            name: dict(Counter(cell["status"] for cell in rows))
            for name, rows in cells.items()
        },
        "baseline_2919_vs_none": compare(baseline["metric_snapshots"], cells["none"]),
        "none_vs_policy": {
            name: compare(cells["none"], cells[name]) for name in POLICIES
        },
        "gt_route_usage": {name: gt_route_usage(cells[name]) for name in POLICIES},
        "terminal_cause_unknown_reasons": {
            name: unknown_reasons(rows, "point.terminal_cause_count")
            for name, rows in cells.items()
        },
        "geometry_candidate_unchanged_by_policy": all(
            [row[1:] for row in candidate[name]]
            == [row[1:] for row in candidate["none"]]
            for name in POLICIES
        ),
        "outcome_gt_diagnostics": {
            name: dict(
                Counter(row["reason"] for row in report["outcome_gt_diagnostics"])
            )
            for name, report in runs.items()
        },
        "point_terminal_causes": {
            name: dict(
                Counter(
                    f"{row['terminal_cause']}|{row['terminal_cause_source']}"
                    for row in report["point_results"]
                )
            )
            for name, report in runs.items()
        },
        "point_terminal_holds": {
            name: dict(
                Counter(
                    row["terminal_binding_reason"] or "(none)"
                    for row in report["point_results"]
                )
            )
            for name, report in runs.items()
        },
        "gt_evidence_example": {
            "snapshot_id": gt_cell["id"],
            "metric": gt_cell["metric_id"],
            "subject": gt_cell["subject_id"],
            "filters": {
                k: v for k, v in gt_cell["filters"].items() if k not in VOLATILE
            },
            "labels": len(labels),
            "label_source_kinds": dict(
                Counter(item["record"]["label"]["label_source_kind"] for item in labels)
            ),
        },
        "timing_seconds": timings,
    }
    save(args.output / "line-calls.json", line_calls)
    save(
        args.output / "metrics-coverage.json",
        {name: metrics_coverage(rows) for name, rows in cells.items()},
    )
    save(args.output / "summary.json", summary)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in ("source_head", "snapshot_counts", "timing_seconds")
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    run()
