"""Compare the registered and corrected game-rate cells from saved replays."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from time import perf_counter
from typing import Any

from assessment_rules import CELL_RULES, compare_metric, joint_status, rule_settings
from freeze import FrozenConfirmation, file_sha256, selected_conditions
from pilot import V6_MANIFEST, Condition
from plan import RUN, read_plan
from sqlalchemy import Connection

from src.tennis_scene.analytics.comparison.report import index_cells
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.db.statistics import read_statistics_tables
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.statistics import aggregate_cells, statistics_input
from src.tennis_scene.analytics.statistics_attribution import Tables
from src.utils.io import write_json_atomic

Row = dict[str, Any]
GAME_METRICS = ("game.service_win_rate", "game.return_win_rate")


@dataclass(frozen=True)
class SavedStage:
    name: str
    splits: tuple[str, ...]
    split_counts: dict[str, int]
    cases: tuple[Condition, ...]
    hashes: dict[str, str]
    scores: Path
    scores_sha256: str | None

    def documents(self, work: Path) -> Iterator[tuple[Condition, Row]]:
        for case in self.cases:
            path = work / self.name / f"{case.label}.json"
            raw = path.read_bytes()
            document = json.loads(raw)
            if (
                sha256(raw).hexdigest() != self.hashes[case.label]
                or document["scope"] != self.name
                or Counter(
                    row["split"] for row in document["measurements_by_clip"].values()
                )
                != self.split_counts
            ):
                raise ValueError(f"Saved replay differs from the receipt: {path}")
            yield case, document


def read_stages(work: Path) -> tuple[FrozenConfirmation, tuple[SavedStage, ...]]:
    plan = read_plan()
    path = RUN / "freeze.json"
    document = json.loads(path.read_bytes())
    cases = selected_conditions(plan, document["selection"])
    replay = json.loads((work / "confirmation-replay.json").read_bytes())
    original = json.loads((RUN / "execution-evidence.json").read_bytes())
    freeze_pin = file_sha256(path)
    if (
        document["condition_list_sha256"] != digest_json(document["condition_list"])
        or document["settings"]["thresholds"] != rule_settings()
        or file_sha256(work / "development-assessment" / "assessment.json")
        != original["development_assessment"]["assessment_data_sha256"]
        or replay["freeze_sha256"] != freeze_pin
        or replay != original["confirmation_replay"]
        or set(replay["conditions"]) != {case.label for case in cases}
    ):
        raise ValueError("Saved confirmation receipt or freeze differs from the run")
    dev = {
        row["condition"].split("/", 1)[1]: row["result_sha256"]
        for line in (work / "budget.jsonl").read_text().splitlines()
        if (row := json.loads(line))["event"] == "completed"
        and row["condition"].startswith("development/")
    }
    if set(dev) != {case.label for case in plan.development}:
        raise ValueError("Development budget does not cover the registered conditions")
    return FrozenConfirmation(document, freeze_pin, cases), (
        SavedStage(
            "development",
            ("development", "train", "val"),
            plan.settings["development_split_counts"],
            plan.development,
            dev,
            work / "development-assessment" / "condition-assessment.json",
            None,
        ),
        SavedStage(
            "confirmation",
            ("test",),
            plan.settings["confirmation_split_counts"],
            cases,
            replay["conditions"],
            work / "confirmation-assessment" / "test-scores.json",
            original["test_scoring"]["test_scores_sha256"],
        ),
    )


def read_case_tables(
    db: Connection, document: Row, boundary: str, splits: dict[str, int]
) -> tuple[Tables, InputPolicy]:
    context = document["contexts"][boundary]
    owner = db.exec_driver_sql(
        "SELECT id FROM teams WHERE slug = 'meiji-c22'"
    ).scalar_one()
    tables, policy = read_statistics_tables(
        db,
        context["match_context_id"],
        owner,
        "auto",
        None,
        None,
        V6_MANIFEST,
    )
    [run] = tables["ingest_runs"]
    if (
        run["id"] != context["ingest_run_id"]
        or run["summary_json"]["condition_sha256"] != document["condition_sha256"]
        or run["summary_json"]["point_inference"]["boundaries"] != boundary
        or policy.to_record() != context["input_policy"]
        or policy.outcome_gt is not None
        or Counter(row["split"] for row in tables["clips"]) != splits
    ):
        raise ValueError("Persisted Auto ingest differs from the replay receipt")
    return tables, policy


def decision(record: Row) -> str:
    if not record["applicable"]:
        return "N"
    return {"pass": "P", "fail": "F", "undetermined": "U"}[record["status"]]


def compare_games(
    before: Row, after: Row, old_control: Row, new_control: Row, official: Row
) -> tuple[list[Row], list[Row], list[Row]]:
    cells, checks_changed, decisions = [], [], []
    checks = []
    for item in official["checks"]:
        if item["metric"] not in GAME_METRICS:
            checks.append(item)
            continue
        metric = item["metric"]
        rule = CELL_RULES[metric]
        old, new = (
            next(
                check
                for check in compare_metric(control[metric], trial[metric], rule)[
                    "checks"
                ]
                if check["criterion"] == item["criterion"]
            )
            for control, trial in ((old_control, before), (new_control, after))
        )
        metadata = {"metric": metric, "family": item["family"]}
        if {**old, **metadata} != item:
            raise ValueError(f"Cannot reproduce the registered criterion: {item}")
        checks.append({**new, **metadata})
        if old != new:
            checks_changed.append({**metadata, "old": old, "new": new})
        if decision(old) != decision(new):
            decisions.append(
                {
                    "metric": metric,
                    "criterion": item["criterion"],
                    "old": decision(old),
                    "new": decision(new),
                }
            )
    status = joint_status(checks)
    if status != official["status"]:
        decisions.append(
            {"criterion": "joint", "old": official["status"], "new": status}
        )
    for metric in GAME_METRICS:
        for key in sorted(before[metric].keys() | after[metric].keys()):
            old_cell, new_cell = before[metric].get(key), after[metric].get(key)
            if old_cell != new_cell:
                cells.append(
                    {"metric": metric, "key": key, "old": old_cell, "new": new_cell}
                )
    return cells, checks_changed, decisions


def audit_stage(
    work: Path,
    stage: SavedStage,
    boundaries: list[str],
    report: Row,
) -> None:
    if (
        stage.scores_sha256 is not None
        and file_sha256(stage.scores) != stage.scores_sha256
    ):
        raise ValueError("The registered assessment file differs from its receipt")
    official = {
        (row["label"], row["boundary"], row["split"]): row
        for row in json.loads(stage.scores.read_bytes())
    }
    if set(official) != {
        (case.label, boundary, split)
        for case in stage.cases
        for boundary in boundaries
        for split in stage.splits
    }:
        raise ValueError("Registered assessment scope is incomplete")
    controls: dict[tuple[str, str, str], tuple[Row, Row]] = {}
    engine = analytics_engine(os.environ[f"C22_{stage.name.upper()}_DATABASE_URL"])
    try:
        for case, document in stage.documents(work):
            path = work / f"{stage.name}-assessment" / f"{case.label}-evidence.json.gz"
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                evidence = json.load(stream)
            control_label = Condition(case.control, 0, case.seed).label
            with engine.connect().execution_options(postgresql_readonly=True) as db:
                for boundary in boundaries:
                    tables, policy = read_case_tables(
                        db, document, boundary, stage.split_counts
                    )
                    data = statistics_input(tables, input_policy=policy)
                    context = document["contexts"][boundary]
                    for split in stage.splits:
                        if stage.name == "development":
                            previous = evidence[f"{boundary}/{split}"]["c5_cells"]
                        else:
                            previous = evidence[boundary][split]["c5_cells"]
                        subset = (
                            None
                            if split == "development"
                            else frozenset(
                                row["id"]
                                for row in tables["clips"]
                                if row["split"] == split
                            )
                        )
                        cells = aggregate_cells(
                            tables,
                            data,
                            scope={
                                "generation": context["generation"],
                                "mode": "auto",
                                "input_policy": policy.to_record(),
                            },
                            reference=True,
                            clip_subset=subset,
                        )
                        indexes = index_cells(
                            cells, tables, oracle=boundary == "oracle_clip"
                        )
                        before = {metric: previous[metric] for metric in GAME_METRICS}
                        after = json.loads(
                            json.dumps(
                                {metric: indexes[metric] for metric in GAME_METRICS}
                            )
                        )
                        if case.label == control_label:
                            controls[(control_label, boundary, split)] = before, after
                        original = official[(case.label, boundary, split)]
                        old_control, new_control = controls[
                            (control_label, boundary, split)
                        ]
                        outcome = compare_games(
                            before, after, old_control, new_control, original
                        )
                        scope = {
                            "label": case.label,
                            "boundary": boundary,
                            "split": split,
                        }
                        report["scopes"][split] += 1
                        for rows, name in zip(
                            outcome, ("cells", "checks", "decisions"), strict=True
                        ):
                            report[name].extend({**scope, **row} for row in rows)
            print(
                f"{stage.name}/{case.label}: inspected both saved boundaries",
                flush=True,
            )
    finally:
        engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    frozen, stages = read_stages(args.work)
    report = {
        "implementation_head": check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "script_sha256": file_sha256(Path(__file__)),
        "freeze_sha256": frozen.sha256,
        "registered_scores_sha256": {
            stage.name: file_sha256(stage.scores) for stage in stages
        },
        "scopes": Counter(),
        "cells": [],
        "checks": [],
        "decisions": [],
    }
    for stage in stages:
        audit_stage(args.work, stage, frozen.document["settings"]["boundaries"], report)
    report["wall_seconds"] = perf_counter() - start
    write_json_atomic(args.output, report)
    print(
        f"Review game rates: {dict(report['scopes'])}, {len(report['cells'])} changed cells, "
        f"{len(report['decisions'])} changed decisions",
        flush=True,
    )
    if report["decisions"]:
        raise SystemExit("Registered ratings changed. Parent decision required.")


if __name__ == "__main__":
    main()
