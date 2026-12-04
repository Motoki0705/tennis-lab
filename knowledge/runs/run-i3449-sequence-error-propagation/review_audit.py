"""Audit the C23 review fixes against the frozen archives without reopening test GT."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from time import monotonic
from types import ModuleType
from unittest.mock import patch

import assessment_inputs
from assess_sequence import connect_replays, reference_database_url
from assessment_archive import METHODS, RUN, Row, read_inventory
from assessment_compare import FAMILIES, depth_coverage, select_development, status_code
from assessment_rules import CELL_RULES, compare_metric, coverage_criterion
from assessment_scope import (
    ALL_CLIPS,
    CONFIRMATION,
    AssessmentScope,
    _verify_projection,
    eligible_depths,
    read_verified_scope,
    scoring_reference,
)
from confirm_sequence import (
    FREEZE,
    GROUPS,
    audit_development,
    inventory_pin,
    selected_cases,
)
from degraded import development_conditions
from development_reference import (
    connect_development_reference,
    provision_development_reference,
)
from execution import WALL_LIMIT_S, fixed_bytes, guard_reference_files
from pilot import Condition
from plan import read_plan
from sqlalchemy import Connection, event
from sqlalchemy.exc import ProgrammingError

from src.tennis_scene.analytics import statistics
from src.tennis_scene.analytics.comparison.report import index_cells
from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import ANNOTATED_SEQUENCE
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.baseline import BASELINE_VERSION
from src.tennis_scene.analytics.statistics_attribution import Tables
from src.utils.io import write_json_atomic

ROOT = RUN.parents[2]
REVIEWED_HEAD = "7c503c2ed7b63f21885639d65a926762375ff70d"
SEQUENCE_MODULE = "src/tennis_scene/analytics/statistics_sequence.py"
DEV_REFERENCE_PIN = "5b104b3d3a9580e21f313b5b4d3523a82cd7299f7d316e9f528f75a293907710"
CellIndex = dict[str, dict[str, Row]]


def _git_source(head: str, path: Path) -> bytes:
    return subprocess.check_output(
        ["git", "show", f"{head}:{path.relative_to(ROOT).as_posix()}"],
        cwd=ROOT,
    )


def _historical_module(name: str, head: str, path: Path) -> ModuleType:
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(_git_source(head, path), str(path), "exec"), module.__dict__)
    return module


def _load(path: Path, pin: str | None = None) -> Row:
    return json.loads(fixed_bytes(path, pin) if pin else path.read_bytes())


@contextmanager
def _reference_reader(context: Row) -> Iterator[tuple[Connection, str]]:
    engine = analytics_engine(reference_database_url())
    schema = f"c23_reference_review_{token_hex(8)}"
    quote = engine.dialect.identifier_preparer.quote_identifier
    try:
        with engine.connect() as db:
            source = quote(db.exec_driver_sql("SELECT current_schema()").scalar_one())
        url = provision_development_reference(
            engine,
            context["match_context_id"],
            context["ingest_run_id"],
            schema=schema,
        )
        assert url.username is not None
        reader = quote(url.username)
        try:
            with ExitStack() as stack:
                db = connect_development_reference(stack, url, schema=schema)
                yield db, source
        finally:
            with engine.begin() as db:
                db.exec_driver_sql(f"DROP SCHEMA {quote(schema)} CASCADE")
                db.exec_driver_sql(f"DROP OWNED BY {reader}")
                db.exec_driver_sql(f"DROP ROLE {reader}")
    finally:
        engine.dispose()


def audit_reference(
    archive: Path,
    job: Path,
    frozen: Row,
    assessment: Row,
    settings: Row,
) -> Row:
    recorded = frozen["development"]
    receipt = _load(job / "completion.json")
    meta = _load(job / "meta.json")
    command = meta["command"]
    if (
        receipt["job_id"] != recorded["job_id"]
        or meta["job_id"] != receipt["job_id"]
        or receipt["state"] != "done"
        or receipt["exit_code"] != 0
        or assessment["head"] != recorded["head"]
        or not any(arg.endswith("/assess_sequence.py") for arg in command)
        or command[command.index("--reference-archive") + 1] != str(archive)
    ):
        raise ValueError("Original development job provenance differs")
    head = assessment["head"]
    helper = Path(assessment_inputs.__file__).resolve()
    helper_bytes = _git_source(head, helper)
    if helper_bytes != helper.read_bytes():
        raise ValueError("The C22 reader differs from the original development job")
    historical = _historical_module(
        "_c23_original_reference",
        head,
        RUN / "assessment_scope.py",
    )
    context = _load(archive / "gt-ingest.json", frozen["reference_archive_sha256"])
    statements = []

    def capture(_conn, _cursor, statement, params, _context, _many):
        statements.append({"sql": statement.strip(), "parameters": params})

    with _reference_reader(context) as (db, source):
        event.listen(db, "before_cursor_execute", capture)
        try:
            original, provenance = historical.scoring_reference(
                db,
                archive,
                settings,
                phase="development",
            )
        finally:
            event.remove(db, "before_cursor_execute", capture)
        corrected, corrected_provenance = scoring_reference(
            db,
            archive,
            settings,
            phase="development",
        )
        pin = digest_json({name: asdict(row) for name, row in original.items()})
        corrected_pin = digest_json(
            {name: asdict(row) for name, row in corrected.items()}
        )
        split_counts = dict(Counter(row.split for row in original.values()))
        if (
            pin != DEV_REFERENCE_PIN
            or pin != frozen["development_reference_sha256"]
            or pin != assessment["reference"]["reference_sha256"]
            or corrected_pin != pin
            or split_counts != {"train": 47, "val": 11}
            or any(
                assessment["reference"][key] != value
                for key, value in provenance.items()
            )
            or corrected_provenance != provenance
        ):
            raise ValueError("Original development reference was not reproduced")
        protected_queries = [
            row
            for row in statements
            if any(
                name in row["sql"]
                for name in (
                    "FROM points ",
                    "FROM point_outcome_gt_labels",
                    "FROM point_outcome_gt_serve_attempts",
                )
            )
        ]
        if (
            len(statements) != 6
            or len(protected_queries) != 4
            or any(
                "c.split = ANY(%s)" not in row["sql"]
                or ["train", "val"] not in row["parameters"]
                for row in protected_queries
            )
        ):
            raise ValueError(
                "Original ledger, label or serve SQL was not split-restricted"
            )
        try:
            db.exec_driver_sql(
                f"SELECT l.id FROM {source}.point_outcome_gt_labels l "
                f"JOIN {source}.clips c ON c.id = l.clip_id WHERE c.split = 'test' LIMIT 0"
            )
        except ProgrammingError as error:
            if getattr(error.orig, "sqlstate", None) != "42501":
                raise
        else:
            raise ValueError(
                "The development reader did not reject the held-out source query"
            )
    return {
        "original_job_id": receipt["job_id"],
        "original_head": head,
        "original_connection_boundary": "split_filtered_SQL",
        "restricted_connection_installed_after_measurement": True,
        "original_job_log_sha256": sha256(
            (job / "output.log").read_bytes()
        ).hexdigest(),
        "historical_C22_reader_sha256": sha256(helper_bytes).hexdigest(),
        "sql_reproduced_from_original_source": statements,
        "development_clip_counts": split_counts,
        "original_reference_sha256": pin,
        "restricted_reference_sha256": corrected_pin,
        "restricted_reader_source_select_sqlstate": "42501",
        "test_reference_rows_read": 0,
    }


def audit_window_contacts(tables: Tables) -> tuple[Tables, Row]:
    names = {row["id"]: row["clip_id"] for row in tables["clips"]}
    observed = defaultdict(dict)
    for row in tables["ball_events"]:
        if row["event_source"] == "annotation" and row["adopted_in_v4"] is True:
            observed[row["clip_id"]][row["source_event_id"]] = row["frame"]
    options, differences = [], []
    for row in tables["match_sequence_options"]:
        expected = sorted(
            key
            for key, frame in observed[row["clip_id"]].items()
            if row["start_frame"] <= frame < row["stop_frame"]
        )
        evidence = row["evidence"]
        supplied = evidence.get("source_event_ids")
        if (
            not isinstance(supplied, list)
            or not all(isinstance(key, str) for key in supplied)
            or sorted(supplied) != expected
        ):
            differences.append(
                {
                    "clip": names[row["clip_id"]],
                    "option_index": row["option_index"],
                    "start_frame": row["start_frame"],
                    "stop_frame": row["stop_frame"],
                    "stored_ids": supplied,
                    "expected_ids": expected,
                }
            )
            row = {**row, "evidence": {**evidence, "source_event_ids": expected}}
        options.append(row)
    fixed = {**tables, "match_sequence_options": options} if differences else tables
    return fixed, {"windows": len(options), "differences": differences}


def split_cells(
    tables: Tables,
    policy: InputPolicy,
    scope: Row,
    groups: Mapping[str, frozenset[int]],
) -> AssessmentScope:
    data = statistics.statistics_input(tables, input_policy=policy)
    return AssessmentScope(
        {
            group: index_cells(
                statistics.aggregate_cells(
                    tables,
                    data,
                    scope=scope,
                    reference=True,
                    clip_subset=clips,
                ),
                tables,
                oracle=False,
            )
            for group, clips in groups.items()
        },
        {},
        eligible_depths(data, {row["id"]: row["clip_id"] for row in tables["clips"]}),
    )


def cell_differences(before: CellIndex, after: CellIndex) -> Iterator[Row]:
    for metric in before:
        old, new = before[metric], after[metric]
        for key in sorted(old.keys() | new.keys()):
            if old.get(key) == new.get(key):
                continue
            row = new[key] if key in new else old[key]
            yield {
                "metric": metric,
                "cell_key": key,
                **{name: value for name, value in row.items() if name != "value"},
                "before": old[key]["value"] if key in old else None,
                "after": new[key]["value"] if key in new else None,
            }


def recheck(
    control: tuple[AssessmentScope, AssessmentScope],
    trial: tuple[AssessmentScope, AssessmentScope],
    split: str,
    names: Sequence[str],
    registered: Row,
    context: Row,
) -> tuple[list[Row], list[Row], Row | None]:
    old_control, new_control = control
    old_trial, new_trial = trial
    old_depth = depth_coverage(old_control, old_trial, names)
    if old_depth != registered["landing_depth"]:
        raise ValueError(f"The original landing depth did not reproduce: {context}")
    depth = depth_coverage(new_control, new_trial, names)
    old_checks, new_checks = {}, {}
    for metric, rule in CELL_RULES.items():
        old = compare_metric(
            old_control.cells[split][metric], old_trial.cells[split][metric], rule
        )
        if old != registered["cell_scores"][metric]:
            raise ValueError(
                f"The original {metric} comparison did not reproduce: {context}"
            )
        new = compare_metric(
            new_control.cells[split][metric], new_trial.cells[split][metric], rule
        )
        for comparison, checks in ((old, old_checks), (new, new_checks)):
            checks.update(
                {(metric, row["criterion"]): row for row in comparison["checks"]}
            )
    key = ("landing_depth", "coverage")
    limit = next(
        row["limit"] for row in registered["checks"] if row["metric"] == key[0]
    )
    old_checks[key] = coverage_criterion(old_depth["coverage_relative"], limit)
    new_checks[key] = coverage_criterion(depth["coverage_relative"], limit)
    differences, checks = [], []
    for row in registered["checks"]:
        key = (row["metric"], row["criterion"])
        labels = {field: row[field] for field in ("metric", "family")}
        before = {**labels, **old_checks[key]} if key in old_checks else row
        if before != row:
            raise ValueError(
                f"The original {key} criterion did not reproduce: {context}"
            )
        # These retained point grades use the same projection, anchor and alignment.
        after = {**labels, **new_checks[key]} if key in new_checks else row
        checks.append(after)
        if after != before:
            differences.append(
                {
                    **context,
                    **labels,
                    "criterion": key[1],
                    "before": before,
                    "after": after,
                    "before_code": status_code([before]),
                    "after_code": status_code([after]),
                }
            )
    if registered["status"] != status_code(registered["checks"]):
        raise ValueError(f"The original condition status did not reproduce: {context}")
    depth_difference = (
        {**context, "before": old_depth, "after": depth} if depth != old_depth else None
    )
    return checks, differences, depth_difference


def verdict_differences(
    before: Sequence[Row], after: Sequence[Row], context: Row
) -> Iterator[Row]:
    for family in ("all", *FAMILIES):
        old, new = (
            status_code(
                [row for row in grades if family == "all" or row["family"] == family]
            )
            for grades in (before, after)
        )
        if old != new:
            yield {**context, "family": family, "before_code": old, "after_code": new}


def test_level_differences(
    before: Mapping[tuple[str, str, str], Row],
    after: Mapping[tuple[str, str, str], Row],
    union: Row,
    seeds: Sequence[int],
) -> Iterator[Row]:
    for method in METHODS:
        for axis, strengths in union.items():
            for strength in strengths:
                labels = [Condition(axis, strength, seed).label for seed in seeds]
                lists = [
                    [
                        check
                        for label in labels
                        for check in scores[label, method, "test"]["checks"]
                    ]
                    for scores in (before, after)
                ]
                yield from verdict_differences(
                    *lists,
                    {
                        "phase": "test",
                        "method": method,
                        "axis": axis,
                        "strength": strength,
                    },
                )


def audit_scopes(
    args: argparse.Namespace,
    frozen: Row,
    confirmation: Row,
    selection: Row,
    cases: tuple[Condition, ...],
    chosen: tuple[Condition, ...],
    settings: Row,
    started: float,
) -> Row:
    old_module = _historical_module(
        "_c23_original_game", REVIEWED_HEAD, ROOT / SEQUENCE_MODULE
    )
    controls = {}
    before, after = {}, {}
    cell_changes, criteria_changes, verdict_changes, depth_changes = [], [], [], []
    audit_counts: Counter[str] = Counter()
    chosen_names = {case.label for case in chosen}
    with ExitStack() as stack:
        _, dbs = connect_replays(stack)
        saves, inventory = read_inventory(dbs, args.archive, cases)
        if inventory_pin(inventory) != frozen["inventory_sha256"]:
            raise ValueError("Replay scope inventory does not match the freeze")
        ledger = stack.enter_context(
            (args.output / "scope-audit.jsonl").open("x", encoding="utf-8")
        )
        for case in cases:
            if args.prior_wall_seconds + monotonic() - started >= WALL_LIMIT_S:
                raise RuntimeError(
                    f"Audit reached the allocated wall-clock limit at {case.label}"
                )
            saved = saves[case.label]
            label = case.label
            print(
                f"Auditing archived DB rows and split statistics for {label}",
                flush=True,
            )
            test = label in chosen_names
            records = {
                "development": _load(
                    args.archive / "development-assessment" / f"{label}.json",
                    frozen["development"]["outputs"][f"{label}.json"],
                )
            }
            if test:
                records["test"] = _load(
                    args.archive / "test-assessment" / f"{label}.json",
                    confirmation["results_sha256"][label],
                )
            control_label = Condition(case.control, 0, case.seed).label
            for method in METHODS:
                tables, policy = read_verified_scope(dbs[saved.archive], saved, method)
                item = saved.receipt["methods"][method]
                _verify_projection(
                    tables, saved.predictions(method), item["scope"]["result_sha256"]
                )
                fixed, contacts = (
                    audit_window_contacts(tables)
                    if method == BASELINE_VERSION
                    else (tables, None)
                )
                evidence = {
                    "case": label,
                    "method": method,
                    "db_archive": saved.archive,
                    "sequence_run_id": item["scope"]["sequence_run_id"],
                    "generation_verified_from_db_rows": item["evidence"][
                        "statistics_generation"
                    ],
                    "test_confirmation_scope": test,
                    "c15_contacts": contacts,
                }
                print(json.dumps(evidence, sort_keys=True), file=ledger, flush=True)
                audit_counts["development_scopes"] += 1
                audit_counts["test_scopes"] += int(test)
                if contacts is not None:
                    audit_counts["c15_development_scopes"] += 1
                    audit_counts["c15_development_windows"] += contacts["windows"]
                    audit_counts["c15_test_scopes"] += int(test)
                    audit_counts["c15_test_windows"] += (
                        contacts["windows"] if test else 0
                    )
                    audit_counts["c15_windows_with_differences"] += len(
                        contacts["differences"]
                    )

                clips = {
                    row["id"]: (row["clip_id"], row["split"]) for row in tables["clips"]
                }
                if Counter(split for _, split in clips.values()) != ALL_CLIPS:
                    raise ValueError(
                        f"Archive split inventory differs: {label}/{method}"
                    )
                splits = {name: {name} for name in ("train", "val")}
                splits["development"] = {"train", "val"}
                if test:
                    splits["test"] = {"test"}
                groups = {
                    group: frozenset(
                        key for key, (_, split) in clips.items() if split in included
                    )
                    for group, included in splits.items()
                }
                scope = {
                    "generation": item["evidence"]["statistics_generation"],
                    "comparison_estimator": method,
                    "mode": ANNOTATED_SEQUENCE,
                    "input_policy": policy.to_record(),
                }
                with patch.object(
                    statistics,
                    "SequenceRatePopulation",
                    old_module.SequenceRatePopulation,
                ):
                    old = split_cells(tables, policy, scope, groups)
                new = split_cells(fixed, policy, scope, groups)
                trial = (old, new)
                if label == control_label:
                    controls[label, method] = trial
                comparisons = {"methods": controls[control_label, method]}
                if case.axis == "E-control":
                    key = Condition("B-control", 0, case.seed).label, method
                    comparisons["E_control_relative_to_B_control"] = controls[key]
                for split, group in groups.items():
                    phase = "test" if split == "test" else "development"
                    context = {
                        "phase": phase,
                        "case": label,
                        "method": method,
                        "split": split,
                    }
                    audit_counts[f"{phase}_split_cells_compared"] += sum(
                        len(rows) for rows in old.cells[split].values()
                    )
                    cell_changes.extend(
                        {**context, **row}
                        for row in cell_differences(old.cells[split], new.cells[split])
                    )
                    names = sorted(clips[clip][0] for clip in group)
                    for comparison, control in comparisons.items():
                        registered = records[phase][comparison][method][split]
                        details = {**context, "comparison": comparison}
                        checks, changes, depth_change = recheck(
                            control, trial, split, names, registered, details
                        )
                        criteria_changes.extend(changes)
                        if depth_change is not None:
                            depth_changes.append(depth_change)
                        verdict_changes.extend(
                            verdict_differences(registered["checks"], checks, details)
                        )
                        if comparison == "methods":
                            before[label, method, split] = {
                                "checks": registered["checks"]
                            }
                            after[label, method, split] = {"checks": checks}
    if audit_counts["development_scopes"] != len(cases) * len(METHODS) or audit_counts[
        "test_scopes"
    ] != len(chosen) * len(METHODS):
        raise ValueError("The audit did not cover all frozen scopes")
    new_selection = select_development(
        after, cases, settings["levels"], settings["seeds"], tuple(GROUPS)
    )
    level_changes = [
        {"before": old, "after": new}
        for old, new in zip(
            selection["level_status"], new_selection["level_status"], strict=True
        )
        if old != new
    ]
    test_levels = list(
        test_level_differences(
            before, after, frozen["union_by_axis"], settings["seeds"]
        )
    )
    selection_changes = [
        {
            "method": method,
            "axis": axis,
            "before": old["selected"],
            "after": new["selected"],
        }
        for method, axes in selection["by_method"].items()
        for axis, old in axes.items()
        if old["selected"]
        != (new := new_selection["by_method"][method][axis])["selected"]
    ]
    if new_selection["conditions"] != frozen["conditions"] and not selection_changes:
        raise ValueError("Frozen condition union changed without a change in selection")
    decisions = {
        "criteria": [
            row for row in criteria_changes if row["before_code"] != row["after_code"]
        ],
        "condition_family": verdict_changes,
        "development_levels": level_changes,
        "test_levels": test_levels,
        "development_selection": selection_changes,
    }
    for name, rows in (
        ("changed-cells.json", cell_changes),
        ("changed-criteria.json", criteria_changes),
        ("changed-landing-depth.json", depth_changes),
        ("changed-decisions.json", decisions),
    ):
        write_json_atomic(args.output / name, rows)
    return {
        **dict(audit_counts),
        "changed_cells": len(cell_changes),
        "changed_criteria": len(criteria_changes),
        "changed_landing_depth": len(depth_changes),
        "changed_decisions": {key: len(values) for key, values in decisions.items()},
        "frozen_union_matches": new_selection["conditions"] == frozen["conditions"],
        "test_reference_batches": 0,
        "replays": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--reference-archive", type=Path, required=True)
    parser.add_argument("--development-job", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-wall-seconds", type=float, required=True)
    args = parser.parse_args()
    guard_reference_files()
    started = monotonic()
    if not 0 <= args.prior_wall_seconds < WALL_LIMIT_S:
        raise ValueError(
            "A remaining portion of the approved wall-clock budget is required"
        )
    args.output.mkdir()
    plan = read_plan()
    cases = development_conditions()
    assessment, _, selection, pins = audit_development(
        args.archive / "development-assessment",
        plan,
        cases,
    )
    confirmation = _load(RUN / "test-confirmation.json")
    frozen = _load(FREEZE, confirmation["freeze_sha256"])
    chosen = selected_cases(frozen, cases)
    if (
        pins != frozen["development"]["outputs"]
        or selection["by_method"] != frozen["development"]["selection"]
        or selection["conditions"] != frozen["conditions"]
        or selection["union_by_axis"] != frozen["union_by_axis"]
        or confirmation["conditions_sha256"] != digest_json(frozen["conditions"])
        or fixed_bytes(FREEZE, confirmation["freeze_sha256"])
        != _git_source(confirmation["freeze_commit"], FREEZE)
        or confirmation != _load(args.archive / "test-assessment" / "confirmation.json")
        or set(confirmation["results_sha256"]) != {case.label for case in chosen}
        or confirmation["status"] != "passed"
        or confirmation["split"] != CONFIRMATION
        or confirmation["reference_batches"] != 1
        or confirmation["replays"] != 0
    ):
        raise ValueError("The original freeze and assessments do not match")
    fixed_bytes(
        RUN / "test-reference-receipt.json", confirmation["reference_receipt_sha256"]
    )
    ref = audit_reference(
        args.reference_archive, args.development_job, frozen, assessment, plan.settings
    )
    write_json_atomic(args.output / "development-reference-audit.json", ref)
    print(
        f"Original development reference verified: {ref['development_clip_counts']}",
        flush=True,
    )
    result = audit_scopes(
        args, frozen, confirmation, selection, cases, chosen, plan.settings, started
    )
    needs_parent = any(result["changed_decisions"].values())
    files = {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.output.iterdir())
    }
    summary = {
        "status": "needs_parent" if needs_parent else "passed",
        "audit_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "freeze_sha256": confirmation["freeze_sha256"],
        "conditions_sha256": confirmation["conditions_sha256"],
        "prior_wall_seconds": args.prior_wall_seconds,
        "audit_wall_seconds": monotonic() - started,
        "outputs_sha256": files,
        **result,
    }
    write_json_atomic(args.output / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 2 if needs_parent else 0


if __name__ == "__main__":
    raise SystemExit(main())
