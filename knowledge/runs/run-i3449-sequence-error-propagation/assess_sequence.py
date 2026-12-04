"""Score the development split from the two approved PostgreSQL replay archives."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from assessment_archive import (
    METHODS,
    RUN,
    Row,
    SavedCondition,
    read_inventory,
    read_only,
)
from assessment_compare import compare_scopes, measured_edits, select_development
from assessment_rules import rule_settings
from assessment_scope import (
    DEVELOPMENT,
    AssessmentScope,
    Reference,
    load_scope,
    scoring_reference,
)
from degraded import development_conditions
from development_reference import connect_development_reference
from execution import (
    DATABASE_LIMIT_BYTES,
    WALL_LIMIT_S,
    check_space,
    database_space,
    guard_reference_files,
)
from pilot import Condition
from plan import read_plan
from sqlalchemy import URL, Connection, Engine

from src.tennis_scene.analytics.db.connection import analytics_engine
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.utils.io import write_json_atomic

PROJECTS = {
    "development": "tennis-c23-3449-development",
    "development-e4-recovery": "tennis-c23-3449-development-e4",
}
REFERENCE_PROJECT = "tennis-c22-3402"


def _endpoint(project: str) -> tuple[str, int]:
    value = subprocess.check_output(
        ["docker", "compose", "--project-name", project, "port", "postgres", "5432"],
        text=True,
    ).strip()
    host, _, port = value.rpartition(":")
    if host != "127.0.0.1":
        raise ValueError(f"Expected a local PostgreSQL port for {project}")
    return host, int(port)


def _connection(
    stack: ExitStack, project: str, *, user: str, password: str, database: str
) -> tuple[Engine, Connection]:
    host, port = _endpoint(project)
    url = URL.create("postgresql+psycopg", user, password, host, port, database)
    engine = analytics_engine(url)
    stack.callback(engine.dispose)
    db = stack.enter_context(engine.connect())
    read_only(db)
    return engine, db


def connect_replays(
    stack: ExitStack,
) -> tuple[dict[str, Engine], dict[str, Connection]]:
    engines, dbs = {}, {}
    for name, project in PROJECTS.items():
        engines[name], dbs[name] = _connection(
            stack,
            project,
            user="tennis_analytics",
            password="tennis_analytics",
            database="tennis_analytics",
        )
    return engines, dbs


def reference_database_url() -> URL:
    password = subprocess.check_output(
        [
            "docker",
            "compose",
            "--project-name",
            REFERENCE_PROJECT,
            "exec",
            "-T",
            "postgres",
            "sh",
            "-c",
            'printf %s "$POSTGRES_PASSWORD"',
        ],
        text=True,
    )
    if not password:
        raise ValueError("C14 reference DB credentials are absent")
    host, port = _endpoint(REFERENCE_PROJECT)
    return URL.create(
        "postgresql+psycopg", "tennis_c22", password, host, port, "c22_control"
    )


def connect_reference(stack: ExitStack) -> Connection:
    engine = analytics_engine(reference_database_url())
    stack.callback(engine.dispose)
    db = stack.enter_context(engine.connect())
    read_only(db)
    return db


def groups_for(
    reference: Mapping[str, Reference], splits: Sequence[str]
) -> dict[str, tuple[str, ...]]:
    groups = {
        split: tuple(
            sorted(name for name, row in reference.items() if row.split == split)
        )
        for split in splits
    }
    if tuple(splits) == tuple(DEVELOPMENT):
        groups["development"] = tuple(sorted(reference))
    return groups


def _space(engines: Mapping[str, Engine], output: Path, retained_bytes: int) -> Row:
    spaces = {
        name: database_space(engine, PROJECTS[name], output)
        for name, engine in engines.items()
    }
    for receipt in spaces.values():
        check_space(receipt, 0)
    total = retained_bytes + sum(
        receipt["database_bytes"] for receipt in spaces.values()
    )
    if total > DATABASE_LIMIT_BYTES:
        raise RuntimeError(
            f"C23 dedicated DB total exceeds the approved limit: {total}"
        )
    return {
        "databases": spaces,
        "retained_database_bytes": retained_bytes,
        "total_database_bytes": total,
    }


def score_saved(
    dbs: Mapping[str, Connection],
    engines: Mapping[str, Engine],
    saved: Mapping[str, SavedCondition],
    cases: Sequence[Condition],
    reference: Mapping[str, Reference],
    groups: Mapping[str, tuple[str, ...]],
    output: Path,
    *,
    started: float,
    spent: float,
) -> tuple[dict[tuple[str, str, str], Row], Row]:
    controls: dict[tuple[str, str], AssessmentScope] = {}
    results = {}
    elapsed = {}
    retained = json.loads((RUN / "development-stopped-replay.json").read_bytes())[
        "retained_db_bytes"
    ]
    initial_space = _space(engines, output, retained)
    for case in cases:
        begin = monotonic()
        if spent + begin - started >= WALL_LIMIT_S:
            raise RuntimeError(f"C23 wall-clock limit reached before {case.label}")
        print(f"Reading persisted scopes for {case.label}", flush=True)
        condition = saved[case.label]
        db = dbs[condition.archive]
        control_label = Condition(case.control, 0, case.seed).label
        edits = condition.edits()
        scores = {}
        contrast = {}
        for method in METHODS:
            trial = load_scope(db, condition, method, reference, groups)
            if case.label == control_label:
                controls[control_label, method] = trial
            control = controls[control_label, method]
            scope_scores = {}
            for split, names in groups.items():
                actual = {name: reference[name] for name in names}
                result = compare_scopes(control, trial, split, actual)
                scope_scores[split] = result
                results[case.label, method, split] = {"checks": result["checks"]}
                if case.axis == "E-control":
                    before = controls[
                        Condition("B-control", 0, case.seed).label, method
                    ]
                    contrast.setdefault(method, {})[split] = compare_scopes(
                        before, trial, split, actual
                    )
            scores[method] = scope_scores
        record = {
            "condition": asdict(case),
            "control": control_label,
            "scope_archive": condition.archive,
            "receipt_sha256": condition.receipt_sha256,
            "edits_sha256": condition.edits_sha256,
            "realized_whole_match": condition.receipt["realized"],
            "measured_by_split": {
                split: measured_edits(case, edits, names)
                for split, names in groups.items()
            },
            "methods": scores,
        }
        if contrast:
            record["E_control_relative_to_B_control"] = contrast
        write_json_atomic(output / f"{case.label}.json", record)
        elapsed[case.label] = {
            "space": _space(engines, output, retained),
            "wall_seconds": monotonic() - begin,
        }
        write_json_atomic(
            output / "budget.json",
            {
                "prior_wall_seconds": spent,
                "wall_seconds": monotonic() - started,
                "initial_space": initial_space,
                "conditions": elapsed,
            },
        )
        print(
            f"Scored {case.label} in {elapsed[case.label]['wall_seconds']:.2f}s",
            flush=True,
        )
    if spent + monotonic() - started > WALL_LIMIT_S:
        raise RuntimeError("C23 wall-clock limit exceeded during scoring")
    return results, {"initial_space": initial_space, "conditions": elapsed}


def development(args: argparse.Namespace) -> None:
    guard_reference_files()
    started = monotonic()
    if not 0 <= args.prior_wall_seconds < WALL_LIMIT_S:
        raise ValueError(
            "Development scoring requires the remaining approved CPU budget"
        )
    plan = read_plan()
    cases = development_conditions()
    with ExitStack() as stack:
        engines, dbs = connect_replays(stack)
        saved, inventory = read_inventory(dbs, args.replay_root, cases)
        args.output.mkdir()
        write_json_atomic(args.output / "inventory.json", inventory)
        with ExitStack() as ref_stack:
            ref_db = connect_development_reference(ref_stack)
            reference, provenance = scoring_reference(
                ref_db, args.reference_archive, plan.settings, phase="development"
            )
            provenance["postgres_version"] = ref_db.exec_driver_sql(
                "SHOW server_version"
            ).scalar_one()
            provenance["migration"] = ref_db.exec_driver_sql(
                "SELECT version_num FROM alembic_version"
            ).scalar_one()
        provenance["reference_sha256"] = digest_json(
            {name: asdict(row) for name, row in reference.items()}
        )
        provenance["cause_source"] = {
            source: sum(row.cause_source == source for row in reference.values())
            for source in sorted({row.cause_source for row in reference.values()})
        }
        groups = groups_for(reference, tuple(DEVELOPMENT))
        results, budget = score_saved(
            dbs,
            engines,
            saved,
            cases,
            reference,
            groups,
            args.output,
            started=started,
            spent=args.prior_wall_seconds,
        )
    selection = select_development(
        results, cases, plan.settings["levels"], plan.settings["seeds"], tuple(groups)
    )
    write_json_atomic(args.output / "selection.json", selection)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    write_json_atomic(
        args.output / "assessment.json",
        {
            "head": head,
            "conditions": len(cases),
            "scopes": len(cases) * len(METHODS),
            "method_order": METHODS,
            "condition_order": [case.label for case in cases],
            "annotation_split_counts": plan.settings["confirmation_split_counts"],
            "scoring_groups": {name: len(values) for name, values in groups.items()},
            "reference": provenance,
            "file_reference_guard": "all_raw_references_blocked",
            "winner_criteria": "winner_side; winner_team only if control confirms",
            "rules": rule_settings(),
            "dependency_versions": {
                name: version(name) for name in ("SQLAlchemy", "psycopg", "alembic")
            },
            "prior_wall_seconds": args.prior_wall_seconds,
            "wall_seconds": monotonic() - started,
            "storage_and_conditions": budget,
            "status": "passed",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-root", type=Path, required=True)
    parser.add_argument("--reference-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-wall-seconds", type=float, required=True)
    development(parser.parse_args())


if __name__ == "__main__":
    main()
