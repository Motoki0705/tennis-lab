"""Freeze the recorded development selection and score its held-out batch once."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from math import ceil
from pathlib import Path
from time import monotonic

from assess_sequence import (
    _space,
    connect_reference,
    connect_replays,
    groups_for,
    score_saved,
)
from assessment_archive import METHODS, RUN, Row, read_inventory
from assessment_compare import select_development
from assessment_rules import rule_settings
from assessment_scope import (
    CONFIRMATION,
    DEVELOPMENT,
    read_verified_scope,
    scoring_reference,
)
from control_parity import PLAN_COMMIT
from degraded import development_conditions
from development_reference import connect_development_reference
from execution import (
    DATABASE_LIMIT_BYTES,
    DP_LIMIT_RSS_KIB,
    DP_LIMIT_S,
    WALL_LIMIT_S,
    fixed_bytes,
    guard_reference_files,
)
from pilot import Condition
from plan import Plan, read_plan
from sqlalchemy import Connection

from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.utils.io import write_json_atomic

SCHEMA = "c23_frozen_confirmation.v1"
GROUPS = DEVELOPMENT | {"development": sum(DEVELOPMENT.values())}
FREEZE = RUN / "freeze.json"


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def _head() -> str:
    if _git("status", "--porcelain"):
        raise ValueError("C23 confirmation requires a clean worktree")
    return _git("rev-parse", "HEAD").decode().strip()


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _versions() -> dict[str, str]:
    return {name: version(name) for name in ("SQLAlchemy", "psycopg", "alembic")}


def _reference_database(db: Connection) -> dict[str, str]:
    return {
        "postgres_version": db.exec_driver_sql("SHOW server_version").scalar_one(),
        "migration": db.exec_driver_sql(
            "SELECT version_num FROM alembic_version"
        ).scalar_one(),
    }


def inventory_pin(inventory: Row) -> str:
    # PostgreSQL may extend or vacuum physical files after the scored snapshot.
    # Logical receipts, cell counts and server/schema versions are fixed.
    databases = {
        key: {field: value for field, value in row.items() if field != "database_bytes"}
        for key, row in inventory["databases"].items()
    }
    return digest_json({"databases": databases, "conditions": inventory["conditions"]})


def audit_development(
    directory: Path, plan: Plan, cases: tuple[Condition, ...]
) -> tuple[Row, Row, Row, Row]:
    keys = [case.label for case in cases]
    files = {"assessment.json", "inventory.json", "selection.json", "budget.json"}
    files.update(f"{key}.json" for key in keys)
    if {path.name for path in directory.glob("*.json")} != files:
        raise ValueError("Missing or extra development assessment files")
    recorded = {}
    pins = {}
    for filename in sorted(files):
        raw = (directory / filename).read_bytes()
        recorded[filename] = json.loads(raw)
        pins[filename] = sha256(raw).hexdigest()
    assessment = recorded["assessment.json"]
    inventory = recorded["inventory.json"]
    reference = assessment["reference"]
    if (
        assessment["status"] != "passed"
        or assessment["conditions"] != len(cases)
        or assessment["scopes"] != len(cases) * len(METHODS)
        or assessment["condition_order"] != keys
        or assessment["method_order"] != list(METHODS)
        or assessment["scoring_groups"] != GROUPS
        or assessment["file_reference_guard"] != "all_raw_references_blocked"
        or assessment["rules"] != rule_settings()
        or assessment["dependency_versions"] != _versions()
        or assessment["annotation_split_counts"] != (DEVELOPMENT | CONFIRMATION)
        or reference["splits"] != DEVELOPMENT
        or reference["projects_sha256"] != plan.settings["projects_sha256"]
        or reference["terminal_gt_policy"] != plan.settings["terminal_gt_policy"]
        or set(inventory["conditions"]) != set(keys)
        or set(assessment["storage_and_conditions"]["conditions"]) != set(keys)
    ):
        raise ValueError("Development assessment does not match the registered design")
    checks = {}
    for case in cases:
        assessed = recorded[f"{case.label}.json"]
        saved = inventory["conditions"][case.label]
        if (
            assessed["condition"] != asdict(case)
            or assessed["scope_archive"] != saved["archive"]
            or assessed["receipt_sha256"] != saved["receipt_sha256"]
            or assessed["edits_sha256"] != saved["edits_sha256"]
            or set(assessed["methods"]) != set(METHODS)
        ):
            raise ValueError(
                f"Development assessment differs from replay inventory: {case.label}"
            )
        for method, splits in assessed["methods"].items():
            if set(splits) != GROUPS.keys():
                raise ValueError(
                    f"Development compared an unexpected split: {case.label}"
                )
            for split, result in splits.items():
                checks[case.label, method, split] = {"checks": result["checks"]}
    chosen = select_development(
        checks, cases, plan.settings["levels"], plan.settings["seeds"], tuple(GROUPS)
    )
    if chosen != recorded["selection.json"]:
        raise ValueError(
            "Frozen criteria do not reproduce the recorded development selection"
        )
    return assessment, inventory, chosen, pins


def selected_cases(selection: Row, cases: Sequence[Condition]) -> tuple[Condition, ...]:
    selected = tuple(Condition(**row) for row in selection["conditions"])
    union = selection["union_by_axis"]
    expected = tuple(
        case
        for case in cases
        if case.axis in ("B-control", "E-control") or case.strength in union[case.axis]
    )
    if selected != expected or len({case.label for case in selected}) != len(selected):
        raise ValueError(
            "Confirmation conditions differ from the two estimators' union"
        )
    return selected


def freeze(args: argparse.Namespace) -> None:
    started = monotonic()
    head = _head()
    plan = read_plan()
    cases = development_conditions()
    assessment, inventory, selection, pins = audit_development(
        args.development, plan, cases
    )
    receipt = json.loads(args.development_job.read_bytes())
    if (
        receipt["state"] != "done"
        or receipt["exit_code"] != 0
        or receipt["name"] != "c23-development-assessment"
        or not receipt["job_id"].endswith("_c23-development-assessment")
        or receipt["duration_seconds"] < assessment["wall_seconds"]
    ):
        raise ValueError("Invalid development assessment job completion receipt")
    _git("merge-base", "--is-ancestor", assessment["head"], head)
    _git("merge-base", "--is-ancestor", PLAN_COMMIT, head)
    with ExitStack() as stack:
        db = connect_development_reference(stack)
        reference_db = _reference_database(db)
        trainval, provenance = scoring_reference(
            db, args.reference_archive, plan.settings, phase="development"
        )
    reference_pin = digest_json({name: asdict(row) for name, row in trainval.items()})
    established = assessment["reference"]
    if reference_pin != established["reference_sha256"] or any(
        established[key] != value for key, value in (reference_db | provenance).items()
    ):
        raise ValueError(
            "The single-query reader did not reproduce the scored development reference"
        )
    chosen = selected_cases(selection, cases)
    condition_rows = [asdict(case) for case in chosen]
    elapsed = monotonic() - started
    spent = ceil(
        assessment["prior_wall_seconds"] + receipt["duration_seconds"] + elapsed
    )
    # Budget the remaining scoring using the observed slowest development condition.
    scoring = assessment["storage_and_conditions"]
    seconds_per_condition = ceil(
        max(row["wall_seconds"] for row in scoring["conditions"].values())
    )
    startup = ceil(
        assessment["wall_seconds"]
        - sum(row["wall_seconds"] for row in scoring["conditions"].values())
    )
    largest_db = max(
        row["space"]["total_database_bytes"] for row in scoring["conditions"].values()
    )
    if (
        spent + startup + len(chosen) * seconds_per_condition > WALL_LIMIT_S
        or largest_db > DATABASE_LIMIT_BYTES
    ):
        raise RuntimeError("Frozen test scoring exceeds the approved budget")
    document = {
        "schema": SCHEMA,
        "plan_commit": PLAN_COMMIT,
        "code_head": head,
        "c22_conditions_sha256": plan.sha256,
        "uv_lock_sha256": _sha(Path("uv.lock")),
        "dependency_versions": _versions(),
        "reference_database": reference_db,
        "reference_archive_sha256": _sha(args.reference_archive / "gt-ingest.json"),
        "reference_policy": {
            key: established[key]
            for key in (
                "ingest_run_id",
                "match_context_id",
                "release_manifest_sha256",
                "projects_sha256",
                "terminal_gt_policy",
            )
        },
        "development_reference_sha256": reference_pin,
        "observed_splits": DEVELOPMENT | CONFIRMATION,
        "scoring_split": CONFIRMATION,
        "methods": METHODS,
        "rules": {
            "c22": rule_settings(),
            "winner": "winner_side",
            "winner_team": "only_if_control_confirms",
        },
        "inventory_sha256": inventory_pin(inventory),
        "replay_databases": inventory["databases"],
        "development": {
            "head": assessment["head"],
            "job_id": receipt["job_id"],
            "job_wall_seconds": receipt["duration_seconds"],
            "reference_audit_wall_seconds": elapsed,
            "outputs": pins,
            "selection": selection["by_method"],
        },
        "budget": {
            "prior_wall_seconds": spent,
            "wall_limit_seconds": WALL_LIMIT_S,
            "database_limit_bytes": DATABASE_LIMIT_BYTES,
            "read_only_database_bytes": largest_db,
            "retained_database_bytes": scoring["initial_space"][
                "retained_database_bytes"
            ],
            "estimate_test_wall_seconds": startup + len(chosen) * seconds_per_condition,
            "dp_limit_seconds": DP_LIMIT_S,
            "dp_peak_rss_kib": DP_LIMIT_RSS_KIB,
            "gpu": 0,
        },
        "inapplicable": selection["inapplicable"],
        "union_by_axis": selection["union_by_axis"],
        "conditions": condition_rows,
        "conditions_sha256": digest_json(condition_rows),
    }
    with FREEZE.open("x", encoding="utf-8") as handle:
        json.dump(document, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        f"Frozen {len(chosen)} conditions, SHA-256 {_sha(FREEZE)}, prior wall {spent}s"
    )


def read_committed_freeze(commit: str) -> tuple[Row, str]:
    head = _head()
    if commit != head:
        raise ValueError("Run confirmation from the complete HEAD of the freeze commit")
    root = Path(_git("rev-parse", "--show-toplevel").decode().strip())
    path = FREEZE.relative_to(root).as_posix()
    raw = FREEZE.read_bytes()
    if raw != _git("show", f"{commit}:{path}"):
        raise ValueError("The working freeze differs from its committed bytes")
    document = json.loads(raw)
    changed = _git("diff", "--name-only", f"{head}^", head).decode().splitlines()
    if (
        document["schema"] != SCHEMA
        or document["code_head"] != _git("rev-parse", f"{head}^").decode().strip()
        or changed != [path]
        or document["plan_commit"] != PLAN_COMMIT
        or document["uv_lock_sha256"] != _sha(root / "uv.lock")
        or document["dependency_versions"] != _versions()
        or document["methods"] != list(METHODS)
        or document["rules"]["c22"] != rule_settings()
        or document["scoring_split"] != CONFIRMATION
        or document["conditions_sha256"] != digest_json(document["conditions"])
    ):
        raise ValueError("The freeze commit or fixed confirmation settings differ")
    return document, sha256(raw).hexdigest()


def claim_reference(path: Path, receipt: Mapping[str, object]) -> None:
    """Claim a single reference read for this replay root, even on failure."""
    with path.open("x", encoding="utf-8") as handle:
        json.dump(dict(receipt), handle, sort_keys=True)
        handle.write("\n")


def confirm(args: argparse.Namespace) -> None:
    started = monotonic()
    document, freeze_pin = read_committed_freeze(args.freeze_commit)
    plan = read_plan()
    cases = development_conditions()
    chosen = selected_cases(document, cases)
    spent = args.prior_wall_seconds
    if (
        plan.sha256 != document["c22_conditions_sha256"]
        or _sha(args.reference_archive / "gt-ingest.json")
        != document["reference_archive_sha256"]
        or not document["budget"]["prior_wall_seconds"] <= spent < WALL_LIMIT_S
        or spent + document["budget"]["estimate_test_wall_seconds"] > WALL_LIMIT_S
    ):
        raise ValueError(
            "Confirmation cannot use altered inputs or exceed the approved time"
        )
    for name, pin in document["development"]["outputs"].items():
        fixed_bytes(args.development / name, pin)
    marker = args.replay_root.resolve(strict=True) / "confirmation-attempt.json"
    if marker.exists():
        raise FileExistsError(
            f"The held-out reference read has already been claimed: {marker}"
        )
    with ExitStack() as stack:
        engines, dbs = connect_replays(stack)
        saved, inventory = read_inventory(dbs, args.replay_root, cases)
        if inventory_pin(inventory) != document["inventory_sha256"]:
            raise ValueError("Replay archives differ from the committed freeze")
        # Use the same read-only snapshot for verification and scoring.
        for case in chosen:
            condition = saved[case.label]
            for method in METHODS:
                read_verified_scope(dbs[condition.archive], condition, method)
        _space(
            engines, args.output.parent, document["budget"]["retained_database_bytes"]
        )
        if (
            spent + monotonic() - started + document["budget"]["estimate_test_wall_seconds"]
            > WALL_LIMIT_S
        ):
            raise RuntimeError("Frozen scoring exceeds the remaining budget after DB verification")
        with ExitStack() as ref_stack:
            db = connect_reference(ref_stack)
            if _reference_database(db) != document["reference_database"]:
                raise ValueError("Reference PostgreSQL version differs from the freeze")
            if args.verify_only:
                print(f"Verified frozen inputs for {len(chosen)} conditions")
                return
            args.output.mkdir()
            proof = {
                "freeze_commit": args.freeze_commit,
                "freeze_sha256": freeze_pin,
                "conditions_sha256": document["conditions_sha256"],
                "split": CONFIRMATION,
                "conditions": len(chosen),
            }
            claim_reference(marker, proof)
            reference, provenance = scoring_reference(
                db, args.reference_archive, plan.settings, phase="confirmation"
            )
        if any(
            provenance[key] != value
            for key, value in document["reference_policy"].items()
        ):
            raise ValueError(
                "Confirmation ledger or reference policy differs from the freeze"
            )
        write_json_atomic(
            args.output / "reference.json",
            {
                **proof,
                **provenance,
                "reference_batches": 1,
                "reference_sha256": digest_json(
                    {name: asdict(row) for name, row in reference.items()}
                ),
            },
        )
        groups = groups_for(reference, tuple(CONFIRMATION))
        _, budget = score_saved(
            dbs,
            engines,
            saved,
            chosen,
            reference,
            groups,
            args.output,
            started=started,
            spent=spent,
        )
    write_json_atomic(
        args.output / "confirmation.json",
        {
            **proof,
            "status": "passed",
            "scopes": len(chosen) * len(METHODS),
            "reference_receipt_sha256": _sha(args.output / "reference.json"),
            "reference_batches": 1,
            "replays": 0,
            "results_sha256": {
                case.label: _sha(args.output / f"{case.label}.json") for case in chosen
            },
            "prior_wall_seconds": spent,
            "wall_seconds": monotonic() - started,
            "storage_and_conditions": budget,
        },
    )


def main() -> None:
    guard_reference_files()
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="phase", required=True)
    prereg = command.add_parser("freeze")
    prereg.add_argument("--development-job", type=Path, required=True)
    heldout = command.add_parser("confirm")
    heldout.add_argument("--replay-root", type=Path, required=True)
    heldout.add_argument("--freeze-commit", required=True)
    heldout.add_argument("--prior-wall-seconds", type=float, required=True)
    heldout.add_argument("--output", type=Path, required=True)
    heldout.add_argument("--verify-only", action="store_true")
    for subcommand in (prereg, heldout):
        subcommand.add_argument("--development", type=Path, required=True)
        subcommand.add_argument("--reference-archive", type=Path, required=True)
    args = parser.parse_args()
    {"freeze": freeze, "confirm": confirm}[args.phase](args)


if __name__ == "__main__":
    main()
