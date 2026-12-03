"""Pin the development decisions, inputs and executable before held-out replay."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from math import ceil, isfinite
from pathlib import Path
from subprocess import check_output
from typing import Any

from assessment_rules import choose_levels, rule_settings
from pilot import Condition
from plan import RUN, Plan, read_plan

from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.utils.io import save_json_atomic

Row = dict[str, Any]
RUN_PATH = f"knowledge/runs/{RUN.name}"
SCHEMA_VERSION = "meiji_v6_confirmation.v1"


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def selected_conditions(plan: Plan, selection: Row) -> tuple[Condition, ...]:
    levels = plan.settings["levels"]
    seeds = plan.settings["seeds"]
    if selection.keys() != levels.keys():
        raise ValueError("The selection must cover the seven preregistered axes")
    cases = [
        Condition(control, 0.0, seed)
        for control in ("B-control", "E-control")
        for seed in seeds
    ]
    for axis, registered in levels.items():
        decision = selection[axis]
        statuses = decision["ordered_statuses"]
        if [level for level, _ in statuses] != registered or any(
            status not in {"pass", "fail", "undetermined"} for _, status in statuses
        ):
            raise ValueError(f"Selection disagrees with registered levels for {axis}")
        chosen = choose_levels(statuses)
        if any(chosen[key] != decision[key] for key in chosen):
            raise ValueError(
                f"Selection disagrees with the preregistered rule for {axis}"
            )
        cases.extend(
            Condition(axis, level, seed)
            for level in chosen["selected"]
            for seed in seeds
        )
    if len(cases) != 48 or len({case.label for case in cases}) != 48:
        raise ValueError("The frozen list must contain 48 distinct conditions")
    return tuple(cases)


def _assessment_inputs(work: Path) -> tuple[Row, Row, Row, dict[str, str]]:
    directory = work / "development-assessment"
    paths = {
        "assessment": directory / "assessment.json",
        "resources": directory / "resources.json",
        "c14_receipt": work / "c14-control/receipt.json",
        "c17_overlap": work / "c17-overlap.json",
        "statistics_parity": work / "confirmation-statistics-parity.json",
    }
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    assessment, resources, parity = (
        json.loads(paths[name].read_bytes())
        for name in ("assessment", "resources", "statistics_parity")
    )
    if resources["assessment_data_sha256"] != hashes["assessment"]:
        raise ValueError("The development assessment differs from its resource receipt")
    return assessment, resources, parity, hashes


def _script_hashes(commit: str) -> dict[str, str]:
    paths = check_output(
        ["git", "ls-tree", "--name-only", f"{commit}:{RUN_PATH}"], text=True
    ).splitlines()
    return {
        name: sha256(
            check_output(["git", "show", f"{commit}:{RUN_PATH}/{name}"])
        ).hexdigest()
        for name in paths
        if Path(name).suffix in {".py", ".sh"}
    }


def _execution_provisions(plan: Plan) -> Row:
    return {
        "conditions_sha256": plan.sha256,
        "prereg_commit": plan.settings["prereg_commit"],
        "prereg_sha256": plan.settings["prereg_sha256"],
        "primary_boundary": plan.settings["primary_boundary"],
        "boundaries": plan.settings["boundary_kinds"],
        "level_selection_split": "development",
        "replay_split_counts": plan.settings["confirmation_split_counts"],
        "independent_scoring_split": "test",
        "thresholds": rule_settings(),
        "projects_sha256": plan.settings["projects_sha256"],
        "terminal_gt_policy": plan.settings["terminal_gt_policy"],
        "seeds": plan.settings["seeds"],
        "e1_population": plan.settings["e1_population"],
    }


def make_freeze(work: Path, plan: Plan, code_head: str, scripts_commit: str) -> Row:
    assessment, resources, parity, hashes = _assessment_inputs(work)
    results = assessment["replay_result_sha256"]
    if (
        assessment["conditions_sha256"] != plan.sha256
        or assessment["thresholds"] != rule_settings()
        or assessment["reference_size"] != plan.settings["development_split_counts"]
        or results.keys() != {case.label for case in plan.development}
        or resources["conditions_completed"] != 90
        or resources["scopes_in_scope_database"] != 180
        or resources["split_scoring_scopes"] != 540
        or resources["development_budget_sha256"] != file_sha256(work / "budget.jsonl")
        or parity["code_head"] != code_head
        or assessment["version"]["execution_head"] != code_head
    ):
        raise ValueError(
            "The development receipts do not establish the complete registered scope"
        )
    if parity["conditions"].keys() != {"B-control-0-s42", "E-control-0-s42"} or any(
        receipt["record_sha256"] != results[label]
        or set(receipt["rows"]) != set(plan.settings["boundary_kinds"])
        or any(count <= 0 for count in receipt["rows"].values())
        for label, receipt in parity["conditions"].items()
    ):
        raise ValueError(
            "The split aggregation change requires matching full C5 control cells"
        )
    selection = assessment["selection"]
    cases = selected_conditions(plan, selection)
    complete = [
        row
        for line in (work / "budget.jsonl").read_text().splitlines()
        if (row := json.loads(line))["event"] == "completed"
    ]
    if len(complete) != 90 or {
        row["condition"]: row["result_sha256"] for row in complete
    } != {f"development/{label}": value for label, value in results.items()}:
        raise ValueError("The development replay receipts differ from the assessment")
    scale = sum(plan.settings["confirmation_split_counts"].values()) / sum(
        plan.settings["development_split_counts"].values()
    )
    seconds_per_case = ceil(
        max(47.13, *(row["condition_wall_seconds"] for row in complete)) * scale
    )
    bytes_per_case = ceil(
        max(row["condition_database_bytes"] for row in complete) * scale
    )
    before_replay = resources["cumulative_wall_seconds"] + parity["wall_seconds"]
    scoring_reserve = ceil(
        resources["cumulative_wall_seconds"] - complete[-1]["cumulative_wall_seconds"]
    )
    if (
        not isfinite(before_replay)
        or before_replay + len(cases) * seconds_per_case + scoring_reserve
        > plan.settings["max_wall_seconds"]
        or resources["database_bytes"] + len(cases) * bytes_per_case
        > plan.settings["max_database_bytes"]
        or len(complete) + len(cases) != plan.settings["max_conditions"]
    ):
        raise ValueError(
            "The registered budget cannot accommodate the projected confirmation"
        )
    c14 = json.loads((work / "c14-control/receipt.json").read_bytes())
    return {
        "schema": SCHEMA_VERSION,
        "settings": _execution_provisions(plan),
        "fixed_inputs": assessment["fixed_inputs"],
        "reference_artifacts_sha256": c14["reference_sha256"],
        "postgres_version": c14["postgres_version"],
        "migration": c14["migration"],
        "dependency_versions": c14["dependency_versions"],
        "development_reference_sha256": assessment["reference_sha256"],
        "development_e_alignment_sha256": assessment["e_alignment_sha256"],
        "development_results_sha256": results,
        "development_budget_sha256": resources["development_budget_sha256"],
        "receipts_sha256": hashes,
        "verification": parity,
        "analysis_version": assessment["version"],
        "code_head": code_head,
        "uv_lock_sha256": sha256(
            check_output(["git", "show", f"{code_head}:uv.lock"])
        ).hexdigest(),
        "scripts_commit": scripts_commit,
        "script_sha256": _script_hashes(scripts_commit),
        "budget_before_replay": {
            "cumulative_wall_seconds": before_replay,
            "database_bytes": resources["database_bytes"],
            "conditions_completed": resources["conditions_completed"],
            "estimated_wall_seconds_per_condition": seconds_per_case,
            "estimated_db_bytes_per_condition": bytes_per_case,
            "scoring_wall_seconds_reserved": scoring_reserve,
        },
        "selection": selection,
        "condition_list": [asdict(case) for case in cases],
        "condition_list_sha256": digest_json([asdict(case) for case in cases]),
    }


@dataclass(frozen=True)
class FrozenConfirmation:
    document: Row
    sha256: str
    cases: tuple[Condition, ...]


def read_freeze(work: Path, plan: Plan, execution: Row) -> FrozenConfirmation:
    path = RUN / "freeze.json"
    raw = path.read_bytes()
    document = json.loads(raw)
    cases = selected_conditions(plan, document["selection"])
    results, _, parity, hashes = _assessment_inputs(work)
    case_records = [asdict(case) for case in cases]
    if (
        document["schema"] != SCHEMA_VERSION
        or document["settings"] != _execution_provisions(plan)
        or document["selection"] != results["selection"]
        or document["condition_list"] != case_records
        or document["condition_list_sha256"] != digest_json(case_records)
        or document["receipts_sha256"] != hashes
        or document["fixed_inputs"] != results["fixed_inputs"]
        or document["development_results_sha256"] != results["replay_result_sha256"]
        or document["verification"] != parity
        or document["code_head"] != execution["execution_head"]
        or document["uv_lock_sha256"] != file_sha256(Path("uv.lock"))
        or any(
            version(name) != pin
            for name, pin in document["dependency_versions"].items()
        )
        or not document["script_sha256"]
        or any(
            file_sha256(RUN / name) != pin
            for name, pin in document["script_sha256"].items()
        )
    ):
        raise ValueError(
            "The recorded confirmation freeze differs from its current inputs or code"
        )
    return FrozenConfirmation(document, sha256(raw).hexdigest(), cases)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--code-head", required=True)
    parser.add_argument("--scripts-commit", required=True)
    args = parser.parse_args()
    path = RUN / "freeze.json"
    if path.exists():
        raise ValueError("The confirmation freeze already exists")
    result = make_freeze(args.work, read_plan(), args.code_head, args.scripts_commit)
    save_json_atomic(result, path)
    print(f"48 conditions frozen: {file_sha256(path)}")


if __name__ == "__main__":
    main()
