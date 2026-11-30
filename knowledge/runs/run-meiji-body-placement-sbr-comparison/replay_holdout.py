"""Open the four fixed test clips once after the validation decision is committed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import scipy
import torch
from fixed_inputs import PROTOCOL, head, read_json, write_json
from record_s1_orientation import (
    minimum_coverage_delta,
    non_heading_gates,
    revision_bytes,
)
from replay_comparison import environment, run_clip
from score_heading import BASELINES, HEADING_CODE, MASK_DOC, score_cohort
from summarize import validation_table
from validation_decision import test_cases

from src.tennis_scene.evaluation.body_placement.replay import geometry_asset_paths
from src.utils.checksum import dual_sha256

DECISION = PROTOCOL.parent / "final/decision.json"
VALIDATION_HEADING = DECISION.with_name("validation-heading.json")


def frozen_decision(revision: str, plan: dict[str, Any]) -> dict[str, Any]:
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError("Supply the full validation decision commit")
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"], check=True)
    for file in (PROTOCOL, DECISION, VALIDATION_HEADING):
        relative = file.resolve().relative_to(Path.cwd())
        frozen = subprocess.check_output(["git", "show", f"{revision}:{relative}"])
        if hashlib.sha256(frozen).hexdigest() != dual_sha256(file):
            raise ValueError(f"The frozen decision inputs changed in {file}")
    decision: dict[str, Any] = read_json(DECISION)
    checked = read_json(VALIDATION_HEADING, decision["validation_heading_sha256"])
    if (
        decision["protocol_sha256"] != dual_sha256(PROTOCOL)
        or decision["test_clips"] != plan["test"]
        or decision["validation_clips"] != plan["validation"]
        or decision["test_cases_in_order"] != list(test_cases(plan))
        or checked["heading_code_sha256"] != dual_sha256(HEADING_CODE)
        or checked["mask_document_sha256"] != dual_sha256(MASK_DOC)
        or f"{decision['selected']['solver']}_{decision['selected']['orientation']}"
        not in test_cases(plan)
    ):
        raise ValueError("Fixed test requires the recorded decision, cohorts and mask")
    return decision


def collect_metrics(
    replay: Path,
    reports: dict[str, Any],
    labels: list[str],
    plan: dict[str, Any],
    heading: dict[str, Any],
) -> dict[str, Any]:
    stats = validation_table(replay, reports, plan["test"], labels)
    s0, s1 = BASELINES
    gates = {
        **non_heading_gates(
            {
                "B0": stats[s0],
                **{
                    label: stats[label]
                    for label in labels
                    if label not in (s0, "S1_R1", "S1_R2")
                },
            },
            plan,
        ),
        **{
            label: values
            for label, values in non_heading_gates(
                {
                    "B0": stats[s1],
                    **{label: stats[label] for label in ("S1_R1", "S1_R2")},
                },
                plan,
            ).items()
            if label != "B0"
        },
    }
    gates[s0] = gates.pop("B0")
    result: dict[str, Any] = {}
    for label in labels:
        case = stats[label]
        reference = s1 if label in ("S1_R1", "S1_R2") else s0
        if any(
            report["cases"][label]["paired_baseline"] != reference
            for report in reports.values()
        ):
            raise ValueError(f"Unexpected paired baseline for {label}")
        delta = heading["nose_ears"]["conditions"][label]["delta"][reference]["p95"]
        result[label] = {
            **{
                key: case[key]
                for key in (
                    "coverage",
                    "new_speed_player_frames",
                    "new_speed_clip_times",
                    "solver_effort",
                    "replay_cpu_seconds",
                    "replay_wall_seconds",
                    "abrupt_categories",
                    "motion_profiles",
                    "valid_pairs",
                    "common_pairs",
                    "near_pi_pairs",
                )
            },
            "paired_baseline": reference,
            "paired_quality": {
                **gates[label],
                "heading_p95_delta_deg": delta,
                "heading_pass": delta is not None
                and delta <= plan["noninferiority"]["heading_p95_deg_increase"],
            },
            "clips": {
                name: {
                    "input_arrays_sha256": row["sha256"],
                    "config": row["config"],
                    "mesh_gate_px": reports[name]["cases"][label]["mesh_gate_px"],
                    "coverage_validity_delta_min_pp": minimum_coverage_delta(
                        row["coverage"]["validity"], case_base["coverage"]["validity"]
                    ),
                    "coverage": {
                        stage: {
                            key: value
                            for key, value in coverage.items()
                            if isinstance(value, int)
                        }
                        for stage, coverage in row["coverage"]["validity"].items()
                    },
                    "new_speed_rejected_player_frames": row["coverage"][
                        "excessive_root_speed_player_frames"
                    ],
                    "reprojection": row["reprojection_summary"],
                    "motion_windows": row["motion_windows"],
                    "unsupported_acute": row["abrupt"]["categories"]["unsupported"],
                    "solver_intervals": row["solver_effort"]["intervals"],
                    "solver_converged_intervals": row["solver_effort"][
                        "converged_intervals"
                    ],
                    "residual_values": row["solver_effort"]["work"]["totals"].get(
                        "residual_values", 0
                    ),
                    "replay_cpu_seconds": row["replay_cpu_seconds"],
                    "failures": failure_records(reports[name]["cases"][label]),
                }
                for name, row in case["clip_results"].items()
                for case_base in (stats[reference]["clip_results"][name],)
            },
        }
    return result


def failure_records(case: dict[str, Any]) -> list[dict[str, Any]]:
    failures = []
    for player, info in case["diagnostics"]["players"].items():
        for row in info["intervals"]:
            if row["status"] == "ok":
                continue
            failure = {
                "player": int(player),
                "reason": row["reason"],
                "message": row["message"],
            }
            if "start_frame" in row:
                failure.update(
                    {
                        "start_frame": row["start_frame"],
                        "end_frame_exclusive": row["end_frame"],
                        "body_segment": row["body_segment"],
                    }
                )
            if "solver" in row:
                failure["attempts"] = [
                    {
                        field: attempt["final_solve"][field]
                        for field in ("status", "message", "nfev", "max_nfev")
                    }
                    for attempt in row["solver"]["attempts"]
                ]
            if row["reason"] == "SOLVER_FAILED" and not failure.get("attempts"):
                raise ValueError(f"Missing solver diagnostics for player {player}")
            failures.append(failure)
    return failures


def compact_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            value, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        file.write("\n")


def finalize(
    output: Path,
    benchmark: Path,
    plan: dict[str, Any],
    pinned: dict[str, Any],
    decision: dict[str, Any],
    decision_commit: str,
) -> None:
    start = perf_counter()
    target = output / "summary"
    if target.exists():
        raise FileExistsError(target)
    names, cases = plan["test"], test_cases(plan)
    opened_path = output / "opened.json"
    opened = read_json(opened_path)
    identity, execution = opened["identity"], opened["code_commit"]
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", decision_commit, execution], check=True
    )
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", execution, "HEAD"], check=True
    )
    if (
        opened["clips"] != names
        or opened["cases"] != {case: list(value) for case, value in cases.items()}
        or identity["decision_commit"] != decision_commit
        or identity["decision_sha256"] != dual_sha256(DECISION)
        or identity["protocol_sha256"] != dual_sha256(PROTOCOL)
        or identity["input_receipt_sha256"]
        != dual_sha256(PROTOCOL.with_name("input-receipt.json"))
        or identity["benchmark_manifest_sha256"] != plan["manifest_sha256"]
        or identity["src_tree"]
        != subprocess.check_output(
            ["git", "rev-parse", f"{execution}:src"], text=True
        ).strip()
        or {p.name for p in output.glob("clip_*")} != set(names)
    ):
        raise ValueError(
            "The replay artifacts do not match the original fixed test opening"
        )
    for script, digest in identity["scripts_sha256"].items():
        if (
            hashlib.sha256(
                revision_bytes(execution, PROTOCOL.with_name(script))
            ).hexdigest()
            != digest
        ):
            raise ValueError(
                f"The test execution script differs from its receipt: {script}"
            )

    digests = {name: dual_sha256(output / name / "report.json") for name in names}
    reports = {
        name: read_json(output / name / "report.json", sha)
        for name, sha in digests.items()
    }
    expected = {
        f"{case}/{artifact}"
        for case in cases
        for artifact in ("angular-samples.npz", "boundary-samples.npz", "stages.npz")
    }
    for name, report in reports.items():
        if (
            report["identity"] != identity
            or report["code_commit"] != execution
            or list(report["cases"]) != list(cases)
            or set(report["files_sha256"]) != expected
        ):
            raise ValueError(
                f"The held-out report does not cover the frozen cases for {name}"
            )
        for relative, sha in report["files_sha256"].items():
            # The scoring reader verifies the stage archives as they are decoded.
            if (
                not relative.endswith("/stages.npz")
                and dual_sha256(output / name / relative) != sha
            ):
                raise ValueError(f"The saved samples changed in {name}/{relative}")

    heading = score_cohort(
        names,
        {label: (output, label) for label in cases},
        {output: digests},
        pinned,
        benchmark,
    )
    metrics = collect_metrics(output, reports, list(cases), plan, heading)
    with TemporaryDirectory(prefix=".summary-", dir=output) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        heading_path, table_path = (
            stage / "test-heading.json",
            stage / "test-metrics.json",
        )
        compact_json(heading_path, heading)
        compact_json(table_path, metrics)
        write_json(
            stage / "test-replay.json",
            {
                "code_commit": execution,
                "reporting_commit": head(),
                "identity": identity,
                "opened_sha256": dual_sha256(opened_path),
                "selected_before_test": decision["selected"],
                "clips": names,
                "conditions": cases,
                "clip_reports_sha256": digests,
                "metrics_sha256": {
                    file.name: dual_sha256(file) for file in (heading_path, table_path)
                },
                "worker_cpu_seconds": sum(
                    report["cpu_seconds"] for report in reports.values()
                ),
                "aggregation_wall_seconds": perf_counter() - start,
            },
        )
        stage.rename(target)
    print(
        f"Verified and aggregated {len(names)} test clips × {len(cases)} conditions from the single opening"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("body_models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("decision_commit")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args()

    plan = read_json(PROTOCOL)
    decision = frozen_decision(args.decision_commit, plan)
    commit = head()
    bundle = PROTOCOL.parent
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--", str(bundle), "src"], text=True
    ).strip():
        raise ValueError("Commit the fixed test code and inputs before opening test")
    names = plan["test"]
    pin = bundle / "input-receipt.json"
    pinned = read_json(pin)
    manifest = read_json(args.benchmark / "manifest.json", plan["manifest_sha256"])
    if (
        len(names) != 4
        or len(set(names)) != 4
        or set(names) & set(plan["validation"] + plan["diagnostic"])
        or not {f"video_000/{name}" for name in names}
        <= set(manifest["splits"]["test"]["clip_ids"])
        or not set(names) <= pinned["clips"].keys()
    ):
        raise ValueError("Unexpected fixed test membership")
    blas = {
        key: os.environ.get(key)
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    if set(blas.values()) != {"1"} or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use the frozen CPU-only replay environment")
    output = args.output.resolve()
    benchmark = args.benchmark.resolve()
    if benchmark in (output, *output.parents):
        raise ValueError("Fixed test output must be outside the benchmark")
    if args.finalize_existing:
        finalize(output, benchmark, plan, pinned, decision, args.decision_commit)
        return
    if output.exists():
        raise FileExistsError(output)
    if {
        key: dual_sha256(path)
        for key, path in geometry_asset_paths(args.body_models).items()
    } != pinned["body_assets_sha256"]:
        raise ValueError("Geometry assets changed since the input audit")
    if args.check_inputs:
        print(
            f"Fixed decision, environment, split and geometry assets verified for {len(names)} unopened test clips"
        )
        return

    cases = test_cases(plan)
    identity = {
        "decision_commit": args.decision_commit,
        "decision_sha256": dual_sha256(DECISION),
        "protocol_sha256": dual_sha256(PROTOCOL),
        "input_receipt_sha256": dual_sha256(pin),
        "benchmark_manifest_sha256": plan["manifest_sha256"],
        "src_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD:src"], text=True
        ).strip(),
        "scripts_sha256": {
            file.name: dual_sha256(file) for file in sorted(bundle.glob("*.py"))
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "blas_threads": blas,
        "torch_threads": 1,
    }
    output.mkdir(parents=True)
    write_json(
        output / "opened.json",
        {"identity": identity, "code_commit": commit, "clips": names, "cases": cases},
    )
    with ProcessPoolExecutor(max_workers=args.workers, initializer=environment) as pool:
        jobs = [
            pool.submit(
                run_clip,
                name,
                pinned["clips"][name],
                plan,
                benchmark,
                args.body_models,
                output,
                identity,
                commit,
                False,
                test_comparison=cases,
            )
            for name in names
        ]
        for job in jobs:
            job.result()
    finalize(output, benchmark, plan, pinned, decision, args.decision_commit)


if __name__ == "__main__":
    main()
