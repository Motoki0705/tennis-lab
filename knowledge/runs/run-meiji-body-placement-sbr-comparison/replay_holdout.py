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
from time import perf_counter
from typing import Any

import numpy as np
import scipy
import torch
from fixed_inputs import PROTOCOL, head, read_json, write_json
from record_s1_orientation import minimum_coverage_delta, non_heading_gates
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
                    "failed_intervals_end_frame_exclusive": [
                        {
                            "player": int(player),
                            **{
                                field: interval[field]
                                for field in (
                                    "start_frame",
                                    "end_frame",
                                    "body_segment",
                                    "status",
                                    "nfev",
                                )
                            },
                            "attempts": [
                                {
                                    field: attempt["final_solve"][field]
                                    for field in ("status", "message", "nfev")
                                }
                                for attempt in interval["solver"]["attempts"]
                            ],
                        }
                        for player, info in reports[name]["cases"][label][
                            "diagnostics"
                        ]["players"].items()
                        for interval in info["intervals"]
                        if interval["status"] != "ok"
                    ],
                }
                for name, row in case["clip_results"].items()
                for case_base in (stats[reference]["clip_results"][name],)
            },
        }
    return result


def compact_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            value, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("body_models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("decision_commit")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()

    wall = perf_counter()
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
    if {
        key: dual_sha256(path)
        for key, path in geometry_asset_paths(args.body_models).items()
    } != pinned["body_assets_sha256"]:
        raise ValueError("Geometry assets changed since the input audit")
    blas = {
        key: os.environ.get(key)
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    if set(blas.values()) != {"1"} or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use the frozen CPU-only replay environment")
    output = args.output.resolve()
    benchmark = args.benchmark.resolve()
    if benchmark in (output, *output.parents) or output.exists():
        raise ValueError(
            "Fixed test needs a new output directory outside the benchmark"
        )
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
        cpu_seconds = sum(job.result()["cpu_seconds"] for job in jobs)

    digests = {name: dual_sha256(output / name / "report.json") for name in names}
    reports = {
        name: read_json(output / name / "report.json", sha)
        for name, sha in digests.items()
    }
    for name, report in reports.items():
        if report["identity"] != identity or list(report["cases"]) != list(cases):
            raise ValueError(
                f"The held-out report does not cover the frozen cases for {name}"
            )
    heading = score_cohort(
        names,
        {label: (output, label) for label in cases},
        {output: digests},
        pinned,
        benchmark,
    )
    metrics = collect_metrics(output, reports, list(cases), plan, heading)
    heading_path = output / "test-heading.json"
    table_path = output / "test-metrics.json"
    compact_json(heading_path, heading)
    compact_json(table_path, metrics)
    write_json(
        output / "test-replay.json",
        {
            "code_commit": commit,
            "identity": identity,
            "selected_before_test": decision["selected"],
            "clips": names,
            "conditions": cases,
            "clip_reports_sha256": digests,
            "metrics_sha256": {
                file.name: dual_sha256(file) for file in (heading_path, table_path)
            },
            "workers": args.workers,
            "worker_cpu_seconds": cpu_seconds,
            "wall_seconds": perf_counter() - wall,
        },
    )
    print(
        f"Completed fixed test: {len(names)} clips × {len(cases)} conditions with pre-test decision {args.decision_commit}"
    )


if __name__ == "__main__":
    main()
