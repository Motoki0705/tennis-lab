"""Collect the three S1 orientation conditions on the 65 clips outside fixed test."""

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
from replay_comparison import environment, run_clip

from src.utils.checksum import dual_sha256

TIMING_KEYS = {"wall_seconds", "window_initialization_seconds"}
PAIRED_COVERAGE_PREFIXES = ("recovered_", "newly_missing_")


def selection_clips(plan: dict[str, Any], pinned: dict[str, Any]) -> list[str]:
    study = plan["orientation_with_s1"]
    selection = plan["solver_selection"]
    test = set(plan["test"])
    population = set(pinned["clips"])
    if len(test) != 4 or len(population) != 69 or not test <= population:
        raise ValueError(
            "Expected the original 69 clips and the original four test members"
        )
    names = population - test
    if (
        study["cohort"] != "all_pinned_clips_except_test"
        or study["cohort"] != selection["cohort"]
        or len(names) != study["clip_count"]
        or len(names) != selection["clip_count"]
        or study["solver"] != "S1"
        or study["baseline"] != "B0"
        or study["conditions"] != ["B0", "R1", "R2"]
    ):
        raise ValueError("Unexpected S1 comparison settings")
    first = [
        *plan["validation"],
        *[shot["clip"] for shot in plan["windows"]],
        *plan["diagnostic"],
    ]
    if not set(first) <= names:
        raise ValueError("A validation or diagnostic clip is outside the selection set")
    return list(dict.fromkeys([*first, *sorted(names)]))


def untimed(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: untimed(item) for key, item in value.items() if key not in TIMING_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [untimed(item) for item in value]
    return value


def verify_control(clip: str, current: dict[str, Any], phase1: dict[str, Any]) -> None:
    for field in (
        "config",
        "resolved_config",
        "mesh_gate_px",
        "input_arrays_sha256",
        "missing",
        "solver_effort",
        "diagnostics",
    ):
        if untimed(current[field]) != untimed(phase1[field]):
            raise ValueError(f"B0×S1 differs from phase 1 S1 in {clip} {field}")
    for stage, coverage in current["coverage"]["validity"].items():
        old = phase1["coverage"]["validity"][stage]
        for name, value in coverage.items():
            if not name.startswith(PAIRED_COVERAGE_PREFIXES) and value != old[name]:
                raise ValueError(
                    f"B0×S1 validity differs from phase 1 S1 in {clip} {stage} {name}"
                )
    for field in ("held_out_reprojection_px", "angular", "motion_windows"):
        if field in current and current[field] != phase1[field]:
            raise ValueError(
                f"B0×S1 detailed result differs from phase 1 S1 in {clip} {field}"
            )


def verify_trace(current: Path, archived: Path) -> None:
    with (
        np.load(current, allow_pickle=False) as left,
        np.load(archived, allow_pickle=False) as right,
    ):
        if set(left.files) != set(right.files):
            raise ValueError(
                f"B0×S1 trace fields changed for {current.parent.parent.name}"
            )
        for key in left.files:
            first, second = left[key], right[key]
            if first.dtype != second.dtype or not np.array_equal(
                first, second, equal_nan=first.dtype.kind in "fc"
            ):
                raise ValueError(
                    f"B0×S1 trace differs from phase 1 S1 in {current.parent.parent.name} {key}"
                )


def compare_clip_receipts(
    name: str,
    output: Path,
    original: Path,
    original_digest: str,
    *,
    validation: bool,
) -> float:
    new = read_json(output / name / "report.json")
    old = read_json(original / name / "report.json", original_digest)
    if (
        new["scene_sha256"] != old["scene_sha256"]
        or new["person_component_sha256"] != old["person_component_sha256"]
    ):
        raise ValueError(f"Phase 1 input identity changed in {name}")
    verify_control(name, new["cases"]["B0"], old["cases"]["S1"])
    if validation:
        old_trace = original / name / "S1/stages.npz"
        new_trace = output / name / "B0/stages.npz"
        if (
            dual_sha256(old_trace) != old["files_sha256"]["S1/stages.npz"]
            or dual_sha256(new_trace) != new["files_sha256"]["B0/stages.npz"]
        ):
            raise ValueError(f"A trace changed on disk for {name}")
        verify_trace(new_trace, old_trace)
    print(f"{name}: B0×S1 matches phase 1 S1", flush=True)
    return float(new["cpu_seconds"])


def prepare(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    bundle = PROTOCOL.parent.resolve()
    plan = read_json(PROTOCOL)
    amendment = plan["amendment_after_phase1"]
    evidence_commit = amendment["phase1_evidence_commit"]
    frozen = subprocess.check_output(
        [
            "git",
            "show",
            f"{evidence_commit}:{PROTOCOL.resolve().relative_to(Path.cwd().resolve())}",
        ]
    )
    previous_protocol_sha = amendment["phase1_protocol_sha256"]
    if hashlib.sha256(frozen).hexdigest() != previous_protocol_sha or any(
        plan.get(key) != value for key, value in json.loads(frozen).items()
    ):
        raise ValueError("The amended protocol changed a frozen phase 1 value")
    archived_receipt = bundle / "phase1/phase1-replay.json"
    phase1 = read_json(
        args.phase1_replay / archived_receipt.name, dual_sha256(archived_receipt)
    )
    pinned = read_json(args.input_receipt, phase1["identity"]["input_receipt_sha256"])
    if (
        pinned["protocol_sha256"] != previous_protocol_sha
        or phase1["identity"]["protocol_sha256"] != previous_protocol_sha
        or dual_sha256(args.benchmark / "manifest.json") != plan["manifest_sha256"]
        or set(phase1["clip_reports_sha256"]) != set(pinned["clips"])
    ):
        raise ValueError("Phase 1 did not use the archived inputs and protocol")

    scripts = [
        bundle / name
        for name in (
            "fixed_inputs.py",
            "measure.py",
            "replay_comparison.py",
            Path(__file__).name,
        )
    ]
    if subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src",
            "uv.lock",
            "pyproject.toml",
            *map(str, scripts),
            str(PROTOCOL),
        ],
        text=True,
    ).strip():
        raise ValueError("Commit the replay code and protocol before starting")
    blas = {
        key: os.environ.get(key)
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    if set(blas.values()) != {"1"} or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use CPU only and one thread per BLAS library")
    identity = {
        "input_receipt_sha256": dual_sha256(args.input_receipt),
        "phase1_replay_receipt_sha256": dual_sha256(archived_receipt),
        "protocol_sha256": dual_sha256(PROTOCOL),
        "src_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD:src"], text=True
        ).strip(),
        "scripts_sha256": {path.name: dual_sha256(path) for path in scripts},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "torch_threads": 1,
        "blas_threads": blas,
    }
    return plan, pinned, phase1, identity


def collect(args: argparse.Namespace) -> None:
    plan, pinned, phase1, identity = prepare(args)
    names = selection_clips(plan, pinned)
    benchmark = args.benchmark.resolve()
    output = args.output.resolve()
    original = args.phase1_replay.resolve()
    if (
        output == original
        or original in output.parents
        or benchmark in (output, *output.parents)
    ):
        raise ValueError("The S1 comparison needs its own output directory")
    output.mkdir(parents=True, exist_ok=True)
    existing = {path.name for path in output.glob("clip_*")}
    unexpected = existing - set(names)
    if unexpected:
        raise ValueError(f"Unplanned clip outputs: {sorted(unexpected)}")
    finish = output / "s1-orientation-replay.json"
    if finish.exists():
        raise FileExistsError(finish)
    commit = head()
    wall = perf_counter()
    new_cpu = 0.0
    replay_cpu = 0.0
    prior_cpu = 0.0
    validation = set(plan["validation"])
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=environment
    ) as workers:
        for offset in range(0, len(names), args.workers):
            cohort = names[offset : offset + args.workers]
            batch = {
                name: workers.submit(
                    run_clip,
                    name,
                    pinned["clips"][name],
                    plan,
                    benchmark,
                    args.body_models,
                    output,
                    identity,
                    commit,
                    args.reuse,
                    orientation_at_s1=True,
                )
                for name in cohort
            }
            for name, future in batch.items():
                new_cpu += future.result()["cpu_seconds"]
                clip_cpu = compare_clip_receipts(
                    name,
                    output,
                    original,
                    phase1["clip_reports_sha256"][name],
                    validation=name in validation,
                )
                replay_cpu += clip_cpu
                if name in existing:
                    prior_cpu += clip_cpu
            if prior_cpu + new_cpu > args.cpu_budget_seconds:
                raise RuntimeError("The accumulated clip work reached the CPU budget")
    write_json(
        finish,
        {
            "code_commit": commit,
            "identity": identity,
            "solver": plan["orientation_with_s1"]["solver"],
            "conditions": plan["orientation_with_s1"]["conditions"],
            "clip_reports_sha256": {
                name: dual_sha256(output / name / "report.json") for name in names
            },
            "control_matches_phase1_s1": {
                "coverage_and_untimed_diagnostics_clips": names,
                "exact_validation_traces": sorted(validation),
            },
            "workers": args.workers,
            "cpu_budget_seconds": args.cpu_budget_seconds,
            "saved_clip_cpu_seconds": replay_cpu,
            "reused_clip_cpu_seconds": prior_cpu,
            "worker_cpu_seconds_this_invocation": new_cpu,
            "wall_seconds": perf_counter() - wall,
        },
    )
    print(
        f"Recorded {len(names)} clips × 3 conditions and verified the S1 controls",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "input-receipt",
        "phase1-replay",
        "benchmark",
        "body-models",
        "output",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu-budget-seconds", type=int, required=True)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.cpu_budget_seconds < 1:
        parser.error("workers and cpu-budget-seconds must be positive")
    collect(args)
