"""Replay the fixed solver population and the non-heading validation measures on CPU."""

from __future__ import annotations

import argparse
import os
import platform
import resource
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from typing import Any, cast

import numpy as np
import scipy
import torch
from fixed_inputs import PROTOCOL, head, read_json, write_json
from measure import (
    Trace,
    abrupt,
    angular_samples,
    boundary_measurements,
    coverage_changes,
    input_signature,
    intervals_by_player,
    motion_window,
    motion_windows,
    summarize_samples,
)

from src.tennis_scene.evaluation.body_placement.metrics import (
    coverage,
    excluded_reprojection,
    first_missing,
    input_support,
    missing_counts,
    run_lengths,
    solver_effort,
)
from src.tennis_scene.evaluation.body_placement.replay import (
    PlacementClip,
    cpu_geometry,
    geometry_asset_paths,
    open_placement_clip,
    placement_parity,
    replay_placement,
)
from src.tennis_scene.evaluation.body_placement.stages import StageRecorder
from src.tennis_scene.pipeline.components.body.reconstruction import (
    ReconstructedPlayers,
)
from src.tennis_scene.visualization.rendering.smpl_court import smpl_vertices_to_court
from src.utils.checksum import dual_sha256

CONTROLS = {"whole_budget_s2": "S2", "whole_budget_s3": "S3"}
VIDEO_MARGIN = 36


def matched_cap(s1: dict[str, Any], budget: int, s1_cap: int) -> tuple[int, int]:
    """Largest clip-wide whole-solve cap within the measured residual budget."""
    solves = [
        row["solver"]["attempts"][0]["final_solve"]
        for rows in intervals_by_player(s1).values()
        for row in rows
    ]

    def work_at(cap: int) -> int:
        return sum(
            row["residual_count"]
            * (1 + (cap if row["status"] == 0 else min(cap, row["nfev"])))
            for row in solves
        )

    if not solves:
        if budget != 0:
            raise ValueError("Window work was recorded without matching whole support")
        return s1_cap, 0
    if budget < work_at(1):
        raise ValueError(
            f"Residual budget {budget} cannot fund one whole-solve evaluation per interval"
        )
    upper = s1_cap
    if any(row["status"] == 0 for row in solves):
        upper = budget // min(row["residual_count"] for row in solves) - 1
    lower = 1
    while lower < upper:
        proposed = (lower + upper + 1) // 2
        if work_at(proposed) <= budget:
            lower = proposed
        else:
            upper = proposed - 1
    return lower, work_at(lower)


def _project(
    clip: PlacementClip, trace: Trace, support: Any, valid: np.ndarray
) -> dict[str, Any]:
    projected = excluded_reprojection(
        trace["fitted_joints_court_m"],
        valid,
        clip.people.grouped,
        clip.cameras,
        clip.people.skeleton.inliers,
        support,
    )
    return cast(dict[str, Any], projected["per_camera"])


def _write_shot(
    folder: Path,
    window: dict[str, Any],
    players: ReconstructedPlayers,
    arrays: Trace,
    regressor: np.ndarray,
) -> None:
    (person,) = np.flatnonzero(arrays["player_ids"] == window["player"])
    start = max(window["start"] - VIDEO_MARGIN, 0)
    stop = min(window["stop"] + VIDEO_MARGIN, arrays["frame"].size)
    rows = slice(person, person + 1), slice(start, stop)
    mesh_valid = arrays["mesh_valid"][rows][0]
    vertices = np.empty((stop - start, 0, 3), dtype=np.float32)
    if mesh_valid.any():
        if players.vertices_local is None:
            raise ValueError("Valid mesh is missing its geometry")
        vertices = smpl_vertices_to_court(
            players.vertices_local[rows],
            players.global_orient[rows],
            players.position[rows],
            players.yaw[rows],
            regressor,
        )[0]
    rotation = arrays["final_root_body_to_court"][rows][0]
    root_valid = arrays["root_valid"][rows][0]
    azimuth = np.rad2deg(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0]))
    np.savez(
        folder / f"{window['id']}.npz",
        frame=arrays["frame"][rows[1]],
        vertices_court_m=vertices,
        mesh_valid=mesh_valid,
        root_valid=root_valid,
        root_reason=arrays["root_reason"][rows][0],
        final_step_deg=np.rad2deg(arrays["final_step_rad"][rows][0]),
        source_step_deg=np.rad2deg(arrays["source_step_rad"][rows][0]),
        root_axis_azimuth_deg=np.where(root_valid, azimuth, np.nan),
        correction_rad=arrays["yaw_correction_rad"][rows][0],
        measured=arrays["measured_joints_court_m"][rows][0],
        measured_valid=arrays["measured_joints_valid"][rows][0],
    )


def run_clip(
    name: str,
    record: dict[str, Any],
    plan: dict[str, Any],
    benchmark: Path,
    models: Path,
    output: Path,
    identity: dict[str, Any],
    code_commit: str,
    reuse: bool,
    *,
    orientation_at_s1: bool = False,
    test_comparison: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    if orientation_at_s1 and name in plan["test"]:
        raise ValueError(
            f"The S1 orientation comparison excludes fixed test clip {name}"
        )
    if test_comparison is not None and (orientation_at_s1 or name not in plan["test"]):
        raise ValueError(f"Unexpected clip or comparison mode for fixed test: {name}")
    wall, cpu = perf_counter(), process_time()
    target = output / name
    if target.exists():
        if not reuse:
            raise FileExistsError(target)
        stored = read_json(target / "report.json")
        if (
            stored["identity"] != identity
            or stored["scene_sha256"] != record["scene"]["sha256"]
        ):
            raise ValueError(f"Prior replay provenance changed for {name}")
        for relative, digest in stored["files_sha256"].items():
            if dual_sha256(target / relative) != digest:
                raise ValueError(f"Incomplete prior replay for {name}: {relative}")
        print(f"Reused {name}", flush=True)
        return {
            "cpu_seconds": process_time() - cpu,
            "replay_cpu_seconds": 0.0,
            "clip": name,
        }

    clip = open_placement_clip(
        benchmark / record["scene"]["path"], scene_sha256=record["scene"]["sha256"]
    )
    if clip.source.num_frames != record["frames"] or clip.source.fps != record["fps"]:
        raise ValueError(f"The replay timeline differs from the manifest for {name}")
    fps = record["fps"]
    metrics = plan["metrics"]
    assets = geometry_asset_paths(models)
    shots = [
        window
        for window in plan["windows"]
        if window["clip"] == name
        and (not orientation_at_s1 or not window["id"].startswith("missingness_"))
    ]
    validation = name in plan["validation"]
    diagnostic = bool(shots)
    detailed = validation or diagnostic or test_comparison is not None
    if test_comparison is not None:
        base_case = "S0_B0"
        cases = test_comparison
        expected_fields = {"max_nfev", "orientation_mode", "orientation_weight"}
    elif orientation_at_s1:
        comparison = plan["orientation_with_s1"]
        base_case = comparison["baseline"]
        cases = {key: (comparison["solver"], key) for key in comparison["conditions"]}
        expected_fields = {"orientation_mode", "orientation_weight"}
    else:
        base_case = "S0"
        orientation_cases = [
            key
            for key in plan["orientation"]
            if key != "B0" and detailed and name != "clip_016"
        ]
        cases = {
            **{key: (key, "B0") for key in (*plan["solver"], *CONTROLS)},
            **{key: ("S0", key) for key in orientation_cases},
        }
        expected_fields = {
            "max_nfev",
            "solver_method",
            "orientation_mode",
            "orientation_weight",
        }
    evidence: dict[str, Any] = {}
    baselines: dict[str, tuple[ReconstructedPlayers, Trace, dict[str, np.ndarray]]] = {}
    with TemporaryDirectory(prefix=f".{name}.", dir=output) as staging:
        root = Path(staging)
        saved = None if orientation_at_s1 else clip.read_saved_placement()
        with cpu_geometry(clip, assets) as body:
            for case, (solver, orient) in cases.items():
                budget_info = None
                overrides = dict(plan["solver"]["S1" if case in CONTROLS else solver])
                if case in CONTROLS:
                    against = CONTROLS[case]
                    budget = evidence[against]["solver_effort"]["work"]["totals"].get(
                        "residual_values", 0
                    )
                    cap, bound = matched_cap(
                        evidence["S1"]["diagnostics"], budget, overrides["max_nfev"]
                    )
                    overrides["max_nfev"] = cap
                    budget_info = {
                        "matched_to": against,
                        "residual_limit": budget,
                        "residual_upper_bound": bound,
                    }
                config = clip.config(
                    {**overrides, **plan["window"], **plan["orientation"][orient]}
                )
                if config.temporal_weight != metrics["position_weight"]:
                    raise ValueError(f"Saved position coefficient changed in {name}")
                if case == base_case:
                    baseline_config = asdict(config)
                    support = input_support(clip, config)
                if {
                    key
                    for key, value in asdict(config).items()
                    if value != baseline_config[key]
                } - expected_fields:
                    raise ValueError(
                        f"Unexpected condition difference in {name} {case}"
                    )
                start_wall, start_cpu = perf_counter(), process_time()
                recorder = StageRecorder(clip, support, config)
                placed = replay_placement(
                    clip, body, config=config, trace_sink=recorder
                )
                trace = recorder.finish(placed)
                replay_cpu, replay_wall = (
                    process_time() - start_cpu,
                    perf_counter() - start_wall,
                )
                missing = first_missing(placed, support)
                signature = input_signature(trace)
                if case == base_case:
                    base_signature = signature
                    windows = (
                        motion_windows(trace, fps, metrics)
                        if validation or test_comparison is not None
                        else []
                    ) + shots
                if case == base_case or case == "S1_B0":
                    baselines[case] = placed, trace, missing
                reference_case = (
                    "S1_B0"
                    if test_comparison is not None and solver == "S1" and orient != "B0"
                    else base_case
                )
                baseline, base_trace, base_missing = baselines[reference_case]
                if signature != base_signature:
                    raise ValueError(
                        f"The same-clip condition inputs differ for {name} {case}"
                    )
                for ident, info in placed.diagnostics["players"].items():
                    previous = baseline.diagnostics["players"][ident]
                    for field in ("scale", "scale_pairs"):
                        if info[field] != previous[field]:
                            raise ValueError(
                                f"The fit scale changed for {name} {case} {ident}"
                            )
                effort = solver_effort(placed)
                if effort["work"]["intervals_missing"]:
                    raise ValueError(f"Missing current accounting for {name} {case}")
                if budget_info is not None:
                    actual = effort["work"]["totals"].get("residual_values", 0)
                    if actual > budget_info["residual_upper_bound"]:
                        raise ValueError(
                            f"Whole solve exceeded the residual budget in {name} {case}"
                        )
                    budget_info["residual_used"] = actual
                boundaries, boundary_data = boundary_measurements(
                    trace,
                    base_trace,
                    evidence[CONTROLS[case]]["diagnostics"]
                    if case in CONTROLS
                    else placed.diagnostics,
                    baseline.diagnostics,
                    fps,
                    metrics,
                )
                missing_masks = {
                    **missing,
                    **{
                        name: ~trace[f"{name}_valid"]
                        for name in ("root", "heading", "mesh")
                    },
                }
                for label, mask in missing_masks.items():
                    boundary_data[f"missing_runs_player_{label}"] = run_lengths(mask)
                    boundary_data[f"missing_runs_time_{label}"] = run_lengths(
                        mask.any(axis=0)
                    )
                report = {
                    "config": asdict(config),
                    "resolved_config": asdict(clip.resolved_config(config)),
                    "mesh_gate_px": clip.mesh_gate_px,
                    "input_arrays_sha256": signature,
                    "solver_effort": effort,
                    "budget_match": budget_info,
                    "diagnostics": placed.diagnostics,
                    "coverage": coverage(placed, support, baseline=baseline),
                    "missing": missing_counts(missing),
                    "changes": coverage_changes(
                        trace, base_trace, missing, base_missing
                    ),
                    "boundaries": boundaries,
                    "replay_cpu_seconds": replay_cpu,
                    "replay_wall_seconds": replay_wall,
                }
                if test_comparison is not None:
                    report["paired_baseline"] = reference_case
                case_dir = root / case
                case_dir.mkdir()
                if case == base_case and saved is not None:
                    report["saved_v5_parity"] = placement_parity(saved, placed)
                if detailed:
                    common = trace["mesh_valid"] & base_trace["mesh_valid"]
                    report["held_out_reprojection_px"] = _project(
                        clip, trace, support, trace["mesh_valid"]
                    )
                    report["paired_reprojection_px"] = {
                        "condition": _project(clip, trace, support, common),
                        "baseline": _project(clip, base_trace, support, common),
                    }
                    report["abrupt"], report["abrupt_rows"] = abrupt(
                        trace, base_trace, metrics
                    )
                    samples = angular_samples(trace)
                    report["angular"] = summarize_samples(samples)
                    np.savez(
                        case_dir / "angular-samples.npz", allow_pickle=False, **samples
                    )
                    report["motion_windows"] = [
                        motion_window(trace, fps, window) for window in windows
                    ]
                if validation or (not orientation_at_s1 and name in plan["test"]):
                    np.savez(case_dir / "stages.npz", allow_pickle=False, **trace)
                np.savez(
                    case_dir / "boundary-samples.npz",
                    allow_pickle=False,
                    **boundary_data,
                )
                for window in shots:
                    if (
                        window["id"].startswith("missingness_")
                        and case in plan["solver"]
                    ) or case in (base_case, "R1", "R2"):
                        _write_shot(
                            case_dir,
                            window,
                            placed,
                            trace,
                            np.atleast_2d(body.root_regressor)[:1].astype(np.float32),
                        )
                evidence[case] = report
                print(f"{name} {case} replay {replay_cpu:.1f} CPU s", flush=True)
        files = sorted(path for path in root.rglob("*.npz"))
        elapsed_cpu = process_time() - cpu
        write_json(
            root / "report.json",
            {
                "clip": name,
                "fps": fps,
                "frames": record["frames"],
                "scene_sha256": record["scene"]["sha256"],
                "person_component_sha256": record["person_component_sha256"],
                "code_commit": code_commit,
                "identity": identity,
                "cases": evidence,
                "files_sha256": {
                    str(path.relative_to(root)): dual_sha256(path) for path in files
                },
                "peak_rss_kib_worker_high_water": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                "cpu_seconds": elapsed_cpu,
                "wall_seconds": perf_counter() - wall,
            },
        )
        root.rename(target)
    return {
        "cpu_seconds": process_time() - cpu,
        "replay_cpu_seconds": elapsed_cpu,
        "clip": name,
    }


def environment() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run(args: argparse.Namespace) -> None:
    plan = read_json(PROTOCOL)
    pin = read_json(args.input_receipt)
    if (
        pin["protocol_sha256"] != dual_sha256(PROTOCOL)
        or dual_sha256(args.benchmark / "manifest.json") != plan["manifest_sha256"]
        or len(pin["clips"]) != 69
    ):
        raise ValueError(
            "The receipt does not pin the current protocol and full release"
        )
    bundle = Path(__file__).parent
    code = [
        bundle / f"{name}.py"
        for name in ("fixed_inputs", "measure", "replay_comparison")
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
            *map(str, code),
            str(PROTOCOL),
        ],
        text=True,
    ).strip():
        raise ValueError("Run from committed replay code and protocol")
    identity = {
        "input_receipt_sha256": dual_sha256(args.input_receipt),
        "src_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD:src"], text=True
        ).strip(),
        "replay_script_sha256": {path.name: dual_sha256(path) for path in code},
        "protocol_sha256": dual_sha256(PROTOCOL),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "torch_threads": 1,
        "blas_threads": {
            key: os.environ[key]
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    if set(identity["blas_threads"].values()) != {"1"}:
        raise ValueError(
            "Use one thread per BLAS instance for the fixed cost comparison"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    finished = args.output / "phase1-replay.json"
    if finished.is_file() and not args.pilot_only:
        prior = read_json(finished)
        if not args.reuse or prior["identity"] != identity:
            raise ValueError(
                "Completed replay does not match the current inputs and code"
            )
        if set(prior["clip_reports_sha256"]) != set(pin["clips"]):
            raise ValueError("Completed replay inventory is missing clips")
        for name, digest in prior["clip_reports_sha256"].items():
            if dual_sha256(args.output / name / "report.json") != digest:
                raise ValueError(f"Completed replay receipt changed for {name}")
        print("Reusing complete phase 1 replay", flush=True)
        return
    commit = head()
    pilot = plan["pilot"]
    names = list(
        dict.fromkeys(
            [
                pilot,
                *plan["diagnostic"],
                *plan["validation"],
                *[shot["clip"] for shot in plan["windows"]],
                *sorted(pin["clips"]),
            ]
        )
    )
    wall = perf_counter()
    cpu = 0.0
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=environment
    ) as workers:

        def submit(name: str) -> Any:
            return workers.submit(
                run_clip,
                name,
                pin["clips"][name],
                plan,
                args.benchmark,
                args.body_models,
                args.output,
                identity,
                commit,
                args.reuse,
            )

        cpu += submit(pilot).result()["cpu_seconds"]
        pilot_data = read_json(args.output / pilot / "report.json")
        print(
            f"Pilot {pilot}: {pilot_data['cpu_seconds']:.1f} CPU s, {pilot_data['peak_rss_kib_worker_high_water'] / 2**20:.2f} GiB peak RSS",
            flush=True,
        )
        pilot_cases = pilot_data["cases"]
        solver_cases = (*plan["solver"], *CONTROLS)
        pilot_s0_cpu = pilot_cases["S0"]["replay_cpu_seconds"]
        diagnostic_s0_cpu = 29.99 * 60.0
        solver_cpu_estimate = diagnostic_s0_cpu * sum(
            pilot_cases[case]["replay_cpu_seconds"] / pilot_s0_cpu
            for case in solver_cases
        )
        orientation_clips = (
            set(plan["validation"]) | {window["clip"] for window in plan["windows"]}
        ) - {"clip_016"}
        orientation_cpu_estimate = (
            sum(
                pilot_cases[case]["replay_cpu_seconds"]
                for case in plan["orientation"]
                if case != "B0"
            )
            * sum(pin["clips"][name]["frames"] for name in orientation_clips)
            / pilot_data["frames"]
        )
        overhead_estimate = len(names) * (
            pilot_data["cpu_seconds"]
            - sum(case["replay_cpu_seconds"] for case in pilot_cases.values())
        )
        estimated_cpu = (
            solver_cpu_estimate + orientation_cpu_estimate + overhead_estimate
        )
        print(
            f"Phase 1 projection from {pilot}: {estimated_cpu / 3600:.2f} CPU h "
            f"(allocation {args.cpu_budget_seconds / 3600:.2f} h)",
            flush=True,
        )
        if args.pilot_only:
            return
        if estimated_cpu > args.cpu_budget_seconds:
            raise RuntimeError(
                "The pilot projection exceeds the phase 1 CPU allocation"
            )
        for offset in range(1, len(names), args.workers):
            group = names[offset : offset + args.workers]
            pending = [submit(name) for name in group]
            for future in pending:
                result = future.result()
                cpu += result["cpu_seconds"]
            if cpu > args.cpu_budget_seconds:
                raise RuntimeError(
                    "The replay reached its CPU allocation after a clip batch"
                )
    write_json(
        finished,
        {
            "code_commit": commit,
            "identity": identity,
            "clip_reports_sha256": {
                name: dual_sha256(args.output / name / "report.json") for name in names
            },
            "wall_seconds": perf_counter() - wall,
            "cpu_seconds_this_invocation": cpu,
            "pilot_projected_cpu_seconds": estimated_cpu,
            "workers": args.workers,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("input-receipt", "benchmark", "body-models", "output"):
        cli.add_argument(f"--{option}", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--cpu-budget-seconds", type=int, required=True)
    cli.add_argument("--pilot-only", action="store_true")
    cli.add_argument(
        "--reuse", action="store_true", help="Verify and reuse completed clip bundles"
    )
    options = cli.parse_args()
    if options.workers < 1 or options.cpu_budget_seconds < 1:
        cli.error("workers and cpu-budget-seconds must be positive")
    run(options)
