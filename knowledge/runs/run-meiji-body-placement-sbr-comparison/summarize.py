"""Aggregate replay receipts into the solver population and validation tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from fixed_inputs import PROTOCOL, read_json, write_json
from measure import STAGES, intervals_by_player, summarize_samples

from src.tennis_scene.evaluation.body_placement.metrics import distribution
from src.utils.checksum import dual_sha256


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def counts(entries: Iterable[dict[str, int | float]]) -> dict[str, int | float]:
    result: Counter[str] = Counter()
    for entry in entries:
        result.update(entry)
    return dict(result)


def rollup(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "clips": len(cases),
        "coverage": {
            name: counts(
                {
                    key: value
                    for key, value in case["coverage"]["validity"][name].items()
                    if isinstance(value, int)
                }
                for case in cases
            )
            for name in STAGES
        },
        "new_speed_player_frames": sum(
            case["coverage"]["excessive_root_speed_player_frames"] for case in cases
        ),
        "new_speed_clip_times": sum(
            case["coverage"]["excessive_root_speed_times"] for case in cases
        ),
        "missing_by_reason": {
            reason: counts(
                {
                    key: value
                    for key, value in case["missing"]["by_reason"][reason].items()
                    if isinstance(value, int)
                }
                for case in cases
            )
            for reason in cases[0]["missing"]["reason_priority"]
        },
        "solver_effort": {
            "intervals": sum(case["solver_effort"]["intervals"] for case in cases),
            "converged_intervals": sum(
                case["solver_effort"]["converged_intervals"] for case in cases
            ),
            "work_totals": counts(
                case["solver_effort"]["work"]["totals"] for case in cases
            ),
        },
        "replay_cpu_seconds": sum(case["replay_cpu_seconds"] for case in cases),
        "replay_wall_seconds": distribution(
            np.array([case["replay_wall_seconds"] for case in cases])
        ),
    }


def pooled_samples(
    path: Path, clips: Iterable[str], case: str, file: str
) -> dict[str, Any]:
    values: dict[str, list[np.ndarray]] = defaultdict(list)
    for name in clips:
        with np.load(path / name / case / file, allow_pickle=False) as data:
            for key in data.files:
                values[key].append(data[key])
    samples = {key: np.concatenate(parts) for key, parts in values.items()}
    result = summarize_samples(samples)
    for name, sample in samples.items():
        if "_z_" in name and "_absolute_" not in name:
            result[name]["p05"] = (
                float(np.quantile(sample, 0.05)) if sample.size else None
            )
    return result


def solver_table_row(clip: str, label: str, case: dict[str, Any]) -> dict[str, Any]:
    cov = case["coverage"]["validity"]
    work = case["solver_effort"]["work"]["totals"]
    row: dict[str, Any] = {
        "clip": clip,
        "condition": label,
        "input_arrays_sha256": case["input_arrays_sha256"],
        "effective_config": json.dumps(case["resolved_config"], sort_keys=True),
        "mesh_gate_px": case["mesh_gate_px"],
        "cpu_seconds": case["replay_cpu_seconds"],
        "wall_seconds": case["replay_wall_seconds"],
        "intervals": case["solver_effort"]["intervals"],
        "converged_intervals": case["solver_effort"]["converged_intervals"],
        "times": cov["mesh"]["all_times"],
        "supported_times": cov["mesh"]["common_support_times"],
        "player_frames": cov["mesh"]["all_player_frames"],
        "new_speed_player_frames": case["coverage"][
            "excessive_root_speed_player_frames"
        ],
        **work,
        **(case["budget_match"] or {}),
    }
    for stage in STAGES:
        for key, value in cov[stage].items():
            if isinstance(value, int) and key not in (
                "all_times",
                "common_support_times",
                "all_player_frames",
            ):
                row[f"{stage}_{key}"] = value
    for reason, stats in case["missing"]["by_reason"].items():
        row[f"{reason}_player_frames"] = stats["player_frames"]
        row[f"{reason}_inclusive_times"] = stats["times_any_player"]
        row[f"{reason}_exclusive_times"] = stats["times_exclusive"]
    return row


def projections(case: dict[str, Any]) -> dict[str, Any]:
    own = case["held_out_reprojection_px"]
    condition = case["paired_reprojection_px"]["condition"]
    baseline = case["paired_reprojection_px"]["baseline"]
    result: dict[str, Any] = {}
    for scope in ("joint_excluded", "frame_excluded"):
        differences = []
        for camera, scopes in condition.items():
            base = baseline[camera][scope]["residual_px"]["p95"]
            estimate = scopes[scope]["residual_px"]["p95"]
            if base is not None and estimate is not None:
                differences.append(estimate - base)
        result[scope] = {
            "points": sum(row[scope]["residual_px"]["count"] for row in own.values()),
            "matched_player_frame_points": sum(
                row[scope]["residual_px"]["count"] for row in condition.values()
            ),
            "baseline_matched_player_frame_points": sum(
                row[scope]["residual_px"]["count"] for row in baseline.values()
            ),
            "max_paired_camera_p95_increase_px": max(differences, default=None),
        }
    return result


def validation_table(
    path: Path, reports: dict[str, Any], names: list[str], labels: list[str]
) -> dict[str, Any]:
    result = {}
    for label in labels:
        local = {name: reports[name]["cases"][label] for name in names}
        cases = list(local.values())
        clips = {
            name: {
                "sha256": case["input_arrays_sha256"],
                "config": case["resolved_config"],
                "coverage": case["coverage"],
                "abrupt": case["abrupt"],
                "abrupt_rows": case["abrupt_rows"],
                "angles": case["angular"],
                "excluded_reprojection": case["held_out_reprojection_px"],
                "paired_excluded_reprojection": case["paired_reprojection_px"],
                "reprojection_summary": projections(case),
                "motion_windows": case["motion_windows"],
                "solver_effort": case["solver_effort"],
                "replay_cpu_seconds": case["replay_cpu_seconds"],
            }
            for name, case in local.items()
        }
        abrupt_categories = cases[0]["abrupt"]["categories"]
        result["B0" if label == "S0" else label] = {
            **rollup(cases),
            "valid_pairs": sum(case["abrupt"]["valid_pairs"] for case in cases),
            "common_pairs": sum(case["abrupt"]["common_pairs"] for case in cases),
            "near_pi_pairs": sum(case["abrupt"]["near_pi_pairs"] for case in cases),
            "abrupt_categories": {
                name: counts(case["abrupt"]["categories"][name] for case in cases)
                for name in abrupt_categories
            },
            "motion_profiles": pooled_samples(
                path, names, label, "angular-samples.npz"
            ),
            "clip_results": clips,
        }
    return result


def summarize(pin: Path, replay: Path, output: Path) -> None:
    plan = read_json(PROTOCOL)
    input_receipt = read_json(pin)
    run = read_json(replay / "phase1-replay.json")
    if run["identity"]["input_receipt_sha256"] != dual_sha256(pin):
        raise ValueError("Replay receipt does not describe the supplied inputs")
    expected = sorted(input_receipt["clips"])
    if sorted(run["clip_reports_sha256"]) != expected or len(expected) != 69:
        raise ValueError("The solver table requires all 69 completed clips")
    reports = {
        name: read_json(replay / name / "report.json", run["clip_reports_sha256"][name])
        for name in expected
    }
    solver_labels = [*plan["solver"], "whole_budget_s2", "whole_budget_s3"]
    solver = {}
    changes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    ledger = []
    for label in solver_labels:
        local = {name: report["cases"][label] for name, report in reports.items()}
        cases = list(local.values())
        solver[label] = {
            **rollup(cases),
            "boundary_and_missing_distributions": pooled_samples(
                replay, expected, label, "boundary-samples.npz"
            ),
            "boundary_validity_counts": {
                cohort: {
                    key: counts(case["boundaries"][cohort][key] for case in cases)
                    for key in ("condition", "baseline")
                }
                for cohort in ("window", "support_segment", "interior")
            },
            "clip_016_player_3": intervals_by_player(local["clip_016"]["diagnostics"])[
                3
            ],
        }
        if label.startswith("whole_budget_"):
            solver[label]["budget_match"] = {
                **counts(
                    {
                        key: value
                        for key, value in case["budget_match"].items()
                        if isinstance(value, int)
                    }
                    for case in cases
                ),
                "max_nfev_distribution": distribution(
                    np.array([case["config"]["max_nfev"] for case in cases])
                ),
            }
        for name, case in local.items():
            ledger.append(solver_table_row(name, label, case))
            changes.extend(
                {"condition": label, "clip": name, **row} for row in case["changes"]
            )
            failures.extend(
                {"condition": label, "clip": name, "player": player, **row}
                for player, intervals in intervals_by_player(
                    case["diagnostics"]
                ).items()
                for row in intervals
                if row["status"] != "ok"
            )

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "solver.json", solver)
    write_csv(output / "solver-clips.csv", ledger)
    write_csv(output / "coverage-changes.csv", changes)
    write_json(output / "failed-support-intervals.json", failures)
    orientations = [name if name != "B0" else "S0" for name in plan["orientation"]]
    validation = validation_table(
        replay, reports, plan["validation"], orientations + solver_labels[1:]
    )
    write_json(output / "validation-non-heading.json", validation)
    write_json(
        output / "diagnostic-windows.json",
        {
            window["id"]: {
                label: {
                    "window": next(
                        w for w in case["motion_windows"] if w["id"] == window["id"]
                    ),
                    "acute_rows": [
                        r
                        for r in case["abrupt_rows"]
                        if r["player"] == window["player"]
                        and window["start"] <= r["frame"] < window["stop"]
                    ],
                }
                for label, case in reports[window["clip"]]["cases"].items()
            }
            for window in plan["windows"]
        },
    )
    write_json(
        output / "phase1-receipt.json",
        {
            "input_receipt_sha256": dual_sha256(pin),
            "replay_receipt_sha256": dual_sha256(replay / "phase1-replay.json"),
            "code_commit": run["code_commit"],
            "summarizer_sha256": dual_sha256(Path(__file__)),
            "files_sha256": {
                file.name: dual_sha256(file) for file in sorted(output.iterdir())
            },
        },
    )
    print(
        f"Wrote {len(ledger)} solver clip rows, {len(changes)} change intervals, and {len(plan['validation'])} validation clips",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("input-receipt", "replay", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    options = parser.parse_args()
    summarize(options.input_receipt, options.replay, options.output)
