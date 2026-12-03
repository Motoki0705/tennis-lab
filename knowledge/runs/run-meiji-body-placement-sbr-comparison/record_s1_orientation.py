"""Retain the 65-clip solver selection, S1 comparisons and preview evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fixed_inputs import PROTOCOL, read_json, write_json
from replay_s1_orientation import selection_clips, verify_control
from summarize import rollup, solver_table_row, validation_table

from src.utils.checksum import dual_sha256


def solver_selection(plan: dict[str, Any], names: list[str]) -> dict[str, Any]:
    config = plan["solver_selection"]
    fields = (
        "times",
        "mesh_all_players_valid_times",
        "root_all_players_valid_times",
        "root_newly_missing_player_frames",
        "heading_newly_missing_player_frames",
        "mesh_newly_missing_player_frames",
        "new_speed_player_frames",
        "residual_values",
        "converged_intervals",
        "intervals",
    )
    totals = {}
    cohort = set(names)
    for condition in config["conditions"]:
        with (PROTOCOL.parent / "phase1" / f"solver-clips-{condition}.csv").open(
            newline="", encoding="utf-8"
        ) as file:
            rows = [row for row in csv.DictReader(file) if row["clip"] in cohort]
        if len(rows) != len(cohort) or {row["clip"] for row in rows} != cohort:
            raise ValueError(f"Missing data in the 65-clip selection for {condition}")
        values: dict[str, Any] = {
            field: sum(int(row[field]) for row in rows) for field in fields
        }
        values["eligible"] = (
            all(
                values[f"{stage}_newly_missing_player_frames"]
                <= config[
                    "max_newly_missing_player_frames_for_each_of_root_heading_mesh"
                ]
                for stage in ("root", "heading", "mesh")
            )
            and values["new_speed_player_frames"]
            <= config["max_new_speed_rejected_player_frames"]
        )
        totals[condition] = values
    rank = {
        label: (
            -row["mesh_all_players_valid_times"],
            -row["root_all_players_valid_times"],
            row["residual_values"],
        )
        for label, row in totals.items()
        if row["eligible"]
    }
    if (
        config["rank"]
        != [
            "max_all_players_mesh_valid_times",
            "max_all_players_root_valid_times",
            "min_residual_values",
        ]
        or not rank
    ):
        raise ValueError("Unknown or empty frozen solver ranking")
    return {
        "clip_count": len(names),
        "clips": sorted(names),
        "excluded_fixed_test": plan["test"],
        "conditions": totals,
        "first_rank": [
            label for label, score in rank.items() if score == min(rank.values())
        ],
    }


def minimum_coverage_delta(
    candidate: dict[str, Any], baseline: dict[str, Any]
) -> float:
    steps: list[float] = []
    for stage, current in candidate.items():
        reference = baseline[stage]
        for metric, denominator in (
            ("valid_player_frames", "all_player_frames"),
            ("all_players_valid_times", "all_times"),
        ):
            if (
                reference[denominator] != current[denominator]
                or current[denominator] <= 0
            ):
                raise ValueError("Coverage denominator changed")
            steps.append(
                100.0 * (current[metric] - reference[metric]) / current[denominator]
            )
    return min(steps)


def non_heading_gates(
    validation: dict[str, Any], plan: dict[str, Any]
) -> dict[str, Any]:
    baseline = validation["B0"]
    limits = plan["noninferiority"]
    report = {}
    for condition, stats in validation.items():
        coverage_delta = minimum_coverage_delta(stats["coverage"], baseline["coverage"])
        clips = stats["clip_results"]
        per_clip = min(
            minimum_coverage_delta(
                row["coverage"]["validity"],
                baseline["clip_results"][name]["coverage"]["validity"],
            )
            for name, row in clips.items()
        )
        projections = [
            row["reprojection_summary"]["joint_excluded"][
                "max_paired_camera_p95_increase_px"
            ]
            for row in clips.values()
        ]
        max_reprojection = max(
            (value for value in projections if value is not None), default=None
        )
        motion: dict[str, list[float]] = {
            "turn_chest": [],
            "swing_chest": [],
            "swing_wrist": [],
        }
        lost = 0
        for name, row in clips.items():
            for actual, before in zip(
                row["motion_windows"],
                baseline["clip_results"][name]["motion_windows"],
                strict=True,
            ):
                if any(
                    actual[key] != before[key]
                    for key in ("id", "player", "start", "stop")
                ):
                    raise ValueError("Validation motion windows changed by condition")
                turn = before["id"].startswith("turn_")
                measures = [
                    ("turn_chest" if turn else "swing_chest", "chest_sweep_deg")
                ]
                if not turn:
                    measures.append(("swing_wrist", "wrist_mps"))
                for target, metric in measures:
                    ref, original, new = (
                        before[f"measured_{metric}"],
                        before[f"mesh_{metric}"],
                        actual[f"mesh_{metric}"],
                    )
                    if ref is None or original is None:
                        continue
                    if ref != actual[f"measured_{metric}"]:
                        raise ValueError(
                            "Validation motion reference changed by condition"
                        )
                    if new is None:
                        lost += 1
                    else:
                        motion[target].append(abs(new - ref) - abs(original - ref))
        maximum = {name: max(values, default=None) for name, values in motion.items()}
        motion_thresholds = {
            "turn_chest": limits["turn_sweep_error_deg_increase"],
            "swing_chest": limits["swing_chest_sweep_error_deg_increase"],
            "swing_wrist": limits["swing_wrist_error_mps_increase"],
        }
        acute = stats["abrupt_categories"]["unsupported"]
        report[condition] = {
            "minimum_coverage_delta_percentage_points": coverage_delta,
            "minimum_single_clip_coverage_delta_percentage_points": per_clip,
            "maximum_paired_reprojection_increase_px": max_reprojection,
            "maximum_motion_error_increase": maximum,
            "lost_motion_measurements": lost,
            "coverage_and_speed_pass": coverage_delta
            >= -limits["coverage_percentage_points"]
            and per_clip >= -limits["per_clip_coverage_percentage_points"]
            and stats["new_speed_player_frames"]
            <= limits["new_speed_rejected_player_frames"],
            "reprojection_pass": max_reprojection is not None
            and max_reprojection <= limits["held_out_joint_p95_px_increase"],
            "motion_pass": not lost
            and all(
                maximum[key] is not None and maximum[key] <= limit
                for key, limit in motion_thresholds.items()
            ),
            "unsupported_acute_pass": acute["baseline_common"] - acute["common"] >= 1
            and acute["all"] <= baseline["abrupt_categories"]["unsupported"]["all"],
        }
    return report


def find_failures(
    reports: dict[str, Any], conditions: list[str]
) -> list[dict[str, Any]]:
    return [
        {"clip": name, "condition": case, "player": int(player), **interval}
        for name, report in reports.items()
        for case in conditions
        for player, info in report["cases"][case]["diagnostics"]["players"].items()
        for interval in info["intervals"]
        if interval["status"] != "ok"
    ]


def revision_bytes(commit: str, path: Path) -> bytes:
    relative = path.resolve().relative_to(Path.cwd().resolve())
    return subprocess.check_output(["git", "show", f"{commit}:{relative}"])


def load_reports(
    output: Path, plan: dict[str, Any], pinned: dict[str, Any], names: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = output / "s1-orientation"
    receipt = read_json(raw / "s1-orientation-replay.json")
    identity = receipt["identity"]
    phase1_path = PROTOCOL.parent / "phase1/phase1-replay.json"
    prior = read_json(phase1_path, identity["phase1_replay_receipt_sha256"])
    if (
        dual_sha256(output / "input-receipt.json") != identity["input_receipt_sha256"]
        or pinned != read_json(PROTOCOL.with_name("input-receipt.json"))
        or receipt["solver"] != plan["orientation_with_s1"]["solver"]
        or receipt["conditions"] != plan["orientation_with_s1"]["conditions"]
        or set(receipt["clip_reports_sha256"]) != set(names)
        or receipt["control_matches_phase1_s1"][
            "coverage_and_untimed_diagnostics_clips"
        ]
        != names
        or receipt["control_matches_phase1_s1"]["exact_validation_traces"]
        != sorted(plan["validation"])
    ):
        raise ValueError("The S1 replay receipt differs from the frozen comparison")
    commit = receipt["code_commit"]
    if (
        subprocess.check_output(
            ["git", "rev-parse", f"{commit}:src"], text=True
        ).strip()
        != identity["src_tree"]
    ):
        raise ValueError("The S1 execution source tree changed")
    for name, checksum in {
        **identity["scripts_sha256"],
        PROTOCOL.name: identity["protocol_sha256"],
    }.items():
        if (
            hashlib.sha256(revision_bytes(commit, PROTOCOL.with_name(name))).hexdigest()
            != checksum
        ):
            raise ValueError(f"Execution script checksum changed: {name}")
    replay_protocol = json.loads(revision_bytes(commit, PROTOCOL))
    if any(plan.get(key) != value for key, value in replay_protocol.items()):
        raise ValueError("A frozen S1 replay setting changed")
    reports = {}
    for name in names:
        report = read_json(
            raw / name / "report.json", receipt["clip_reports_sha256"][name]
        )
        saved = read_json(
            output / "replay" / name / "report.json", prior["clip_reports_sha256"][name]
        )
        if (
            report["clip"] != name
            or report["identity"] != identity
            or report["scene_sha256"] != pinned["clips"][name]["scene"]["sha256"]
            or report["person_component_sha256"]
            != pinned["clips"][name]["person_component_sha256"]
            or set(report["cases"]) != set(receipt["conditions"])
        ):
            raise ValueError(f"Clip provenance changed in {name}")
        baseline = report["cases"]["B0"]
        verify_control(name, baseline, saved["cases"]["S1"])
        for label, case in report["cases"].items():
            if (
                case["config"] != {**baseline["config"], **plan["orientation"][label]}
                or case["input_arrays_sha256"] != baseline["input_arrays_sha256"]
                or case["solver_effort"]["work"]["intervals_missing"]
            ):
                raise ValueError(f"Condition or fixed inputs changed in {label} {name}")
            if name in plan["validation"]:
                relative = f"{label}/angular-samples.npz"
                if (
                    dual_sha256(raw / name / relative)
                    != report["files_sha256"][relative]
                ):
                    raise ValueError(f"Validation samples changed in {label} {name}")
        reports[name] = report
    return reports, receipt


def verified_videos(
    output: Path,
    windows: list[dict[str, Any]],
    pinned: dict[str, Any],
    renderer_commit: str,
) -> dict[str, Any]:
    videos = []
    for window in windows:
        folder = output / "preview-s1" / window["id"]
        (receipt,) = read_json(folder / "video-receipt.json")
        file = folder / receipt["file"]
        clip = pinned["clips"][window["clip"]]
        if (
            receipt["window"] != window
            or receipt["cases"] != ["B0", "R1"]
            or receipt["solver"] != "S1"
            or file.stat().st_size != receipt["bytes"]
            or dual_sha256(file) != receipt["sha256"]
            or receipt["first_frame"] > window["start"]
            or receipt["last_frame"] < window["stop"] - 1
            or receipt["frames"] != receipt["last_frame"] - receipt["first_frame"] + 1
            or receipt["fps"] != clip["fps"] / 2
            or {v["camera_id"]: v["sha256"] for v in clip["cameras"]}
            != {cam: meta["sha256"] for cam, meta in receipt["source_media"].items()}
        ):
            raise ValueError(f"Unexpected source or output timeline for {file}")
        videos.append(
            {**receipt, "relative_to_run_output": str(file.relative_to(output))}
        )
    return {
        "renderer_commit": renderer_commit,
        "renderer_sha256": hashlib.sha256(
            revision_bytes(renderer_commit, PROTOCOL.with_name("render_comparison.py"))
        ).hexdigest(),
        "videos": videos,
    }


def write_bundle(output: Path, destination: Path, renderer_commit: str) -> None:
    plan = read_json(PROTOCOL)
    pinned = read_json(output / "input-receipt.json")
    names = selection_clips(plan, pinned)
    reports, receipt = load_reports(output, plan, pinned, names)
    cases = receipt["conditions"]
    replay = output / "s1-orientation"
    windows = [
        entry for entry in plan["windows"] if not entry["id"].startswith("missingness_")
    ]
    validation = validation_table(replay, reports, plan["validation"], cases)
    window_data = {
        window["id"]: {
            label: next(
                row
                for row in reports[window["clip"]]["cases"][label]["motion_windows"]
                if row["id"] == window["id"]
            )
            for label in cases
        }
        for window in windows
    }
    swing_geometry = {}
    phase1 = read_json(
        PROTOCOL.parent / "phase1/phase1-replay.json",
        receipt["identity"]["phase1_replay_receipt_sha256"],
    )
    for window in windows:
        if not window["id"].startswith("swing_"):
            continue
        clip, filename = window["clip"], f"{window['id']}.npz"
        old = read_json(
            output / "replay" / clip / "report.json",
            phase1["clip_reports_sha256"][clip],
        )
        comparison = {}
        for label in cases:
            prior_label = "S0" if label == "B0" else label
            before = dual_sha256(output / "replay" / clip / prior_label / filename)
            after = dual_sha256(replay / clip / label / filename)
            if (
                before != old["files_sha256"][f"{prior_label}/{filename}"]
                or after != reports[clip]["files_sha256"][f"{label}/{filename}"]
            ):
                raise ValueError(f"Swing geometry changed in {clip} {label}")
            comparison[label] = {"phase1_sha256": before, "s1_sha256": after}
        swing_geometry[window["id"]] = comparison
    configs = {}
    table = []
    for label in cases:
        for name, report in reports.items():
            row = solver_table_row(name, label, report["cases"][label])
            config = row.pop("effective_config")
            checksum = hashlib.sha256(config.encode()).hexdigest()
            configs[checksum] = json.loads(config)
            table.append({**row, "resolved_config_sha256": checksum})
    with (destination / "clip-metrics.csv").open(
        "x", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(dict.fromkeys(key for row in table for key in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(table)

    summary = {
        "cohort": {
            label: rollup([row["cases"][label] for row in reports.values()])
            for label in cases
        },
        "resolved_configs": configs,
        "before_heading_validation_gates": non_heading_gates(validation, plan),
        "diagnostic_windows": window_data,
        "swing_geometry_for_phase1_centered_windows": swing_geometry,
        "failed_intervals": find_failures(reports, cases),
    }
    write_json(destination / "results.json", summary)
    for result in validation.values():
        for row in result["clip_results"].values():
            for duplicate in (
                "config",
                "coverage",
                "solver_effort",
                "angles",
                "excluded_reprojection",
            ):
                del row[duplicate]
    with (destination / "validation.json").open("x", encoding="utf-8") as file:
        json.dump(
            validation, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        file.write("\n")
    write_json(destination / "solver-selection.json", solver_selection(plan, names))
    write_json(
        destination / "videos.json",
        verified_videos(output, windows, pinned, renderer_commit),
    )
    shutil.copyfile(replay / "s1-orientation-replay.json", destination / "replay.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output", type=Path, required=True, help="Root of the placement run outputs"
    )
    cli.add_argument("--destination", type=Path, required=True)
    cli.add_argument("--renderer-commit", required=True)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    with TemporaryDirectory(prefix="placement-s1-results-") as temp:
        staged = Path(temp)
        write_bundle(args.output, staged, args.renderer_commit)
        if args.verify:
            retained = {
                file.name: dual_sha256(file)
                for file in args.destination.iterdir()
                if file.is_file()
            }
            if retained != {file.name: dual_sha256(file) for file in staged.iterdir()}:
                raise ValueError(
                    "The retained S1 comparison differs from the audited artifacts"
                )
        else:
            shutil.copytree(staged, args.destination)
    print(
        "Verified the S1 comparisons on 65 clips, four validation clips and six videos",
        flush=True,
    )
