"""Verify completed CPU replay receipts and retain the pre-heading evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from fixed_inputs import PROTOCOL, read_json, write_json
from measure import intervals_by_player, motion_window

from src.tennis_scene.evaluation.body_placement.heading import torso_direction
from src.tennis_scene.evaluation.body_placement.replay import geometry_asset_paths
from src.utils.checksum import dual_sha256

CONTROLS = {"whole_budget_s2": "S2", "whole_budget_s3": "S3"}


def reports_and_audit(
    output: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    phase = output / "phase1"
    bundle = Path(__file__).resolve().parent
    summary = read_json(phase / "phase1-receipt.json")
    for name, digest in summary["files_sha256"].items():
        if dual_sha256(phase / name) != digest:
            raise ValueError(f"Aggregate file checksum mismatch: {name}")
    replay = read_json(
        output / "replay/phase1-replay.json", summary["replay_receipt_sha256"]
    )
    identity = replay["identity"]
    pinned = read_json(output / "input-receipt.json", summary["input_receipt_sha256"])
    expected_clips = {f"clip_{i:03d}" for i in range(69)}
    if (
        pinned != read_json(bundle / "input-receipt.json")
        or expected_clips != set(pinned["clips"])
        or expected_clips != set(replay["clip_reports_sha256"])
    ):
        raise ValueError("This run must use the frozen 69-clip input receipt")

    commit = replay["code_commit"]
    if (
        commit != summary["code_commit"]
        or subprocess.check_output(
            ["git", "rev-parse", f"{commit}:src"], text=True
        ).strip()
        != identity["src_tree"]
    ):
        raise ValueError("The replay did not report its execution tree consistently")
    committed = {
        **identity["replay_script_sha256"],
        PROTOCOL.name: identity["protocol_sha256"],
        "summarize.py": summary["summarizer_sha256"],
    }
    plan = read_json(PROTOCOL)
    for name, digest in committed.items():
        relative = (bundle / name).relative_to(Path.cwd().resolve())
        executed = subprocess.check_output(["git", "show", f"{commit}:{relative}"])
        if hashlib.sha256(executed).hexdigest() != digest:
            raise ValueError(
                f"The phase 1 execution source does not match its receipt: {name}"
            )
        if name == PROTOCOL.name:
            frozen = json.loads(executed)
            if any(plan.get(key) != value for key, value in frozen.items()):
                raise ValueError(
                    "The current protocol changed a frozen phase 1 setting"
                )
    orientations = set(plan["orientation"]) - {"B0"}
    needs_orientation = (
        set(plan["validation"]) | {window["clip"] for window in plan["windows"]}
    ) - {"clip_016"}
    solver_labels = set(plan["solver"]) | CONTROLS.keys()
    counts: Counter[str] = Counter()
    parity: Counter[str] = Counter()
    budget_check: Counter[str] = Counter()
    solver_rotation: dict[str, Counter[str]] = {
        label: Counter(initial_near_pi=0, final_near_pi=0)
        for label in sorted(solver_labels)
    }
    orientation_failures: list[dict[str, Any]] = []
    scene_reports = {}
    for clip, checksum in replay["clip_reports_sha256"].items():
        report = read_json(output / "replay" / clip / "report.json", checksum)
        record = pinned["clips"][clip]
        if (
            report["scene_sha256"] != record["scene"]["sha256"]
            or report["person_component_sha256"] != record["person_component_sha256"]
            or report["identity"] != identity
        ):
            raise ValueError(f"Unexpected replay or person inputs: {clip}")
        cases = report["cases"]
        expected = solver_labels | (
            orientations if clip in needs_orientation else set()
        )
        if set(cases) != expected:
            raise ValueError(f"Unplanned condition or missing replay: {clip}")
        base = cases["S0"]
        parity.update(
            {
                k: v
                for k, v in base["saved_v5_parity"].items()
                if k.endswith("_differences")
            }
        )
        for name, row in cases.items():
            counts[name] += 1
            if (
                row["input_arrays_sha256"] != base["input_arrays_sha256"]
                or row["solver_effort"]["work"]["intervals_missing"]
            ):
                raise ValueError(
                    f"Input signature or work telemetry mismatch: {clip} {name}"
                )
            if row["config"]["temporal_weight"] != plan["metrics"]["position_weight"]:
                raise ValueError(f"The position coefficient changed in {clip} {name}")
            if name in plan["solver"]:
                fixed = {**base["config"], **plan["solver"][name]}
                if row["config"] != fixed:
                    raise ValueError(
                        f"The solver comparison changed another setting: {clip} {name}"
                    )
            if name in orientations:
                fixed = {**base["config"], **plan["orientation"][name]}
                if row["config"] != fixed:
                    raise ValueError(
                        f"The orientation comparison changed another setting: {clip} {name}"
                    )
                for player, rows in intervals_by_player(row["diagnostics"]).items():
                    orientation_failures.extend(
                        {
                            "cohort": "validation"
                            if clip in plan["validation"]
                            else "diagnostic",
                            "clip": clip,
                            "condition": name,
                            "player": player,
                            **interval,
                        }
                        for interval in rows
                        if interval["status"] != "ok"
                    )
            if name in CONTROLS:
                match = row["budget_match"]
                fixed = {**base["config"], "max_nfev": row["config"]["max_nfev"]}
                if row["config"] != fixed:
                    raise ValueError(
                        f"The budget control changed another setting: {clip} {name}"
                    )
                used = row["solver_effort"]["work"]["totals"].get("residual_values", 0)
                target = cases[CONTROLS[name]]["solver_effort"]["work"]["totals"].get(
                    "residual_values", 0
                )
                if (
                    used != match["residual_used"]
                    or not used
                    <= match["residual_upper_bound"]
                    <= match["residual_limit"]
                    == target
                ):
                    raise ValueError(
                        f"Whole solve exceeded the measured budget: {clip} {name}"
                    )
                budget_check[name] += 1
            if name in solver_labels:
                for rows in intervals_by_player(row["diagnostics"]).values():
                    for interval in rows:
                        solver = interval["solver"]
                        for key, rotation in (
                            ("initial_near_pi", solver["initial_rotation"]),
                            ("final_near_pi", solver["attempts"][-1]["final_rotation"]),
                        ):
                            if (
                                rotation is not None
                                and rotation["near_pi_steps"] is not None
                            ):
                                solver_rotation[name][key] += rotation["near_pi_steps"]
                            else:
                                solver_rotation[name][
                                    f"{key}_unavailable_intervals"
                                ] += 1
        scene_reports[clip] = report

    previews = read_json(output / "preview/video-receipt.json")
    if [row["window"] for row in previews] != plan["windows"]:
        raise ValueError("The video receipt does not cover the fixed windows")
    for preview in previews:
        media = output / "preview" / preview["file"]
        scene = pinned["clips"][preview["window"]["clip"]]
        camera_hashes = {v["camera_id"]: v["sha256"] for v in scene["cameras"]}
        if (
            dual_sha256(media) != preview["sha256"]
            or media.stat().st_size != preview["bytes"]
            or preview["frames"] != preview["last_frame"] - preview["first_frame"] + 1
            or preview["fps"] != scene["fps"] / 2
            or camera_hashes
            != {k: v["sha256"] for k, v in preview["source_media"].items()}
        ):
            raise ValueError(f"Video receipt mismatch: {media}")

    audit = {
        "code_commit": commit,
        "clips": len(scene_reports),
        "conditions_by_clip_count": dict(sorted(counts.items())),
        "s0_saved_placement_mask_and_reason_differences": dict(parity),
        "controls_within_measured_clip_budget": dict(sorted(budget_check.items())),
        "videos_verified": len(previews),
        "peak_worker_rss_kib": max(
            report["peak_rss_kib_worker_high_water"]
            for report in scene_reports.values()
        ),
        "solver_rotation_steps_within_one_degree_of_pi": {
            key: dict(value) for key, value in solver_rotation.items()
        },
        "orientation_failed_intervals": orientation_failures,
        "stage_replay_receipt_sha256": summary["replay_receipt_sha256"],
    }
    return scene_reports, pinned, audit


def centered_swing(
    output: Path, reports: dict[str, Any], pinned: dict[str, Any], models: Path
) -> dict[str, Any]:
    asset = "smpl_smpl_coco17_regressor"
    path = geometry_asset_paths(models)[asset]
    digest = dual_sha256(path)
    if digest != pinned["body_assets_sha256"][asset]:
        raise ValueError("The swing check needs the pinned COCO17 regressor")
    regressor = (
        torch.load(path, map_location="cpu", weights_only=True)
        .numpy()
        .astype(np.float64)
    )
    results = {}
    for original in read_json(PROTOCOL)["windows"]:
        ident = original["id"]
        if not ident.startswith("swing_"):
            continue
        center = original["start"]
        clip = original["clip"]
        result = {}
        for case in ("S0", "R1", "R2"):
            report = reports[clip]
            media = Path(case) / f"{ident}.npz"
            path = output / "replay" / clip / media
            if dual_sha256(path) != report["files_sha256"][str(media)]:
                raise ValueError(f"The rendered geometry changed: {path}")
            with np.load(path, allow_pickle=False) as data:
                measured = data["measured"]
                measured_valid = data["measured_valid"]
                mesh = data["vertices_court_m"].astype(np.float64)
                mesh_valid = data["mesh_valid"]
                frame = data["frame"]
                frame_zero = int(frame[0])
                start = center - frame_zero
                if not mesh_valid[start - 3 : start + 7].all():
                    raise ValueError(
                        "The two swing windows must have complete mesh support"
                    )
                estimated = np.einsum("jv,tvc->tjc", regressor, mesh)
                estimated_valid = np.broadcast_to(
                    mesh_valid[:, None], estimated.shape[:2]
                )
                trace = {
                    "frame": frame,
                    "player_ids": np.array([original["player"]]),
                    "measured_joints_court_m": np.where(
                        measured_valid[..., None], measured, np.nan
                    )[None],
                    "fitted_joints_court_m": estimated[None],
                    "observed_chest_xy": torso_direction(
                        measured, measured_valid
                    ).chest_xy[None],
                    "fitted_mesh_chest_xy": torso_direction(
                        estimated, estimated_valid
                    ).chest_xy[None],
                    "final_step_rad": np.deg2rad(data["final_step_deg"])[None],
                    "root_valid": data["root_valid"][None],
                    "heading_valid": mesh_valid[None],
                    "mesh_valid": mesh_valid[None],
                }
            metrics = (
                "measured_chest_sweep_deg",
                "mesh_chest_sweep_deg",
                "measured_wrist_mps",
                "mesh_wrist_mps",
            )
            saved = next(
                row
                for row in report["cases"][case]["motion_windows"]
                if row["id"] == ident
            )
            check = motion_window(
                trace, report["fps"], {**original, "start": start, "stop": start + 7}
            )
            differences = {key: abs(check[key] - saved[key]) for key in metrics}
            if any(value > 0.001 for value in differences.values()):
                raise ValueError(
                    f"Archived mesh joint regression disagrees with the replay in {case} {ident}"
                )
            anchored = motion_window(
                trace,
                report["fps"],
                {**original, "start": start - 3, "stop": start + 4},
            )
            result[case] = {
                **{key: anchored[key] for key in metrics},
                "hand": "right" if anchored["hand"] == 1 else "left",
                "reproduced_original_window_metric_deltas": differences,
            }
        results[ident] = {
            "clip": clip,
            "player": original["player"],
            "center_frame": center,
            "start": center - 3,
            "stop": center + 4,
            "conditions": result,
        }
    return {"scope": "diagnostic_only", "regressor_sha256": digest, "windows": results}


def write_bundle(output: Path, staged: Path, models: Path) -> None:
    reports, pinned, audit = reports_and_audit(output)
    plan = read_json(PROTOCOL)
    phase = output / "phase1"
    for name in (
        "diagnostic-windows.json",
        "failed-support-intervals.json",
        "phase1-receipt.json",
        "solver.json",
    ):
        shutil.copyfile(phase / name, staged / name)
    (staged / "coverage-changes.csv").write_text(
        (phase / "coverage-changes.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
        newline="\n",
    )
    shutil.copyfile(output / "replay/phase1-replay.json", staged / "phase1-replay.json")
    shutil.copyfile(
        output / "preview/video-receipt.json", staged / "video-receipt.json"
    )
    with (phase / "solver-clips.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    solver_labels = (*plan["solver"], *CONTROLS)
    for case in solver_labels:
        matched = [row for row in rows if row["condition"] == case]
        if len(matched) != 69 or {row["clip"] for row in matched} != set(reports):
            raise ValueError(f"Missing solver table rows for {case}")
        with (staged / f"solver-clips-{case}.csv").open(
            "x", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=list(matched[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(matched)
    validation = staged / "validation"
    validation.mkdir()
    summary = read_json(phase / "validation-non-heading.json")
    if set(summary) != set(plan["orientation"]) | (set(solver_labels) - {"S0"}):
        raise ValueError("Incomplete validation comparison")
    for case, row in summary.items():
        if set(row["clip_results"]) != set(plan["validation"]):
            raise ValueError(f"Unexpected validation cohort for {case}")
        with (validation / f"{case}.json").open("x", encoding="utf-8") as file:
            json.dump(
                row, file, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            file.write("\n")
    write_json(staged / "audit.json", audit)
    write_json(
        staged / "centered-swing-diagnostics.json",
        centered_swing(output, reports, pinned, models),
    )


def record(output: Path, destination: Path, models: Path, *, verify: bool) -> None:
    with TemporaryDirectory(prefix="placement-phase1-") as temporary:
        staged = Path(temporary)
        write_bundle(output, staged, models)
        if verify:
            generated = {
                path.relative_to(staged): dual_sha256(path)
                for path in staged.rglob("*")
                if path.is_file()
            }
            kept = {
                path.relative_to(destination): dual_sha256(path)
                for path in destination.rglob("*")
                if path.is_file()
            }
            if generated != kept:
                affected = sorted(
                    str(key)
                    for key in generated.keys() | kept.keys()
                    if generated.get(key) != kept.get(key)
                )
                raise ValueError(f"Recorded phase 1 evidence differs: {affected}")
        else:
            shutil.copytree(staged, destination)
    print(
        "Verified 69 clip receipts, 138 budget comparisons and 7 four-camera videos",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("output", "destination", "body-models"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    record(args.output, args.destination, args.body_models, verify=args.verify)
