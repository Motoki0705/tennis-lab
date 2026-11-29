"""Check the completed 69-clip replay and aggregate its saved stage traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from src.tennis_scene.evaluation.body_placement.metrics import distribution, run_lengths
from src.tennis_scene.evaluation.body_placement.replay import open_placement_clip
from study import dump, read_json


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_counts(review: Path) -> dict[str, Any]:
    windows = read_json(review / "review_windows.json")
    csv_path = review / "orientation_candidates.csv"
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    threshold = windows["thresholds"]["acute_step_deg"]
    by_stage = Counter(row["stage"] for row in rows)
    if by_stage != windows["candidate_rows_by_stage"]:
        raise ValueError("Candidate CSV and review window counts disagree")
    acute = {
        key: Counter(
            row["stage"] for row in rows if row[key] and float(row[key]) >= threshold
        )
        for key in ("source_deg", "fit_deg", "final_deg", "export_deg")
    }
    if sum(acute["fit_deg"].values()) != windows["candidate_rows_with_acute_fit"]:
        raise ValueError("Candidate CSV and acute fit count disagree")
    return {
        "candidate_csv_sha256": sha256(csv_path),
        "candidate_csv_bytes": csv_path.stat().st_size,
        "candidate_rows": len(rows),
        "acute_step_deg": threshold,
        "acute_rows_by_stage": {key: dict(count) for key, count in acute.items()},
    }


def audit(args: argparse.Namespace) -> None:
    pinned = read_json(args.manifest, args.manifest_sha256)
    summary = read_json(args.traces / "summary.json")
    clips = pinned["clips"]
    if (
        len(clips) != 69
        or len(summary["clips"]) != len(clips)
        or set(summary["clips"]) != set(clips)
        or summary["pin_manifest_sha256"] != args.manifest_sha256
        or summary["benchmark_manifest_sha256"] != pinned["benchmark_manifest_sha256"]
        or summary["code_commit"] != pinned["pin_code_commit"]
        or summary["overrides"]
    ):
        raise ValueError(
            "Expected the complete unmodified S0 replay of the pinned input"
        )

    positions: list[np.ndarray] = []
    runs: dict[str, list[np.ndarray]] = defaultdict(list)
    masks = {"root": "root_valid", "heading": "heading_valid", "mesh": "mesh_valid"}
    parity: Counter[str] = Counter()
    mesh_changes: list[dict[str, Any]] = []
    coverage: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    effort: Counter[str] = Counter()
    camera_support: dict[str, Counter[str]] = defaultdict(Counter)
    traces: dict[str, Any] = {}
    export: Counter[str] = Counter()
    cpu_fit_delta_rad = 0.0
    largest_root_delta: dict[str, Any] = {"difference_m": -1.0}
    for clip, spec in clips.items():
        folder = args.traces / Path(clip).name
        trace_path, metrics_path = folder / "stages.npz", folder / "metrics.json"
        metrics = read_json(metrics_path)
        traces[clip] = {
            "trace_sha256": sha256(trace_path),
            "metrics_sha256": sha256(metrics_path),
        }
        with np.load(trace_path, allow_pickle=False) as stage:
            if (
                str(stage["clip_id"]) != clip
                or str(stage["scene_index_sha256"]) != spec["scene"]["sha256"]
                or str(stage["benchmark_manifest_sha256"])
                != summary["benchmark_manifest_sha256"]
                or str(stage["replay_code_commit"]) != summary["code_commit"]
                or not np.array_equal(stage["frame"], np.arange(spec["frames"]))
                or metrics["clip_id"] != clip
                or metrics["frames"] != spec["frames"]
            ):
                raise ValueError(f"Trace or metrics identity mismatch in {clip}")

            ids = stage["player_ids"]
            common = stage["root_valid"] & stage["saved_root_valid"]
            distance = np.linalg.norm(
                stage["root_position_court_m"][common].astype(np.float64)
                - stage["saved_root_position_court_m"][common],
                axis=-1,
            )
            positions.append(distance)
            clip_parity = {
                **{
                    f"{key}_valid_differences": int(
                        np.count_nonzero(stage[mask] != stage[f"saved_{mask}"])
                    )
                    for key, mask in masks.items()
                },
                "root_reason_differences": int(
                    np.count_nonzero(stage["root_reason"] != stage["saved_root_reason"])
                ),
                "position_exact_rows": int(np.count_nonzero(distance == 0)),
                "common_valid_positions": int(distance.size),
            }
            if any(metrics["S0_parity"][k] != v for k, v in clip_parity.items()):
                raise ValueError(f"Trace and replay parity metrics disagree in {clip}")
            parity.update(clip_parity)
            export_delta = stage["export_contract_delta_rad"]
            export["rotation_different_rows"] += int(
                np.count_nonzero(np.isfinite(export_delta) & (export_delta != 0))
            )
            index = int(distance.argmax())
            if distance[index] > largest_root_delta["difference_m"]:
                player, frame = np.argwhere(common)[index]
                largest_root_delta = {
                    "clip_id": clip,
                    "player_id": int(ids[player]),
                    "frame": int(frame),
                    "difference_m": float(distance[index]),
                }

            for key, condition in (("saved", "saved_"), ("replay", "")):
                for name, mask in masks.items():
                    valid = stage[f"{condition}{mask}"]
                    runs[f"{key}_{name}_player"].append(run_lengths(~valid))
                    runs[f"{key}_{name}_time"].append(run_lengths(~valid.all(axis=0)))

            difference = np.argwhere(stage["mesh_valid"] != stage["saved_mesh_valid"])
            if difference.size:
                source = open_placement_clip(
                    args.benchmark / spec["scene"]["path"],
                    scene_sha256=spec["scene"]["sha256"],
                )
                saved = source.read_saved_placement()
                gate = source.mesh_gate_px
                rerun_residual = stage["mesh_reprojection_px"]
                for player, frame in difference:
                    old_px = float(saved.mesh_reprojection_px[player, frame])
                    new_px = float(rerun_residual[player, frame])
                    mesh_changes.append(
                        {
                            "clip_id": clip,
                            "player_id": int(ids[player]),
                            "frame": int(frame),
                            "gate_px": gate,
                            "saved_torso_max_px": old_px,
                            "cpu_torso_max_px": new_px,
                            "saved_mesh_valid": bool(
                                stage["saved_mesh_valid"][player, frame]
                            ),
                            "cpu_mesh_valid": bool(stage["mesh_valid"][player, frame]),
                            "crosses_reprojection_gate": (old_px <= gate)
                            != (new_px <= gate),
                            "root_position_difference_m": float(
                                np.linalg.norm(
                                    stage["root_position_court_m"][
                                        player, frame
                                    ].astype(np.float64)
                                    - stage["saved_root_position_court_m"][
                                        player, frame
                                    ]
                                )
                            ),
                        }
                    )

        solver = metrics["solver_effort"]
        effort.update(
            {
                "intervals": solver["intervals"],
                "converged_intervals": solver["converged_intervals"],
                **{
                    f"{name}_{key}": value
                    for name, counts in solver["evaluations"].items()
                    for key, value in counts.items()
                },
            }
        )
        for player_id, intervals in metrics["intervals"].items():
            failures.extend(
                {"clip_id": clip, "player_id": int(player_id), **interval}
                for interval in intervals
                if interval["status"] != "ok"
            )
        export["position_different_clips"] += not metrics["export_parity"][
            "position_exact"
        ]
        export["mesh_mask_differences"] += metrics["export_parity"][
            "mesh_mask_differences"
        ]
        cpu_fit_delta_rad = max(
            cpu_fit_delta_rad, metrics["renderer_contract_delta_rad"]["max"]
        )
        coverage["new_12mps_rejected_times"] += metrics["replay_coverage"][
            "excessive_root_speed_times"
        ]
        coverage["new_12mps_rejected_player_frames"] += metrics["replay_coverage"][
            "excessive_root_speed_player_frames"
        ]
        for camera in metrics["excluded_camera_reprojection"]["per_camera"].values():
            for name, counts in camera.items():
                camera_support[name].update(
                    {
                        "eligible_points": counts["eligible_points"],
                        "behind_camera": counts["behind_camera"],
                        "residual_points": counts["residual_px"]["count"],
                    }
                )
        traces[clip]["total_cpu_s"] = metrics["total_cpu_s"]
        traces[clip]["replay_cpu_s"] = metrics["replay_cpu_s"]

    actual = np.concatenate(positions)
    if actual.size != summary["saved_coverage"]["root"]["valid_player_frames"]:
        raise ValueError("Common root count disagrees with the saved coverage")
    dump(
        args.output,
        {
            "schema_version": 1,
            "input_manifest_sha256": args.manifest_sha256,
            "replay_code_commit": summary["code_commit"],
            "clips": len(clips),
            "frames": summary["times"],
            "parity": dict(parity),
            "common_valid_root_position_delta_m": distribution(actual),
            "largest_root_position_delta": largest_root_delta,
            "mesh_changes": mesh_changes,
            "missing_run_lengths_frames": {
                k: distribution(np.concatenate(v)) for k, v in runs.items()
            },
            "only_new_12mps_rejections": dict(coverage),
            "solver_effort": dict(effort),
            "solver_failures": failures,
            "saved_export_parity": dict(export),
            "max_cpu_renderer_delta_rad": cpu_fit_delta_rad,
            "excluded_camera_support": {k: dict(v) for k, v in camera_support.items()},
            "split_cpu_s": {
                name: sum(traces[clip]["total_cpu_s"] for clip in pinned["split"][name])
                for name in ("validation", "test")
            },
            "trace_files": traces,
            "orientation_review": candidate_counts(args.review),
        },
    )
    print(
        f"Audited {len(clips)} clips, {actual.size} common root rows, {len(mesh_changes)} mesh differences"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("benchmark", "manifest", "traces", "review", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    audit(parser.parse_args())
