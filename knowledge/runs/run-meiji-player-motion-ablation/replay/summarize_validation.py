"""Paired validation reports and a schema-compatible preregistration draft."""

import argparse
import csv
import json
from itertools import chain
from pathlib import Path

import numpy as np

from compare_validation import CONFIGURATIONS, sha256
from src.tennis_scene.player_motion_refinement.validation import (
    SCHEMA,
    verify_validation_record,
)
from src.utils.io import write_json_atomic
from validation_metrics import error_deg


REPLICATES = 10_000
BOOTSTRAP_SEED = 2855
THRESHOLD_DRAFT = {
    "heading_median_increase_max_deg": 0.5,
    "heading_p95_increase_max_deg": 1.0,
    "fixed_reprojection_p95_increase_max_px": 1.0,
    "turn_abs_peak_lag_p95_increase_max_s": 0.0167,
    "turn_amplitude_ratio_p10_decrease_max": 0.10,
    "turn_lost_events_max": 0,
    "turn_new_direction_reversals_max": 0,
    "new_missing_fixed_points_max": 0,
    "prohibited_fill_episodes_max": 0,
    "synthetic_prohibited_fill_frames_max": 0,
    "gained_mesh_reprojection_worst_clip_p95_max_px": 40.0,
    "future_A1_max_s": 0.0,
    "future_A2_max_s": 0.067,
    "future_C1_max_s": 0.201,
    "future_C2_max_s": 0.251,
    "future_E6_max_s": 0.268,
    "C2_root_p95_reduction_relative_min": 0.10,
    "C2_boundary_velocity_jump_p95_increase_max_m_s": 0.10,
}


def read(path):
    return json.loads(path.read_text())


def follow(obj, *keys):
    for key in keys:
        if obj is None:
            return None
        obj = obj.get(key)
    return obj


def bounds(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def experiment(cur, baseline, draw, total=False):
    """Estimate a mean of clip statistics, or a sum of per-clip counts."""
    cur, baseline = np.array(cur, float), np.array(baseline, float)
    common = np.isfinite(cur) & np.isfinite(baseline)
    if not common.any():
        return None
    used = int(common.sum())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = draw if common.all() else rng.integers(0, used, (REPLICATES, used))
    val, base = cur[common], baseline[common]
    reducer = np.sum if total else np.mean
    delta = val - base
    point = reducer(val)
    difference = reducer(delta)
    return {
        "value": float(point),
        "ci95": bounds(reducer(val[sample], axis=1)),
        "paired_delta": float(difference),
        "paired_delta_ci95": bounds(reducer(delta[sample], axis=1)),
        "clips": used,
    }


def std_metrics():
    vals = {
        "heading_median_deg": ("reference_heading_deg", "median"),
        "heading_p95_deg": ("reference_heading_deg", "p95"),
        "heading_d0_p95_deg": ("d0_heading_deg_ear_or_eye", "p95"),
        "reprojection_median_px": ("reprojection", "common_points_px", "median"),
        "reprojection_p95_px": ("reprojection", "common_points_px", "p95"),
        "gained_reprojection_p95_px": ("gained_mesh_reprojection_px", "p95"),
        "turn_peak_abs_offset_median_s": (
            "turn_following_common",
            "absolute_peak_offset_s",
            "median",
        ),
        "turn_peak_abs_offset_p95_s": (
            "turn_following_common",
            "absolute_peak_offset_s",
            "p95",
        ),
        "turn_amplitude_ratio_median": (
            "turn_following_common",
            "amplitude_ratio",
            "median",
        ),
        "turn_amplitude_error_p95": (
            "turn_following_common",
            "abs_amplitude_ratio_error",
            "p95",
        ),
        "turn_speed_ratio_median": ("turn_following_common", "speed_ratio", "median"),
        "max_missing_s": ("mesh_availability", "longest_missing_seconds"),
        "missing_reprojection_points": ("reprojection", "missing_points"),
    }
    for group in ("still_or_slow", "turn"):
        for key, field in (
            ("acc", "angular_acceleration_abs_rad_s2"),
            ("jerk", "angular_jerk_abs_rad_s3"),
        ):
            for stat in ("median", "p95"):
                vals[f"{group}_{key}_{stat}"] = ("kinematics", group, field, stat)
    return vals


def turn_sample(row):
    return [e for e in row["natural"]["turns"] if e["available"]]


def quantile(vals, percentile):
    return float(np.percentile(vals, percentile)) if len(vals) else None


def cohort_summary(clip_rows, name, comparison, output):
    ids = [r["clip_id"] for r in clip_rows]
    draw = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(clip_rows), (REPLICATES, len(clip_rows))
    )
    current = [r["configurations"][name] for r in clip_rows]
    prev = [r["configurations"][comparison] for r in clip_rows]
    result = {"clips": ids, "compared_to": comparison}
    for key, path in std_metrics().items():
        left = [follow(r["natural"], *path) for r in current]
        right = [follow(r["natural"], *path) for r in prev]
        result[key] = experiment(
            left, right, draw, total=(key == "missing_reprojection_points")
        )
        if key == "gained_reprojection_p95_px":
            valid = [v for v in left if v is not None]
            result[key] = (
                {"value": float(np.mean(valid)), "clips": len(valid)} if valid else None
            )
    for group, contents in current[0]["targeted_artificial"].items():
        data = {}
        for key, val in contents.items():
            if not isinstance(val, dict):
                data[key] = (
                    sum(r["targeted_artificial"][group][key] for r in current)
                    if key.startswith("mesh_")
                    else max(r["targeted_artificial"][group][key] for r in current)
                )
                continue
            left = [r["targeted_artificial"][group][key]["p95"] for r in current]
            right = [follow(r["targeted_artificial"], group, key, "p95") for r in prev]
            data[key + "_p95"] = experiment(left, right, draw)
            if data[key + "_p95"] is None and any(v is not None for v in left):
                data[key + "_p95"] = {
                    "value": float(np.mean([v for v in left if v is not None]))
                }
        result.setdefault("targeted_artificial", {})[group] = data
    for kind in ("selected", "tracking_observed"):
        totals, valid, previous = [], [], []
        for a, b in zip(current, prev, strict=True):
            key = (
                "mesh_availability"
                if kind == "selected"
                else "mesh_availability_when_track_observed"
            )
            ca, cb = a["natural"][key], b["natural"][key]
            if ca["frames"] != cb["frames"]:
                raise ValueError("Mesh denominator changed")
            totals.append(ca["frames"])
            valid.append(ca["mesh_frames"])
            previous.append(cb["mesh_frames"])
        totals, valid, previous = np.array(totals), np.array(valid), np.array(previous)
        pct = 100 * valid[draw].sum(axis=1) / totals[draw].sum(axis=1)
        delta = 100 * (valid - previous)[draw].sum(axis=1) / totals[draw].sum(axis=1)
        result[f"mesh_{kind}_pct"] = {
            "value": float(100 * valid.sum() / totals.sum()),
            "ci95": bounds(pct),
            "paired_delta": float(100 * (valid - previous).sum() / totals.sum()),
            "paired_delta_ci95": bounds(delta),
            "mesh_frames": int(valid.sum()),
            "frames": int(totals.sum()),
        }
    result["gained_mesh_frames"] = experiment(
        [r["natural"]["mesh_availability"]["gained_mesh_frames"] for r in current],
        [r["natural"]["mesh_availability"]["gained_mesh_frames"] for r in prev],
        draw,
        total=True,
    )
    result["lost_mesh_frames"] = sum(
        r["natural"]["mesh_availability"]["lost_mesh_frames"] for r in current
    )
    result["longest_missing_s"] = max(
        r["natural"]["mesh_availability"]["longest_missing_seconds"] for r in current
    )
    result["missing_length_histogram"] = {}
    result["natural_prohibitions"] = {}
    result["synthetic_prohibited_restore_frames"] = {}
    for row in current:
        for field, values in (
            (
                "missing_length_histogram",
                row["natural"]["mesh_availability"]["missing_episodes"],
            ),
            ("natural_prohibitions", row["natural"]["gap_audit"]["counts"]),
            (
                "synthetic_prohibited_restore_frames",
                row["synthetic_prohibition_restored_frames"] or {},
            ),
        ):
            for key, value in values.items():
                result[field][key] = result[field].get(key, 0) + value
    result["future_max_s"] = {
        field: max(
            r["natural"]["additional_future_seconds"][field]["max"] for r in current
        )
        for field in ("root", "heading", "pose")
    }
    result["refinement_seconds"] = {
        "sum": sum(r["refinement_s"] for r in current),
        "median_per_clip": quantile([r["refinement_s"] for r in current], 50),
        "p95_per_clip": quantile([r["refinement_s"] for r in current], 95),
    }
    all_turns = list(chain.from_iterable(turn_sample(r) for r in current))
    result["pooled_turns"] = {
        "available": len(all_turns),
        "eligible": sum(len(r["natural"]["turns"]) for r in current),
        "peak_abs_p95_s": quantile([abs(e["peak_offset_s"]) for e in all_turns], 95),
        "peak_signed_p50_s": quantile([e["peak_offset_s"] for e in all_turns], 50),
        "amplitude_p10": quantile([e["amplitude_ratio"] for e in all_turns], 10),
        "amplitude_p50": quantile([e["amplitude_ratio"] for e in all_turns], 50),
    }
    residuals = []
    for clip in ids:
        with np.load(output / (Path(clip).name + ".npz"), allow_pickle=False) as f:
            mask = f["heading_common"]
            residuals.append(
                error_deg(f[f"heading_{name}"][mask], f["reference_rad"][mask])
            )
    err = np.concatenate(residuals)
    result["pooled_heading"] = {
        "frames": len(err),
        "p50_deg": quantile(err, 50),
        "p95_deg": quantile(err, 95),
        "at_least_135_frames": int((err >= 135).sum()),
        "between_40_and_135_frames": int(((err >= 40) & (err < 135)).sum()),
    }
    return result


def cli_parity(cli, grid):
    if set(cli["conditions"]) != set(CONFIGURATIONS):
        raise ValueError("Baseline did not execute the five requested conditions")
    fields = (
        "mesh_availability",
        "kinematics",
        "additional_future_seconds",
        "reprojection",
    )
    for name in CONFIGURATIONS:
        expected = cli["conditions"][name]["natural"]
        actual = grid["configurations"][name]["natural"]
        for field in fields:
            if expected[field] != actual[field]:
                raise ValueError(f"CLI parity failure: {cli['clip_id']} {name} {field}")
        art = cli["conditions"][name]["artificial"]
        if art["windows"] != grid["artificial_windows"]["cli"]:
            raise ValueError("Artificial windows differ between sweep and CLI")
        for group, targets in grid["configurations"][name][
            "targeted_artificial"
        ].items():
            expected_group = art["groups"][group]
            if expected_group["coverage"]["mesh_available"] != {
                "available": targets["mesh_filled"],
                "target_frames": targets["mesh_target"],
            }:
                raise ValueError("Artificial coverage differs between sweep and CLI")
            metric = (
                "heading_error_deg"
                if "heading_error_deg" in targets
                else "root_error_m"
            )
            cli_metric = metric.replace("heading_error_deg", "heading_error_rad")
            a, b = (
                targets[metric]["p95"],
                expected_group["distributions"][cli_metric]["p95"],
            )
            if a is None and b is None:
                continue
            if cli_metric.endswith("_rad"):
                b = np.rad2deg(b)
            if not np.isclose(a, b, rtol=0, atol=2e-6):
                raise ValueError(
                    f"Artificial error differs between sweep and CLI: {name} {group}"
                )


def artificial_table(reports):
    rows = []
    for name in CONFIGURATIONS:
        conditions = [r["conditions"][name]["artificial"] for r in reports]
        draw = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, len(conditions), (REPLICATES, len(conditions))
        )
        baseline = "E4" if name == "E5" else "E0"
        reference = [r["conditions"][baseline]["artificial"] for r in reports]
        for group in conditions[0]["groups"]:
            current = [r["groups"][group] for r in conditions]
            prev = [r["groups"][group] for r in reference]
            row = {"condition": name, "case": group, "paired_against": baseline}
            for field in ("root", "heading", "pose", "mesh"):
                counts = [r["coverage"][f"{field}_available"] for r in current]
                row[f"{field}_available"] = sum(v["available"] for v in counts)
                row[f"{field}_targets"] = sum(v["target_frames"] for v in counts)
            for metric in current[0]["distributions"]:
                vals = [r["distributions"][metric]["p95"] for r in current]
                candidates = [v for v in vals if v is not None]
                row[metric + "_p95"] = (
                    float(np.mean(candidates)) if candidates else None
                )
                row[metric + "_p95_paired"] = experiment(
                    vals,
                    [r["distributions"][metric]["p95"] for r in prev],
                    draw,
                )
            for name_future in current[0]["maximum_additional_future_s"]:
                row[f"{name_future}_max_future_s"] = max(
                    r["maximum_additional_future_s"][name_future] for r in current
                )
            rows.append(row)
    return rows


def draft_record(report, manifest_path, configs, choices):
    settings = {
        k: report[k]
        for k in (
            "benchmark_manifest_sha256",
            "evaluation_manifest_sha256",
            "faces_sha256",
            "code_sha256",
            "seed",
            "device",
            "torch_threads",
        )
    }
    # Split IDs are manifest metadata. This script never resolves a test clip's files.
    manifest = read(manifest_path)
    test_ids = set(manifest["splits"]["test"])
    settings["clip_ids"] = [
        entry["clip_id"] for entry in manifest["clips"] if entry["clip_id"] in test_ids
    ]
    chosen_fields = {field: configs[name][field] for field, name in choices.items()}
    settings["configurations"] = {
        name: {**report["configurations"][name], **chosen_fields}
        for name in CONFIGURATIONS
    }
    return {
        "schema": SCHEMA,
        "settings": settings,
        "adoption_thresholds": THRESHOLD_DRAFT,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--grid", default="grid-v2")
    parser.add_argument("--one-euro", default="E1_2Hz_beta0.7")
    parser.add_argument("--window", default="E2_0.15s_1e-06")
    parser.add_argument("--gp", default="E5_3f_0.08s")
    parser.add_argument("--grid-only", action="store_true")
    args = parser.parse_args()
    root = args.work
    grid_root = root / args.grid
    baseline_root = root / "baseline"
    grid = read(grid_root / "metrics.json")
    if len(grid["clip_ids"]) != 11 or grid["split"] != "val":
        raise ValueError("The report requires the complete validation grid")
    rows = [read(grid_root / f"{clip}.json") for clip in grid["clips"]]
    full_cli = []
    if args.grid_only:
        cli = {
            **grid,
            "device": "cpu",
            "torch_threads": 2,
            "configurations": {key: grid["conditions"][key] for key in CONFIGURATIONS},
        }
    else:
        cli = read(baseline_root / "metrics.json")
        for field in (
            "clip_ids",
            "split",
            "seed",
            "code_commit",
            "code_sha256",
            "benchmark_manifest_sha256",
            "evaluation_manifest_sha256",
            "faces_sha256",
        ):
            if grid[field] != cli[field]:
                raise ValueError(f"CLI and grid {field} differ")
        full_cli = [
            read(baseline_root / receipt["metrics"]) for receipt in cli["clips"]
        ]
        for a, b in zip(full_cli, rows, strict=True):
            cli_parity(a, b)
    tuning = [row for row in rows if row["clip_id"] in grid["tuning_subset"]]
    base = {key: cohort_summary(rows, key, "E0", grid_root) for key in CONFIGURATIONS}
    choices = {
        name: cohort_summary(
            tuning, name, "E4" if name.startswith("E5") else "E0", grid_root
        )
        for name in grid["conditions"]
    }
    comparisons = {
        "clip_bootstrap": {
            "replicates": REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "estimand": "mean of per-clip percentiles unless marked pooled or a count; differences use the same sampled clips",
        },
        "validation_all": base,
        "tuning": choices,
        "validation_C2_direct_vs_C1": cohort_summary(rows, "E5", "E4", grid_root),
        "cli_parity": {
            "full_split_checked": bool(full_cli),
            "clips_in_full_check": len(full_cli),
            "conditions_per_clip": len(CONFIGURATIONS),
        },
        "strong_reference_frames": sum(r["strong_reference_frames"] for r in rows),
        "total_player_frames": sum(r["benchmark_player_frames"] for r in rows),
        "d0_windows": {
            key: sum(row["artificial_windows"][key] for row in rows)
            for key in ("d0", "cli", "shared")
        },
        "d0_jumps": {
            name: [
                dict(clip_id=row["clip_id"], **e)
                for row in rows
                for e in row["configurations"][name]["natural"]["d0_jumps"]
            ]
            for name in CONFIGURATIONS
        },
        "opposite_episodes": {
            name: [
                dict(clip_id=row["clip_id"], **e)
                for row in rows
                for e in row["configurations"][name]["natural"]["opposite"]
            ]
            for name in CONFIGURATIONS
        },
        "artificial_full_cli": artificial_table(full_cli) if full_cli else None,
        "timing": {
            "grid_elapsed_s": grid["elapsed_s"],
            "cli_elapsed_s": cli["elapsed_s"] if full_cli else None,
            "cli_peak_rss_kib": cli["peak_rss_kib"] if full_cli else None,
        },
    }
    suffix = "-grid" if args.grid_only else ""
    write_json_atomic(root / f"comparison-summary{suffix}.json", comparisons)
    draft = draft_record(
        cli,
        root / "evaluation-manifest.json",
        grid["conditions"],
        {
            "one_euro": args.one_euro,
            "window": args.window,
            "gp": args.gp,
        },
    )
    draft_path = root / "validation-record-draft.json"
    write_json_atomic(draft_path, draft)
    digest = sha256(draft_path)
    verify_validation_record(draft_path, digest, draft["settings"])
    write_json_atomic(
        root / "input-sha256.json",
        {
            "benchmark_manifest_sha256": cli["benchmark_manifest_sha256"],
            "evaluation_manifest_sha256": cli["evaluation_manifest_sha256"],
            "faces_sha256": cli["faces_sha256"],
            "code_commit": cli["code_commit"],
            "code_sha256": cli["code_sha256"],
            "d0_input_hashes": grid["d0_input_hashes"],
            "grid_script_hashes": grid["addendum_sha256"],
            "aggregate_script_sha256": sha256(Path(__file__)),
            "baseline_metrics_sha256": sha256(baseline_root / "metrics.json")
            if full_cli
            else None,
            "grid_metrics_sha256": sha256(grid_root / "metrics.json"),
            "validation_record_draft_sha256": digest,
            "validation_clips": {r["clip_id"]: r["input"] for r in rows},
        },
    )
    with (root / f"comparison{suffix}.csv").open("w", newline="") as f:
        columns = tuple(std_metrics()) + (
            "mesh_selected_pct",
            "mesh_tracking_observed_pct",
            "gained_mesh_frames",
        )
        writer = csv.writer(f)
        writer.writerow(
            (
                "cohort",
                "condition",
                "metric",
                "estimate",
                "ci_lo",
                "ci_hi",
                "paired_delta",
                "delta_ci_lo",
                "delta_ci_hi",
                "clip_n",
            )
        )
        for cohort, entries in (("val11", base), ("tuning6", choices)):
            for key, row in entries.items():
                for metric in columns:
                    stat = row.get(metric)
                    if stat:
                        writer.writerow(
                            (
                                cohort,
                                key,
                                metric,
                                stat["value"],
                                *stat.get("ci95", (None, None)),
                                stat.get("paired_delta"),
                                *stat.get("paired_delta_ci95", (None, None)),
                                stat.get("clips"),
                            )
                        )
    print(
        f"Compared {len(rows)} validation clips, verified {len(full_cli) * len(CONFIGURATIONS)} condition/clip CLI pairs"
    )
    print(f"Draft SHA-256 {digest}")


if __name__ == "__main__":
    main()
