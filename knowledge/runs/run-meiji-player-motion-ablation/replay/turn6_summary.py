"""Apply the preregistered predicates and tabulate validation versus test."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import turn2_gaps
from compare_validation import sha256
from summarize_validation import BOOTSTRAP_SEED, REPLICATES, experiment
from turn2_validation import read
from turn3_aggregate import formal_turns, interaction
from turn3_eval import rules
from turn4_record import TURN3_SUMMARY, UPPER_KEYS, update_decisions
from turn6_run import ATTEMPT, CONDITIONS, DRAFT, DRAFT_SHA, HEAD, ROOT, SRC_SHA

from src.utils.io import json_value, write_json_atomic

VALIDATION_DECISIONS = (
    "ad99f7faba9739b24d324e8dd1071033b3397fb17bf29fd1d3a5f146b4c766cf"
)
VALIDATION_GAPS = "fd48862dc339db02d26f200ec70db338a66779595aa1b8a716fb5e4e966cbb6e"
C_METHODS = ("E4", "E5")
KINEMATICS = ("angular_acceleration_abs_rad_s2", "angular_jerk_abs_rad_s3")
GAP_CHECKS = (
    "any_episode",
    "wrong_or_ambiguous_v5_identity",
    "exit_geometry_proxy",
    "no_tracking_observation_in_span",
    "body_segment_or_camera_boundary",
    "cut_court_or_source_boundary",
    "edge_or_length_limit",
    "interpolated_outside_saved_gap_frames",
)


def checks_per_clip(row):
    audit = row["natural_gap_audit"]
    if (
        sum(e["gained_mesh_frames"] for e in audit["episodes"])
        != row["natural"]["mesh_availability"]["gained_mesh_frames"]
    ):
        raise ValueError("Natural gaps do not account for all recovered meshes")
    return {
        **{key: audit["counts"].get(key, 0) for key in GAP_CHECKS},
        "prohibited_artificial_frames": sum(row["synthetic_prohibited"].values()),
        "over_limit_fill_frames": sum(
            group["mesh_filled"]
            for label, group in row["artificial_targeted"].items()
            if label.endswith("/30")
        ),
        "changed_frames_outside_fill": row["outside_fill"]["changed_player_frames"],
        "gained_without_interpolated_origin": row["gained_without_interpolated_origin"],
    }


def summarize(clips, errors, draw):
    turns = [formal_turns(clip, "conditions") for clip in clips]
    amplitudes = [v["E0"]["amplitude"] for v in turns]
    base = [clip["conditions"]["E0"] for clip in clips]
    result = {}
    for name in CONDITIONS:
        rows = [clip["conditions"][name] for clip in clips]

        def paired(candidate, port, key):
            return experiment(
                [r[port][key] for r in candidate], [r[port][key] for r in base], draw
            )

        def total(values):
            return experiment(values, [0] * len(clips), draw, total=True)

        def reproj(items):
            return [r["reprojection"]["common_points_px"]["p95"] for r in items]

        def lag(label):
            return [
                rules.quantile(np.asarray(r[label]["lag_s"]) * c["fps"], 95)
                for r, c in zip(turns, clips, strict=True)
            ]

        shift = [v[name]["lag_s"] for v in turns]
        amp = [v[name]["amplitude"] for v in turns]
        counts = [v[name]["new_missing_reversed"] for v in turns]
        quality = [r["natural"]["mesh_availability"] for r in rows]
        natural_future = [
            max(v["max"] for v in r["natural"]["additional_future_seconds"].values())
            for r in rows
        ]
        synthetic_future = [max(c["synthetic_future"][name].values()) for c in clips]
        future = np.maximum(natural_future, synthetic_future)
        angular = errors[name]
        condition = {
            "common": {
                "heading_median_deg": paired(rows, "heading_summary", "median"),
                "heading_p95_deg": paired(rows, "heading_summary", "p95"),
                "fixed_point_p95_px": experiment(reproj(rows), reproj(base), draw),
                "turn_abs_peak_p95_frames": experiment(lag(name), lag("E0"), draw),
                "turn_amplitude_p10_loss": rules.pooled_turn_loss(amp, amplitudes),
                "new_missing_turns": total([n[0] for n in counts]),
                "new_reversed_turns": total([n[1] for n in counts]),
                "new_missing_fixed_points": total(
                    [r["new_missing_fixed_points"] for r in rows]
                ),
            },
            "heading_pooled_deg": {
                "formal": [rules.quantile(angular, q) for q in (50, 95)]
            },
            "heading_coverage": {
                label: sum(r[key] for r in rows)
                for label, key in (
                    ("eligible", "eligible"),
                    ("scored", "scored"),
                    ("recovered", "heading_scored_recovered"),
                    ("new_missing", "heading_scored_new_missing"),
                )
            },
            "lag_pooled_p95_ms": {
                "formal": rules.quantile(np.concatenate(shift) * 1000, 95)
            },
            "turn_paired_events": sum(map(len, amp)),
            "mesh_coverage_pct": rules.ratio_bootstrap(
                [r["mesh_frames"] for r in quality],
                [r["natural"]["mesh_availability"]["mesh_frames"] for r in base],
                [r["frames"] for r in quality],
                draw,
            ),
            "severe_common": {
                threshold: {
                    key: experiment(
                        [r["severe_common"][threshold][key] for r in rows],
                        [r["severe_common"][threshold][key] for r in base],
                        draw,
                        total=True,
                    )
                    for key in ("frames", "episodes", "seconds")
                }
                for threshold in ("90", "135")
            },
            "sustained_reversals": sum(
                e["sustained_reversal_candidate"]
                for r in rows
                for e in r["opposite_cases"]
            ),
            "missing_episodes": sum(
                sum(q["missing_episodes"].values()) for q in quality
            ),
            "longest_missing_s": max(q["longest_missing_seconds"] for q in quality),
            "gained_mesh_frames": sum(q["gained_mesh_frames"] for q in quality),
            "fixed_point_common_n": sum(
                r["reprojection"]["common_points_px"]["n"] for r in rows
            ),
            "refinement_time_s": sum(r["seconds"] for r in rows),
            "future": {
                "natural_max_s": max(natural_future),
                "artificial_max_s": max(synthetic_future),
                "all_max_s": float(future.max()),
                "clip_resampled_max_ci95_s": rules.bounds(future[draw].max(axis=1)),
            },
            "kinematics": {
                category: {
                    key: experiment(
                        [
                            r["natural"]["kinematics"][category][key]["p95"]
                            for r in rows
                        ],
                        [
                            r["natural"]["kinematics"][category][key]["p95"]
                            for r in base
                        ],
                        draw,
                    )
                    for key in KINEMATICS
                }
                for category in ("still_or_slow", "turn")
            },
            "artificial_jump_p95_deg": {
                label: experiment(
                    [
                        r["artificial_targeted"][label]["heading_error_deg"]["p95"]
                        for r in rows
                    ],
                    [
                        r["artificial_targeted"][label]["heading_error_deg"]["p95"]
                        for r in base
                    ],
                    draw,
                )
                for label in ("heading_spike/1", "heading_reversal/1")
            },
        }
        if name in C_METHODS:
            checks = [checks_per_clip(r) for r in rows]
            condition["fill_counts"] = {
                key: total([c[key] for c in checks]) for key in checks[0]
            }
        result[name] = condition
    return result


def gate_summary(clips):
    rows = {
        name: [
            frame
            for c in clips
            for frame in c["conditions"][name]["gap_controls"]["rows"]
        ]
        for name in C_METHODS
    }
    unavailable = {
        name: dict(
            Counter(
                f["replay_reason"] for f in values if "candidate" not in f["scores"]
            )
        )
        for name, values in rows.items()
    }
    gates = {
        name: {
            **turn2_gaps.summaries(seq, "filled"),
            "episodes": len({r["episode"] for r in seq}),
            "comparable_fit_frames": sum("candidate" in r["scores"] for r in seq),
            "missing_replay_candidates": unavailable[name],
            "replayed_reprojection_gate_rejections": sum(
                bool(r["replay_rejected_by_reprojection"]) for r in seq
            ),
            "by_joint": turn2_gaps.by_joint(seq, "filled"),
        }
        for name, seq in rows.items()
    }
    return {
        "all_fill_frames": gates,
        "missing_replay_candidates": unavailable["E5"],
        "rejected_candidate": {
            name: {
                metric: turn2_gaps.paired(seq, "filled", "candidate", metric)
                for metric in turn2_gaps.METRICS
            }
            for name, seq in rows.items()
        },
        "per_clip": [
            {
                "clip_id": c["clip_id"],
                "conditions": {
                    name: summarize_clip_gates(
                        c["conditions"][name]["gap_controls"]["rows"]
                    )
                    for name in C_METHODS
                },
            }
            for c in clips
        ],
    }


def summarize_clip_gates(rows):
    present = [r for r in rows if "candidate" in r["scores"]]
    result = turn2_gaps.summaries(rows, "filled")
    for key in ("torso_gate_max_px", "fixed_p95_px"):
        changes = [
            r["scores"]["filled"][key] - r["scores"]["candidate"][key]
            for r in present
            if r["scores"]["filled"][key] is not None
            and r["scores"]["candidate"][key] is not None
        ]
        result[f"{key}_paired_median_delta"] = rules.quantile(np.asarray(changes), 50)
        result[f"{key}_pairs"] = len(changes)
    result["episodes"] = len({r["episode"] for r in rows})
    return result


def test_decision(summary, gates, recovery):
    base = rules.apply_rules(summary, {"gaps": gates}, recovery)
    verdict = update_decisions({"rules": base, "conditions": summary})
    flags = verdict["conditions"]["E5"]
    del verdict["A_candidate"], verdict["C_candidate"]
    verdict["selection_fixed_on_validation"] = {
        "heading": "E0",
        "gap_candidate": "E5",
        "E3": "omitted",
    }
    verdict["diagnostic_test_passing_configurations"] = {
        name: value["pass"] for name, value in verdict["conditions"].items()
    }
    verdict["E5_preregistered_C_pass"] = (
        flags["pass"] and verdict["C2_selection_criterion"]
    )
    return verdict


def comparison_rows(label, conditions, gate_records):
    result = []
    for name in CONDITIONS:
        source = conditions[name]
        stats = source["common"]
        med, tail = source["heading_pooled_deg"]["formal"]
        gate = gate_records.get(name, {})
        row = {
            "split": label,
            "condition": name,
            "heading_median_deg_pooled": med,
            "heading_p95_deg_pooled": tail,
            "heading_common_median_clip_mean_deg": stats["heading_median_deg"]["value"],
            "heading_common_p95_clip_mean_deg": stats["heading_p95_deg"]["value"],
            "fixed_reprojection_p95_px": stats["fixed_point_p95_px"]["value"],
            "peak_abs_lag_p95_ms": source["lag_pooled_p95_ms"]["formal"],
            "amplitude_ratio_p10": stats["turn_amplitude_p10_loss"]["value"],
            "common_turns": source["turn_paired_events"],
            "mesh_coverage_pct": source["mesh_coverage_pct"]["value"],
            "missing_episodes": source["missing_episodes"],
            "longest_missing_s": source["longest_missing_s"],
            "all_max_future_s": source["future"]["all_max_s"],
            "natural_max_future_s": source["future"]["natural_max_s"],
            "scored_heading_frames": source["heading_coverage"]["scored"],
            "heading_error_gte_90_frames": source["severe_common"]["90"]["frames"][
                "value"
            ],
            "heading_error_gte_135_frames": source["severe_common"]["135"]["frames"][
                "value"
            ],
            "refinement_s": source["refinement_time_s"],
            "gate_pass_filled_frames": gate.get("gate_pass_frames"),
            "checked_filled_frames": gate.get("frames"),
            "net_mesh_frame_gain_vs_E0": (
                source["mesh_coverage_pct"]["mesh_frames"]
                - conditions["E0"]["mesh_coverage_pct"]["mesh_frames"]
            ),
        }
        for group, metrics in source["kinematics"].items():
            row[f"{group}_acc_p95_rad_s2"] = metrics[KINEMATICS[0]]["value"]
            row[f"{group}_jerk_p95_rad_s3"] = metrics[KINEMATICS[1]]["value"]
        for kind in ("heading_spike/1", "heading_reversal/1"):
            estimate = source.get("artificial_jump_p95_deg", {}).get(kind, {})
            row[kind] = estimate.get("value")
        result.append(row)
    return result


def checks_table(split, verdict):
    rows = []

    def add(name, condition, estimate, ci, op, threshold, passed):
        rows.append(
            {
                "split": split,
                "condition": name,
                "rule": condition,
                "estimate": estimate,
                "ci95_lower": ci[0],
                "ci95_upper": ci[1],
                "operator": op,
                "threshold": threshold,
                "pass": passed,
            }
        )

    for name, method in verdict["conditions"].items():
        for key, item in method["common"].items():
            stat = item["stats"]
            add(
                name,
                key,
                stat["paired_delta"],
                stat["paired_delta_ci95"],
                "upper <=",
                item["upper"],
                item["pass"],
            )
        for key, item in method.get("primary", {}).items():
            stat = item["stats"]
            add(
                name,
                f"primary/{key}",
                stat["paired_delta"],
                stat["paired_delta_ci95"],
                "upper <",
                0,
                item["pass"],
            )
        future = method["future"]
        add(
            name,
            "max_additional_future_s",
            future["value"],
            future["ci95_s"],
            "measured max <=",
            future["upper"],
            future["pass"],
        )
        for key, item in method.get("fill", {}).items():
            add(
                name,
                key,
                item["value"],
                item["stats"]["ci95"],
                "count <=",
                0,
                item["pass"],
            )
        if name in C_METHODS:
            coverage = method["coverage"]
            stat = coverage["stats"]
            add(
                name,
                "mesh_coverage_gain_pp",
                stat["paired_delta"],
                stat["paired_delta_ci95"],
                "lower >",
                0,
                coverage["pass"],
            )
            for key, item in method["paired_reprojection"].items():
                stat = item["stats"]
                add(
                    name,
                    f"rejected_fit/{key}",
                    stat["paired_delta_median_px"],
                    stat["paired_delta_ci95_px"],
                    "upper <=",
                    1,
                    item["pass"],
                )
    for size, item in verdict["E5_vs_E4"].items():
        velocity = item["boundary_velocity"]
        stat = velocity["stats"]
        add(
            "E5",
            f"all_missing/{size}/root_relative_reduction",
            item["root_reduction_relative"],
            item["root_reduction_relative_ci95"],
            "point >=",
            0.10,
            item["root_pass"],
        )
        add(
            "E5",
            f"all_missing/{size}/boundary_velocity_m_s",
            stat["paired_delta"],
            stat["paired_delta_ci95"],
            "upper <=",
            velocity["upper"],
            velocity["pass"],
        )
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    root = args.scored.resolve()
    doc = read(root / "metrics.json")
    receipt = read(ATTEMPT)
    if (
        doc["split"] != "test"
        or doc["code_commit"] != HEAD
        or doc["code_sha256"] != SRC_SHA
        or doc["cli_metrics_sha256"] != receipt["cli_metrics_sha256"]
        or doc["reference_arrays_sha256"] != receipt["reference_array_manifest_sha256"]
        or doc["record_sha256"] != DRAFT_SHA
        or len(doc["clips"]) != 11
    ):
        raise ValueError("Unmatched scored split or preregistration inputs")
    expected_thresholds = {
        UPPER_KEYS.get(key, key): val for key, val in rules.THRESHOLDS.items()
    }
    if read(DRAFT, DRAFT_SHA)["adoption_thresholds"] != expected_thresholds:
        raise ValueError("Numeric rule parameters must equal the preregistered record")
    clips = []
    errors = {name: [] for name in CONDITIONS}
    for entry in doc["clips"]:
        scored = read(root / entry["metrics"], entry["metrics_sha256"])
        if scored["clip_id"] != entry["clip_id"]:
            raise ValueError("Test score receipt points to a different clip")
        clips.append(scored)
        path = root / entry["arrays"]
        if sha256(path) != entry["arrays_sha256"]:
            raise ValueError("Scored error array differs from its receipt")
        with np.load(path, allow_pickle=False) as source:
            for name in CONDITIONS:
                errors[name].append(source[f"heading_error_{name}_deg"])
    errors = {key: np.concatenate(values) for key, values in errors.items()}
    draw = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(clips), (REPLICATES, len(clips))
    )
    test = summarize(clips, errors, draw)
    gates = gate_summary(clips)
    recovery = rules.compare_recovery(clips, draw)
    verdicts = test_decision(test, gates, recovery)
    validation = read(ROOT / "turn3-validation-summary.json", TURN3_SUMMARY)
    val_decisions = read(
        ROOT / "turn4-validation-decisions.json", VALIDATION_DECISIONS
    )["rules"]
    validation_gates = read(ROOT / "turn2/summary.json", VALIDATION_GAPS)["gaps"]
    out = ROOT / "turn6-test-summary.json"
    write_json_atomic(
        out,
        json_value(
            {
                "split": "test",
                "code_commit": HEAD,
                "code_sha256": SRC_SHA,
                "scored_manifest_sha256": sha256(root / "metrics.json"),
                "cli_metrics_sha256": doc["cli_metrics_sha256"],
                "reference_arrays_sha256": doc["reference_arrays_sha256"],
                "record_sha256": DRAFT_SHA,
                "clip_ids": [c["clip_id"] for c in clips],
                "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": REPLICATES},
                "heading_rows": sum(c["heading_score_mask_rows"] for c in clips),
                "common_heading_frames": sum(c["common_heading_frames"] for c in clips),
                "artificial_windows": sum(c["windows"] for c in clips),
                "conditions": test,
                "rules": verdicts,
                "gaps": gates,
                "d0_jumps": [item for c in clips for item in c["d0_jumps"]],
                "factorial_interaction": interaction(clips, draw),
                "validation_summary_sha256": TURN3_SUMMARY,
                "validation_decisions_sha256": VALIDATION_DECISIONS,
                "elapsed_s": perf_counter() - started,
            }
        ),
    )
    write_csv(
        ROOT / "turn6-comparison.csv",
        comparison_rows(
            "val", validation["conditions"], validation_gates["all_fill_frames"]
        )
        + comparison_rows("test", test, gates["all_fill_frames"]),
    )
    write_csv(
        ROOT / "turn6-adoption-conditions.csv",
        checks_table("val", val_decisions) + checks_table("test", verdicts),
    )
    print(
        f"Test rules applied to {len(clips)} clips; E5 C pass={verdicts['E5_preregistered_C_pass']}; "
        f"{perf_counter() - started:.2f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
