"""Aggregate the six-config validation run and verify a new CLI-compatible draft."""

import argparse
import csv
from pathlib import Path

import numpy as np

from compare_validation import sha256
from src.tennis_scene.player_motion_refinement.validation import (
    SCHEMA,
    verify_validation_record,
)
from src.utils.io import json_value, write_json_atomic
from summarize_validation import BOOTSTRAP_SEED, REPLICATES, experiment
from turn2_validation import TURN1_DRAFT_SHA, read
from turn3_eval import rules
from turn3_validation import specifications, TURN2_SUMMARY_SHA

NAMES = ("E0", "E1", "E2", "E4", "E5", "E6")
BASELINE_METRICS_SHA = (
    "b246ec8d67b09fa1ca66245f69ebd0dbf8b92e1e57cd0f3efb646b7bcd8d25c9"
)


def per_clip_result(docs, clip_id):
    return read(docs["directory"] / docs["receipts"][clip_id]["metrics"])


def receipts(root, directory, expected=None):
    directory = root / directory
    settings = read(directory / "metrics.json", expected)
    if settings["split"] != "val":
        raise ValueError("Expected published validation results")
    return {
        "directory": directory,
        "settings": settings,
        "receipts": {row["clip_id"]: row for row in settings["clips"]},
    }


def formal_turns(clip, condition_key):
    events = {name: clip[condition_key][name]["turn_events"] for name in NAMES}
    event_ids = [(e["player"], e["start"], e["stop"]) for e in events["E0"]]
    for rows in events.values():
        if [(e["player"], e["start"], e["stop"]) for e in rows] != event_ids:
            raise ValueError("Turn comparison is not paired on the same windows")
    keep = [
        all(e["available"] for e in rows) for rows in zip(*events.values(), strict=True)
    ]
    return {
        name: {
            "lag_s": [
                abs(e["peak_offset_s"])
                for e, valid in zip(rows, keep, strict=True)
                if valid
            ],
            "amplitude": [
                e["amplitude_ratio"]
                for e, valid in zip(rows, keep, strict=True)
                if valid
            ],
            "new_missing_reversed": rules.reverse_counts(rows, events["E0"]),
        }
        for name, rows in events.items()
    }


def widest_future(groups):
    return {
        key: max(g["maximum_additional_future_s"][key] for g in groups.values())
        for key in ("root", "heading", "pose")
    }


def clip_copies(fresh, baseline, e6_runs):
    for clip in fresh:
        prior = per_clip_result(baseline, clip["clip_id"])["conditions"]
        e6 = per_clip_result(e6_runs, clip["clip_id"])["conditions"]["E6"]
        actual = clip["conditions"]["E6"]
        for field in ("mesh_availability", "kinematics", "additional_future_seconds"):
            if actual["natural"][field] != e6["natural"][field]:
                raise ValueError(
                    f"E6 natural {field} differs from the published CLI artifact"
                )
        for field in ("fixed_points", "missing_points", "valid_points_px"):
            if actual["reprojection"][field] != e6["natural"]["reprojection"][field]:
                raise ValueError(
                    f"E6 projected {field} differs from the published CLI artifact"
                )
        for name in ("E0", "E4"):
            for field in (
                "mesh_availability",
                "kinematics",
                "additional_future_seconds",
            ):
                if (
                    clip["conditions"][name]["natural"][field]
                    != prior[name]["natural"][field]
                ):
                    raise ValueError(
                        f"{name} independent metric {field} differs from turn 1"
                    )
        if e6["artificial"]["windows"] != clip["windows"]:
            raise ValueError(
                "E6 artificial windows differ from the validation injection protocol"
            )
        prior_groups = {
            name: data["artificial"]["groups"] for name, data in prior.items()
        }
        clip["synthetic_future"] = {
            name: widest_future(g) for name, g in prior_groups.items()
        }
        clip["synthetic_future"]["E5"] = {
            **clip["synthetic_future"]["E4"],
            "root": max(
                g["root_additional_future_max_s"]
                for g in clip["conditions"]["E5"]["artificial_targeted"].values()
            ),
        }
        clip["synthetic_future"]["E6"] = widest_future(e6["artificial"]["groups"])
        clip["full_artificial_E6"] = e6["artificial"]["groups"]
        if any(
            g["coverage"]["mesh_available"]["available"]
            for label, g in prior_groups["E4"].items()
            if label.endswith("/30")
        ):
            raise ValueError("Reuse receipt indicates an over-limit completion")


def summarize(clips, array_files):
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(clips), (REPLICATES, len(clips))
    )
    base = [clip["conditions"]["E0"] for clip in clips]
    reference_turns = [formal_turns(clip, "conditions") for clip in clips]
    provisional_turns = [formal_turns(clip, "provisional_conditions") for clip in clips]
    raw_amp = [r["E0"]["amplitude"] for r in reference_turns]
    result = {}
    for name in NAMES:
        rows = [clip["conditions"][name] for clip in clips]

        def score(key, subkey):
            return experiment(
                [r[key][subkey] for r in rows], [r[key][subkey] for r in base], draws
            )

        def total(vals):
            return experiment(vals, [0] * len(clips), draws, total=True)

        def reproj(source):
            return [r["reprojection"]["common_points_px"]["p95"] for r in source]

        shift = [v[name]["lag_s"] for v in reference_turns]
        amp = [v[name]["amplitude"] for v in reference_turns]
        lag = lambda label: [
            rules.quantile(np.asarray(t[label]["lag_s"]) * clip["fps"], 95)
            for t, clip in zip(reference_turns, clips, strict=True)
        ]
        counts = [v[name]["new_missing_reversed"] for v in reference_turns]
        severity = {
            threshold: {
                key: experiment(
                    [r["severe_common"][threshold][key] for r in rows],
                    [r["severe_common"][threshold][key] for r in base],
                    draws,
                    total=True,
                )
                for key in ("frames", "episodes", "seconds")
            }
            for threshold in ("90", "135")
        }
        alt = {
            key: [r["natural"]["mesh_availability"][key] for r in rows]
            for key in ("mesh_frames", "frames")
        }
        future_natural = [
            max(v["max"] for v in r["natural"]["additional_future_seconds"].values())
            for r in rows
        ]
        future_artificial = [
            max(v[name].values()) for v in [c["synthetic_future"] for c in clips]
        ]
        future_pairs = np.maximum(future_natural, future_artificial)
        with_arrays = {k: [] for k in ("formal", "provisional")}
        for path in array_files:
            with np.load(path, allow_pickle=False) as f:
                with_arrays["formal"].append(f[f"heading_error_{name}_deg"])
                with_arrays["provisional"].append(f[f"old_heading_error_{name}_deg"])
        result[name] = {
            "common": {
                "heading_median_deg": score("heading_summary", "median"),
                "heading_p95_deg": score("heading_summary", "p95"),
                "fixed_point_p95_px": experiment(reproj(rows), reproj(base), draws),
                "turn_abs_peak_p95_frames": experiment(lag(name), lag("E0"), draws),
                "turn_amplitude_p10_loss": rules.pooled_turn_loss(amp, raw_amp),
                "new_missing_turns": total([x[0] for x in counts]),
                "new_reversed_turns": total([x[1] for x in counts]),
                "new_missing_fixed_points": total(
                    [r["new_missing_fixed_points"] for r in rows]
                ),
            },
            "heading_pooled_deg": {
                k: [rules.quantile(np.concatenate(v), q) for q in (50, 95)]
                for k, v in with_arrays.items()
            },
            "lag_pooled_p95_ms": {
                "formal": rules.quantile(np.concatenate(shift) * 1000, 95),
                "provisional": rules.quantile(
                    np.concatenate([v[name]["lag_s"] for v in provisional_turns])
                    * 1000,
                    95,
                ),
            },
            "turn_amplitude_p10_provisional": rules.quantile(
                np.concatenate([v[name]["amplitude"] for v in provisional_turns]), 10
            ),
            "turn_paired_events": sum(map(len, amp)),
            "heading_coverage": {
                "eligible": sum(r["eligible"] for r in rows),
                "scored": sum(r["scored"] for r in rows),
                "recovered": sum(r["heading_scored_recovered"] for r in rows),
                "new_missing": sum(r["heading_scored_new_missing"] for r in rows),
            },
            "mesh_coverage_pct": rules.ratio_bootstrap(
                alt["mesh_frames"],
                [r["natural"]["mesh_availability"]["mesh_frames"] for r in base],
                alt["frames"],
                draws,
            ),
            "severe_common": severity,
            "sustained_reversals": sum(
                e["sustained_reversal_candidate"]
                for r in rows
                for e in r["opposite_cases"]
            ),
            "sustained_reversals_all_strong": sum(
                r["opposite_cases_all_strong"] for r in rows
            ),
            "missing_episodes": sum(
                sum(r["natural"]["mesh_availability"]["missing_episodes"].values())
                for r in rows
            ),
            "longest_missing_s": max(
                r["natural"]["mesh_availability"]["longest_missing_seconds"]
                for r in rows
            ),
            "future": {
                "natural_max_s": max(future_natural),
                "artificial_max_s": max(future_artificial),
                "all_max_s": float(future_pairs.max()),
                "clip_resampled_max_ci95_s": rules.bounds(
                    future_pairs[draws].max(axis=1)
                ),
            },
            "kinematics": {
                category: {
                    metric: experiment(
                        [
                            r["natural"]["kinematics"][category][metric]["p95"]
                            for r in rows
                        ],
                        [
                            r["natural"]["kinematics"][category][metric]["p95"]
                            for r in base
                        ],
                        draws,
                    )
                    for metric in (
                        "angular_acceleration_abs_rad_s2",
                        "angular_jerk_abs_rad_s3",
                    )
                }
                for category in ("still_or_slow", "turn")
            },
            "fixed_point_common_n": sum(
                r["reprojection"]["common_points_px"]["n"] for r in rows
            ),
            "refinement_time_s": sum(r["seconds"] for r in rows),
        }
        if name in ("E1", "E2"):
            result[name]["artificial_jump_p95_deg"] = {
                label: experiment(
                    [
                        r["artificial_targeted"][label]["heading_error_deg"]["p95"]
                        for r in rows
                    ],
                    [
                        r["artificial_targeted"][label]["heading_error_deg"]["p95"]
                        for r in base
                    ],
                    draws,
                )
                for label in ("heading_spike/1", "heading_reversal/1")
            }
        if name in ("E4", "E5"):
            for row in rows:
                audit = row["natural_gap_audit"]
                if (
                    sum(e["gained_mesh_frames"] for e in audit["episodes"])
                    != row["natural"]["mesh_availability"]["gained_mesh_frames"]
                ):
                    raise ValueError("Some gained meshes lack interpolation evidence")
            result[name]["fill_counts"] = {
                key: total([r["natural_gap_audit"]["counts"].get(key, 0) for r in rows])
                for key in (
                    "any_episode",
                    "wrong_or_ambiguous_v5_identity",
                    "exit_geometry_proxy",
                    "no_tracking_observation_in_span",
                    "body_segment_or_camera_boundary",
                    "cut_court_or_source_boundary",
                    "edge_or_length_limit",
                    "interpolated_outside_saved_gap_frames",
                )
            }
            result[name]["fill_counts"].update(
                {
                    "prohibited_artificial_frames": total(
                        [sum(r["synthetic_prohibited"].values()) for r in rows]
                    ),
                    "over_limit_artificial_frames": total(
                        [
                            r["artificial_targeted"]["all_missing/30"]["mesh_filled"]
                            for r in rows
                        ]
                    ),
                    "changed_frames_outside_fill": total(
                        [r["outside_fill"]["changed_player_frames"] for r in rows]
                    ),
                }
            )
    return result, draws


def interaction(clips, draw):
    formula = ("E6", "E2", "E5", "E0")

    def contrasts(metric):
        values = []
        for clip in clips:
            a, b, c, d = [metric(clip["conditions"][name]) for name in formula]
            values.append(a - b - c + d)
        return values

    results = {
        "heading_p95_deg": experiment(
            contrasts(lambda r: r["heading_summary"]["p95"]), [0] * len(clips), draw
        ),
        "fixed_p95_px": experiment(
            contrasts(lambda r: r["reprojection"]["common_points_px"]["p95"]),
            [0] * len(clips),
            draw,
        ),
        "mesh_coverage_pct": rules.ratio_bootstrap(
            contrasts(lambda r: r["natural"]["mesh_availability"]["mesh_frames"]),
            [0] * len(clips),
            [
                c["conditions"]["E0"]["natural"]["mesh_availability"]["frames"]
                for c in clips
            ],
            draw,
        ),
    }
    return {"formula": "E6 - E2 - E5 + E0", "stats": results}


def build_draft(root, formal, table, mask_hashes):
    manifest = read(root / "evaluation-manifest.json")
    test_metadata = set(manifest["splits"]["test"])
    meta_clip_ids = [
        entry["clip_id"]
        for entry in manifest["clips"]
        if entry["clip_id"] in test_metadata
    ]
    # The expected settings are the CLI metadata only. No test clip data is resolved.
    settings = {
        k: formal[k]
        for k in (
            "benchmark_manifest_sha256",
            "evaluation_manifest_sha256",
            "faces_sha256",
            "code_sha256",
            "seed",
            "device",
            "torch_threads",
            "configurations",
        )
    }
    settings["clip_ids"] = meta_clip_ids
    if json_value(specifications()) != settings["configurations"]:
        raise ValueError(
            "The validated settings differ from the comparison CLI registry"
        )
    path = root / "validation-record-draft.json"
    old = root / "validation-record-draft-turn1.json"
    if path.is_file() and sha256(path) == TURN1_DRAFT_SHA and not old.exists():
        old.write_bytes(path.read_bytes())
    if sha256(old) != TURN1_DRAFT_SHA:
        raise ValueError("Missing the previously validated, immutable draft")
    write_json_atomic(
        path,
        {
            "schema": SCHEMA,
            "settings": settings,
            "adoption_thresholds": rules.THRESHOLDS,
        },
    )
    checksum = sha256(path)
    verification = verify_validation_record(path, checksum, settings)
    sidecar = root / "validation-record-draft-evidence.json"
    write_json_atomic(
        sidecar,
        {
            "schema": "player_motion_validation_evidence_v1",
            "draft_name": path.name,
            "draft_sha256": checksum,
            "cli_verification": verification,
            "comparison_commit": formal["code_commit"],
            "comparison_code_sha256": formal["code_sha256"],
            "tuning_flags": formal["tuning_flags"],
            "reference": formal["reference"],
            "mask_arrays_relative_path": str(mask_hashes.relative_to(root)),
            "mask_arrays_sha256": sha256(mask_hashes),
            "evaluation_sources_sha256": {
                **formal["source_sha256"],
                Path(__file__).name: sha256(Path(__file__)),
                "turn3_eval/rules.py": sha256(Path(rules.__file__)),
            },
            "validation_summary_relative_path": str(table.relative_to(root)),
            "validation_summary_sha256": sha256(table),
            "configuration_set": list(NAMES),
            "omitted_E3": {
                "reason": "No supported persistent flip with preceding agreement in E0 validation",
                "supported": read(table)["rules"]["B_omission_still_supported"],
            },
            "factorial_cells": ["E0", "E2", "E5", "E6"],
            "bootstrap": {
                "replicates": REPLICATES,
                "seed": BOOTSTRAP_SEED,
                "pairing": {
                    "most": "clip",
                    "rejected_candidate_reprojection": "gap episode",
                },
            },
            "predicates": "Common noninferiority uses paired point differences; A superiority uses CI upper<0. "
            "Coverage requires CI lower>0 and paired rejected-candidate residual CI upper<=1 px. "
            "Use C2 if the 6- and 12-frame recovery tests and the C safety predicates pass.",
            "status": "draft awaiting reference merge parity and parent preregistration",
        },
    )
    return checksum, sha256(sidecar)


def write_table(path, summary):
    rows = []
    for name, data in summary.items():
        rows.append(
            {
                "condition": name,
                "heading_median_deg": data["heading_pooled_deg"]["formal"][0],
                "heading_p95_deg": data["heading_pooled_deg"]["formal"][1],
                "provisional_heading_median_deg": data["heading_pooled_deg"][
                    "provisional"
                ][0],
                "provisional_heading_p95_deg": data["heading_pooled_deg"][
                    "provisional"
                ][1],
                "fixed_reprojection_p95_px": data["common"]["fixed_point_p95_px"][
                    "value"
                ],
                "peak_abs_lag_p95_ms": data["lag_pooled_p95_ms"]["formal"],
                "amplitude_ratio_p10": data["common"]["turn_amplitude_p10_loss"][
                    "value"
                ],
                "quiet_acc_p95_rad_s2": data["kinematics"]["still_or_slow"][
                    "angular_acceleration_abs_rad_s2"
                ]["value"],
                "quiet_jerk_p95_rad_s3": data["kinematics"]["still_or_slow"][
                    "angular_jerk_abs_rad_s3"
                ]["value"],
                "mesh_coverage_pct": data["mesh_coverage_pct"]["value"],
                "natural_max_future_ms": data["future"]["natural_max_s"] * 1000,
                "all_max_future_ms": data["future"]["all_max_s"] * 1000,
            }
        )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    root = args.work
    formal_root = root / "turn3-formal"
    formal = read(formal_root / "metrics.json")
    baseline = receipts(root, "baseline", BASELINE_METRICS_SHA)
    e6_runs = receipts(root, "turn3-e6-cli")
    e6 = e6_runs["settings"]
    if (
        formal["split"] != "val"
        or len(formal["clip_ids"]) != 11
        or tuple(formal["configurations"]) != NAMES
    ):
        raise ValueError(
            "Expected the completed official 6-configuration validation run"
        )
    for key in (
        "split",
        "clip_ids",
        "benchmark_manifest_sha256",
        "evaluation_manifest_sha256",
        "faces_sha256",
        "code_sha256",
        "code_commit",
        "seed",
        "torch_threads",
        "device",
    ):
        if e6[key] != formal[key]:
            raise ValueError(f"E6 CLI differs in {key}")
    if e6["configurations"] != {"E6": formal["configurations"]["E6"]}:
        raise ValueError("E6 comparison runner used different parameters")
    clips = [
        read(formal_root / f"{Path(clip).name}.json") for clip in formal["clip_ids"]
    ]
    clip_copies(clips, baseline, e6_runs)
    array_files = [
        formal_root / f"{Path(clip).name}.npz" for clip in formal["clip_ids"]
    ]
    summary, draw = summarize(clips, array_files)
    turn2 = read(root / "turn2/summary.json", TURN2_SUMMARY_SHA)
    recovery = rules.compare_recovery(clips, draw)
    verdicts = rules.apply_rules(summary, turn2, recovery)
    report = {
        "split": "val",
        "clip_ids": formal["clip_ids"],
        "conditions": summary,
        "rules": verdicts,
        "reference": formal["reference"],
        "reference_masks": {
            key: sum(clip[key] for clip in clips)
            for key in (
                "heading_score_mask_rows",
                "common_heading_frames",
                "old_reference_strong",
                "old_common_heading_frames",
                "old_mask_retained",
                "old_mask_removed",
                "old_mask_added",
                "strong_turns",
                "provisional_strong_turns",
            )
        },
        "d0_jumps": [r for c in clips for r in c["jumps"]],
        "factorial_interaction": interaction(clips, draw),
        "E6_API": {
            "clips": len(clips),
            "refinements_and_readbacks_matched": True,
            "elapsed_s": e6["elapsed_s"],
            "metrics_sha256": sha256(e6_runs["directory"] / "metrics.json"),
        },
        "formal_scoring_elapsed_s": formal["elapsed_s"],
        "reused": {
            "turn1": {
                "sha256": BASELINE_METRICS_SHA,
                "metrics": "synthetic future and broad artificial cases for fixed configs E0/E4; E2 window duration unchanged",
            },
            "turn2": {
                "sha256": TURN2_SUMMARY_SHA,
                "metrics": "same-frame rejected placement diagnostics and gate pass rates",
            },
        },
    }
    result = root / "turn3-validation-summary.json"
    write_json_atomic(result, json_value(report))
    write_table(root / "turn3-comparison.csv", summary)
    a, b = build_draft(root, formal, result, formal_root / "heading-array-sha256.json")
    print(
        f"A {verdicts['A_candidate']}, C {verdicts['C_candidate']}, E6 future {verdicts['E6_future_pass']}"
    )
    print(f"Draft {a}; evidence {b}")


if __name__ == "__main__":
    main()
