"""Apply the parent adoption predicates to the pinned validation comparison."""

import numpy as np

from summarize_validation import BOOTSTRAP_SEED, REPLICATES, experiment

FUTURE_LIMIT_S = {"E1": 0, "E2": 0.067, "E4": 0.201, "E5": 0.251, "E6": 0.268}
COMMON_UPPER = {
    "heading_median_deg": 0.5,
    "heading_p95_deg": 1.0,
    "fixed_point_p95_px": 1.0,
    "turn_abs_peak_p95_frames": 1.0,
    "turn_amplitude_p10_loss": 0.10,
    "new_missing_turns": 0,
    "new_reversed_turns": 0,
    "new_missing_fixed_points": 0,
}
THRESHOLDS = {
    "heading_median_increase_max_deg": COMMON_UPPER["heading_median_deg"],
    "heading_p95_increase_max_deg": COMMON_UPPER["heading_p95_deg"],
    "fixed_reprojection_p95_increase_max_px": COMMON_UPPER["fixed_point_p95_px"],
    "turn_abs_peak_lag_p95_increase_max_native_frames": COMMON_UPPER[
        "turn_abs_peak_p95_frames"
    ],
    "turn_amplitude_ratio_p10_decrease_max": COMMON_UPPER["turn_amplitude_p10_loss"],
    "turn_lost_events_max": COMMON_UPPER["new_missing_turns"],
    "turn_new_direction_reversals_max": COMMON_UPPER["new_reversed_turns"],
    "new_missing_fixed_points_max": COMMON_UPPER["new_missing_fixed_points"],
    "primary_severe_difference_deg": 135,
    "primary_paired_delta_ci95_upper_strict_max": 0,
    "prohibited_fill_episodes_max": 0,
    "synthetic_prohibited_fill_frames_max": 0,
    "over_limit_fill_frames_max": 0,
    "outside_fill_changed_frames_max": 0,
    "fill_gap_limit_s_before_native_rounding": 0.20,
    "coverage_paired_gain_ci95_lower_strict_min_pp": 0,
    "C_paired_gate_torso_delta_ci95_upper_max_px": 1,
    "C_paired_fixed_p95_delta_ci95_upper_max_px": 1,
    "C2_root_p95_reduction_relative_min": 0.10,
    "C2_boundary_velocity_jump_p95_increase_max_m_s": 0.10,
    **{f"future_{name}_max_s": bound for name, bound in FUTURE_LIMIT_S.items()},
}


def bounds(samples):
    return np.percentile(samples, [2.5, 97.5]).tolist()


def ratio_bootstrap(n, base, denominator, draw):
    n, base, denom = [np.asarray(x, float) for x in (n, base, denominator)]
    sampled = denom[draw].sum(axis=1)
    return {
        "value": 100 * n.sum() / denom.sum(),
        "ci95": bounds(100 * n[draw].sum(axis=1) / sampled),
        "paired_delta": 100 * (n - base).sum() / denom.sum(),
        "paired_delta_ci95": bounds(100 * (n - base)[draw].sum(axis=1) / sampled),
        "frames": int(denom.sum()),
        "mesh_frames": int(n.sum()),
    }


def quantile(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def pooled_turn_loss(current, base):
    items = [
        (np.array(x), np.array(y)) for x, y in zip(current, base, strict=True) if len(x)
    ]
    if not items:
        return None
    draw = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(items), (REPLICATES, len(items))
    )
    # Compute the P10 in each paired sample, including its within-clip event counts.
    sampled = np.asarray(
        [
            [
                quantile(np.concatenate([items[i][k] for i in sample]), 10)
                for k in (0, 1)
            ]
            for sample in draw
        ]
    )
    candidate, reference = [
        quantile(np.concatenate([pair[k] for pair in items]), 10) for k in (0, 1)
    ]
    return {
        "value": candidate,
        "ci95": bounds(sampled[:, 0]),
        "paired_delta": reference - candidate,
        "paired_delta_ci95": bounds(sampled[:, 1] - sampled[:, 0]),
        "clips": len(items),
    }


def gate(stat, upper):
    passed = None if stat is None else stat["paired_delta"] <= upper + 1e-12
    return {"stats": stat, "upper": upper, "pass": passed}


def measured_bound(value, upper):
    return {"value": value, "upper": upper, "pass": value <= upper + 1e-12}


def reverse_counts(records, base):
    missing = reversed_turns = 0
    for raw, after in zip(base, records, strict=True):
        missing += raw["available"] and not after["available"]
        reversed_turns += (
            raw["available"]
            and after["available"]
            and raw["amplitude_ratio"] >= 0
            and after["amplitude_ratio"] < 0
        )
    return missing, reversed_turns


def compare_recovery(clips, draw):
    result = {}
    for n in (6, 12):
        label = f"all_missing/{n}"
        e4, e5 = [
            [clip["conditions"][method]["artificial_targeted"][label] for clip in clips]
            for method in ("E4", "E5")
        ]
        root4 = np.array([row["root_error_m"]["p95"] for row in e4])
        root5 = np.array([row["root_error_m"]["p95"] for row in e5])
        ratio = 1 - root5.mean() / root4.mean()
        velocity = experiment(
            [row["boundary_velocity_jump_m_s"]["p95"] for row in e5],
            [row["boundary_velocity_jump_m_s"]["p95"] for row in e4],
            draw,
        )
        result[str(n)] = {
            "C1_root_p95_m": float(root4.mean()),
            "C2_root_p95_m": float(root5.mean()),
            "root_reduction_relative": ratio,
            "root_reduction_relative_ci95": bounds(
                1 - root5[draw].mean(axis=1) / root4[draw].mean(axis=1)
            ),
            "paired_root_delta": experiment(root5, root4, draw),
            "root_pass": ratio >= THRESHOLDS["C2_root_p95_reduction_relative_min"],
            "boundary_velocity": gate(
                velocity, THRESHOLDS["C2_boundary_velocity_jump_p95_increase_max_m_s"]
            ),
        }
    return result


def apply_rules(summary, turn2, recovery):
    conditions = {}
    for name, data in summary.items():
        if name == "E0":
            continue
        conditions[name] = {
            "common": {
                key: gate(data["common"][key], upper)
                for key, upper in COMMON_UPPER.items()
            },
            "future": {
                **measured_bound(data["future"]["all_max_s"], FUTURE_LIMIT_S[name]),
                "ci95_s": data["future"]["clip_resampled_max_ci95_s"],
            },
        }
    for name in ("E1", "E2"):
        decision = conditions[name]
        decision["primary"] = {
            key: {"stats": stats, "pass": stats["paired_delta_ci95"][1] < 0}
            for key, stats in (
                ("severe_135_frames", summary[name]["severe_common"]["135"]["frames"]),
                ("heading_p95_deg", summary[name]["common"]["heading_p95_deg"]),
            )
        }
        decision["pass"] = (
            all(row["pass"] for row in decision["common"].values())
            and decision["future"]["pass"]
            and any(row["pass"] for row in decision["primary"].values())
        )
    for name in ("E4", "E5"):
        decision, data = conditions[name], summary[name]
        decision["fill"] = {
            key: {"stats": stats, **measured_bound(stats["value"], 0)}
            for key, stats in data["fill_counts"].items()
        }
        decision["coverage"] = {
            "stats": data["mesh_coverage_pct"],
            "pass": data["mesh_coverage_pct"]["paired_delta_ci95"][0] > 0,
        }
        decision["paired_reprojection"] = {}
        for metric in ("torso_gate_max_px", "fixed_p95_px"):
            evidence = turn2["gaps"]["rejected_candidate"][name][metric]
            decision["paired_reprojection"][metric] = {
                "stats": evidence,
                "pass": evidence["paired_delta_ci95_px"][1] <= 1.0,
            }
        decision["pass"] = (
            all(
                check["pass"]
                for group in ("common", "fill", "paired_reprojection")
                for check in decision[group].values()
            )
            and decision["future"]["pass"]
            and decision["coverage"]["pass"]
        )
    a = [name for name in ("E1", "E2") if conditions[name]["pass"]]
    e5_effect = all(
        row["root_pass"] and row["boundary_velocity"]["pass"]
        for row in recovery.values()
    )
    c = (
        "E5"
        if conditions["E5"]["pass"] and e5_effect
        else "E4"
        if conditions["E4"]["pass"]
        else "E0"
    )
    return {
        "conditions": conditions,
        "E5_vs_E4": recovery,
        "A_candidate": (a or ["E0"])[0] if len(a) <= 1 else a,
        "B_confirmed_reversals_E0": summary["E0"]["sustained_reversals"],
        "B_omission_still_supported": summary["E0"]["sustained_reversals"] == 0,
        "C_candidate": c,
        "C2_selection_criterion": e5_effect,
        "C_frames_without_rejected_candidate": turn2["gaps"][
            "missing_replay_candidates"
        ],
        "factorial_cells": ["E0", "E2", "E5", "E6"],
        "E6_future_pass": conditions["E6"]["future"]["pass"],
    }
