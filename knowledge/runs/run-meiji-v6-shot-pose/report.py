"""Write aggregate evidence and compact figures for the V6 pose study."""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from measure import dump, json_file, robust_quantiles

SHOT_TYPES = {
    "groundstroke_forehand": "Forehand",
    "groundstroke_backhand": "Backhand",
    "volley_forehand": "Forehand volley",
    "volley_backhand": "Backhand volley",
    "smash": "Smash",
    "volley_center": "Centre volley",
    "serve_overhead": "Overhead serve",
    "serve_underhand": "Underhand serve",
}
FEATURES = {
    "trunk_lean_deg": "Trunk lean (deg)",
    "knee_flexion_deg": "Knee flexion (deg)",
    "shoulder_hip_twist_deg": "Shoulder–hip twist (deg)",
    "shoulder_rotation_deg": "Shoulder rotation (deg)",
    "ankle_excursion_m": "Ankle excursion (m)",
    "ball_above_pelvis_m": "Ball height above pelvis (m)",
    "ball_pelvis_xy_m": "Ball–pelvis ground distance (m)",
    "rotation_peak_ms": "Shoulder rotation peak (ms)",
}
V1_LIMITS = {"trunk_lean_deg": 8.0, "knee_flexion_deg": 12.0}
OUTCOME_GROUPS = ("success", "miss", "unknown")


def quantiles(values, q=(25, 50, 75)):
    return [
        round(x, 4) if x is not None else None
        for x in robust_quantiles([value for value in values if value is not None], q)
    ]


def candidate_v1(feature, detail):
    return (
        detail is not None
        and detail["all_anchors"]
        and detail["anchor_max_delta"] <= V1_LIMITS[feature]
    )


def feature_summary(rows, name):
    detail = [row["features"].get(name) for row in rows]
    measurable = [item for item in detail if item is not None]
    value_count = sum(item["value"] is not None for item in measurable)
    summary = {
        "raw": sum(item["raw_available"] for item in measurable),
        "screened": value_count,
        "whole_contact_range": sum(item["all_anchors"] for item in measurable),
        "holds": dict(
            Counter(
                item["hold"] if item is not None else row["pose_hold"]
                for row, item in zip(rows, detail, strict=True)
                if item is None or item["hold"] is not None
            )
        ),
    }
    for key in (
        "anchor_max_delta",
        "weak_view_frac",
        "jitter_p90",
        "reprojection_p90_px",
    ):
        summary[f"{key}_p50_p90"] = quantiles(
            (item[key] for item in measurable), (50, 90)
        )
    for group in OUTCOME_GROUPS[:2]:
        subset = [
            (row, item)
            for row, item in zip(rows, detail, strict=True)
            if row["group"] == group and item is not None and item["value"] is not None
        ]
        summary[group] = {
            "n": len(subset),
            "clips": len({row["clip"] for row, _ in subset}),
            "p25_p50_p75": quantiles(item["value"] for _, item in subset),
        }
        if name in V1_LIMITS:
            stable = [(row, item) for row, item in subset if candidate_v1(name, item)]
            summary[group]["v1"] = {
                "n": len(stable),
                "clips": len({row["clip"] for row, _ in stable}),
                "p25_p50_p75": quantiles(item["value"] for _, item in stable),
            }
    if name in V1_LIMITS:
        summary["v1_total"] = sum(candidate_v1(name, item) for item in measurable)
    return summary


def camera_summary(rows):
    camera_rows = [item for row in rows for item in row.get("cameras", {}).values()]
    summary = {}
    for position in ("near", "far"):
        relevant = [item for item in camera_rows if item["range"] == position]
        counts = sum(item["valid_joints"] for item in relevant)
        observed = sum(item["observed_joints"] for item in relevant)
        residuals = [x for item in relevant for x in item["residuals_px"]]
        summary[position] = {
            "valid_joints": counts,
            "observed_joints": observed,
            "residual_px_p50_p90": quantiles(residuals, (50, 90)),
        }
    return summary


def summarize(rows):
    knees = [
        row["smpl_coco_knee_delta_deg"]
        for row in rows
        if row.get("smpl_coco_knee_delta_deg") is not None
    ]
    return {
        "n": len(rows),
        "outcomes": {
            group: sum(row["group"] == group for row in rows)
            for group in OUTCOME_GROUPS
        },
        "outcome_evidence": dict(Counter(row["outcome_evidence"] for row in rows)),
        "pose_holds": dict(
            Counter(row["pose_hold"] for row in rows if row["pose_hold"])
        ),
        "ball_valid": sum(row.get("ball_valid_at_contact", False) for row in rows),
        "smpl_valid": sum(row.get("smpl_valid_at_contact", False) for row in rows),
        "smpl_coco_knee_delta_deg": {
            "n": len(knees),
            "p50_p90": quantiles(knees, (50, 90)),
        },
        "frame_uncertainty": dict(Counter(row["frame_uncertainty"] for row in rows)),
        "camera_audit_at_contact": camera_summary(rows),
        "features": {name: feature_summary(rows, name) for name in FEATURES},
    }


def figure_quality(summary, path):
    rows = [(key, title) for key, title in SHOT_TYPES.items()]
    rates = np.array(
        [
            [
                summary[key]["features"][f]["whole_contact_range"] / summary[key]["n"]
                for f in FEATURES
            ]
            for key, _ in rows
        ]
    )
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    im = ax.imshow(rates, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(FEATURES)), FEATURES.values(), rotation=31, ha="right")
    ax.set_yticks(range(len(rows)), [title for _, title in rows])
    ax.set_title("Feature calculable at every plausible contact frame")
    for i, (key, _) in enumerate(rows):
        n = summary[key]["n"]
        for j, feature in enumerate(FEATURES):
            count = summary[key]["features"][feature]["whole_contact_range"]
            ax.text(
                j,
                i,
                f"{count}/{n}",
                ha="center",
                va="center",
                color="white" if rates[i, j] > 0.65 else "#24364b",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, format="{x:.0%}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_outcomes(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, layout="constrained")
    for ax, feature in zip(axes, V1_LIMITS, strict=True):
        for i, key in enumerate(SHOT_TYPES):
            row = summary[key]
            for group, marker, color, offset in (
                ("success", "o", "#155986", -0.13),
                ("miss", "D", "#9d3b26", 0.13),
            ):
                result = row["features"][feature][group]["v1"]
                n = result["n"]
                lo, mid, hi = result["p25_p50_p75"]
                y = i + offset
                if n >= 5 and result["clips"] >= 5:
                    ax.errorbar(
                        mid,
                        y,
                        xerr=[[mid - lo], [hi - mid]],
                        fmt=marker,
                        color=color,
                        capsize=3,
                        markersize=5,
                    )
                ax.text(
                    1.03,
                    y,
                    f"{n}/{row['outcomes'][group]}",
                    color=color,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=8,
                )
        ax.set_yticks(range(len(SHOT_TYPES)), SHOT_TYPES.values())
        ax.set_ylim(len(SHOT_TYPES) - 0.5, -0.5)
        ax.set_xlabel(FEATURES[feature])
        ax.grid(axis="x", alpha=0.22)
        ax.set_title("Available / labelled", loc="right", fontsize=9)
        ax.margins(x=0.15)
    fig.suptitle(
        "Successful contacts (blue) and errors (rust)\n"
        "Median and interquartile range shown for groups with at least five points"
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(source, output):
    data = json_file(source)
    rows = data["rows"]
    grouped = {
        key: summarize([row for row in rows if row["shot_type"] == key])
        for key in SHOT_TYPES
    }
    dump(
        output / "summary.json",
        {
            "version": data["version"],
            "inputs": data["inputs"],
            "all": summarize(rows),
            "by_shot_type": grouped,
            "v1_exploratory_anchor_limits": V1_LIMITS,
        },
    )
    figure_quality(grouped, output / "coverage.png")
    figure_outcomes(grouped, output / "comparison.png")
    print(f"Wrote aggregate summary and 2 figures in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.shots, args.output)
