"""Summarise how well disjoint camera pairs agree on each contact form candidate."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

GROUPS = {
    "all": None, "forehand": ("groundstroke_forehand",), "backhand": ("groundstroke_backhand",),
    "serve": ("serve_overhead",), "underhand_serve": ("serve_underhand",),
    "volley": ("volley_forehand", "volley_backhand", "volley_center"), "smash": ("smash",),
}
MIN_CONTACTS = 10
# Players stand around the baselines and the service lines; one metre is hip height.
PLACES = np.array([[0.0, y, 1.0] for y in (-11.0, -5.0, 5.0, 11.0)])


def ranks(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values)).astype(float)


def summary(rows: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    values = np.array([row["all"][name] for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MIN_CONTACTS:
        return None
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    differences, correlations, pairs = [], [], []
    for split in range(3):
        first, second = (np.array([row["splits"][split][half][name] for row in rows], dtype=float) for half in (0, 1))
        both = np.isfinite(first) & np.isfinite(second)
        if both.sum() < MIN_CONTACTS:
            continue
        pairs.append(int(both.sum()))
        differences.append(round(float(np.median(np.abs(first[both] - second[both]))), 3))
        correlations.append(round(float(np.corrcoef(ranks(first[both]), ranks(second[both]))[0, 1]), 2))
    return {
        "contacts": len(values), "median": round(float(median), 3), "iqr": round(float(q3 - q1), 3),
        "pair_contacts": pairs, "pair_median_abs_difference": differences, "pair_rank_correlation": correlations,
    }


def ball_error(contacts: list[dict[str, Any]]) -> dict[str, Any]:
    """The accepted fits' own error estimates, which the camera pairs share and cannot show."""
    fits = [contact["quality_json"]["contact"] for contact in contacts]
    errors = np.array([fit["fit"]["error_xyz_m"] for fit in fits if fit["fit_missing_reason"] is None], dtype=float)
    return {
        "contacts": len(errors),
        "median_xyz": np.round(np.median(errors, axis=0), 3).tolist(),
        "p90_xyz": np.round(np.percentile(errors, 90, axis=0), 3).tolist(),
    }


def smallest_difference(found: dict[str, Any]) -> dict[str, float]:
    """The worst disagreement of a pair, with the ball's own error where the ball is part of the measure."""
    measures, error = found["measures"], found["ball_error_m"]
    axis = {"side_m": 0, "front_m": 1}
    result = {"height_m": error["p90_xyz"][2]}
    for name in ("front_m", "side_m", "speed_mps", "forward_speed_mps", "trunk_lean_deg", "knee_flexion_deg"):
        if differences := measures[name]["pair_median_abs_difference"]:
            ball = error["median_xyz"][axis[name]] if name in axis else 0.0
            result[name] = round(float(np.hypot(max(differences), ball)), 3)
    return result


def ray_angles(match: Path) -> dict[str, list[int]]:
    """Smallest and largest angle between two cameras' rays to a player. Near 180 degrees fixes no depth."""
    [metadata] = (match / "clips" / "clip_000" / "scene" / "exports").glob("*/scene.metadata.json")
    fits = json.loads(metadata.read_text(encoding="utf-8"))["court_reference"]["camera_fits"]
    centers = [-np.asarray(fit["R"]).T @ np.asarray(fit["t"]).reshape(3) for fit in fits]
    rays = [(center - PLACES) / np.linalg.norm(center - PLACES, axis=1, keepdims=True) for center in centers]
    angles = {}
    for a, b in combinations(range(len(rays)), 2):
        degrees = np.degrees(np.arccos((rays[a] * rays[b]).sum(axis=1)))
        angles[f"{a}-{b}"] = [round(float(degrees.min())), round(float(degrees.max()))]
    return angles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-directory", type=Path, required=True)
    parser.add_argument("--contacts", type=Path, required=True)
    parser.add_argument("--measures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.measures.read_text(encoding="utf-8"))
    contacts = {contact["id"]: contact for contact in json.loads(args.contacts.read_text(encoding="utf-8"))}
    report: dict[str, Any] = {
        "contacts": len(rows), "camera_pair_ray_angle_deg": ray_angles(args.match_directory), "groups": {},
    }
    for group, subtypes in GROUPS.items():
        members = [row for row in rows if subtypes is None or row["subtype"] in subtypes]
        found = {name: summary(members, name) for name in rows[0]["all"]}
        report["groups"][group] = {
            "contacts": len(members), "ball_error_m": ball_error([contacts[row["id"]] for row in members]),
            "measures": {name: value for name, value in found.items() if value is not None},
        }
        report["groups"][group]["smallest_difference"] = smallest_difference(report["groups"][group])
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for group, found in report["groups"].items():
        print(f"== {group} ({found['contacts']}), ball error {found['ball_error_m']}")
        print(f"   smallest difference {found['smallest_difference']}")
        for name, value in found["measures"].items():
            print(f"{name:28s} n={value['contacts']:3d} median {value['median']:7.2f} IQR {value['iqr']:6.2f} "
                  f"| pairs |d| {value['pair_median_abs_difference']} r {value['pair_rank_correlation']}")


if __name__ == "__main__":
    main()
