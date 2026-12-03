"""Join the C14 reference and pilot sensitivity for the tolerance discussion."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from typing import Any

from pilot import REFERENCE, RUN, Condition, _control_gate

MODES = ("gt", "hybrid", "auto")
BOUNDARIES = ("oracle_clip", "observed")
CellIndex = dict[str, dict[str, dict[str, Any]]]
SHIFT_FIELDS = (
    "max_abs_value", "max_abs_bounds", "max_abs_denominator", "paired_values",
    "available_delta_pp", "reference_cells", "changed_estimate_kind", "lost_keys", "gained_keys",
)
GEOMETRY_FIELDS = (
    "geometry.contact_height_m", "geometry.incoming_speed_mps", "geometry.outgoing_speed_mps",
    "net_crossings.z_center_m", "net_crossings.net_clearance_bottom_m", "net_crossings.time_s",
    "geometry.landing_depth_m", "geometry.landing_course", "geometry.landing_lane",
    "shots.player", "shots.pair",
)


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def value_range(values: list[float]) -> list[float] | None:
    return [min(values), max(values)] if values else None


def v6_reference(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    oracle = json.loads(path.read_bytes())["oracle"]
    metrics = {**oracle["metrics"], **oracle["diagnostic_metrics"]}
    indexed: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for metric, row in (
        *((name, row) for name, group in metrics.items() for row in group["cells"]),
        *((row["metric_id"], row) for row in oracle["non_common_cells"]),
    ):
        for mode, record in row["cells"].items():
            indexed[metric][mode].append({
                **record,
                "label": row["subject_id"] if row["subject_type"] == "team" and not row["filters"] else None,
            })
    result = {}
    for name, modes in indexed.items():
        result[name] = {}
        for mode, values in modes.items():
            kinds = Counter(cell["estimate_kind"] for cell in values)
            result[name][mode] = {
                "value_range": value_range([cell["value"] for cell in values if cell["value"] is not None]),
                "denominator_range": value_range([cell["denominator"] for cell in values]),
                "team_values": {
                    row["label"]: {
                        key: row[key] for key in ("value", "lower_bound", "upper_bound", "denominator")
                    }
                    for row in values if row["label"] is not None
                },
                "available_cells": len(values) - kinds["unavailable"],
                "cells": len(values),
                "available_pct": round(100 * (1 - kinds["unavailable"] / len(values)), 3),
                "estimate_kinds": dict(kinds),
            }
    return metrics, result


def release_changes() -> dict[str, Any]:
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    denominators: dict[tuple[str, str], list[float]] = defaultdict(list)
    for mode in MODES:
        for path in sorted(REFERENCE.glob(f"v5-v6-{mode}-*.csv")):
            with path.open(newline="") as file:
                for row in csv.DictReader(file):
                    key = (row["metric"], mode)
                    if row["delta.value"]:
                        values[key].append(float(row["delta.value"]))
                    if row["delta.denominator"]:
                        denominators[key].append(float(row["delta.denominator"]))
    result: dict[str, dict[str, Any]] = defaultdict(dict)
    with (REFERENCE / "v5-v6-by-metric.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            mode, metric = row["mode"], row["metric"]
            key = (metric, mode)
            result[metric][mode] = {
                "value_delta_range": value_range(values[key]),
                "paired_values": len(values[key]),
                "denominator_delta_range": value_range(denominators[key]),
                "available_delta_pp": round(100 * float(row["delta.denominator_available_rate"]), 3)
                if row["delta.denominator_available_rate"] else None,
                "changed_cells": int(row["changed_cells_excluding_reasons"]),
            }
    return result


def cell_shifts(
    base: dict[str, dict[str, Any]], changed: dict[str, dict[str, Any]], scale: int,
) -> dict[str, Any]:
    fixed = base.keys()
    all_keys = fixed | changed.keys()
    supports = Counter()
    max_shift: dict[str, float] = {}
    for key in all_keys:
        left, right = base.get(key, {}).get("value", {}), changed.get(key, {}).get("value", {})
        supports["reference_available"] += left.get("estimate_kind") not in (None, "unavailable")
        supports["condition_available_on_reference_keys"] += (
            key in fixed and right.get("estimate_kind") not in (None, "unavailable")
        )
        supports["changed_estimate_kind"] += left.get("estimate_kind") != right.get("estimate_kind")
        for field in ("value", "denominator", "lower_bound", "upper_bound"):
            a, b = left.get(field), right.get(field)
            if a is not None and b is not None:
                supports[f"paired_{field}"] += 1
                difference = abs(a - b) * (1 if field == "denominator" else scale)
                max_shift[field] = max(max_shift.get(field, 0.0), difference)
    return {
        "max_abs_value": max_shift.get("value"),
        "max_abs_bounds": max(
            (max_shift[k] for k in ("lower_bound", "upper_bound") if k in max_shift),
            default=None,
        ),
        "max_abs_denominator": max_shift.get("denominator"),
        "paired_values": supports["paired_value"],
        "available_delta_pp": (
            100 * (supports["condition_available_on_reference_keys"] - supports["reference_available"]) / len(fixed)
            if fixed else None
        ),
        "reference_cells": len(fixed),
        "changed_estimate_kind": supports["changed_estimate_kind"],
        "lost_keys": len(fixed - changed.keys()),
        "gained_keys": len(changed.keys() - fixed),
    }


def combine_pairs(
    base_and_changed: list[tuple[CellIndex, CellIndex]], kinds: dict[str, int],
) -> dict[str, Any]:
    result = {}
    for metric, scale in kinds.items():
        shifts = [cell_shifts(left[metric], right[metric], scale) for left, right in base_and_changed]
        result[metric] = {
            field: value_range([round(item[field], 5) for item in shifts if item[field] is not None])
            for field in SHIFT_FIELDS
        }
    return result


def _case_index(out: Path, case: Condition) -> dict[str, CellIndex]:
    document, _ = _read_case(out, case)
    return document["indexes"]


def _read_case(out: Path, case: Condition) -> tuple[dict[str, Any], str]:
    raw = (out / f"{case.label}.json").read_bytes()
    document = json.loads(raw)
    if Condition(**document["condition"]) != case:
        raise ValueError(f"Pilot result differs from its registered case: {case.label}")
    return document, sha256(raw).hexdigest()


def _median(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    return round(median(values), 5) if values else None


def condition_receipts(out: Path, destination: Path) -> None:
    plan = json.loads((RUN / "conditions.json").read_bytes())
    cases = [
        Condition(axis, 0, seed)
        for axis in ("B-control", "E-control")
        for seed in plan["control_seeds"]
    ]
    cases.extend(
        Condition(axis, strength, seed)
        for axis, strengths in plan["levels"].items()
        for strength in strengths
        for seed in plan["intervention_seeds"]
    )
    results = []
    for case in cases:
        doc, raw_digest = _read_case(out, case)
        rows = list(doc["diagnostic_by_clip"].values())
        trajectories = [row["ball_3d"] for row in rows if "ball_3d" in row]
        contacts = {
            kind: {
                field: sum(row["contact_evaluation"][kind][field] for row in rows)
                for field in (
                    "tp", "fp", "fn", "fn_outside_detector_coverage",
                    "prediction_outside_reference_coverage",
                )
            }
            for kind in ("shot", "bounce", "net")
        }
        tp, fp, fn = (sum(counts[name] for counts in contacts.values()) for name in ("tp", "fp", "fn"))
        result = {
            "axis": case.axis,
            "strength": case.strength,
            "seed": case.seed,
            "clips": len(rows),
            "condition_sha256": doc["condition_sha256"],
            "raw_result_sha256": raw_digest,
            "seconds": round(doc["seconds"], 3),
            **{
                field: sum(row[field] for row in rows) if field in rows[0] else None
                for field in (
                    "native_pixels", "removed_by_condition", "outside_image", "remaining_pixels",
                    "source_contacts", "edited", "ineligible", "collisions", "eligible_contacts",
                )
            },
            "pixel_error_clip_p90_median_fhd_px": _median(rows, "pixel_error_p90_fhd_px"),
            "reprojection_clip_p90_median_px": _median(rows, "reprojection_p90_px"),
            "position_error_clip_p90_median_m": _median(trajectories, "position_p90_m"),
            "original_3d_valid": sum(row["original_valid"] for row in trajectories) if trajectories else None,
            "edited_3d_valid": sum(row["edited_valid"] for row in trajectories) if trajectories else None,
            "lost_3d_frames": sum(row["lost"] for row in trajectories) if trajectories else None,
            "shift_clip_p90_median_ms": _median(rows, "ms_shift_p90"),
            "event_f1_at_2_frames": round(2 * tp / (2 * tp + fp + fn), 5) if tp or fp or fn else None,
            "event_counts_by_kind": compact(contacts),
        }
        for boundary, report in doc["reports"].items():
            availability = report["coverage"]
            result.update({
                f"{boundary}.points": report["points"],
                f"{boundary}.resolved_winner_teams": report["resolved_winners"],
                f"{boundary}.scores_after_available": availability["points.score_after_json"]["available"],
                f"{boundary}.snapshots": report["statistic_rows"],
                f"{boundary}.geometry_availability": compact({
                    field: [availability[field]["available"], availability[field]["total"]]
                    for field in GEOMETRY_FIELDS
                }),
            })
        results.append(result)
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


def pilot_changes(
    out: Path, kinds: dict[str, int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = json.loads((RUN / "conditions.json").read_bytes())
    noise: dict[str, dict[str, Any]] = defaultdict(dict)
    effects: dict[str, dict[str, Any]] = defaultdict(dict)
    controls = {}
    for control in ("B-control", "E-control"):
        samples = [_case_index(out, Condition(control, 0, seed)) for seed in plan["control_seeds"]]
        controls[control] = samples[0]
        for boundary in BOUNDARIES:
            compare = [(a[boundary], b[boundary]) for a, b in combinations(samples, 2)]
            for metric, entries in combine_pairs(compare, kinds).items():
                noise[metric][f"{control}/{boundary}"] = entries
    for axis, strengths in plan["levels"].items():
        for strength in strengths:
            conditions = [Condition(axis, strength, seed) for seed in plan["intervention_seeds"]]
            cases = [_case_index(out, case) for case in conditions]
            control = controls[conditions[0].control]
            for boundary in BOUNDARIES:
                paired = [(control[boundary], case[boundary]) for case in cases]
                effects_by_seed = combine_pairs(paired, kinds)
                seed_spread = combine_pairs([(a[boundary], b[boundary]) for a, b in combinations(cases, 2)], kinds)
                for metric, entries in effects_by_seed.items():
                    entries["seed_spread_value"] = seed_spread[metric]["max_abs_value"]
                    effects[metric][f"{axis} {strength:g}/{boundary}"] = entries
    return noise, effects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases-out", type=Path)
    args = parser.parse_args()
    _control_gate(args.control)
    metrics, reference = v6_reference(args.control / "comparison.json")
    changes = release_changes()
    kinds = {name: 100 if spec["value_kind"] == "rate" else 1 for name, spec in metrics.items()}
    if len(metrics) != 32:
        raise ValueError("Expected the full C14 metric catalogue")
    noise, effects = pilot_changes(args.pilot, kinds)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow((
            "統計", "比較差の単位", "V6参照値・分母・算出可能率", "C14 V5→V6差（率の値は比率）",
            "無介入seedの揺らぎ", "予備測定の変化", "許容誤差", "必要coverage", "誤確定率の上限",
        ))
        for name, spec in sorted(metrics.items()):
            current, previous = reference.get(name, {}), changes.get(name, {})
            unit = "pp" if kinds[name] == 100 else "打/point" if name.startswith("rally.") else spec["unit"]
            writer.writerow((
                name, unit,
                compact(current), compact(previous),
                compact({key: [row[field] for field in SHIFT_FIELDS] for key, row in noise[name].items()}),
                compact({
                    key: [row[field] for field in (*SHIFT_FIELDS, "seed_spread_value")]
                    for key, row in effects[name].items()
                }),
                "", "", "",
            ))
    if args.cases_out is not None:
        condition_receipts(args.pilot, args.cases_out)


if __name__ == "__main__":
    main()
