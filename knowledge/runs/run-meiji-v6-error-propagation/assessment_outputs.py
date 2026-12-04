"""Summarize measured coordinates, threshold decisions, and empirical ranges."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from assessment_rules import choose_levels, fraction_record, joint_status, pass_interval
from pilot import Condition

Row = dict[str, Any]
FAMILIES = (
    "point_results",
    "shots",
    "landing",
    "service_rates",
    "return_rates",
    "score_rates",
    "score_confirmation",
)


def event_metrics(
    diagnostics: Mapping[str, Row], measurements: Mapping[str, Row]
) -> Row:
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    frame_offsets: dict[str, list[int]] = defaultdict(list)
    ms_offsets: dict[str, list[float]] = defaultdict(list)
    for name in sorted(measurements):
        for kind, row in diagnostics[name]["contact_evaluation"].items():
            for label in (kind, "all"):
                frame_offsets[label].extend(row["offset_frames"])
                ms_offsets[label].extend(
                    1000 * offset / measurements[name]["fps"]
                    for offset in row["offset_frames"]
                )
                groups[label].update(
                    {key: value for key, value in row.items() if key != "offset_frames"}
                )
    return {
        kind: {
            "counts": dict(counts),
            "precision": fraction_record(counts["tp"], counts["tp"] + counts["fp"]),
            "recall": fraction_record(counts["tp"], counts["tp"] + counts["fn"]),
            "f1": fraction_record(
                2 * counts["tp"], 2 * counts["tp"] + counts["fn"] + counts["fp"]
            ),
            "abs_offset_p90_frames": float(
                np.percentile(np.abs(frame_offsets[kind]), 90)
            )
            if frame_offsets[kind]
            else None,
            "abs_offset_p90_ms": float(np.percentile(np.abs(ms_offsets[kind]), 90))
            if ms_offsets[kind]
            else None,
        }
        for kind, counts in sorted(groups.items())
    }


def measured_coordinates(document: Row, split: str, clips: Sequence[str]) -> Row:
    diagnostics = document["diagnostic_by_clip"]
    selected = {name: document["measurements_by_clip"][name] for name in clips}
    events = event_metrics(diagnostics, selected)
    missing_3d = fraction_record(
        sum(row["lost_frames"] for row in selected.values()),
        sum(row["valid_before"] for row in selected.values()),
    )
    missing_2d = None
    if all("native_pixels" in diagnostics[name] for name in clips):
        original = sum(diagnostics[name]["native_pixels"] for name in clips)
        missing_2d = fraction_record(
            original - sum(diagnostics[name]["remaining_pixels"] for name in clips),
            original,
        )
    pooled = document["pooled_distributions"][split]
    return {
        "pixel_p90_fhd_px": pooled.get("pixel_error_fhd_px", {}).get("p90"),
        "ball_position_p90_m": pooled["ball_position_error_m"]["p90"],
        "reprojection_p90_px": pooled.get("reprojection_px", {}).get("p90"),
        "missing_2d_pct": missing_2d["pct"] if missing_2d is not None else None,
        "missing_3d_pct": missing_3d["pct"],
        "missing_2d": missing_2d,
        "missing_3d": missing_3d,
        "event_precision_pct": events["all"]["precision"]["pct"],
        "event_recall_pct": events["all"]["recall"]["pct"],
        "event_f1_pct": events["all"]["f1"]["pct"],
        "event_offset_p90_ms": events["all"]["abs_offset_p90_ms"],
        "events": events,
    }


COORDINATES = {
    "B1": ("pixel_p90_fhd_px", "ball_position_p90_m"),
    "B2": ("missing_2d_pct",),
    "B4": ("ball_position_p90_m",),
    "B5": ("missing_3d_pct",),
    "E1": ("event_precision_pct", "event_recall_pct", "event_f1_pct"),
    "E2": ("event_precision_pct", "event_recall_pct", "event_f1_pct"),
    "E4": (
        "event_precision_pct",
        "event_recall_pct",
        "event_f1_pct",
        "event_offset_p90_ms",
    ),
}
AXIS_LABELS = {
    "pixel_p90_fhd_px": "2D error p90 (FHD px)",
    "ball_position_p90_m": "3D error p90 (m)",
    "missing_2d_pct": "New 2D missing (%)",
    "missing_3d_pct": "New 3D missing (%)",
    "event_precision_pct": "Event precision (%)",
    "event_recall_pct": "Event recall (%)",
    "event_f1_pct": "Event F1 (%)",
    "event_offset_p90_ms": "Absolute event offset p90 (ms)",
}


def variation(values: Sequence[float | None]) -> Row:
    finite = [value for value in values if value is not None]
    return {
        "median": median(finite) if finite else None,
        "minimum": min(finite, default=None),
        "maximum": max(finite, default=None),
        "available_seeds": len(finite),
    }


def summarize_levels(
    settings: Row, assessment: Mapping[tuple[str, str, str], Row]
) -> Row:
    levels = []
    families = []
    ranges = []
    selections = {}
    for axis, strengths in settings["levels"].items():
        control_axis = Condition(axis, 0, 42).control
        for boundary in settings["boundary_kinds"]:
            for split in ("development", *settings["development_split_counts"]):
                for family in ("all", *FAMILIES):
                    verdicts = []
                    for strength in strengths:
                        conditions = [
                            assessment[
                                (Condition(axis, strength, seed).label, boundary, split)
                            ]
                            for seed in settings["seeds"]
                        ]
                        applicable = [
                            check
                            for condition in conditions
                            for check in condition["checks"]
                            if family == "all" or check["family"] == family
                        ]
                        status = joint_status(applicable)
                        verdicts.append((strength, status))
                        coords = {
                            key: variation(
                                [condition["measured"][key] for condition in conditions]
                            )
                            for key in COORDINATES[axis]
                        }
                        levels.append(
                            {
                                "axis": axis,
                                "strength": strength,
                                "boundary": boundary,
                                "split": split,
                                "family": family,
                                "status": status,
                                "coordinates": coords,
                                "applicable": sum(
                                    check["applicable"] for check in applicable
                                ),
                                "failed": sorted(
                                    {
                                        check["metric"] + "/" + check["criterion"]
                                        for check in applicable
                                        if check["status"] == "fail"
                                    }
                                ),
                                "undetermined_applicable": sorted(
                                    {
                                        check["metric"] + "/" + check["criterion"]
                                        for check in applicable
                                        if check["status"] == "undetermined"
                                        and check["applicable"]
                                    }
                                ),
                            }
                        )
                        if family == "all":
                            by_criterion = defaultdict(list)
                            for check in applicable:
                                by_criterion[
                                    check["metric"], check["criterion"]
                                ].append(check)
                            for (metric, criterion), checks in sorted(
                                by_criterion.items()
                            ):
                                families.append(
                                    {
                                        "axis": axis,
                                        "strength": strength,
                                        "boundary": boundary,
                                        "split": split,
                                        "metric": metric,
                                        "criterion": criterion,
                                        "status": joint_status(checks),
                                        "value": variation(
                                            [check["value"] for check in checks]
                                        ),
                                        "support": variation(
                                            [check["support"] for check in checks]
                                        ),
                                    }
                                )
                    interval = pass_interval(verdicts)
                    measured = {
                        level["strength"]: level["coordinates"]
                        for level in levels
                        if (
                            level["axis"],
                            level["boundary"],
                            level["split"],
                            level["family"],
                        )
                        == (axis, boundary, split, family)
                    }
                    ranges.append(
                        {
                            "axis": axis,
                            "boundary": boundary,
                            "split": split,
                            "family": family,
                            **interval,
                            "last_pass_measured": measured.get(
                                interval["last_contiguous_pass"]
                            ),
                            "first_nonpass_measured": measured.get(
                                interval["first_nonpass"]
                            ),
                            "first_fail_measured": measured.get(interval["first_fail"]),
                        }
                    )
                    if (
                        family == "all"
                        and split == "development"
                        and boundary == settings["primary_boundary"]
                    ):
                        selections[axis] = {
                            **choose_levels(verdicts),
                            "control": control_axis,
                            "ordered_statuses": [
                                [strength, status] for strength, status in verdicts
                            ],
                        }
    return {
        "levels": levels,
        "criteria_by_level": families,
        "ranges": ranges,
        "selection": selections,
    }


def write_csv(path: Path, records: Sequence[Row]) -> None:
    if not records:
        raise ValueError(f"No observations for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        fields = list(dict.fromkeys(key for record in records for key in record))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def plot(
    output: Path, assessment: Mapping[tuple[str, str, str], Row], settings: Row
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for axis, strengths in settings["levels"].items():
        coords = COORDINATES[axis]
        fig, plots = plt.subplots(
            len(FAMILIES),
            len(coords),
            figsize=(3.1 * len(coords) + 1, 10.1),
            squeeze=False,
            layout="constrained",
        )
        for r, family in enumerate(FAMILIES):
            for c, coord in enumerate(coords):
                chart = plots[r, c]
                chart.axhline(1, linewidth=0.8, color="#777777", linestyle="--")
                for seed in settings["seeds"]:
                    points = []
                    for strength in (0, *strengths):
                        condition = Condition(axis, strength, seed)
                        label = (
                            condition.label
                            if strength
                            else Condition(condition.control, 0, seed).label
                        )
                        outcome = assessment[(label, "observed", "development")]
                        measured = outcome["measured"][coord]
                        checks = [
                            row for row in outcome["checks"] if row["family"] == family
                        ]
                        ratios = [
                            (100 - check["value"]) / (100 - check["limit"])
                            if check["criterion"] == "coverage"
                            else check["value"] / check["limit"]
                            for check in checks
                            if check["value"] is not None
                        ]
                        status = joint_status(checks)
                        if measured is None:
                            points.append((None, None))
                            continue
                        value = max(ratios, default=None)
                        points.append((measured, value))
                        color, marker = {
                            "pass": ("#146c61", "o"),
                            "fail": ("#b24231", "s"),
                            "undetermined": ("#5e6270", "x"),
                        }[status]
                        if value is not None:
                            chart.scatter(
                                measured, value, c=color, marker=marker, s=20, zorder=3
                            )
                        else:
                            chart.scatter(
                                measured,
                                0.07,
                                transform=chart.get_xaxis_transform(),
                                c=color,
                                marker=marker,
                                s=17,
                            )
                    for left, right in zip(points, points[1:], strict=False):
                        if None not in (*left, *right):
                            chart.plot(
                                [left[0], right[0]],
                                [left[1], right[1]],
                                c="#a9adb7",
                                linewidth=0.55,
                                alpha=0.65,
                            )
                if c == 0:
                    chart.set_ylabel(family.replace("_", " "))
                if r == len(FAMILIES) - 1:
                    chart.set_xlabel(AXIS_LABELS[coord])
        fig.suptitle(
            f"{axis}  |  observed development\nWorst measured fraction of the tolerance in each family. "
            "Line at 1 is the limit. Crosses at the bottom indicate no value.",
            fontsize=10,
        )
        fig.savefig(output / f"sensitivity-{axis}.png", dpi=130)
        plt.close(fig)
