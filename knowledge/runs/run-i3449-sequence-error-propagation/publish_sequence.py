"""Publish C23 tables and figures from the sealed receipts and scored files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

from assessment_rules import joint_status

BUNDLE = Path(__file__).resolve().parent
C22 = BUNDLE.parent / "run-meiji-v6-error-propagation"
METHODS = {"C15": "annotation_point_rules_score_prefix.v2", "DP": "connected_dp"}
Row = dict[str, Any]


def load(path: Path, expected: str | None = None) -> Row:
    data = path.read_bytes()
    if expected is not None and sha256(data).hexdigest() != expected:
        raise ValueError(f"Recorded SHA-256 differs: {path}")
    return json.loads(data)


def write_table(path: Path, rows: Iterable[Row]) -> None:
    records = list(rows)
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def status(checks: Iterable[Row]) -> str:
    applicable = [check for check in checks if check["applicable"]]
    if not applicable:
        return "N"
    return {"pass": "P", "fail": "F", "undetermined": "U"}[joint_status(applicable)]


def criterion_text(check: Row) -> str:
    value = check["value"]
    return f"{status([check])}:{'' if value is None else format(value, '.8g')}:{check['support']}"


def fraction(row: Row) -> str:
    return f"{row['numerator']}/{row['denominator']}"


def score_columns(result: Row) -> Row:
    fields = {
        "coverage_control": "coverage_absolute_control",
        "coverage": "coverage_absolute",
        "retained": "coverage_relative",
        "accuracy_control": "absolute_control_accuracy",
        "accuracy": "absolute_trial_accuracy",
        "wrong_control": "absolute_control",
        "wrong": "absolute_trial",
        "introduced_wrong": "introduced_wrong",
    }
    summary = {
        f"{unit}/{short}": fraction(grade[key])
        for unit, grade in result["point_scores"].items()
        for short, key in fields.items()
    }
    for unit, grade in result["point_scores"].items():
        step = grade["one_control_confirmation_pp"]
        summary[f"{unit}/one_control_confirmation_pp"] = (
            "" if step is None else f"{step:.6g}"
        )
        summary[f"{unit}/unaligned_confirmed"] = grade["unaligned_confirmations"][
            "trial"
        ]
        summary[f"{unit}/without_reference"] = grade["confirmations_without_reference"][
            "trial"
        ]
    for source, row in result["point_scores"]["cause"]["by_source"].items():
        summary[f"cause/{source}/coverage"] = fraction(row["coverage_absolute"])
        summary[f"cause/{source}/wrong"] = fraction(row["absolute_trial"])
    detail = result["point_diagnostics"]["trial"]
    counts = detail["candidate_counts"]
    summary["score_candidate_contains"] = (
        f"{counts.get('score_candidate_contains_reference', 0)}/"
        f"{counts.get('scorable_score_candidates', 0)}"
    )
    summary["score_stops"] = ";".join(
        f"{key}={n}" for key, n in sorted(detail["score_stops"].items())
    )
    summary["landing_depth/retained"] = fraction(
        result["landing_depth"]["coverage_relative"]
    )
    summary["landing_depth/coverage"] = fraction(
        result["landing_depth"]["coverage_absolute_trial"]
    )
    return summary


def assessment_tables(
    output: Path, development: list[tuple[str, Row]], test: list[tuple[str, Row]]
) -> dict[tuple[str, int, float, str], list[Row]]:
    test_checks = {}
    control_rows = []
    for phase, records in (("development", development), ("test", test)):
        criteria, measurements, cell_coverage = [], [], []
        for label, record in records:
            for display, method in METHODS.items():
                for split, result in record["methods"][method].items():
                    key = {"condition": label, "split": split, "method": display}
                    checks = result["checks"]
                    if status(checks) != result["status"]:
                        raise ValueError(
                            f"Saved criterion status differs for {label}, {method}, {split}"
                        )
                    criteria.append(
                        {
                            **key,
                            "all": result["status"],
                            **{
                                f"{check['metric']}/{check['criterion']}": criterion_text(
                                    check
                                )
                                for check in checks
                            },
                        }
                    )
                    metrics = {
                        metric: fraction(row["coverage"]["relative"])
                        for metric, row in result["cell_scores"].items()
                    }
                    cell_coverage.append({**key, **metrics})
                    measures = record["measured_by_split"][split]
                    measurements.append(
                        {
                            **key,
                            "control": record["control"],
                            "all": result["status"],
                            **score_columns(result),
                            **{
                                f"input/{name}": fraction(value)
                                if isinstance(value, dict) and "numerator" in value
                                else json.dumps(
                                    value, sort_keys=True, separators=(",", ":")
                                )
                                for name, value in measures.items()
                            },
                        }
                    )
                    if phase == "test":
                        condition = record["condition"]
                        test_checks[
                            condition["axis"],
                            condition["seed"],
                            condition["strength"],
                            display,
                        ] = checks
                    if (
                        contrast := record.get("E_control_relative_to_B_control")
                    ) is not None:
                        control_rows.append(
                            {
                                **key,
                                "control": label.replace("E-control", "B-control"),
                                **score_columns(contrast[method][split]),
                            }
                        )
        write_table(output / f"{phase}-criteria.csv", criteria)
        write_table(output / f"{phase}-condition-results.csv", measurements)
        write_table(output / f"{phase}-cell-coverage.csv", cell_coverage)
    write_table(output / "control-contrast.csv", control_rows)
    return test_checks


def comparison_tables(
    output: Path, selection: Row, frozen: Row, test_checks: dict
) -> tuple[dict, dict]:
    name_of = {description: name for name, description in METHODS.items()}
    regions: dict[tuple[str, str, str], Row] = defaultdict(dict)
    grid_dev = {}
    for row in selection["ranges"]:
        group = regions[row["axis"], row["split"], row["family"]]
        method = name_of[row["method"]]
        for field in (
            "last_contiguous_pass",
            "first_nonpass",
            "first_nonpass_status",
            "first_fail",
            "other_passing_levels",
        ):
            group[f"{method}/{field}"] = row[field]
    for row in selection["level_status"]:
        if row["split"] == "development" and row["family"] == "all":
            grid_dev[row["axis"], row["strength"], name_of[row["method"]]] = row[
                "status"
            ]
    families = sorted({"all", *(family for _, _, family in regions)})
    development_levels = [
        {
            **row,
            "method": name_of[row["method"]],
            "seed_status": "".join(row["seed_status"]),
        }
        for row in selection["level_status"]
    ]
    for split in ("development", "train", "val"):
        for family in families:
            regions["E2", split, family] = {
                "status": "N",
                "reason": frozen["inapplicable"]["E2"]["reason"],
            }
            development_levels.extend(
                {
                    "axis": "E2",
                    "split": split,
                    "family": family,
                    "method": method,
                    "status": "N",
                }
                for method in METHODS
            )
    write_table(output / "development-levels.csv", development_levels)
    write_table(
        output / "method-comparison.csv",
        [
            {"axis": axis, "split": split, "family": family, **row}
            for (axis, split, family), row in sorted(regions.items())
        ],
    )
    test_levels = []
    grid_test = {}
    for axis, strengths in frozen["union_by_axis"].items():
        for strength in strengths:
            for family in families:
                row = {"axis": axis, "strength": strength, "family": family}
                for display in METHODS:
                    seeds = [
                        [
                            item
                            for item in test_checks[axis, seed, strength, display]
                            if family == "all" or item["family"] == family
                        ]
                        for seed in (42, 43, 44)
                    ]
                    grade = status(check for items in seeds for check in items)
                    row[f"{display}/status"] = grade
                    row[f"{display}/seed_42_43_44"] = "".join(
                        status(items) for items in seeds
                    )
                    if family == "all":
                        grid_test[axis, strength, display] = grade
                test_levels.append(row)
    for family in families:
        test_levels.append(
            {"axis": "E2", "family": family, "C15/status": "N", "DP/status": "N"}
        )
    write_table(output / "test-levels.csv", test_levels)
    with (C22 / "precision-ranges.csv").open(encoding="utf-8") as handle:
        write_table(
            output / "c22-auto-reference.csv",
            (
                {"estimator": "Auto V3", **row}
                for row in csv.DictReader(handle)
                if row["boundary"] == "observed" and row["split"] == "development"
            ),
        )
    return grid_dev, grid_test


def replay_tables(output: Path, root: Path, inventory: Row) -> None:
    ledger = []
    ball: dict[str, list[Row]] = defaultdict(list)
    contacts: dict[str, list[Row]] = defaultdict(list)
    for label, entry in inventory["conditions"].items():
        source = root / entry["archive"] / label
        record = load(source / "condition.json", entry["receipt_sha256"])
        edits = load(source / "edits.json", entry["edits_sha256"])
        common = {
            "condition": label,
            "archive": entry["archive"],
            "receipt_sha256": entry["receipt_sha256"],
            "edits_sha256": entry["edits_sha256"],
            "observation_sha256": record["observation_sha256"],
            "player_evidence_sha256": record["player_evidence_sha256"],
            "realized_whole_match": json.dumps(
                record["realized"], sort_keys=True, separators=(",", ":")
            ),
        }
        for display, method in METHODS.items():
            item = record["methods"][method]
            ledger.append(
                {
                    **common,
                    "method": display,
                    **item["scope"],
                    **item["evidence"],
                    "points_sha256": item["predictions_sha256"],
                    "statistics_sha256": item["statistics_sha256"],
                    "inference_seconds": item["inference_wall_seconds"],
                    "db_and_statistics_seconds": item[
                        "database_and_statistics_seconds"
                    ],
                    **{f"dp_{key}": value for key, value in item.get("dp", {}).items()},
                }
            )
        axis = record["condition"]["axis"]
        for index, (clip, row) in enumerate(sorted(edits.items())):
            key = {"condition": label, "clip": clip, "clip_rng_index": index}
            if axis in ("B1", "B2", "B4", "B5"):
                chart = {
                    field: row[field]
                    for field in (
                        "valid_before",
                        "valid_after",
                        "lost_frames",
                        "gained_frames",
                    )
                }
                if axis in ("B1", "B2"):
                    chart.update(
                        {
                            field: row[field]
                            for field in ("native_pixels", "remaining_pixels")
                        }
                    )
                ball[axis].append({**key, **chart})
            elif axis in ("E1", "E4"):
                alignments = {
                    (a["original_frame"], a["kind"]): a["source_event_id"]
                    for a in row["alignment"]
                }
                destinations = {d["source_event_id"]: d for d in row["destinations"]}
                strength = record["condition"]["strength"]
                for edit in row["edits"]:
                    frame, kind = edit["original"]
                    source_event = alignments[frame, kind]
                    dest = destinations.get(source_event, {})
                    contacts[f"{axis.lower()}-{strength:g}"].append(
                        {
                            **key,
                            "source_event": source_event,
                            "original_frame": frame,
                            "kind": kind,
                            "action": edit["action"],
                            "before_frame": edit["before"][0],
                            "proposed_frame": edit["after"][0]
                            if edit["after"] is not None
                            else None,
                            "was_supported": int(edit["previously_supported"]),
                            "destination_frame": dest.get("frame"),
                            "supported": dest.get("supported"),
                        }
                    )
    write_table(output / "replay-ledger.csv", ledger)
    for axis, rows in ball.items():
        write_table(output / f"edits-{axis.lower()}.csv", rows)
    for level, rows in contacts.items():
        write_table(output / f"edits-{level}.csv", rows)


def figure(path: Path, levels: Row, development: dict, test: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    colors = {
        "P": "#16736f",
        "F": "#ad492b",
        "U": "#71569b",
        "N": "#d8dfe6",
        "—": "#f5f6f8",
    }
    units = {
        "B1": "p90 px at 1080p",
        "B2": "% 2D missing",
        "B4": "p90 m",
        "B5": "% 3D missing",
        "E1": "% deleted",
        "E2": "% inserted",
        "E4": "± frames",
    }
    labels = ("Dev C15", "Dev DP", "Test C15", "Test DP")
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 5.6), layout="constrained")
    flat = axes.ravel()
    for ax, (axis, strengths) in zip(flat, levels.items(), strict=False):
        ax.set_title(f"{axis}  {units[axis]}", fontsize=11, loc="left")
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(3.5, -0.5)
        ax.set_yticks(range(4), labels)
        ticks = [
            f"{value * 100 if axis in ('B2', 'B5', 'E1', 'E2') else value:g}"
            for value in strengths
        ]
        ax.set_xticks(range(4), ticks)
        ax.tick_params(axis="both", length=0)
        ax.axhline(1.5, color="#929da3", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for x, strength in enumerate(strengths):
            for y, (data, method) in enumerate(
                ((development, "C15"), (development, "DP"), (test, "C15"), (test, "DP"))
            ):
                code = "N" if axis == "E2" else data.get((axis, strength, method), "—")
                ax.add_patch(
                    Rectangle(
                        (x - 0.46, y - 0.41), 0.92, 0.82, color=colors[code], lw=0
                    )
                )
                ax.text(
                    x,
                    y,
                    code,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#152535" if code in ("N", "—") else "white",
                )
    flat[-1].axis("off")
    flat[-1].legend(
        handles=[
            Patch(facecolor=colors[key], label=f"{key}  {text}")
            for key, text in (
                ("P", "Pass"),
                ("F", "Fail"),
                ("U", "Undetermined"),
                ("N", "Not applicable"),
                ("—", "Level not tested"),
            )
        ],
        loc="center left",
        frameon=False,
    )
    fig.suptitle("Meiji V6  |  Paired robustness by severity", fontsize=16)
    fig.supxlabel(
        "Fixed input levels, weakest to strongest  •  All applicable criteria across seeds 42, 43, 44"
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = load(BUNDLE / "freeze.json")
    receipt = load(BUNDLE / "test-confirmation.json")
    dev = args.archive / "development-assessment"
    test = args.archive / "test-assessment"
    pins = frozen["development"]["outputs"]
    if (
        load(test / "confirmation.json") != receipt
        or receipt["status"] != "passed"
        or receipt["replays"] != 0
    ):
        raise ValueError("Expected the recorded held-out scoring receipt")
    load(BUNDLE / "test-reference-receipt.json", receipt["reference_receipt_sha256"])
    load(test / "reference.json", receipt["reference_receipt_sha256"])
    load(BUNDLE / "freeze.json", receipt["freeze_sha256"])
    if (
        receipt["reference_batches"] != 1
        or receipt["split"] != {"test": 11}
        or receipt["conditions_sha256"] != frozen["conditions_sha256"]
    ):
        raise ValueError(
            "Expected one held-out batch and the committed condition ordering"
        )
    orders = load(dev / "assessment.json", pins["assessment.json"])["condition_order"]
    development = [
        (label, load(dev / f"{label}.json", pins[f"{label}.json"])) for label in orders
    ]
    test_records = [
        (label, load(test / f"{label}.json", pin))
        for label, pin in receipt["results_sha256"].items()
    ]
    selected = {
        label: row["condition"]
        for label, row in development
        if label in receipt["results_sha256"]
    }
    if (
        list(selected.values()) != frozen["conditions"]
        or len(test_records) != receipt["conditions"]
        or any(row["condition"] != selected.get(label) for label, row in test_records)
    ):
        raise ValueError("The test result list differs from the frozen conditions")
    output = args.output
    output.mkdir()
    selection = load(dev / "selection.json", pins["selection.json"])
    inventory = load(dev / "inventory.json", pins["inventory.json"])
    levels = load(C22 / "conditions.json", frozen["c22_conditions_sha256"])["levels"]
    criteria = assessment_tables(output, development, test_records)
    grid_dev, grid_test = comparison_tables(output, selection, frozen, criteria)
    replay_tables(output, args.archive, inventory)
    figure(output / "method-comparison.png", levels, grid_dev, grid_test)
    print(
        f"Published {len(development)} development and {len(test_records)} frozen test conditions"
    )


if __name__ == "__main__":
    main()
