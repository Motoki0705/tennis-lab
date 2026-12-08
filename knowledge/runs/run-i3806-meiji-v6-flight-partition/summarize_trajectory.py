"""Audit and summarize a completed train/val trajectory replay."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {row["split"] for row in rows} - {"train", "val"}:
        raise ValueError(f"Unexpected split in {path}")
    return rows


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group(row):
    return row["split"], row["stage"], row["kind"]


def reference_key(row, event_field):
    return (*group(row), row["clip"], row[event_field])


def describe_contacts(folder):
    records = read_rows(folder / "contact-metrics.csv")
    matches = read_rows(folder / "contact-matches.csv")
    metrics = {(r["version"], group(r)): r for r in records}
    matches_per_group = Counter((r["version"], group(r)) for r in matches)
    accepted = {
        method: {
            reference_key(r, "reference_event_id"): r
            for r in matches
            if r["version"] == method
        }
        for method in ("rule", "trajectory")
    }
    lost = accepted["rule"].keys() - accepted["trajectory"].keys()
    gained = accepted["trajectory"].keys() - accepted["rule"].keys()
    lost_per_group = Counter(key[:3] for key in lost)
    gained_per_group = Counter(key[:3] for key in gained)
    output = {}
    for (method, key), old in metrics.items():
        if method != "rule":
            continue
        new = metrics[("trajectory", key)]
        assert old["reference"] == new["reference"]
        assert int(old["tp"]) == matches_per_group[("rule", key)]
        assert int(new["tp"]) == matches_per_group[("trajectory", key)]
        assert (
            int(old["tp"]) - int(new["tp"])
            == lost_per_group[key] - gained_per_group[key]
        )
        decreased = []
        for name, denominator in (("recall", "reference"), ("precision", "predicted")):
            before = (
                Fraction(int(old["tp"]), int(old[denominator]))
                if int(old[denominator])
                else None
            )
            after = (
                Fraction(int(new["tp"]), int(new[denominator]))
                if int(new[denominator])
                else None
            )
            if before is not None and after is not None and after < before:
                decreased.append(name)
        output[key] = {
            "split": key[0],
            "stage": key[1],
            "kind": key[2],
            "decreased": decreased,
            "newly_lost": lost_per_group[key],
            "newly_matched": gained_per_group[key],
        }
    issues = []
    for row in read_rows(folder / "contact-discrepancies.csv"):
        if row["split"] != "val" or row["version"] != "trajectory":
            continue
        key = group(row)
        metric = "recall" if row["population"] == "fn" else "precision"
        if metric not in output[key]["decreased"]:
            continue
        event = reference_key(row, "event_id")
        old = accepted["rule"].get(event) if row["population"] == "fn" else None
        detail = row["reason"]
        if (
            detail == "no_kinematic_peak_within_tolerance"
            and int(row["usable_3d_5_frames_after"]) < 3
            and not json.loads(row["unconfirmed_nearby"])
        ):
            detail = "no_kinematic_peak_short_clip_tail"
        issues.append(
            {
                "clip": row["clip"],
                "stage": row["stage"],
                "kind": row["kind"],
                "population": row["population"],
                "frame": row["frame"],
                "matched_by_rule": bool(old),
                "rule_frame": old["frame"] if old else "",
                "detail": detail,
                **{
                    name: row[name]
                    for name in (
                        "event_id",
                        "stored_3d_at_frame",
                        "usable_3d_5_frames_before",
                        "usable_3d_5_frames_after",
                        "two_observed_views_at_frame",
                        "unconfirmed_nearby",
                        "trajectory_events_nearby",
                        "kinematic_peaks_within_5",
                        "locally_supported_boundaries_within_5",
                        "excluded_racket_boundaries_within_5",
                    )
                },
            }
        )
    assert sum(r["matched_by_rule"] for r in issues) == sum(
        group_metrics["newly_lost"]
        for key, group_metrics in output.items()
        if key[0] == "val" and "recall" in group_metrics["decreased"]
    )
    true_losses = [r for r in issues if r["matched_by_rule"]]
    return list(output.values()), issues, true_losses


def describe_points(folder, receipt):
    points = read_rows(folder / "point-comparison.csv")
    scores = {r["clip"]: r for r in read_rows(folder / "score-series.csv")}
    assert len(points) == len(scores) == receipt["evaluated_clip_count"]
    assert Counter(r["split"] for r in points) == {
        s: count
        for s, count in receipt["inventory"].items()
        if s in receipt["scored_splits"]
    }
    holds = [r for r in points if r["rule_winner"] and not r["trajectory_winner"]]
    summary = {}
    for split in ("train", "val", "development"):
        rows = [r for r in points if split == "development" or r["split"] == split]
        newly_decided = [
            r for r in rows if not r["rule_winner"] and r["trajectory_winner"]
        ]
        summary[split] = {
            "points": len(rows),
            "decided_before_3798": sum(bool(r["before_3798"]) for r in rows),
            "decided_after_3798": sum(bool(r["rule_winner"]) for r in rows),
            "decided_trajectory": sum(bool(r["trajectory_winner"]) for r in rows),
            "rule_loss_holds": dict(
                Counter(r["trajectory_hold"] for r in rows if r in holds)
            ),
            "newly_decided": [
                {
                    "clip": r["clip"],
                    "side": r["trajectory_winner"],
                    "team": scores[r["clip"]]["trajectory_local_winner_team"],
                    "ledger_team": r["ledger_winner"],
                    "side_match": r["trajectory_winner_match"],
                }
                for r in newly_decided
            ],
            "winners": {
                version: dict(Counter(r[f"{version}_winner_match"] for r in rows))
                for version in ("rule", "trajectory")
            },
            "gt_v2_causes": {
                version: dict(Counter(r[f"{version}_cause_match"] for r in rows))
                for version in ("rule", "trajectory")
            },
        }
    series = {}
    for version in ("rule", "trajectory"):
        complete = [
            r for r in scores.values() if r[f"{version}_score_status"] == "auto"
        ]
        series[version] = {
            "confirmed_score_pairs": len(complete),
            "score_pairs_matching_ledger": sum(
                all(
                    ast.literal_eval(r[f"{version}_score_{side}_json"])
                    == ast.literal_eval(r[f"reference_score_{side}_json"])
                    for side in ("before", "after")
                )
                for r in complete
            ),
            "score_holds": dict(
                Counter(
                    r[f"{version}_score_hold"]
                    for r in scores.values()
                    if r[f"{version}_score_status"] != "auto"
                )
            ),
        }
    return summary, series, holds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads((args.run / "receipt.json").read_text())
    contacts, checks, losses = describe_contacts(args.run)
    points, series, holds = describe_points(args.run, receipt)
    certain_by_stage = Counter(
        (r["split"], r["stage"], r["kind"], r["result"])
        for r in read_rows(args.run / "certain-contacts.csv")
        if r["version"] == "trajectory"
    )
    result = {
        "git_head": receipt["git_head"],
        "split_inventory": receipt["inventory"],
        "scoring_gap_before_clip": receipt["first_scoring_gap_before_clip"],
        "contacts": contacts,
        "points": points,
        "score_series": series,
        "val_recall_regression_causes": {
            stage: dict(Counter(r["detail"] for r in losses if r["stage"] == stage))
            for stage in ("physical", "role")
        },
        "certain": [
            dict(split=s, stage=stage, kind=kind, result=outcome, count=n)
            for (s, stage, kind, outcome), n in sorted(certain_by_stage.items())
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "validation-summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    write_rows(args.output / "val-contact-regressions.csv", checks)
    write_rows(args.output / "previously-decided-points-held.csv", holds)


if __name__ == "__main__":
    main()
