"""Tabulate the one-time test scoring from the stored audit and reading comparison."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

MODES = ("reviewed_sequence", "auto")
SPLITS = ("train", "val", "test")
READINGS = ("strict", "teacher", "practical")


def main(measured: Path) -> None:
    summary: dict[str, object] = {}
    kind_rows, group_rows = [], []
    for mode in MODES:
        audit = json.loads((measured / f"{mode}-audit-groups.json").read_text())
        comparison = json.loads((measured / f"{mode}-policy-comparison.json").read_text())
        policy = json.loads((measured / f"{mode}-policy.json").read_text())
        if set(audit["scored_splits"]) != set(SPLITS):
            raise ValueError("The audit must score train, val and test")
        by_split: dict[str, Counter[str]] = defaultdict(Counter)
        by_kind: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        for row in audit["groups"]:
            for target in (by_split[row["split"]], by_kind[row["split"], row["kind"]]):
                if row["decision"] == "confirmed":
                    target["confirmed"] += row["count"]
                    target["confirmed_checked"] += row["confirmed_evaluated"]
                    target["confirmed_wrong"] += row["confirmed_wrong"]
                elif row["decision"] == "held":
                    target["held"] += row["count"]
                    target["held_prediction_checked"] += row["held_prediction_evaluated"]
                    target["held_prediction_correct"] += row["held_prediction_correct"]
        readings: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        reading_kind: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        for row in comparison["groups"]:
            for target in (
                readings[row["split"], row["mode"]],
                reading_kind[row["split"], row["kind"], row["mode"]],
            ):
                target["adopted"] += row["adopted"]
                target["checked"] += row["evaluated"]
                target["wrong"] += row["wrong"]
        summary[mode] = {
            "policy_thresholds": policy["thresholds"],
            "by_split": {
                split: {
                    **by_split[split],
                    **{
                        f"{reading}_{key}": readings[split, reading][key]
                        for reading in READINGS
                        for key in ("adopted", "checked", "wrong")
                    },
                }
                for split in SPLITS
            },
        }
        for (split, kind), counts in sorted(by_kind.items()):
            row = {"configuration": mode, "split": split, "kind": kind}
            for key in (
                "confirmed", "confirmed_checked", "confirmed_wrong",
                "held", "held_prediction_checked", "held_prediction_correct",
            ):
                row[key] = counts[key]
            for reading in READINGS:
                for key in ("adopted", "checked", "wrong"):
                    row[f"{reading}_{key}"] = reading_kind[split, kind, reading][key]
            kind_rows.append(row)
        held = {
            (row["kind"], row["hold_reason"], row["prediction_source_kind"], row["split"]): row
            for row in audit["held_prediction_groups"]
        }
        for group in policy["groups"]:
            if group["decision"] is None:
                continue
            row = {
                "configuration": mode,
                "policy_decision": group["decision"],
                "kind": group["kind"],
                "hold_reason": group["hold_reason"],
                "prediction_source_kind": group["prediction_source_kind"],
            }
            for split in SPLITS:
                found = held.get(
                    (group["kind"], group["hold_reason"], group["prediction_source_kind"], split)
                )
                row[f"{split}_checked"] = found["held_prediction_evaluated"] if found else 0
                row[f"{split}_correct"] = found["held_prediction_correct"] if found else 0
            group_rows.append(row)
    (measured / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    for name, rows in (("by-kind.csv", kind_rows), ("policy-groups.csv", group_rows)):
        with (measured / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
