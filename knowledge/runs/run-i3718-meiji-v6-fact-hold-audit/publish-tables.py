"""Write the grouped audit, dependency and DB-QA count tables."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MODES = ("reviewed_sequence", "auto")
JUDGMENT_COUNTS = (
    "reference_available", "reference_missing", "reference_same_source", "reference_unresolved",
    "held_prediction_correct", "held_prediction_wrong", "held_prediction_evaluated",
    "held_without_prediction_with_reference", "confirmed_correct", "confirmed_wrong",
    "confirmed_evaluated", "duplicate_score_records",
)
COUNT_KEYS = ("count", "root", "inherited", "duplicate_clip_records")
REPORT_KEYS = (*COUNT_KEYS, *JUDGMENT_COUNTS)


def csv_table(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def line(*values: Any) -> str:
    return "| " + " | ".join(str(value) for value in values) + " |"


def values(row: dict[str, Any]) -> str:
    if not row:
        return "—"
    return " · ".join(str(row[name]) for name in (
        "count", "reference_available", "held_prediction_correct", "held_prediction_evaluated",
        "confirmed_correct", "confirmed_wrong", "reference_missing",
        "reference_same_source", "reference_unresolved",
    ))


def write_tables(audits: dict[str, Any], out: Path) -> None:
    for mode, audit in audits.items():
        for section, labels in (
            ("groups", ("kind", "decision", "reason")),
            ("qa_exclusions", ("reason",)),
        ):
            rows = audit[section]
            csv_table(
                out / f"{mode}-{section}.csv", ("split", *labels, *REPORT_KEYS),
                [row for row in rows if row["split"] in audit["scored_splits"]],
            )
            csv_table(
                out / f"{mode}-{section}-test-counts.csv", ("split", *labels, *COUNT_KEYS),
                [row for row in rows if row["split"] == "test"],
            )
        csv_table(
            out / f"{mode}-roots.csv",
            ("record_id", "clip_id", "split", "kind", "hold_reason", "downstream_unblocked", "downstream_reachable"),
            sorted(audit["roots"], key=lambda row: (-row["downstream_unblocked"], row["record_id"])),
        )


def write_review_diff(
    before: dict[str, Any], after: dict[str, Any], out: Path,
) -> None:
    axes = ("split", "kind", "decision", "reason")

    def indexed(rows: list[dict[str, Any]]) -> dict[tuple[str, ...], dict[str, Any]]:
        return {tuple(row.get(axis) or "" for axis in axes): row for row in rows}

    changes = []
    for mode in MODES:
        for section in ("groups", "qa_exclusions"):
            old, new = indexed(before[mode][section]), indexed(after[mode][section])
            for key in sorted(old.keys() | new.keys()):
                metrics = REPORT_KEYS if key[0] in after[mode]["scored_splits"] else COUNT_KEYS
                for name in metrics:
                    left = old.get(key, {}).get(name, 0)
                    right = new.get(key, {}).get(name, 0)
                    if left != right:
                        changes.append({
                            "mode": mode, "section": section,
                            **dict(zip(axes, key, strict=True)),
                            "metric": name, "before": left, "after": right, "delta": right - left,
                        })
    csv_table(
        out / "review-diff.csv",
        ("mode", "section", *axes, "metric", "before", "after", "delta"),
        changes,
    )


def totals(audits: dict[str, Any]) -> None:
    print("## 全体集計\n")
    print("| 構成 | split | 確定 | 保留 | 対象外 | 独立参照 | 同一出典 | 参照なし | 参照未確定 | 保留予測 正解／比較 | 保留・独立参照あり・予測なし | 確定 正解／比較（誤り） |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode, audit in audits.items():
        for split in audit["scored_splits"]:
            groups = [row for row in audit["groups"] if row["split"] == split]
            by_decision = Counter()
            counts = Counter()
            for row in groups:
                by_decision[row["decision"]] += row["count"]
                for name in JUDGMENT_COUNTS:
                    counts[name] += row[name]
            print(line(
                mode, split, by_decision["confirmed"], by_decision["held"], by_decision["not_applicable"],
                counts["reference_available"], counts["reference_same_source"], counts["reference_missing"],
                counts["reference_unresolved"], f'{counts["held_prediction_correct"]}/{counts["held_prediction_evaluated"]}',
                counts["held_without_prediction_with_reference"],
                f'{counts["confirmed_correct"]}/{counts["confirmed_evaluated"]}（{counts["confirmed_wrong"]}）',
            ))
    print("\n| 構成 | test 確定件数 | test 保留件数 | test 対象外件数 |")
    print("| --- | ---: | ---: | ---: |")
    for mode, audit in audits.items():
        counts = Counter()
        for row in audit["groups"]:
            if row["split"] == "test":
                counts[row["decision"]] += row["count"]
        print(line(mode, counts["confirmed"], counts["held"], counts["not_applicable"]))


def grouped(audits: dict[str, Any]) -> None:
    print("\n## 事実の種類・判断・理由・split 別の集計\n")
    print("train・val の各セルは、総件数・独立参照あり・保留予測の正解・保留予測の比較可能数・確定の正解・確定の誤り・参照なし・同一出典・参照未確定の順。保留予測の比較可能数は独立参照と予測が両方ある件数。test は総件数。")
    for mode, audit in audits.items():
        print(f"\n<details>\n<summary>{mode}</summary>\n\n")
        print("| 種類 | 判断 | 理由 | train | val | test 件数 |")
        print("| --- | --- | --- | --- | --- | ---: |")
        rows = defaultdict(dict)
        for row in audit["groups"]:
            rows[row["kind"], row["decision"], row["reason"] or "—"][row["split"]] = row
        for key, group in sorted(rows.items()):
            print(line(*key, values(group.get("train", {})), values(group.get("val", {})), group.get("test", {}).get("count", 0)))
        print("\n</details>")


def roots(audits: dict[str, Any]) -> None:
    print("\n## 保留の根と下流\n")
    print("| 構成 | split | 根 | 下流1件以上の根 | 単独根の下流件数 | 複数根も含む延べ下流件数 |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for mode, audit in audits.items():
        for split in ("train", "val", "test"):
            rows = [row for row in audit["roots"] if row["split"] == split]
            print(line(mode, split, len(rows), sum(bool(row["downstream_reachable"]) for row in rows),
                       sum(row["downstream_unblocked"] for row in rows),
                       sum(row["downstream_reachable"] for row in rows)))
    print("\n| 構成 | split | 台帳 ID | 根の理由 | 単独で解ける下流 | 到達する下流 |")
    print("| --- | --- | --- | --- | ---: | ---: |")
    for mode, audit in audits.items():
        largest = sorted(audit["roots"], key=lambda row: (-row["downstream_unblocked"], row["record_id"]))
        for row in largest[:8]:
            print(line(mode, row["split"], f'`{row["record_id"]}`', row["hold_reason"],
                       row["downstream_unblocked"], row["downstream_reachable"]))


def qa(audits: dict[str, Any]) -> None:
    print("\n## 現行 DB-QA の事実除外\n")
    print("各セルは除外された台帳行数と、保留予測の正解数／独立参照と予測が揃う件数。複数の条件に該当する事実は各行に数えた。")
    print("\n| 構成 | 除外条件 | train 件数・保留予測 | val 件数・保留予測 | test 件数 |")
    print("| --- | --- | --- | --- | ---: |")
    for mode, audit in audits.items():
        groups = defaultdict(dict)
        for row in audit["qa_exclusions"]:
            groups[row["reason"]][row["split"]] = row
        for reason, grouped_rows in sorted(groups.items()):
            scored = []
            for split in audit["scored_splits"]:
                row = grouped_rows.get(split, {})
                scored.append(f'{row.get("count", 0)} · {row.get("held_prediction_correct", 0)}/{row.get("held_prediction_evaluated", 0)}')
            print(line(mode, reason, *scored, grouped_rows.get("test", {}).get("count", 0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--before", type=Path, help="Audit JSON directory before the review fixes")
    args = parser.parse_args()
    audits = read_audits(args.results)
    write_tables(audits, args.bundle)
    if args.before is not None:
        write_review_diff(read_audits(args.before), audits, args.bundle)
    totals(audits)
    grouped(audits)
    roots(audits)
    qa(audits)


def read_audits(directory: Path) -> dict[str, Any]:
    return {mode: json.loads((directory / f"{mode}-audit.json").read_bytes()) for mode in MODES}


if __name__ == "__main__":
    main()
