"""Render the comparison tables without accessing stored reference scores."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")
FITTED_POINT_RESULTS = (
    Path(__file__).parent / "measured" / "fitted-point-landings" / "point-winners.json"
)


def delta(old, new):
    return f"{old:,} → {new:,}"


def fact_rows(configurations):
    for mode, config in configurations.items():
        for fact in config["facts"]:
            old, new = fact["before"] or {}, fact["after"]
            checked = fact.get("confirmed_checked", {})
            yield {
                "configuration": mode,
                "kind": fact["kind"],
                "split": fact["split"],
                "confirmed_before": old.get("confirmed"),
                "confirmed_after": new["confirmed"],
                "held_before": old.get("held"),
                "held_after": new["held"],
                "hold_rate_before": old.get("hold_rate"),
                "hold_rate_after": new.get("hold_rate"),
                "evaluated_before": checked.get("before", {}).get("evaluated"),
                "evaluated_after": checked.get("after", {}).get("evaluated"),
                "wrong_before": checked.get("before", {}).get("wrong"),
                "wrong_after": checked.get("after", {}).get("wrong"),
                "before_missing_reason": fact.get("before_missing_reason"),
            }


def split_totals(mode, config, split):
    facts = [row for row in config["facts"] if row["split"] == split]
    points = [row for row in config["points"] if row["split"] == split]
    qa = [row for row in config["qa"] if row["split"] == split]
    decisions = {
        field: delta(
            *(
                sum(row[phase][field] for row in facts if row[phase] is not None)
                for phase in ("before", "after")
            )
        )
        for field in ("confirmed", "held")
    }
    local = delta(
        *(
            sum(row[phase]["local_winner"] for row in points)
            for phase in ("before", "after")
        )
    )
    series = delta(
        *(
            sum(row[phase]["series_winner"] for row in points)
            for phase in ("before", "after")
        )
    )
    wins = "—"
    fact_wrong = "—"
    qa_wrong = "—"
    if split != "test":
        wins = delta(
            *(
                sum(row[f"{phase}_check"] == "wrong" for row in points)
                for phase in ("before", "after")
            )
        )
        fact_wrong = " → ".join(
            f"{sum(row['confirmed_checked'][phase]['wrong'] for row in facts)}/"
            f"{sum(row['confirmed_checked'][phase]['evaluated'] for row in facts)}"
            for phase in ("before", "after")
        )
        qa_wrong = " → ".join(
            f"{sum(row[f'{phase}_checked']['wrong'] for row in qa)}/"
            f"{sum(row[f'{phase}_checked']['evaluated'] for row in qa)}"
            for phase in ("before", "after")
        )
    questions = delta(*(sum(row[phase] for row in qa) for phase in ("before", "after")))
    return [
        mode,
        split,
        decisions["confirmed"],
        decisions["held"],
        fact_wrong,
        local,
        wins,
        series,
        *(
            delta(
                config["readings"][reading]["by_split"][split]["before"],
                config["readings"][reading]["by_split"][split]["after"],
            )
            for reading in ("strict", "teacher", "practical")
        ),
        questions,
        qa_wrong,
    ]


def table(header, rows):
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        ]
    )


def point_comparison(configurations, fitted):
    for mode, config in configurations.items():
        archive = fitted[mode]["points"]
        by_point = {(row["clip"], row["split"]): row for row in archive}
        points = [row for row in config["points"] if row["split"] in ("train", "val")]
        if len(by_point) != len(archive) or by_point.keys() != {
            (row["clip"], row["split"]) for row in points
        }:
            raise ValueError(f"{mode}: the fitted and main point populations differ")
        for row in points:
            previous = by_point[row["clip"], row["split"]]
            yield {
                "configuration": mode,
                "split": row["split"],
                "clip": row["clip"],
                "before_local_winner": row["before"]["local_winner"],
                "before_local_hold": row["before"]["local_hold"],
                "main_local_winner": row["after"]["local_winner"],
                "main_local_hold": row["after"]["local_hold"],
                "fitted_local_winner": previous["local_winner"],
                "fitted_local_hold": previous["local_hold"],
            }


def report(configurations, line, point_rows, fitted):
    counts = []
    policies = []
    statistics = []
    for mode, config in configurations.items():
        counts.extend(split_totals(mode, config, split) for split in SPLITS)
        groups = config["policy_groups"]
        policy_counts = {
            phase: Counter(
                row[phase] or "insufficient"
                for row in groups
                if row[f"{phase}_present"]
            )
            for phase in ("before", "after")
        }
        policies.append(
            [
                mode,
                sum(not row["before_present"] for row in groups),
                sum(not row["after_present"] for row in groups),
                *[
                    delta(policy_counts["before"][code], policy_counts["after"][code])
                    for code in ("relax", "estimate", "reject", "insufficient")
                ],
            ]
        )
        for reading, paired in config["statistics"].items():
            statistics.append(
                [
                    mode,
                    reading,
                    *(
                        delta(paired["before"][kind], paired["after"][kind])
                        for kind in ("value", "interval", "unavailable")
                    ),
                    paired["changed"],
                    paired["added"],
                    paired["removed"],
                ]
            )
    line_summary = []
    for split in (*SPLITS[:2], "train + val"):
        rows = [row for row in line if split == "train + val" or row["split"] == split]
        calls = {"in", "out_long", "out_wide", "out_both"}
        line_summary.append(
            [
                split,
                len(rows),
                *(
                    sum(row[field] in calls for row in rows)
                    for field in ("before", "previously_measured_after", "after")
                ),
                sum(
                    (row["after"] == "in") != (row["reference"] == "in")
                    for row in rows
                    if row["after"] in calls
                ),
            ]
        )
    winner_counts = []
    for mode, config in configurations.items():
        for split in SPLITS:
            selected = [row for row in config["points"] if row["split"] == split]
            winner_counts.append(
                [
                    mode,
                    split,
                    sum(row["before"]["local_winner"] for row in selected),
                    sum(row["after"]["local_winner"] for row in selected),
                    (
                        fitted[mode]["test_counts"]["local_winners"]
                        if split == "test"
                        else sum(
                            row["fitted_local_winner"]
                            for row in point_rows
                            if row["configuration"] == mode and row["split"] == split
                        )
                    ),
                ]
            )
    held_with_fit = [
        [row["configuration"], row["split"], row["clip"], row["fitted_local_hold"]]
        for row in point_rows
        if row["main_local_winner"] and not row["fitted_local_winner"]
    ]
    return (
        "\n\n".join(
            [
                "# 明治 V6 の前後比較",
                "train と val は開発データ。test は件数を集計した。系列の local は保存した"
                "支持候補のローカル判定、系列確定はその試合系列の勝者の合意。"
                "確認した誤りの分母は独立な参照と照合できた件数。",
                table(
                    [
                        "構成",
                        "split",
                        "確定",
                        "保留",
                        "事実の誤り/照合",
                        "local 勝者",
                        "local 誤り",
                        "系列勝者",
                        "strict",
                        "teacher",
                        "practical",
                        "QA",
                        "QA の誤り/照合",
                    ],
                    counts,
                ),
                "## クリップ内の勝者確定と着弾判定の比較",
                table(
                    ["構成", "split", "改善前", "main の点判定", "当てはめ接続あり"],
                    winner_counts,
                ),
                "当てはめを接続した構成で保留に移った点。",
                table(["構成", "split", "クリップ", "接続時の保留理由"], held_with_fit),
                "## train から導出した方針",
                table(
                    [
                        "構成",
                        "追加群",
                        "消失群",
                        "relax",
                        "estimate",
                        "reject",
                        "判定なし",
                    ],
                    policies,
                ),
                "## 試合単位の統計",
                "統計セルは試合単位で保存される。split ごとのセルは出力契約に存在しない。",
                table(
                    [
                        "構成",
                        "読み出し",
                        "値あり",
                        "区間",
                        "算出不可",
                        "値・区間の変化",
                        "追加",
                        "消失",
                    ],
                    statistics,
                ),
                "## #3802 の着弾ライン参照",
                table(
                    [
                        "split",
                        "参照数",
                        "旧版の確定",
                        "#3802 の確定",
                        "今回の確定",
                        "今回の誤り",
                    ],
                    line_summary,
                ),
            ]
        )
        + "\n"
    )


def main(output):
    data = json.loads((output / "before_after.json").read_bytes())
    configurations = data["configurations"]
    fitted = json.loads(FITTED_POINT_RESULTS.read_bytes())["configurations"]
    rows = list(fact_rows(configurations))
    with (output / "facts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    line = json.loads((output / "line_review.json").read_bytes())
    point_rows = list(point_comparison(configurations, fitted))
    with (output / "point-comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(point_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(point_rows)
    (output / "report.md").write_text(report(configurations, line, point_rows, fitted))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
