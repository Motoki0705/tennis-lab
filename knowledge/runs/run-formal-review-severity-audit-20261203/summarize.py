"""Rebuild the tables from the published, redacted records."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

HERE = Path(__file__).resolve().parent
EXAMPLES = {
    2226,
    2334,
    2372,
    2720,
    2727,
    2827,
    3038,
    3094,
    3180,
    3197,
    3205,
    3212,
    3219,
}
SEVERITIES = {"blocker", "major", "minor", "nit", "evidence_gap"}
RESPONSES = {"adopted", "declined", "partial", "deferred"}
PATCHES = {
    2226: ("636edaf4e", "636edaf4e"),
    2372: ("4739c50aa", "4739c50aa"),
    3030: ("9b13049e3", "9b13049e3"),
    3034: ("e5173497a", "e5173497a"),
    3038: ("49d0a6025", "234db633d"),
    3094: ("032436dc7", "032436dc7"),
    3197: ("856d49326", "856d49326"),
    3219: ("cef855814", "cef855814"),
}


def git(*args: str) -> str:
    return subprocess.check_output(("git", *args), text=True)


def size(lines: int) -> str:
    if lines < 300:
        return "<300"
    if lines < 1000:
        return "300–999"
    return "≥1000"


def lines(row: dict) -> int:
    return int(row["additions"]) + int(row["deletions"])


def selected_sample(baseline: list[dict]) -> set[str]:
    strata = defaultdict(list)
    for run in baseline:
        strata[
            (size(sum(lines(t) for t in run["targets"])), run["domain"], run["verdict"])
        ].append(run)
    random_sample = {
        row["review"]
        for (_, _, verdict), group in strata.items()
        for row in sorted(
            group, key=lambda x: sha256(("3259:" + x["review"]).encode()).digest()
        )[: 2 if verdict == "major" else 1]
    }
    return random_sample | {
        row["review"]
        for row in baseline
        if EXAMPLES.intersection(t["pr"] for t in row["targets"])
    }


def med(values: Iterable[int | float | None]) -> str:
    xs = [v for v in values if v is not None]
    return f"{median(xs):,.2f} ({len(xs)})" if xs else "未確認"


def percentage(n: int, denominator: int) -> str:
    return f"{n}/{denominator} ({n / denominator:.1%})" if denominator else "—"


def table(columns: Sequence[object], rows: Iterable[Sequence[object]]) -> str:
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in (columns, ["---"] * len(columns), *rows)
    )


def section_metrics(
    group: list[dict], findings: dict, later_review: dict, *, historical: bool = True
) -> tuple:
    pairs = [(run, t) for run in group for t in run["targets"]]
    unique = len({t["pr"] for _, t in pairs})
    hits = [row for run in group for row in findings[run["review"]]]
    field = "historical_response_text" if historical else "parent_response_text"
    replies = Counter(row[field] for row in hits)
    documented = sum(replies[key] for key in RESPONSES)
    merged = [(run, t) for run, t in pairs if t["merge_seconds"] is not None]
    return (
        len(group),
        len(pairs),
        unique,
        percentage(sum(run["verdict"] == "major" for run in group), len(group)),
        len(hits),
        percentage(replies["adopted"], documented),
        replies["unknown"],
        replies["resolution_receipt"],
        med(t["merge_seconds"] / 60 for _, t in merged),
        sum(later_review[run["review"], t["pr"]] for run, t in pairs),
        med(t["post_review_ci_runs"] for _, t in merged),
        med(t["post_review_ci_reruns"] for _, t in merged),
        sum(t["post_review_ci_runs"] for _, t in merged),
        sum(t["post_review_ci_reruns"] for _, t in merged),
    )


def sample_comparisons(selected: list, labels: dict, findings: dict) -> str:
    group_votes = []
    label_votes = []
    strata: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for run in selected:
        rows = findings[run["review"]]
        run_lines = sum(lines(t) for t in run["targets"])
        cell = strata[size(run_lines), run["domain"]]
        cell["reviews"] += 1
        cell["prs"] += len(run["targets"])
        target_risk = {t["pr"]: t["risk_path"] for t in run["targets"]}
        large = run_lines >= 1000
        detail = []
        for row in rows:
            label = labels[row["review"], row["finding"]]
            hold = label["blocks"] == "yes"
            risky = large or any(target_risk[n] for n in row["affected_prs"])
            risk_policy = label["severity"] in {"blocker", "evidence_gap"} or (
                hold and risky
            )
            detail.append((hold, risk_policy, label["severity"]))
            label_votes.append((row, label, hold, risk_policy))
            cell[label["severity"]] += 1
        group_votes.append(
            (
                run["verdict"] == "major",
                any(x[0] for x in detail),
                any(x[1] for x in detail),
            )
        )
    total = len(group_votes)
    need = sum(v[1] for v in group_votes)
    methods = []
    for pos, name in enumerate(("現行", "深刻度＋停止理由", "規模・パスでmajorを緩和")):
        methods.append(
            (
                name,
                percentage(sum(x[pos] for x in group_votes), total),
                percentage(sum(x[pos] and not x[1] for x in group_votes), total - need),
                percentage(sum(not x[pos] and x[1] for x in group_votes), need),
            )
        )
    counts = Counter(x[1]["severity"] for x in label_votes)
    comparison = Counter(
        (r["historical_code"][-1], hold) for r, _, hold, _ in label_votes
    )
    serious = sum(
        hold and label["severity"] != "evidence_gap"
        for _, label, hold, _ in label_votes
    )
    disregarded = sum(hold and not risk for _, _, hold, risk in label_votes)
    dispositions = Counter(
        label["parent_disposition"] for _, label, _, _ in label_votes
    )
    deferred = [
        label
        for _, label, _, _ in label_votes
        if label["parent_disposition"] == "deferred"
    ]
    split = [
        f"再判定 {len(label_votes)}件の内訳は "
        + "、".join(
            f"`{label}` {counts[label]}"
            for label in ("blocker", "major", "minor", "nit", "evidence_gap")
        )
        + f"。重大欠陥 {serious}件と根拠不足 {counts['evidence_gap']}件を分けた。",
        f"旧コードのYだけを停止と置くと、今回の停止判定との一致は {percentage(comparison['Y', True] + comparison['P', False] + comparison['N', False], len(label_votes))}。"
        f"判定者間の4段階一致率は未測定。機械的な規模・パス緩和は停止根拠 {disregarded}件を除外する。",
        "標本の親対応は "
        + "、".join(f"{key} {value}" for key, value in sorted(dispositions.items()))
        + f"。実際に延期された {len(deferred)}件のうち、追跡Issueと実装PRの両方を確認できたものは"
        + f" {sum(bool(x['follow_up_issue'] and x['follow_up_pr']) for x in deferred)}件。",
        "母数は同じレビュー束。過剰停止率の分母は今回停止不要とした束、見逃し率の分母は停止要とした束。",
    ]
    return "\n\n".join(
        (
            table(
                ("方式", "停止／全束", "過剰停止／停止不要束", "停止漏れ／停止必要束"),
                methods,
            ),
            *split,
            table(
                ("旧コード", "今回停止", "今回通過"),
                [(key, comparison[key, True], comparison[key, False]) for key in "YPN"],
            ),
            table(
                (
                    "対象HEADの規模",
                    "種別",
                    "レビュー",
                    "PR",
                    "blocker",
                    "major",
                    "minor",
                    "nit",
                    "根拠不足",
                ),
                [
                    (
                        *key,
                        *(
                            cell[name]
                            for name in (
                                "reviews",
                                "prs",
                                "blocker",
                                "major",
                                "minor",
                                "nit",
                                "evidence_gap",
                            )
                        ),
                    )
                    for key, cell in sorted(strata.items())
                ],
            ),
        )
    )


def condition_count(revision: str, paths: list[str]) -> int:
    total = 0
    for path in paths:
        result = subprocess.run(
            ("git", "show", f"{revision}:{path}"), check=False, capture_output=True
        )
        if result.returncode == 0:
            total += sum(
                isinstance(node, (ast.If, ast.IfExp, ast.Match))
                for node in ast.walk(ast.parse(result.stdout))
            )
        elif git("ls-tree", revision, "--", path).strip():
            result.check_returncode()
    return total


def patch_sizes() -> str:
    rows = []
    for pr, (first, head) in PATCHES.items():
        base = git("rev-parse", f"{first}^").strip()
        full_head = git("rev-parse", head).strip()
        delta: dict[str, list[int]] = {"code": [0, 0], "test": [0, 0], "other": [0, 0]}
        py_paths = []
        stats = git("diff", "--no-renames", "--numstat", base, full_head).splitlines()
        for line in stats:
            add, delete, name = line.split("\t", 2)
            if not add.isdigit():
                continue
            kind = (
                "test"
                if name.startswith("tests/")
                else "code"
                if Path(name).suffix in {".py", ".rs", ".sh", ".ts", ".tsx"}
                else "other"
            )
            delta[kind][0] += int(add)
            delta[kind][1] += int(delete)
            if kind == "code" and name.endswith(".py"):
                py_paths.append(name)
        rows.append(
            (
                f"#{pr}",
                f"[`{full_head[:9]}`](https://github.com/Motoki0705/tennis-lab/compare/{base}...{full_head})",
                len(stats),
                *(f"+{c[0]}/−{c[1]}" for c in delta.values()),
                f"{condition_count(base, py_paths)}→{condition_count(full_head, py_paths)}"
                if py_paths
                else "—",
            )
        )
    return table(
        (
            "PR",
            "修正差分",
            "ファイル",
            "コード",
            "テスト",
            "その他",
            "変更Pythonの条件式・分岐",
        ),
        rows,
    )


def render() -> str:
    reviews = [
        json.loads(line) for line in (HERE / "reviews.jsonl").read_text().splitlines()
    ]
    baseline = [run for run in reviews if run["historical_report"]]
    by_key = {row["review"]: row for row in reviews}
    if len(by_key) != len(reviews):
        raise ValueError("duplicate review key")
    for run in reviews:
        domains = {pr["domain"] for pr in run["targets"]}
        run["domain"] = domains.pop() if len(domains) == 1 else "mixed"
    sample = selected_sample(baseline)
    keys = set()
    f_by_run = defaultdict(list)
    with (HERE / "findings.csv").open(newline="") as fh:
        for entry in csv.DictReader(fh):
            row: dict[str, Any] = entry
            key = row["review"], row["finding"]
            affected_prs = {int(n) for n in row["prs"].split("+")}
            if key in keys or not affected_prs <= {
                t["pr"] for t in by_key[row["review"]]["targets"]
            }:
                raise ValueError("duplicate finding or mismatch in its PRs")
            row["affected_prs"] = affected_prs
            keys.add(key)
            f_by_run[row["review"]].append(row)
    for run in reviews:
        if bool(f_by_run[run["review"]]) != (run["verdict"] == "major"):
            raise ValueError("stored verdict and finding count disagree")
    with (HERE / "adjudications.csv").open(newline="") as fh:
        adjudications = list(csv.DictReader(fh))
    labels = {(row["review"], row["finding"]): row for row in adjudications}
    if len(labels) != len(adjudications) or set(labels) != {
        key for key in keys if key[0] in sample
    }:
        raise ValueError("adjudications must cover every selected finding exactly once")
    for row in labels.values():
        if (
            row["severity"] not in SEVERITIES
            or row["blocks"] not in {"yes", "no"}
            or not row["reason"]
        ):
            raise ValueError(
                "adjudication is missing a supported severity, gate decision or reason"
            )
        if row["parent_disposition"] not in RESPONSES | {"unknown"}:
            raise ValueError("unknown disposition")
    last = {}
    later = {}
    for run in sorted(reviews, key=lambda row: row["finished_utc"], reverse=True):
        for target in run["targets"]:
            n = target["pr"]
            later[run["review"], n] = int(n in last)
            last[n] = run["review"]
    all_metrics = (
        "レビュー",
        "PR延べ",
        "PR実数",
        "レビューmajor率",
        "指摘",
        "明示採用／判読可能",
        "対応不明",
        "旧方式の解決receipt",
        "mergeまで分［n］",
        "後続レビューありの組",
        "CI run中央値［n］",
        "rerun中央値［n］",
        "CI run計",
        "rerun計",
    )
    groups = {
        "当初の最新結果": baseline,
        "取得時点の最新結果": [
            r for r in reviews if r["source"] == "progression_latest"
        ],
        "保存済み旧ラウンド": [
            r for r in reviews if r["source"] == "progression_archived"
        ],
        "旧CLIの独立した実行": [r for r in reviews if r["source"] == "previous_schema"],
        "期間内の有効結果全体": reviews,
    }
    cohort_rows = [
        (name, *section_metrics(group, f_by_run, later, historical=group is baseline))
        for name, group in groups.items()
    ]
    model_rows = []
    for model in sorted({str(r["model"]) for r in baseline}):
        group = [r for r in baseline if str(r["model"]) == model]
        model_rows.append((model, *section_metrics(group, f_by_run, later)))
    full_model_rows = [
        (model or "未確認", effort or "未確認", source, count)
        for (model, effort, source), count in sorted(
            Counter(
                (r["model"], r["effective_effort"], r["source"]) for r in reviews
            ).items(),
            key=lambda item: tuple(str(x) for x in item[0]),
        )
    ]
    verdict_rows = [
        (
            verdict,
            *section_metrics(
                [r for r in baseline if r["verdict"] == verdict], f_by_run, later
            ),
        )
        for verdict in ("approve", "major")
    ]
    revised_sizes = [
        (
            bucket,
            *section_metrics(
                [
                    r
                    for r in baseline
                    if size(sum(lines(t) for t in r["targets"])) == bucket
                ],
                f_by_run,
                later,
            ),
        )
        for bucket in ("<300", "300–999", "≥1000")
    ]
    historical_sizes = [
        (
            bucket,
            *section_metrics(
                [r for r in baseline if size(r["historical_lines"]) == bucket],
                f_by_run,
                later,
            ),
        )
        for bucket in ("<300", "300–999", "≥1000")
    ]
    by_domain = [
        (
            kind,
            *section_metrics(
                [r for r in baseline if r["domain"] == kind], f_by_run, later
            ),
        )
        for kind in ("research", "operations", "mixed", "other")
    ]
    prior_domain = []
    for kind in ("research", "ops"):
        group = [r for r in baseline if r["historical_type"] == kind]
        major = [r for r in group if r["verdict"] == "major"]
        old_votes = sum(
            any(f["historical_code"].endswith("-Y") for f in f_by_run[r["review"]])
            for r in group
        )
        prior_domain.append((kind, len(group), len(major), old_votes))
    grouped_findings = [r for run in baseline for r in f_by_run[run["review"]]]
    tally = Counter(row["historical_code"][-1] for row in grouped_findings)
    auto = Counter(row["screen_severity"] for rows in f_by_run.values() for row in rows)
    screen_only = Counter(
        row["screen_severity"]
        for rows in f_by_run.values()
        for row in rows
        if (row["review"], row["finding"]) not in labels
    )
    evidence = Counter(row["reviewer_evidence"] for row in grouped_findings)
    duration = []
    for verdict in ("all", "approve", "major"):
        group = [r for r in baseline if verdict in ("all", r["verdict"])]
        duration.append(
            (
                verdict,
                med(r["review_seconds"] / 60 for r in group),
                *(
                    med(r["tokens"][key] for r in group)
                    for key in ("input", "cached_read", "cached_write", "output")
                ),
            )
        )
    return (
        "\n\n".join(
            (
                "# 正式レビュー監査の集計表",
                "nは取得できた行数。merge時間とCIの列はレビュー完了後にマージされたPRで集計した。CIは `CI` のPR起動と同runの再実行で、それぞれ分けて数えた。"
                "「後続レビューあり」は観測期間内に同PRへの別の有効な判定があるレビュー・PR組の数。履歴を含むため行をまたいだCIの合計には重複があり得る。",
                "## 母集団と対応",
                table(("対象", *all_metrics), cohort_rows),
                table(("旧符号", "指摘"), sorted(tally.items())),
                table(("レビュー本文の検証表記", "件数"), sorted(evidence.items())),
                "## 当初の対象158回",
                table(("verdict", *all_metrics), verdict_rows),
                "### レビューした版の差分行数",
                table(("加算＋削除", *all_metrics), revised_sizes),
                "### 当初のPRメタデータの差分行数",
                table(("加算＋削除", *all_metrics), historical_sizes),
                "### レビューした版の作業種別",
                table(("種別", *all_metrics), by_domain),
                "### 当初の手動種別",
                table(
                    ("種別", "全レビュー", "majorレビュー", "Yを含むレビュー"),
                    prior_domain,
                ),
                "### 実効モデル",
                table(("モデル", *all_metrics), model_rows),
                "### 全期間の実効モデルとeffort",
                table(("モデル", "effort", "保存経路", "レビュー"), full_model_rows),
                "### レビュー実行時間とトークン",
                table(
                    (
                        "verdict",
                        "実行分［n］",
                        "入力計［n］",
                        "cache read［n］",
                        "cache write［n］",
                        "出力［n］",
                    ),
                    duration,
                ),
                "## 分類と候補方式の比較",
                table(
                    ("一次分類", "全指摘", "本文再判定の標本外"),
                    [(key, auto[key], screen_only[key]) for key in sorted(auto)],
                ),
                sample_comparisons(
                    [r for r in baseline if r["review"] in sample], labels, f_by_run
                ),
                "## 修正前後の差分",
                "各行は指摘対応として親が指定したコミット範囲。取り込んだmainとの差分を含めていない。"
                "テストと別に実装の行数を数え、変更されたPythonファイルのif・条件式・matchをASTで数えた。",
                patch_sizes(),
            )
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--check", action="store_true")
    options.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = render()
    target = HERE / "tables.md"
    if args.write:
        target.write_text(output, encoding="utf-8")
    elif target.read_text(encoding="utf-8") != output:
        raise SystemExit("tables.md differs from regenerated tables")
    else:
        print("tables.md matches the published inputs")


if __name__ == "__main__":
    main()
