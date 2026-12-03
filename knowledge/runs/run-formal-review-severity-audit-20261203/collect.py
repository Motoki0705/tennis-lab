"""Project historical review state and GitHub metadata into publishable audit inputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

START = datetime.fromisoformat("2026-11-15T00:00:00+09:00").timestamp()
EARLIER = datetime.fromisoformat("2026-12-03T10:45:04.204728+09:00").timestamp()
REPO = "Motoki0705/tennis-lab"
OPS = (
    ".agents/",
    ".github/",
    ".codex/",
    ".claude/",
    "scripts/ci_metrics/",
    "scripts/dev/",
    "tests/e2e/agents_ops/",
    "tests/unit/agents_ops/",
    "tests/integration/agents_ops/",
    "tests/e2e/development/",
    "tests/e2e/skills/",
    "knowledge/nodes/parent_cli/",
    "knowledge/nodes/review_evaluation/",
    "src/utils/training_queue",
    "tests/unit/utils/test_training_queue",
)
RESEARCH = (
    "src/",
    "configs/",
    "experiments/",
    "paper/",
    "tests/benchmarks/",
    "tests/unit/tasks/",
    "tests/integration/tasks/",
    "tests/e2e/tasks/",
    "knowledge/nodes/",
    "knowledge/runs/",
    "knowledge/research/",
)
RISK_PATH = re.compile(
    r"^\.(?:github/workflows|agents/ops/(?:parent|review|native|runtime|storage_tier))/"
    r"|(?:^|[/_])(?:eval(?:uate|uation)?|holdout|split|labels?|score|scoring|"
    r"permission|authorization|calibration|manifest)(?:[/_.]|$)"
)
MODELS = {
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "claude-opus-5-5",
}
EFFORTS = {"high", "xhigh", "max", "medium", "low", "ultra"}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args: str) -> bytes:
    return subprocess.check_output(("git", *args))


def timestamp(value: str | None) -> float | None:
    return (
        datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        if value
        else None
    )


def diff(base: str, head: str) -> dict:
    stats = {"additions": 0, "deletions": 0, "binary": 0}
    for row in git(
        "diff", "--numstat", "--find-renames", "--no-ext-diff", base, head
    ).splitlines():
        added, deleted, _ = row.split(b"\t", 2)
        if added == b"-":
            stats["binary"] += 1
        else:
            stats["additions"] += int(added)
            stats["deletions"] += int(deleted)
    return stats


def domain(pr: dict, paths: list[str], research_issues: set[int]) -> str:
    ops = any(path.startswith(OPS) for path in paths)
    research = bool(research_issues.intersection(pr["issues"])) or any(
        path.startswith(RESEARCH) and not path.startswith(OPS) for path in paths
    )
    if ops and research:
        return "mixed"
    return "operations" if ops else "research" if research else "other"


def evidence(detail: str) -> str:
    lead = detail.splitlines()[0].lstrip("*[（(")[:70]
    if not re.search(
        r"未実行|実行なし|実機未|^実行[\s・]+していない", lead
    ) and re.search(
        r"実行検証|CPU実行|実行再現|実機|動作再現|再現確認|^再現[。:：]", lead
    ):
        return "execution_reported"
    if re.search(r"静的|未実行|実行なし", lead):
        return "static_reported"
    return "unspecified"


def screen(title: str) -> tuple[str, str]:
    """Rank records for reading. The text cues grant no authority to pass a gate."""
    if re.search(
        r"権限.*(?:侵害|越え|迂回|突破|なし)|無権限|未承認.*(?:変更|書き込|実行|通過)|"
        r"(?:データ|成果物|共有.*DB).*(?:消失|全削除|破壊)|全担当解除",
        title,
    ):
        return "blocker", "authority_or_loss"
    if re.search(
        r"(?:受入|証拠|出典|根拠).*(?:未実施|未確認|確認できな|照合できな|がない)",
        title,
    ):
        return "unresolved", "evidence_gap_cue"
    if re.search(r"^表記|^命名|^可読性|^スタイル|^誤字|^typo", title, re.I):
        return "nit", "presentation"
    if re.search(
        r"(?:テスト|テストケース).*(?:検出|検査|見逃|守|固定してい)|"
        r"(?:再計算|再取得|余計な|不要な|重複計算|冗長)|(?:表示|README).*(?:不明瞭|分かりにく)",
        title,
    ):
        return "minor", "test_or_efficiency"
    if re.search(
        r"リーク|混入|誤(?:配送|マージ|判定|計測|集計)|権限|取り違|反転|"
        r"(?:別|旧|異なる).*(?:書き込|受理|使われ|配送|送る|有効|採用|返す|受け入れ)|"
        r"(?:精度|評価|スコア|勝者|集計|対応).*(?:誤|ずれ|一致しな)|二重(?:実行|起動|登録)|"
        r"(?:許可|禁止|失敗|不一致|不正|未確認).*(?:通過|成功扱い|受理|公開でき|記録しな)|"
        r"(?:来歴|SHA-?256|digest|確定|互換|境界|分母|署名|誤って|絶対パス|欠測|不一致|食い違)|"
        r"(?:通知|再開|再試行|復旧|移行|起動|保存|読[めみ]|再現|再生成).*(?:できな|止ま|失わ|戻れ|欠け|拒否)|"
        r"(?:参照|入力|identity|キー).*(?:抜け|検査しな|欠け|照合しな)|"
        r"(?:未完了|未検出|未計測|破損).*(?:通|受|確|更新|残|見逃)|(?:終了コード0|成功)と空",
        title,
    ):
        return "major", "correctness_or_integrity"
    return "unresolved", "impact_requires_reading"


def parent_responses(instruction: str, count: int) -> list[str]:
    """Read explicit disposition words. Ambiguous numbering or fixes stay unknown."""
    responses = ["unknown"] * count
    if not instruction:
        return responses
    if re.search(
        rf"(?:全\s*{count}\s*件(?:を|とも)|{count}\s*件(?:を\s*)?(?:全て|すべて|とも)|(?:指摘|major)を(?:全て|すべて))\s*"
        r"(?:妥当(?:と判断)?|採用(?:し|した|済み|。|、)|(?:修正|解消)(?:し|済み))",
        instruction[:1000],
    ) and not re.search(
        r"一部採用|部分採用|不採用|非採用|では直さない|別件として扱う", instruction
    ):
        responses = ["adopted"] * count
    for line in instruction.splitlines():
        item = re.match(
            r"^\s*(?:#{1,5}\s+|[-*]\s+|\|\s*)?(?:\*\*)?(?:指摘\s*|[Mm])?"
            r"(\d{1,2})(?:\.|[）):：|、]|\s*[（(])\s*(.{0,120})$",
            line,
        )
        if not item or not 1 <= int(item[1]) <= count:
            continue
        text = item[2]
        if re.search(r"部分採用|一部採用", text):
            responses[int(item[1]) - 1] = "partial"
        elif re.search(r"不採用|非採用|採用しない|対象外と判断", text):
            responses[int(item[1]) - 1] = "declined"
        elif re.search(r"(?<!不)(?<!非)採用(?!条|案|候補|方針|判定|前)", text):
            responses[int(item[1]) - 1] = "adopted"
    if (
        count == 1
        and responses[0] == "unknown"
        and re.search(r"(?<!不)(?<!非)採用[・、]修正済み|指摘を採用した", instruction)
        and not re.search(r"一部採用|部分採用|不採用|非採用", instruction)
    ):
        responses[0] = "adopted"
    return responses


def prior_codes(root: Path, prior: dict) -> dict:
    groups = {
        int(match[1]): tuple(sorted(int(n) for n in re.findall(r"\d+", match[2])))
        for match in re.finditer(
            r"^\[(\d+)\] #\[([\d, ]+)\] ", (root / "titles.txt").read_text(), re.M
        )
    }
    by_prs = {tuple(sorted(run["prs"])): run["id"] for run in prior.values()}
    return {
        by_prs[groups[int(index)]]: codes
        for index, *codes in (
            line.split() for line in (root / "codes.txt").read_text().splitlines()
        )
    }


def ci_index(root: Path, requests: list[dict]) -> tuple[dict, int, int]:
    branches = defaultdict(set)
    for request in requests:
        for target in request["prs"]:
            branches[target["branch"]].add(target["number"])
    rows = [
        run
        for name in ("ci-first.jsonl", "ci-second.jsonl")
        for line in (root / name).read_text().splitlines()
        for run in json.loads(line)["runs"]
    ]
    attempts = defaultdict(list)
    attempt_rows = read(root / "ci-attempts.json")
    for row in attempt_rows:
        attempts[row["id"]].append(timestamp(row["run_started_at"]))
    if len({run["id"] for run in rows}) != len(rows) or sum(
        run["run_attempt"] - 1 for run in rows
    ) != len(attempt_rows):
        raise ValueError("incomplete or duplicate CI pages or retry data")
    index = defaultdict(list)
    for run in rows:
        numbers = run["prs"]
        if not numbers and run["head_repo"] == REPO:
            numbers = sorted(branches[run["head_branch"]])
            if len(numbers) != 1:
                continue
        for number in numbers:
            index[number].append((timestamp(run["created_at"]), attempts[run["id"]]))
    return index, len(rows), sum(map(len, attempts.values()))


def review_target(
    pr: dict,
    head: str,
    merged: dict,
    ci_rows: list,
    finish: float,
    cutoff: float,
    research_issues: set[int],
) -> dict:
    base = pr["merge_base_sha"]
    if pr["head_sha"] != head:
        raise ValueError("review result HEAD differs from the request")
    paths = (
        git("diff", "--name-only", "--no-renames", "-z", base, head)
        .decode(errors="surrogateescape")
        .split("\0")[:-1]
    )
    comparison = diff(base, head)
    end = timestamp(merged["mergedAt"])
    if end is not None and end > cutoff:
        end = None
    limit = end if end is not None else cutoff
    new_runs = sum(finish <= created <= limit for created, _ in ci_rows)
    reruns = sum(
        finish <= started <= limit for _, attempts in ci_rows for started in attempts
    )
    final_head = merged["headRefOid"]
    repair = None
    if end is not None and final_head != head:
        revisions = (
            git("rev-list", "--first-parent", final_head, f"^{head}").decode().split()
        )
        if (
            revisions
            and git("rev-parse", f"{revisions[-1]}^").decode().strip() == head
            and not git("rev-list", "--merges", f"{head}..{final_head}").strip()
        ):
            repair = {**diff(head, final_head), "commits": len(revisions)}
    return {
        "pr": pr["number"],
        "base": base,
        "head": head,
        **comparison,
        "domain": domain(pr, paths, research_issues),
        "risk_path": any(RISK_PATH.search(path) for path in paths),
        "merge_seconds": round(end - finish, 3)
        if end is not None and end >= finish
        else None,
        "merge_before_review_finished": end is not None and end < finish,
        "merged": end is not None,
        "final_head": final_head if end is not None else None,
        "post_review_ci_runs": new_runs,
        "post_review_ci_reruns": reruns,
        "linear_head_delta": repair,
    }


def extract_finding(
    key: str,
    index: int,
    finding: dict,
    *,
    response: str,
    old_response: str = "",
    old_code: str = "",
    old_severity: str = "",
) -> dict:
    sev, reason = screen(finding["title"])
    return {
        "review": key,
        "finding": index,
        "prs": "+".join(map(str, sorted(finding["prs"]))),
        "reviewer_evidence": evidence(finding["detail"]),
        "screen_severity": sev,
        "screen_reason": reason,
        "parent_response_text": response,
        "historical_code": old_code,
        "historical_response_text": old_response,
        "previous_schema_severity": old_severity,
    }


def archived_reviews(
    states: list[tuple[Path, dict]], exclusions: Counter[str]
) -> Iterator[tuple[Path, dict, dict, str]]:
    for path, state in states:
        for review in state.get("review_history", []):
            if review.get("result"):
                yield path, state, review, "progression_archived"
            else:
                exclusions["archived_round_without_result"] += 1
        if state["review"].get("result"):
            yield path, state, state["review"], "progression_latest"
        else:
            exclusions[state["request"].get("kind", "formal_without_result")] += 1


def previous_reviews(
    rows: list[tuple[Path, dict]], pr_metadata: dict, ci: dict, cutoff: float
) -> Iterator[tuple[dict, list[dict]]]:
    rounds: Counter[str] = Counter()
    for path, record in sorted(rows, key=lambda row: row[1]["finished_at"]):
        if record["status"] != "succeeded" or record["kind"] != "result":
            continue
        finish = timestamp(record["finished_at"])
        assert finish is not None and START <= finish <= cutoff
        request = record["request"]
        numbers = sorted(pr["number"] for pr in request["prs"])
        prefix = "previous:" + "+".join(map(str, numbers))
        rounds[prefix] += 1
        key = f"{prefix}:{rounds[prefix]}"
        issue_map = {pr["number"]: pr["child_issues"] for pr in record["prs"]}
        targets = [
            review_target(
                {**pr, "issues": [request["parent_issue"], *issue_map[pr["number"]]]},
                pr["head_sha"],
                pr_metadata[str(pr["number"])],
                ci[pr["number"]],
                finish,
                cutoff,
                set(),
            )
            for pr in sorted(request["prs"], key=lambda row: row["number"])
        ]
        runtime = record["runtime_settings"]
        selected = runtime["selected"]
        choices = runtime["effective"]
        started = timestamp(record["started_at"])
        assert started is not None
        resolutions = [read(p) for p in path.parent.glob("resolution-*.json")]
        receipts = {
            row["record"]["finding"] for row in resolutions if row.get("published")
        }
        found = [
            (finding, [pr["number"]])
            for pr in record["prs"]
            for finding in pr["findings"]
        ]
        if record["cross_findings"]:
            raise ValueError("predecessor cross-PR records need separate mapping")
        yield (
            {
                "review": key,
                "targets": targets,
                "parent_issue": request["parent_issue"],
                "source": "previous_schema",
                "historical_report": False,
                "historical_type": None,
                "historical_lines": None,
                "verdict": "major"
                if record["verdict"] == "request_changes"
                else record["verdict"],
                "model": choices["model"]["value"]
                if choices["model"]["value"] in MODELS
                else None,
                "effective_effort": choices["effort"]["value"]
                if choices["effort"]["value"] in EFFORTS
                else None,
                "selected_model": selected["model"]
                if selected["model"] in MODELS
                else None,
                "selected_effort": selected["effort"]
                if selected["effort"] in EFFORTS
                else None,
                "review_seconds": round(finish - started, 3),
                "finished_utc": datetime.fromtimestamp(finish, UTC).isoformat(
                    timespec="seconds"
                ),
                "confirmed_launches": read(path.parent / "execution.json").get(
                    "agent_invocations"
                ),
                "round": None,
                "decision_text": bool(receipts),
                "historical_decision_text": None,
                "tokens": {
                    "input": None,
                    "cached_read": None,
                    "cached_write": None,
                    "output": None,
                },
            },
            [
                extract_finding(
                    key,
                    i,
                    {
                        "title": finding["rule"],
                        "detail": finding["detail"],
                        "prs": numbers,
                    },
                    response="resolution_receipt"
                    if finding["id"] in receipts
                    else "unknown",
                    old_severity=finding["severity"],
                )
                for i, (finding, numbers) in enumerate(found, start=1)
            ],
        )


def collect(root: Path) -> tuple[list, list, dict]:
    cutoff = timestamp((root / "cutoff.txt").read_text().strip())
    assert cutoff is not None
    states = [(f, read(f)) for f in sorted((root / "snapshot").glob("*/state.json"))]
    old_states = [
        (f, read(f)) for f in sorted((root / "previous").glob("*/result.json"))
    ]
    prior = {row["id"]: row for row in read(root / "prior-revs.json")}
    prior_prs = {row["number"]: row for row in read(root / "prior-prs.json")}
    prior_domains = read(root / "prior-domain.json")
    codes = prior_codes(root, prior)
    ci, workflow_runs, workflow_reruns = ci_index(
        root, [x["request"] for _, x in states + old_states]
    )
    pr_metadata = read(root / "prs.json")
    reviews = []
    findings = []
    exclusions: Counter[str] = Counter()
    raw_exclusions = Counter(
        f"{state['request'].get('kind', 'formal_without_result')}/{state['status']}"
        for _, state in states
        if not state["review"].get("result")
    )
    for path, state, review, source_kind in archived_reviews(states, exclusions):
        request = state["request"]
        round_number = review["round"]
        result = review["result"]
        round_dir = path.parent / f"review-{round_number}"
        local_result = read(round_dir / "result.json")
        if any(
            result[key] != local_result[key]
            for key in ("verdict", "major", "reviewed_heads")
        ):
            raise ValueError("progression and round result disagree")
        runtime = read(round_dir / "agent-runtime/result.json")
        finish = runtime["finished_at"]
        if not START <= finish <= cutoff:
            exclusions["result_outside_capture_window"] += 1
            continue
        latest = source_kind == "progression_latest"
        from_report = latest and state["id"] in prior
        if latest and from_report != (finish <= EARLIER):
            raise ValueError(
                "historical report membership and review finish cutoff disagree"
            )
        saved = prior[state["id"]] if from_report else {}
        if from_report and (
            saved["majors"] != result["major"] or saved["verdict"] != result["verdict"]
        ):
            raise ValueError("historical verdict or findings changed")
        old_codes = codes.get(state["id"], []) if from_report else []
        if from_report and len(old_codes) != len(result["major"]):
            raise ValueError("historical code count differs from the finding count")
        ctx = read(round_dir / "context.json")
        launch_request = read(round_dir / "request.json")
        research_issues = {
            item["issue"]["number"]
            for item in ctx["issues"]
            if any(
                label["name"] in {"research", "ablation", "experiment"}
                for label in item["issue"]["labels"]
            )
        }
        numbers = sorted(map(int, result["reviewed_heads"]))
        key = "+".join(map(str, numbers)) + f":r{round_number}"
        saved_targets = {pr["number"]: pr for pr in request["prs"]}
        targets = []
        for pr in sorted(launch_request["prs"], key=lambda item: item["number"]):
            number = pr["number"]
            head = result["reviewed_heads"][str(number)]
            target = {
                **pr,
                "issues": [request["parent_issue"], *saved_targets[number]["issues"]],
            }
            targets.append(
                review_target(
                    target,
                    head,
                    pr_metadata[str(number)],
                    ci[number],
                    finish,
                    cutoff,
                    research_issues,
                )
            )
        if numbers != [t["pr"] for t in targets]:
            raise ValueError("request and result PR sets disagree")
        launch_records = [
            read(f) for f in round_dir.glob("**/agent-runtime/result.json")
        ]
        selected = result["runtime"]["selected"]
        actual = runtime["runtime"]["effective"]
        model = actual["model"].get("value")
        model = model if model in MODELS else None
        effort = actual["effort"].get("value")
        effort = effort if effort in EFFORTS else None
        usage = runtime["runtime"]["usage"].get("value", {})
        input_tokens = usage.get("input_tokens")
        if runtime["contract"]["settings"]["agent"] == "claude":
            keys = (
                "input_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            )
            input_tokens = (
                sum(usage[k] for k in keys)
                if all(isinstance(usage.get(k), int) for k in keys)
                else None
            )
        historic_lines = (
            sum(prior_prs[n]["additions"] + prior_prs[n]["deletions"] for n in numbers)
            if from_report
            else None
        )
        reviews.append(
            {
                "review": key,
                "targets": targets,
                "parent_issue": request["parent_issue"],
                "source": source_kind,
                "historical_report": from_report,
                "historical_type": prior_domains.get(state["id"])
                if from_report
                else None,
                "historical_lines": historic_lines,
                "verdict": result["verdict"],
                "model": model,
                "effective_effort": effort,
                "selected_model": selected["model"]
                if selected["model"] in MODELS
                else None,
                "selected_effort": selected["effort"]
                if selected["effort"] in EFFORTS
                else None,
                "review_seconds": round(finish - runtime["started_at"], 3),
                "finished_utc": datetime.fromtimestamp(finish, UTC).isoformat(
                    timespec="seconds"
                ),
                "confirmed_launches": sum(
                    v.get("agent_spawned") is True for v in launch_records
                ),
                "round": round_number,
                "decision_text": bool(review.get("major_repaired")),
                "historical_decision_text": bool(saved.get("major_repaired"))
                if from_report
                else None,
                "tokens": {
                    "input": input_tokens,
                    "cached_read": usage.get(
                        "cached_input_tokens", usage.get("cache_read_input_tokens")
                    ),
                    "cached_write": usage.get(
                        "cache_write_input_tokens",
                        usage.get("cache_creation_input_tokens"),
                    ),
                    "output": usage.get("output_tokens"),
                },
            }
        )
        dispositions = parent_responses(
            review.get("major_repaired", ""), len(result["major"])
        )
        earlier = parent_responses(
            saved.get("major_repaired") or "", len(result["major"])
        )
        for i, (finding, response) in enumerate(
            zip(result["major"], dispositions, strict=True), start=1
        ):
            findings.append(
                extract_finding(
                    key,
                    i,
                    finding,
                    response=response,
                    old_response=earlier[i - 1] if from_report else "",
                    old_code=old_codes[i - 1] if old_codes else "",
                )
            )
    for review, previous_findings in previous_reviews(
        old_states, pr_metadata, ci, cutoff
    ):
        reviews.append(review)
        findings.extend(previous_findings)
    before_by_kind: Counter[str] = Counter()
    live_by_id = {row["id"]: row for _, row in states}
    for row in read(root / "prior-rows.json"):
        if not row["verdict"]:
            before_by_kind[
                live_by_id[row["id"]]["request"].get("kind", "formal_without_result")
            ] += 1
    source = {
        "cutoff": datetime.fromtimestamp(cutoff, UTC).isoformat(),
        "state_records": len(states),
        "exclusions": dict(exclusions),
        "exclusion_statuses": dict(raw_exclusions),
        "earlier_exclusions": dict(before_by_kind),
        "github_ci_workflow_runs_scanned": workflow_runs,
        "github_ci_workflow_reruns_scanned": workflow_reruns,
        "previous_schema_records": dict(
            Counter(f"{row['kind']}/{row['status']}" for _, row in old_states)
        ),
        "october_polling_review_records": len(list((root / "legacy").glob("*.json"))),
        "october_polling_findings": dict(
            Counter(
                row["severity"]
                for f in (root / "legacy").glob("*.json")
                for row in read(f)["findings"]
            )
        ),
    }
    return (
        sorted(reviews, key=lambda row: row["review"]),
        sorted(findings, key=lambda row: (row["review"], row["finding"])),
        source,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="private normalized layout described in README.md"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reviews, findings, source = collect(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "reviews.jsonl").open("w", encoding="utf-8") as handle:
        for row in reviews:
            print(json.dumps(row, sort_keys=True, ensure_ascii=False), file=handle)
    with (args.output / "findings.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(findings[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(findings)
    (args.output / "source.json").write_text(
        json.dumps(source, sort_keys=True, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"{len(reviews)} reviews, {len(findings)} findings and {source['state_records']} progression records"
    )


if __name__ == "__main__":
    main()
