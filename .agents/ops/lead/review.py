"""``tl lead review``: one formal review round of the lead's integrated PR HEAD.

The reviewer reads the lead's own worktree read-only; no review worktree is
created. The worktree must be exactly the PR HEAD with no tracked changes and
no untracked (not ignored) files, before and after the run, so the saved
verdict names the commit it read. The diff and merge base are taken from that
PR HEAD commit, not from ``HEAD``. One round per issue runs at a time (an
exclusive lock in the issue's records). A failed run leaves no
``review.json``; the gate then has nothing to accept.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from contextlib import AbstractContextManager
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING, Any

from .records import LeadError

if TYPE_CHECKING:
    from .github import GhClient

DEFAULT_TIMEOUT = 1800
COMMENT_LIMIT = 60000
PROMPT = Path(__file__).with_name("review_prompt.md")
LOCK_NAME = "review.lock"
STOP_TIMEOUT = 60
# The runner enforces --timeout itself; this is the wait beyond it.
RUNNER_GRACE = 300


def _require_worktree(root: Path, head: str) -> None:
    from .records import run_git

    local = run_git(root, "rev-parse", "HEAD")
    if local != head:
        raise LeadError(
            "worktree_not_pr_head",
            f"worktree HEAD {local} is not PR HEAD {head}",
            "統合した版を push して PR の HEAD と一致させてから再実行する",
        )
    tracked = run_git(root, "diff", "--name-only", "HEAD").splitlines()
    untracked = run_git(
        root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "--directory",
        "--no-empty-directory",
    ).splitlines()
    if tracked or untracked:
        parts = [
            f"{label}: " + ", ".join(names[:10]) + (" ..." if len(names) > 10 else "")
            for label, names in (
                ("tracked files have uncommitted changes", tracked),
                ("untracked files not in HEAD", untracked),
            )
            if names
        ]
        raise LeadError(
            "worktree_dirty",
            "; ".join(parts),
            "変更をコミットして push するか、取り除いて（または ignore して）から再実行する",
        )


def _review_lock(records: Path) -> AbstractContextManager[None]:
    """Hold the issue's review lock for one round, or refuse at once."""
    from .records import held

    path = records / LOCK_NAME
    return held(
        path,
        LeadError(
            "review_in_progress",
            f"another review of this issue holds {path}",
            "実行中の tl lead review の終了を待ってから再実行する",
        ),
    )


def _runner_wait(timeout: float) -> float:
    """How long review waits for the runner it launched."""
    return timeout + RUNNER_GRACE


def _stop_runner(run_dir: Path) -> str:
    """Stop the run like ``tl lead worker stop``; the outcome, for the detail."""
    from runtime.context import child_command

    try:
        done = child_command("agent-runtime", "stop", "--run-dir", str(run_dir)).run(
            check=False, capture_output=True, text=True, timeout=STOP_TIMEOUT
        )
    except subprocess.TimeoutExpired:
        return f"runner stop did not end in {STOP_TIMEOUT}s; inspect local processes"
    if done.returncode:
        message = (done.stderr or done.stdout or "").strip()[-300:]
        return f"runner stop exited {done.returncode}: {message or '(no output)'}"
    try:
        summary = json.loads(done.stdout)
        alive = [
            key
            for key in ("runner_alive", "agent_alive", "agent_group_alive")
            if summary[key] is not False
        ]
    except (ValueError, KeyError, TypeError) as exc:
        return f"runner stop output is not its summary: {exc}"
    if alive:
        return "runner stop left processes: " + ", ".join(alive)
    return "runner and reviewer stopped"


def _merge_base(root: Path, base_ref: str, base_oid: str, head: str) -> str:
    from .records import run_git

    try:
        return run_git(root, "--no-replace-objects", "merge-base", base_oid, head)
    except LeadError as exc:
        raise LeadError(
            "base_ref_missing",
            f"cannot compare {base_ref} at {base_oid} with {head}",
            f"git fetch origin {base_ref} を実行してから再実行する",
        ) from exc


def _new_review_dir(reviews: Path) -> Path:
    """Reserve the next ``reviews/<nnn>`` directory (exclusive mkdir)."""
    from .records import require_private_path

    require_private_path(reviews)
    reviews.mkdir(parents=True, exist_ok=True, mode=0o700)
    taken = [int(d.name) for d in reviews.iterdir() if d.name.isdigit()]
    number = max(taken, default=0) + 1
    while True:
        directory = reviews / f"{number:03d}"
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            number += 1
            continue
        return directory


def blocker_id(round_number: int, index: int) -> str:
    return f"B{index}" if round_number == 1 else f"R{round_number}-B{index}"


def _fenced(text: str) -> str:
    fence = "~~~~"
    while fence in text:
        fence += "~"
    return f"{fence}text\n{text}\n{fence}"


def _related(finding: dict[str, Any]) -> str:
    numbers = finding.get("related_prs", [])
    return "（関連 " + ", ".join(f"#{n}" for n in numbers) + "）" if numbers else ""


def _previous_section(previous: dict[str, Any], response: str | None) -> str:
    lines = [
        f"## 前ラウンド（ラウンド {previous['round']}、commit {previous['head_sha']}）の blocker",
        "",
    ]
    if previous["blockers"]:
        for blocker in previous["blockers"]:
            lines += [
                f"### {blocker['id']} {blocker['title']}{_related(blocker)}",
                f"- 発生条件: {blocker['trigger']}",
                f"- 失敗の現れ方: {blocker['failure']}",
                f"- 根拠: {blocker['detail']}",
                "",
            ]
    else:
        lines += ["（前ラウンドは blocker なしで承認。その後 HEAD が変わった）", ""]
    lines += [
        "## リードの回答",
        "",
        _fenced(response) if response is not None else "（回答なし）",
        "",
        "## 前ラウンドの blocker の扱い",
        "",
        "- 現在の HEAD で直っていれば blocker にしない。",
        "- リードの回答に同意できれば取り下げ、summary に ID と理由を書く。",
        "- 同意できなければ blocker として維持し、title の先頭に元の ID を書いて新しい blocker と同じ形式で返す。",
        "- 新しく見つかった問題も同じ基準で判定する。",
    ]
    return "\n".join(lines)


def build_prompt(
    *,
    issue: dict[str, Any],
    pr: dict[str, Any],
    round_number: int,
    merge_base: str,
    diff_stat: str,
    diff_file: Path,
    previous: dict[str, Any] | None,
    response: str | None,
) -> str:
    from runtime.context import ops_root

    # The finding criteria have one home, the formal review's own instructions.
    findings = (ops_root() / "review/finding_instructions.md").read_text(
        encoding="utf-8"
    )
    template = Template(PROMPT.read_text(encoding="utf-8"))
    head = template.substitute(
        issue=issue["number"],
        pr=pr["number"],
        head=pr["headRefOid"],
        round=round_number,
        base_ref=pr["baseRefName"],
        merge_base=merge_base,
        diff_file=diff_file,
        findings=findings.strip(),
    )
    sections = [
        head.strip(),
        f"## Issue #{issue['number']}: {issue['title']}\n\n{_fenced(issue['body'])}",
        f"## PR #{pr['number']}: {pr['title']}\n\n{_fenced(pr['body'])}",
        f"## 変更の概要（git diff --stat {merge_base}..{pr['headRefOid']}）"
        f"\n\n{_fenced(diff_stat)}",
    ]
    if previous is not None:
        sections.append(_previous_section(previous, response))
    return "\n\n".join(sections) + "\n"


def _comment_head(review: dict[str, Any]) -> list[str]:
    verdict = (
        "承認（blocker なし）"
        if review["verdict"] == "approved"
        else "要修正（blocker あり）"
    )
    return [
        f"<!-- lead-review:v1 round={review['round']} head={review['head_sha']} -->",
        f"## 正式レビュー ラウンド {review['round']}: {verdict}",
        "",
        f"対象: #{review['pr']} の `{review['head_sha']}`（Issue #{review['issue']}、reviewer: {review['agent']}）",
        "",
    ]


def reduced_comment(review: dict[str, Any]) -> str:
    """The round's outcome with no reviewer text, for a body that cannot be public."""
    ids = "、".join(blocker["id"] for blocker in review["blockers"])
    return (
        "\n".join(
            [
                *_comment_head(review),
                f"blocker {len(review['blockers'])} 件{f'（{ids}）' if ids else ''}、"
                f"minor {len(review['minors'])} 件。",
                "",
                "レビューの本文は公開前の検査を通らなかったため載せていない。"
                "内容はリードの手元の記録にある。",
            ]
        )
        + "\n"
    )


def comment_body(review: dict[str, Any]) -> str:
    from lib.ops_review.review_policy import neutralize_markers as safe

    lines = [
        *_comment_head(review),
        "### 要約",
        "",
        safe(review["summary"]),
    ]
    if review["blockers"]:
        lines += ["", "### Blocker"]
        for blocker in review["blockers"]:
            lines += [
                "",
                f"#### {blocker['id']} {safe(blocker['title'])}{_related(blocker)}",
                "",
                f"- **発生条件**: {safe(blocker['trigger'])}",
                f"- **失敗の現れ方**: {safe(blocker['failure'])}",
                f"- **根拠**: {safe(blocker['detail'])}",
            ]
    if review["minors"]:
        lines += ["", "### Minor", ""]
        lines += [
            f"- **{safe(m['title'])}**{_related(m)}: {safe(m['detail'])}"
            for m in review["minors"]
        ]
    if review["unchecked"]:
        lines += ["", "### 未確認", ""]
        lines += [f"- {safe(item)}" for item in review["unchecked"]]
    return "\n".join(lines) + "\n"


def public_comment(
    body: str, *, roots: list[str], private: list[str], repo: str, commit: str
) -> tuple[str | None, str | None]:
    """The text that may be posted, or why none of it may (one of the two).

    The existing publication guard makes paths under the checkout roots
    repository-relative and masks other local paths and private values.
    Credentials, session identifiers and unsafe URLs cannot be masked: they
    withhold the whole text.
    """
    from worker_logs.journal import PublicationError
    from worker_logs.safety import Guard

    from .outbound import check_outgoing

    if len(body) > COMMENT_LIMIT:
        return None, f"comment exceeds {COMMENT_LIMIT} characters"
    try:
        check_outgoing(body)
        clean = Guard(private, roots, repo=repo, commit=commit).sanitize(body)
    except PublicationError as exc:
        return None, f"public check failed: {exc}"
    return clean.text, None


def _runner_record(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "result.json"
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _failed(
    run_dir: Path, reason: str, detail: str, args: argparse.Namespace, code: int
) -> dict[str, Any]:
    retry = f"tl lead review --issue {args.issue} --pr {args.pr}"
    if args.response_file is not None:
        retry += f" --response-file {args.response_file}"
    return {
        "status": "review_failed",
        "reason": reason,
        "detail": detail,
        "run_dir": str(run_dir),
        "next": f"run_dir の result.json と stderr.log を確認し、原因を除いてから {retry} で再実行する",
        "exit_code": code or 1,
    }


def review_command(args: argparse.Namespace) -> dict[str, Any]:
    from lib.review_settings import load_policy, policy_agent

    from . import github
    from .gate import require_single_issue
    from .records import issue_dir, repo_slug, worktree_root

    if args.timeout <= 0:
        raise LeadError(
            "invalid_timeout", f"--timeout must be positive: {args.timeout}"
        )
    root = worktree_root(Path.cwd())
    repo = repo_slug(root)
    # The reviewer is a repository setting (agents.conf REVIEW_AGENT), not a
    # per-run choice.
    agent = policy_agent(load_policy(None))
    gh = github.client(root)
    pr = gh.pr(args.pr)
    if pr["state"] != "OPEN":
        raise LeadError(
            "pr_not_open", f"PR #{args.pr} is {pr['state']}", "open の PR を指定する"
        )
    if not github.references_issue(pr["body"], repo, args.issue):
        raise LeadError(
            "pr_does_not_reference_issue",
            f"PR #{args.pr} body does not reference Issue #{args.issue}",
            f"PR 本文に Closes #{args.issue}（または Refs #{args.issue}）を書いてから再実行する",
        )
    head = pr["headRefOid"]
    _require_worktree(root, head)
    issue = gh.issue(args.issue)
    merge_base = _merge_base(root, pr["baseRefName"], pr["baseRefOid"], head)
    # From reading the previous round to posting the comment: one round at a
    # time per issue, or round numbers collide.
    with _review_lock(issue_dir(repo, args.issue)):
        require_single_issue(repo, args.issue, args.pr)
        return _round(args, root, repo, agent, gh, pr, issue, merge_base)


def _round(
    args: argparse.Namespace,
    root: Path,
    repo: str,
    agent: str,
    gh: GhClient,
    pr: dict[str, Any],
    issue: dict[str, Any],
    merge_base: str,
) -> dict[str, Any]:
    from lib.agent_events import runtime_errors_failed
    from lib.ops_review.parent_review_policy import parse_output
    from lib.review_settings import runtime_view
    from runtime.context import ops_root, runner_command

    from .gate import reviews
    from .records import (
        issue_dir,
        main_root,
        run_git,
        state_root,
        utc_now,
        write_json,
    )

    head = pr["headRefOid"]
    done = reviews(repo, args.issue, args.pr)
    previous = done[-1][1] if done else None
    response = None
    if args.response_file is not None:
        if previous is None:
            raise LeadError(
                "response_without_review",
                f"PR #{args.pr} has no earlier review to respond to",
                "--response-file を外して1回目のレビューを実行する",
            )
        try:
            response = Path(args.response_file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise LeadError(
                "response_unreadable",
                f"{args.response_file}: {exc}",
                "UTF-8 の回答ファイルを指定する",
            ) from exc
        if not response.strip():
            raise LeadError("response_empty", f"{args.response_file} is empty")
    elif previous is not None and previous["blockers"]:
        raise LeadError(
            "response_required",
            f"round {previous['round']} has blockers "
            + ", ".join(b["id"] for b in previous["blockers"]),
            "各 blocker への対応（修正した commit、または不同意の理由）を書いたファイルを --response-file で渡す",
        )
    round_number = len(done) + 1

    directory = _new_review_dir(issue_dir(repo, args.issue) / "reviews")
    run_dir = directory / "run"
    inputs = directory / "input"
    inputs.mkdir(mode=0o700)
    diff_file = inputs / "diff.patch"
    diff_file.write_text(
        run_git(root, "--no-replace-objects", "diff", f"{merge_base}..{head}") + "\n",
        encoding="utf-8",
    )
    prompt = directory / "prompt.md"
    prompt.write_text(
        build_prompt(
            issue=issue,
            pr=pr,
            round_number=round_number,
            merge_base=merge_base,
            diff_stat=run_git(
                root, "--no-replace-objects", "diff", "--stat", f"{merge_base}..{head}"
            ),
            diff_file=diff_file,
            previous=previous,
            response=response,
        ),
        encoding="utf-8",
    )
    ops = ops_root()
    command = runner_command(
        ops / "lib/agent_exec.sh",
        "--agent", agent,
        "--profile", "review",
        "--mode", "read-only",
        "--cwd", str(root),
        "--read-dir", str(inputs),
        "--prompt-file", str(prompt),
        "--json-schema", str(ops / "review/result_schema.json"),
        "--run-dir", str(run_dir),
        "--timeout", str(args.timeout),
    )  # fmt: skip
    try:
        launched = command.run(
            capture_output=True,
            text=True,
            timeout=_runner_wait(args.timeout),
            check=False,
        )
    except subprocess.TimeoutExpired:
        # Killing the launcher can leave the runner and its reviewer alive.
        stopped = _stop_runner(run_dir)
        return _failed(
            run_dir, "runner_timeout", f"the runner did not end; {stopped}", args, 1
        )
    record = _runner_record(run_dir)
    if (
        record is None
        or record.get("result") != "completed"
        or record.get("exit_code") != 0
        or launched.returncode != 0
        or record.get("cleanup_complete") is not True
        or runtime_errors_failed(record)
    ):
        detail = (
            "no runner result.json"
            if record is None
            else f"result={record.get('result')} turn_end_reason={record.get('turn_end_reason')}"
        )
        stderr = launched.stderr.strip().splitlines()
        if stderr:
            detail += f"; stderr: {stderr[-1][:300]}"
        return _failed(run_dir, "reviewer_failed", detail, args, launched.returncode)
    try:
        result = parse_output(
            (run_dir / "final.md").read_text(encoding="utf-8"), [args.pr]
        )
    except (OSError, ValueError) as exc:
        return _failed(run_dir, "invalid_output", str(exc), args, 1)
    try:
        _require_worktree(root, head)
    except LeadError as exc:
        return _failed(
            run_dir, "worktree_changed", f"during the review: {exc.detail}", args, 1
        )

    blockers = [
        {
            "id": blocker_id(round_number, i),
            "related_prs": b.get("related_prs", []),
            **{k: b[k] for k in ("title", "trigger", "failure", "detail")},
        }
        for i, b in enumerate(result["blockers"], start=1)
    ]
    view = runtime_view(record)
    review = {
        "version": 1,
        "round": round_number,
        "issue": args.issue,
        "pr": args.pr,
        "head_sha": head,
        "base_ref": pr["baseRefName"],
        "merge_base": merge_base,
        "agent": agent,
        "verdict": "blocked" if blockers else "approved",
        "summary": result["summary"],
        "blockers": blockers,
        "minors": [
            {
                "title": m["title"],
                "detail": m["detail"],
                "related_prs": m.get("related_prs", []),
            }
            for m in result["minors"]
        ],
        "unchecked": result["unchecked"],
        "selected": view["selected"],
        "effective": view["effective"],
        "finished_at": utc_now(),
        "comment_url": None,
    }
    review_path = directory / "review.json"
    write_json(review_path, review)

    from worker_logs.sources import IDENTITIES, runtime_identifiers

    body, withheld = public_comment(
        comment_body(review),
        roots=[str(root), str(main_root(root))],
        private=[
            str(state_root()),
            str(Path.home()),
            *runtime_identifiers(record),
            *(os.environ[key] for key in IDENTITIES if key in os.environ),
        ],
        repo=repo,
        commit=head,
    )
    output: dict[str, Any] = {
        "status": "reviewed",
        "verdict": review["verdict"],
        "round": round_number,
        "pr": args.pr,
        "head_sha": head,
        "blockers": [{"id": b["id"], "title": b["title"]} for b in blockers],
        "minors": len(review["minors"]),
        "review_json": str(review_path),
        "selected": view["selected"],
    }
    if body is None:
        # The PR still gets the outcome: the verdict and counts, no reviewer text.
        body = reduced_comment(review)
        output["comment_reason"] = withheld
    try:
        review["comment_url"] = gh.comment_pr(args.pr, body)
    except LeadError as exc:
        output.update(comment="failed", comment_reason=exc.detail, exit_code=1)
    else:
        output.update(
            comment="posted" if withheld is None else "reduced",
            comment_url=review["comment_url"],
        )
    # The local record says whether the shared record (the PR comment) exists.
    review["comment"] = output["comment"]
    if "comment_reason" in output:
        review["comment_reason"] = output["comment_reason"]
    write_json(review_path, review)
    if review["verdict"] == "approved":
        output["next"] = (
            f"tl lead gate --issue {args.issue} --pr {args.pr} で合格を確かめ、tl lead merge へ進む"
        )
    else:
        output["next"] = (
            "blocker ごとに、直した内容か不同意の理由をファイルに書き（直した分は push する）、"
            f"tl lead review --issue {args.issue} --pr {args.pr} --response-file <F> で再レビューする"
        )
    if output["comment"] == "reduced":
        output["next"] += (
            "。PR には判定と件数だけを投稿した（本文は公開検査を通らなかった。"
            "review.json にある）"
        )
    return output


def register(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    text = "PRの現在のHEAD（この worktree と同じ版）を正式レビューに1回かける"
    parser = subparsers.add_parser("review", help=text, description=text)
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument(
        "--response-file",
        type=Path,
        help="前回の指摘への回答（直した内容、または不同意の理由）。前回に指摘があれば必須",
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help="reviewer の上限秒数"
    )
    parser.set_defaults(handler=review_command)
