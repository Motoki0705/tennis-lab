"""Taking, handing over and finishing an issue.

Who owns which issue lives in the assignment registry that the board and the
Herdr display already read, so a lead is registered there with the registry's
own CLI (``tl parent register`` and friends). This module only forwards: it
adds no second registry, and it keeps the registry's answer in the output.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .records import (
    LeadError,
    held,
    issue_dir,
    read_json,
    repo_slug,
    state_root,
    utc_now,
    write_json,
)

REGISTRY_TIMEOUT = 300  # seconds; the registry CLI bounds its own GitHub work


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _registry(
    repo: str, issue: int | None, *command: str, note: str | None = None
) -> dict[str, Any]:
    """Run one command of the assignment registry's CLI on the same code."""
    from runtime.context import child_command

    scope = ["--repo", repo, *(() if issue is None else ("--parent", str(issue)))]
    if note is not None:
        # Send the checked text, never a path the parent would have to re-open.
        command += ("--lead-assignment", "--note-file", "-")
    try:
        done = child_command("parent", *scope, *command).run(
            input=note,
            capture_output=True,
            encoding="utf-8",
            timeout=REGISTRY_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LeadError(
            "registry_unavailable",
            f"tl parent {command[0]}: {exc}",
            "tl parent assignments で担当の状態を確認してから、同じ操作をやり直す。",
        ) from exc
    answer = _json_object(done.stdout)
    if done.returncode != 0 or not done.stdout.strip():
        # On failure the parent may emit the observed assignment and publication
        # state on stdout, then the reason and written effects on stderr.
        failure = _json_object(done.stderr)
        if failure is not None:
            answer = {**(answer or {}), **failure}
    if answer is None:
        text = done.stdout.strip() or done.stderr.strip()
        raise LeadError(
            "registry_unreadable",
            f"tl parent {command[0]} exited {done.returncode} without a JSON object: "
            f"{text[-800:]}",
        )
    if done.returncode != 0 and answer.get("parent_action_applied") is not True:
        detail = str(answer.get("reason") or answer.get("error") or answer)
        repair = answer.get("repair") if isinstance(answer.get("repair"), str) else None
        changes_assignment = command[0] in ("register", "handoff", "release")
        if (
            issue is not None
            and changes_assignment
            and answer.get("applied") not in (None, "none")
        ):
            # The registry CLI failed after some of its effects were written. Ask
            # the registry what holds now instead of trusting the exit status.
            return _after_partial(repo, issue, command, answer, done.returncode, detail)
        if command[0] == "register" and "handoff --accept" in detail and issue:
            # The registry keeps an issue that another session finished or
            # released until the next owner takes it over explicitly.
            repair = (
                "前の担当が終了・解除したIssue。前の成果と残りを確かめてメモに書き、"
                f"tl lead handoff {issue} --accept --summary <要約> --note-file <メモ> で引き取る。"
            )
        raise LeadError(
            "assignment_refused", detail, repair, extra={"registry": answer}
        )
    # Applied, but a non-zero exit means the board or display follow-up failed.
    return {**answer, "_exit_code": done.returncode}


# What the registry lists for this session once each command has taken effect.
HELD_AFTER = {
    "register": "active",
    "handoff --accept": "active",
    "handoff": "handoff_pending",
}


def _after_partial(
    repo: str,
    issue: int,
    command: tuple[str, ...],
    answer: dict[str, Any],
    exit_code: int,
    detail: str,
) -> dict[str, Any]:
    """Settle a partly applied registry command from the registry's own listing."""
    name = "handoff --accept" if command[:2] == ("handoff", "--accept") else command[0]
    problem = {"registry": answer}
    try:
        listed = _registry(repo, None, "assignments").get("assignments")
    except LeadError as exc:
        raise LeadError(
            "assignment_uncertain",
            f"tl parent {name} failed after writing part of its effects ({detail}), "
            f"and the current assignment could not be read: {exc.detail}",
            f"tl lead board whoami と tl parent assignments で #{issue} の担当を確かめてから、同じ操作をやり直す。",
            extra=problem,
        ) from exc
    if not isinstance(listed, list):
        raise LeadError("registry_unreadable", "assignments returned no list")
    held = [
        row.get("status")
        for row in listed
        if isinstance(row, dict)
        and str(row.get("repo")).casefold() == repo.casefold()
        and row.get("parent") == issue
    ]
    if name == "release":
        took_effect = "active" not in held and "handoff_pending" not in held
    elif name in HELD_AFTER:
        took_effect = HELD_AFTER[name] in held
    else:
        took_effect = False
    if not took_effect:
        raise LeadError(
            "assignment_incomplete",
            f"tl parent {name} failed after writing part of its effects ({detail}); "
            f"the registry now lists #{issue} for this session as {held or 'not held'}",
            "原因を解消して同じ操作をやり直す（反映済みの部分は registry が照合する）。",
            extra=problem,
        )
    return {**answer, "_exit_code": exit_code}


def require_current_lead(repo: str, issue: int) -> None:
    """Use the live session's registry view, never the shared review directory."""
    rows = _registry(repo, None, "assignments").get("assignments")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise LeadError("registry_unreadable", "invalid session assignments")
    states = [
        row.get("status")
        for row in rows
        if str(row.get("repo")).casefold() == repo.casefold()
        and row.get("parent") == issue
    ]
    if states != ["active"]:
        raise LeadError(
            "not_current_lead",
            f"this session does not hold the active assignment for {repo}#{issue}",
            "tl lead board whoami と tl parent assignments で引継ぎ先と担当を確認する。",
        )


def _repo(args: argparse.Namespace) -> str:
    repo: str = repo_slug(Path.cwd()) if args.repo is None else args.repo
    # Reject an ambiguous or unsafe state location before changing ownership.
    issue_dir(repo, args.issue)
    return repo


def _note(args: argparse.Namespace) -> str:
    """Read the external note once and reject private text before any mutation."""
    from board.safety import public
    from runtime.context import repo_root
    from worker_logs.safety import Guard

    from .outbound import check_outgoing

    path = Path(args.note_file)
    if not path.is_file():
        raise LeadError("note_missing", f"no note file at {path}")
    try:
        path = path.resolve()
        if path.is_relative_to(repo_root().resolve()):
            raise LeadError("note_in_repo", "メモはリポジトリの外に置いてください。")
        note = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        raise LeadError("note_unreadable", "メモを UTF-8 で読み取れません。") from exc
    if not note:
        raise LeadError("note_empty", "メモが空です。")
    try:
        check_outgoing(note)
        public(note, {}, os.environ)
        Guard(private=(str(state_root()), str(Path.home()))).check(note)
    except ValueError as exc:
        raise LeadError(
            "unsafe_note",
            "証拠用Issueに公開できない内容がメモに含まれています。",
            "認証情報・セッション識別子・手元のパスなどを除き、再実行してください。",
        ) from exc
    return note


def _integration(answer: dict[str, Any]) -> dict[str, Any]:
    """Keep integration failures and the registry's publication recovery advice."""
    board = answer.get("board_sync")
    display = answer.get("display_sync")
    view: dict[str, Any] = {}
    if isinstance(board, dict) and board.get("name"):
        view["board_name"] = board["name"]
    if isinstance(display, dict):
        view["display"] = display.get("status")
    problems = {
        key: answer[key]
        for key in (
            "board_sync",
            "display_sync",
            "board_delivery",
            "assignment_evidence",
        )
        if isinstance(answer.get(key), dict) and answer[key].get("status") == "error"
    }
    checkpoint = answer.get("publication_exit")
    if (
        answer.get("publication_error")
        or answer.get("publication_inventory_error")
        or answer.get("remaining_publications")
        or (isinstance(checkpoint, dict) and checkpoint.get("error"))
    ):
        for key in (
            "publication_error",
            "publication_inventory_error",
            "remaining_publications",
            "publication_recovery",
            "decision_resume_command",
            "publication_exit",
        ):
            if answer.get(key) is not None:
                problems[key] = answer[key]
    if answer["_exit_code"] != 0:
        if not problems or not answer.get("parent_action_applied"):
            problems["registry_exit_code"] = answer["_exit_code"]
        if not answer.get("parent_action_applied") and answer.get("reason"):
            problems["registry_reason"] = answer["reason"]
    if problems:
        view["applied_with_problems"] = problems
        view["exit_code"] = 1
    return view


@contextmanager
def _locked_record(repo: str, issue: int) -> Iterator[Path]:
    """Keep the registry operation and its lead.json update together."""
    directory = issue_dir(repo, issue)
    with held(
        directory / "assignment.lock",
        LeadError(
            "assignment_in_progress",
            f"{repo}#{issue} の担当記録を更新中です。",
            "更新の終了を待ってから再実行する。",
        ),
    ):
        yield directory / "lead.json"


def _open_round(record: Path, repo: str, issue: int) -> dict[str, Any]:
    """The lead's local record of the current round of work on an issue."""
    lead = read_json(record) if record.exists() else None
    if lead is None or "finished_at" in lead:
        # A first start, or a new start after a finish: time it from now and
        # keep the earlier rounds for later reading.
        lead = {
            "version": 1,
            "repo": repo,
            "issue": issue,
            "started_at": utc_now(),
            **({} if lead is None else {"earlier": [*lead.pop("earlier", []), lead]}),
        }
        write_json(record, lead)
    return lead


def start(args: argparse.Namespace) -> dict[str, Any]:
    repo = _repo(args)
    summary = () if args.summary is None else ("--summary", args.summary)
    with _locked_record(repo, args.issue) as record:
        answer = _registry(repo, args.issue, "register", *summary)
        lead = _open_round(record, repo, args.issue)
    return {
        "status": "started",
        "repo": repo,
        "issue": args.issue,
        "started_at": lead["started_at"],
        "records": str(record.parent),
        **_integration(answer),
        "next": (
            "目的を自分の言葉で言い直して人間に確かめる。合っていれば作り始め、"
            "最初の実物を早く見せる（.agents/skills/lead-session/SKILL.md）。"
        ),
    }


def summary(args: argparse.Namespace) -> dict[str, Any]:
    repo = _repo(args)
    answer = _registry(repo, args.issue, "summary", "--text", args.text)
    return {
        "status": "updated",
        "repo": repo,
        "issue": args.issue,
        "summary": args.text,
        **_integration(answer),
    }


def handoff(args: argparse.Namespace) -> dict[str, Any]:
    repo = _repo(args)
    if (args.summary is not None or args.recover) and not args.accept:
        raise LeadError(
            "invalid_arguments", "--summary と --recover は --accept と一緒に使う"
        )
    command = [
        "handoff",
        *(("--accept",) if args.accept else ()),
        *(("--recover",) if args.recover else ()),
        *(() if args.summary is None else ("--summary", args.summary)),
    ]
    note = _note(args)
    with _locked_record(repo, args.issue) as record:
        answer = _registry(repo, args.issue, *command, note=note)
        if args.accept:
            _open_round(record, repo, args.issue)
    return {
        "status": "accepted" if args.accept else "handoff_pending",
        "repo": repo,
        "issue": args.issue,
        **_integration(answer),
        "next": (
            "引き継いだ作業の状態を tl lead status で確かめる。"
            if args.accept
            else "引き継ぐ側のセッションが tl lead handoff --accept で受け取る。"
        ),
    }


def finish(args: argparse.Namespace) -> dict[str, Any]:
    repo = _repo(args)
    note = _note(args)
    with _locked_record(repo, args.issue) as record:
        answer = _registry(repo, args.issue, "release", note=note)
        if record.exists():
            write_json(record, {**read_json(record), "finished_at": utc_now()})
    return {
        "status": "finished",
        "repo": repo,
        "issue": args.issue,
        **_integration(answer),
    }


def shown(args: argparse.Namespace) -> dict[str, Any]:
    """Record that the human was shown something real (a page, a video, a run)."""
    repo = _repo(args)
    with _locked_record(repo, args.issue) as record:
        lead = read_json(record)
        entry = {"at": utc_now(), "what": args.what}
        if args.url is not None:
            entry["url"] = args.url
        lead = {**lead, "shown": [*lead.get("shown", []), entry]}
        write_json(record, lead)
    return {
        "status": "recorded",
        "repo": repo,
        "issue": args.issue,
        "shown": len(lead["shown"]),
        **_first_shown(lead),
    }


def _minutes(earlier: str, later: str) -> int:
    from datetime import datetime

    return int(
        (
            datetime.fromisoformat(later) - datetime.fromisoformat(earlier)
        ).total_seconds()
        // 60
    )


def _first_shown(lead: dict[str, Any]) -> dict[str, Any]:
    """Minutes from the start to the first real thing shown, or how long without."""
    shown_items = lead.get("shown", [])
    if shown_items:
        return {
            "first_shown_after_minutes": _minutes(
                lead["started_at"], shown_items[0]["at"]
            )
        }
    if "finished_at" in lead:
        return {"first_shown_after_minutes": None}
    return {"nothing_shown_for_minutes": _minutes(lead["started_at"], utc_now())}


def status(args: argparse.Namespace) -> dict[str, Any]:
    """What this lead holds locally for one issue. Reads files only."""
    repo = _repo(args)
    directory = issue_dir(repo, args.issue)
    if not (directory / "lead.json").is_file():
        raise LeadError(
            "not_started",
            f"no lead record for {repo}#{args.issue}",
            f"tl lead start {args.issue} --summary <要約> で担当する。",
        )
    lead = read_json(directory / "lead.json")
    workers = []
    for path in sorted(directory.glob("workers/*/worker.json")):
        worker = read_json(path)
        workers.append(
            {
                "name": worker["name"],
                "turns": len(worker["turns"]),
                "worktree": worker["worktree"],
                "branch": worker["branch"],
            }
        )
    reviews = [read_json(p) for p in sorted(directory.glob("reviews/*/review.json"))]
    latest = reviews[-1] if reviews else None
    return {
        "repo": repo,
        "issue": args.issue,
        "started_at": lead["started_at"],
        "finished_at": lead.get("finished_at"),
        **_first_shown(lead),
        "shown": lead.get("shown", []),
        "workers": workers,
        "latest_review": None
        if latest is None
        else {
            key: latest[key]
            for key in ("round", "pr", "head_sha", "verdict", "finished_at")
        },
        "records": str(directory),
    }


FORWARDED = {
    "board": "担当中のAI・人間との連絡（引数は掲示板のCLIへそのまま渡す）",
    "display": "Herdrの担当表示（引数は表示のCLIへそのまま渡す）",
}


def forward(owner: str, arguments: list[str]) -> int:
    """Hand ``board``/``display`` arguments to the CLI that owns them, unchanged."""
    from runtime.context import child_command

    done = child_command("parent", owner, *arguments).run(check=False)
    return int(done.returncode)


def register(subparsers: Any) -> None:
    def issue_command(name: str, text: str) -> argparse.ArgumentParser:
        command: argparse.ArgumentParser = subparsers.add_parser(
            name, help=text, description=text
        )
        command.add_argument("issue", type=int, help="Issue番号")
        command.add_argument("--repo", help="owner/name。省略時は origin から決める")
        return command

    command = issue_command(
        "start", "openなIssueを担当する（ラベルや本文の形式は問わない）"
    )
    command.add_argument(
        "--summary", help="一覧に出す短い要約（全角12字まで）。初回は必須"
    )
    command.set_defaults(handler=start)

    command = issue_command(
        "status", "このIssueで自分が持っている記録（ワーカー・レビュー）を読む"
    )
    command.set_defaults(handler=status)

    command = issue_command(
        "shown", "人間に実物（ページ・動画・実行結果）を見せたことを記録する"
    )
    command.add_argument("--what", required=True, help="何を見せたか（1行）")
    command.add_argument("--url", help="見せたもののURL（あれば）")
    command.set_defaults(handler=shown)

    command = issue_command("summary", "一覧に出す要約を更新する")
    command.add_argument("--text", required=True)
    command.set_defaults(handler=summary)

    command = issue_command("handoff", "別のセッションへ引き継ぐ／引き継ぎを受け取る")
    command.add_argument("--accept", action="store_true", help="受け取る側が指定する")
    command.add_argument(
        "--recover",
        action="store_true",
        help="前の担当が予期せず止まったことを確かめたうえで引き取る",
    )
    command.add_argument("--summary", help="--accept のときの要約")
    command.add_argument("--note-file", required=True, help="引き継ぎメモ")
    command.set_defaults(handler=handoff)

    command = issue_command("finish", "担当を終える（成果と残りをメモに書く）")
    command.add_argument("--note-file", required=True, help="終了メモ")
    command.set_defaults(handler=finish)

    # Listed for --help only: cli.main forwards these before argparse runs, so
    # that every argument, --help included, reaches the CLI that owns them.
    for owner, text in FORWARDED.items():
        subparsers.add_parser(name=owner, help=text, add_help=False)
