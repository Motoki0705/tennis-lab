"""Lead lifecycle with local ownership and post-commit board/display updates."""

from __future__ import annotations

import argparse
import os
import subprocess
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from registry import ownership
from registry.ownership import Action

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


def _current() -> list[dict[str, Any]]:
    try:
        return ownership.current()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise LeadError("registry_unreadable", str(exc)) from exc


def assignments(args: argparse.Namespace) -> dict[str, Any]:
    return {"assignments": _current()}


def require_current_lead(repo: str, issue: int) -> None:
    if not any(
        row["status"] == "active"
        and row["repo"] == repo.casefold()
        and row["issue"] == issue
        for row in _current()
    ):
        raise LeadError(
            "not_current_lead",
            f"this session does not hold the active assignment for {repo}#{issue}",
            "tl lead assignments で引継ぎ先と担当を確認する。",
        )


def _change(
    repo: str,
    issue: int,
    action: Action,
    *,
    summary: str | None = None,
    note: str | None = None,
    recover: bool = False,
) -> dict[str, Any]:
    from board.errors import BoardError
    from board.lifecycle import restored
    from board.service import sync_parent
    from herdr_labels.service import display_error, sync, sync_confirmed
    from issues.github import GitHub
    from lib.agy_session import AGY_LAUNCH_ENV
    from lib.identity import session_identity

    env = dict(os.environ)
    try:
        identity = session_identity(env)
        if (
            action in ("start", "accept")
            and identity.startswith("agy:")
            and env.get(AGY_LAUNCH_ENV) != "1"
        ):
            raise ValueError(
                "start agy with .agents/ops/herdr_labels/agy-lead.sh to enable the board hook"
            )
        if action == "start":
            with closing(GitHub(repo)) as github:
                if github.issue(issue)["state"] != "open":
                    raise ValueError("open な Issue だけを担当できます。")
        result = ownership.change(
            repo, issue, action, summary=summary, note=note, recover=recover
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        raise LeadError(
            "assignment_refused",
            str(exc),
            f"tl lead assignments と掲示板で担当を確認し、引継ぎ待ち・終了済みなら tl lead handoff {issue} --accept --summary <要約> --note-file <メモ> で受け取る。",
        ) from exc
    problems: dict[str, Any] = {}
    if result.problem:
        problems["session"] = result.problem

    def project(name: str, operation: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        try:
            value = operation()
        except BoardError as exc:
            value = {"status": "error", "error": str(exc)}
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            value = {"status": "error", "reason": type(exc).__name__}
            if name.endswith("display_sync"):
                value["error"] = display_error(exc)
                value["repair"] = (
                    "専用ランチャーで同じ会話を開いて tl lead start を再実行する。"
                    if identity.startswith("agy:")
                    else "表示先を確認し、必要なら tl lead display bind の後に tl lead display sync を実行する。"
                )

        if value.get("status") == "error":
            problems[name] = value
        return value

    taking = action in ("start", "accept")
    board = (
        project("board_sync", lambda: sync_parent(env, repo, issue))
        if action != "summary"
        else {}
    )
    display = project(
        "display_sync",
        lambda: sync(
            env,
            confirm_parent=taking,
            refresh_inbox=action in ("accept", "offer", "finish"),
        ),
    )
    predecessor_display = None
    if previous := result.predecessor:
        predecessor_display = project(
            "previous_display_sync", lambda: sync_confirmed(env, previous)
        )
    if taking and board.get("name"):
        project("board_delivery", lambda: restored(env))
    return {
        **({"board_name": board["name"]} if board.get("name") else {}),
        "display": display.get("status"),
        **(
            {"previous_display_sync": predecessor_display}
            if predecessor_display
            else {}
        ),
        **({"board_sync": board} if board else {}),
        **({"applied_with_problems": problems, "exit_code": 1} if problems else {}),
    }


def _repo(args: argparse.Namespace) -> str:
    repo: str = repo_slug(Path.cwd()) if args.repo is None else args.repo
    # Reject an ambiguous or unsafe state location before changing ownership.
    issue_dir(repo, args.issue)
    return repo


def _note(args: argparse.Namespace) -> str:
    """Read the external note once and reject private text before any mutation."""
    from board.safety import public
    from lib.public_text import Guard
    from runtime.context import repo_root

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
            "メモに非公開情報が含まれています。",
            "認証情報・セッション識別子・手元のパスなどを除き、再実行してください。",
        ) from exc
    return note


@contextmanager
def _locked_record(repo: str, issue: int) -> Iterator[Path]:
    """Serialize assignment changes with the lead.json update for this issue."""
    directory = issue_dir(repo, issue)
    with held(
        directory / "assignment.lock",
        LeadError(
            "assignment_in_progress",
            f"{repo}#{issue} の担当記録を更新中です。",
            "更新の終了を待ってから再実行する。",
        ),
    ):
        path = directory / "lead.json"
        if path.exists():
            read_json(path)
        yield path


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


def _record_change(
    repo: str,
    issue: int,
    action: Action,
    *,
    note: str | None = None,
    summary: str | None = None,
    recover: bool = False,
) -> dict[str, Any]:
    """The registry commits first. Retrying can repair the local timing file."""
    with _locked_record(repo, issue) as record:
        answer = _change(
            repo, issue, action, note=note, summary=summary, recover=recover
        )
        try:
            if action in ("start", "accept"):
                answer["started_at"] = _open_round(record, repo, issue)["started_at"]
            elif action == "finish" and record.exists():
                prior = read_json(record)
                if "finished_at" not in prior:
                    write_json(record, {**prior, "finished_at": utc_now()})
        except (OSError, LeadError) as exc:
            answer.setdefault("applied_with_problems", {})["record"] = {
                "reason": type(exc).__name__,
                "repair": "名簿は更新済みです。保存先を確認し、同じコマンドを再実行してください。",
            }
            answer["exit_code"] = 1
        return answer


def start(args: argparse.Namespace) -> dict[str, Any]:
    repo = _repo(args)
    answer = _record_change(repo, args.issue, "start", summary=args.summary)
    return {
        "status": "started",
        "repo": repo,
        "issue": args.issue,
        **answer,
        "next": (
            "目的を自分の言葉で言い直して人間に確かめる。合っていれば作り始め、"
            "最初の実物を早く見せる（.agents/skills/lead-session/SKILL.md）。"
        ),
    }


def summary(args: argparse.Namespace) -> dict[str, Any]:
    repo = _repo(args)
    answer = _change(repo, args.issue, "summary", summary=args.text)
    return {
        "status": "updated",
        "repo": repo,
        "issue": args.issue,
        "summary": args.text,
        **answer,
    }


def handoff(args: argparse.Namespace) -> dict[str, Any]:
    repo = _repo(args)
    if (args.summary is not None or args.recover) and not args.accept:
        raise LeadError(
            "invalid_arguments", "--summary と --recover は --accept と一緒に使う"
        )
    note = _note(args)
    answer = _record_change(
        repo,
        args.issue,
        "accept" if args.accept else "offer",
        note=note,
        summary=args.summary,
        recover=args.recover,
    )
    return {
        "status": "accepted" if args.accept else "handoff_pending",
        "repo": repo,
        "issue": args.issue,
        **answer,
        "next": (
            "引き継いだ作業の状態を tl lead status で確かめる。"
            if args.accept
            else "引き継ぐ側のセッションが tl lead handoff --accept で受け取る。"
        ),
    }


def finish(args: argparse.Namespace) -> dict[str, Any]:
    repo = _repo(args)
    note = _note(args)
    answer = _record_change(repo, args.issue, "finish", note=note)
    return {
        "status": "finished",
        "repo": repo,
        "issue": args.issue,
        **answer,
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
    from lib.identity import session_identity
    from registry.session_records import summary_fields
    from registry.state import Store, state_directory

    try:
        identity = session_identity(os.environ)
        store = Store(state_directory())
        with store.snapshot():
            row = store.parents.get(f"{repo.casefold()}#{args.issue}", {})
            assignment = {
                "assignment": row.get("status"),
                "generation": row.get("generation"),
                "current_session_is_owner": row.get("session") == identity,
                **summary_fields(store, row),
            }
            if row.get("lead_notes"):
                assignment["last_note"] = row["lead_notes"][-1]
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise LeadError("registry_unreadable", str(exc)) from exc
    if not (directory / "lead.json").is_file():
        if row:
            return {
                **assignment,
                "issue": args.issue,
                "repo": repo,
                "started_at": None,
                "next": f"同じ担当の継続は tl lead start {args.issue} --summary <要約>、引継ぎは tl lead handoff {args.issue} --accept を使う。",
            }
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
        **assignment,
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
    if owner == "board":
        from board.cli import main as board_main

        return board_main(arguments)
    from herdr_labels.cli import main as display_main

    return display_main(arguments)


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

    subparsers.add_parser(
        "assignments", help="このセッションの担当と引継ぎ待ちを一覧する"
    ).set_defaults(handler=assignments)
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
