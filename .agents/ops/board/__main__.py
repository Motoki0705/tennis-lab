"""Parent board identity, messages and recipient state CLI."""

from __future__ import annotations

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

import argparse
import json
import os
import sys
from pathlib import Path
from typing import NoReturn

from . import messages, questions
from .errors import BoardError
from .notifiers import configured, receipts
from .reactions import react
from .redelivery import dispatch_post
from .renaming import rename
from .safety import MAX_BODY_LENGTH
from .service import agents, whoami


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise BoardError("invalid board arguments; use parent board --help")


def _question_arguments(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument(
        "--parent", type=int, help="optional subject issue owned by the session"
    )
    parser.add_argument(
        "--operation", required=required, help="operation requiring an answer"
    )
    parser.add_argument(
        "--options", required=required, help="options and recommendation"
    )
    parser.add_argument(
        "--while-waiting", required=required, help="work to continue while waiting"
    )


def main(argv: list[str] | None = None) -> int:
    try:
        parser = Parser(
            prog="parent board",
            description=__doc__,
            epilog="手順  .agents/skills/parent-session/references/board.md",
        )
        commands = parser.add_subparsers(dest="command", required=True)
        commands.add_parser("whoami", help="show the caller's active parent name")
        commands.add_parser("agents", help="list registered active parents")
        commands.add_parser(
            "migration-check",
            help="check v8 migration on temporary copies of shared state",
        )
        commands.add_parser(
            "questions", help="list unanswered human questions from all active parents"
        )
        asking = commands.add_parser("question", help="ask the human for a decision")
        asking.add_argument("--subject", required=True)
        _question_arguments(asking, required=True)
        resolving = commands.add_parser(
            "resolve", help="record a human answer given in the parent conversation"
        )
        resolving.add_argument("--post", required=True)
        resolving.add_argument("--source", required=True)
        resolving.add_argument("--body-file", required=True)
        renaming = commands.add_parser(
            "rename", help="explicitly rename a registered board session"
        )
        target = renaming.add_mutually_exclusive_group(required=True)
        target.add_argument("--current", help="current board name")
        target.add_argument("--parent", type=int, help="legacy issue selector")
        renaming.add_argument("--name")
        posting = commands.add_parser("post", help="append a post to board names")
        posting.add_argument(
            "--to",
            action="append",
            default=[],
            help="optional recipient name or all; combined with body @mentions; repeatable",
        )
        posting.add_argument(
            "--kind", choices=("info", "question", "request"), required=True
        )
        posting.add_argument("--subject", required=True)
        posting.add_argument("--body-file", required=True)
        _question_arguments(posting, required=False)
        replying = commands.add_parser("reply", help="reply to the original author")
        replying.add_argument("--post", required=True)
        replying.add_argument(
            "--to",
            action="append",
            default=[],
            help="additional name or all; combined with body @mentions and the original author; repeatable",
        )
        replying.add_argument("--body-file", required=True)
        commands.add_parser(
            "read", help="retrieve a post and mark it read"
        ).add_argument("post_id")
        commands.add_parser(
            "thread", help="read a thread and mark addressed posts read"
        ).add_argument("post_id")
        commands.add_parser("inbox", help="list received post previews").add_argument(
            "--unread", action="store_true"
        )
        acknowledging = commands.add_parser("ack", help="acknowledge a received post")
        acknowledging.add_argument("--post", required=True)
        acknowledging.add_argument(
            "--state", choices=("accepted", "declined", "done"), required=True
        )
        reacting = commands.add_parser("react", help="add or remove a free reaction")
        reacting.add_argument("--post", required=True)
        reacting.add_argument("--emoji", required=True)
        reacting.add_argument("--remove", action="store_true")
        commands.add_parser("status", help="show per-recipient states of sent posts")
        dispatching = commands.add_parser(
            "dispatch", help="retry eligible notifications of a sent post"
        )
        dispatching.add_argument("--post", required=True)
        dispatching.add_argument("--to")
        commands.add_parser(
            "receipts", help="refresh Codex queue receipt phases without sending"
        )
        viewing = commands.add_parser(
            "web", help="serve the local board for human participation"
        )
        viewing.add_argument("--port", type=int, default=8790)
        args = parser.parse_args(argv)
        env = os.environ
        exit_code = 0
        if args.command == "web":
            if not 1 <= args.port <= 65535:
                raise BoardError("board web port must be between 1 and 65535")
            from .web import serve

            return serve(env, port=args.port)
        if args.command in {"post", "reply", "resolve"}:
            with Path(args.body_file).open(encoding="utf-8") as source:
                body = source.read(MAX_BODY_LENGTH + 1)
            if args.command == "post":
                fields = (args.operation, args.options, args.while_waiting)
                details = None
                if any(value is not None for value in fields):
                    if any(value is None for value in fields):
                        raise BoardError(
                            "human questions require --operation, --options and --while-waiting"
                        )
                    details = questions.Details(*fields)
                result = messages.post(
                    env,
                    to=args.to,
                    kind=args.kind,
                    subject=args.subject,
                    body=body,
                    notifiers=configured(env),
                    question_details=details,
                    question_parent=args.parent,
                )
            elif args.command == "reply":
                result = messages.reply(
                    env,
                    post_id=args.post,
                    to=args.to,
                    body=body,
                    notifiers=configured(env),
                )
            else:
                result = messages.resolve_human(
                    env, post_id=args.post, source=args.source, answer=body
                )
        elif args.command == "question":
            result = messages.ask_human(
                env,
                subject=args.subject,
                operation=args.operation,
                options=args.options,
                while_waiting=args.while_waiting,
                question_parent=args.parent,
            )
        elif args.command == "questions":
            result = questions.pending(env)
        elif args.command == "migration-check":
            from runtime.state_contract import (
                RegistryLockBusy,
                session_migration_dry_run,
            )

            try:
                migration = session_migration_dry_run()
            except RegistryLockBusy as exc:
                raise BoardError(str(exc)) from None
            result = {
                "status": "dry_run_passed"
                if migration.required
                else "already_migrated",
                "counts": migration.counts,
            }
        elif args.command == "rename":
            result = rename(
                env, current=args.current, parent=args.parent, name=args.name
            )
        elif args.command == "read":
            result = messages.read(env, args.post_id)
        elif args.command == "thread":
            result = messages.thread(env, args.post_id)
        elif args.command == "inbox":
            result = messages.inbox(env, unread=args.unread)
        elif args.command == "ack":
            result = messages.ack(env, post_id=args.post, state=args.state)
        elif args.command == "react":
            result = react(env, post_id=args.post, emoji=args.emoji, remove=args.remove)
        elif args.command == "status":
            result = messages.status(env)
        elif args.command == "dispatch":
            result = dispatch_post(env, configured(env), post_id=args.post, to=args.to)
            exit_code = 0 if result["status"] in {"notified", "awaiting_hook"} else 1
        elif args.command == "receipts":
            result = receipts(env)
        else:
            result = whoami(env) if args.command == "whoami" else agents(env)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        if args.command == "rename" and result["display_sync"]["status"] == "error":
            return 1
        return exit_code
    except BoardError as exc:
        print(f"board: {exc}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError):
        # OS/JSON/registry errors can embed IDs, paths or arbitrary payloads.
        print(
            "board: configuration or parent registry unavailable/inconsistent",
            file=sys.stderr,
        )
    return 2


if __name__ == "__main__":
    from runtime.entry import require

    require()
    raise SystemExit(main())
