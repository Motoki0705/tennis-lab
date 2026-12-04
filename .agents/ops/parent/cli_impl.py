"""Explicit parent orchestration. Writes only when an agent calls a subcommand."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import closing, nullcontext, suppress
from pathlib import Path
from typing import Any

from decision_logs import parent_commands as decision_capture
from decision_logs.capture import CURRENT
from lib.agent_settings import implementation_models
from lib.agy_session import AGY_LAUNCH_ENV, CONVERSATION_ENV, AgyExcluded
from lib.identity import session_identity
from lib.state_files import StateFileError
from runtime import skill_notice
from runtime.context import RuntimeContextError, repo_root
from runtime.context import response as runtime_response
from worker_logs.sources import read_original

from . import forwarding, metrics, worker_notifications
from .agreement_comments import record_ignored
from .execution import execution_input, record_autonomous, validate_candidate
from .github import GitHub
from .log_publication import BEFORE_WORKER, Continuation, read_only
from .manual_workers import RunnerEnvironmentUnavailable, require_runner_environment
from .policy import issue_number, nonempty, number, object_value
from .proposals import receive
from .session import ParentSession
from .state import RegistryStateError, Store, state_directory, unique_object


def read_text(path: str) -> str:
    return nonempty(Path(path).read_text(encoding="utf-8"), path)


def saved_note(session: ParentSession, reference: str) -> str:
    from .policy import digest

    history = session.gh.record_history(session.parent, session.login)
    history.require_valid()
    notes = [
        r
        for r in history.records
        if r.payload.get("event") == "note"
        and r.publisher_verified
        and reference in (r.url, r.payload.get("body_sha256"))
    ]
    if not notes:
        raise ValueError("evidence-ref must identify a verified note of this parent")
    values = set()
    for note in notes:
        _, separator, body = note.body.partition("\n\n")
        if not separator or digest(body) != note.payload["body_sha256"]:
            raise ValueError("saved evidence content changed")
        values.add(body)
    if len(values) != 1:
        raise ValueError("ambiguous evidence reference")
    return values.pop()


def read_object(path: str) -> dict[str, Any]:
    return object_value(json.loads(read_text(path), object_pairs_hook=unique_object))


WORK_ITEM_HELP = (
    "担当Issue番号。正式な子なしでは --parent と同じ番号を指定（子の新設ではない）"
)


def parser() -> argparse.ArgumentParser:
    from .cli_help import configure

    root = argparse.ArgumentParser(
        prog="parent",
        description="親Issueの担当、委任、正式レビュー、受入を管理。共通引数は操作名の前に指定する。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    try:
        models = implementation_models()
    except (OSError, ValueError) as exc:
        root.error(str(exc))
    root.add_argument("--repo", help="対象のowner/repo。省略時はgit remoteから特定")
    root.add_argument(
        "--state-dir",
        type=Path,
        help="親registryの場所。自律親はbootstrapのparent_state_dirを指定",
    )
    root.add_argument(
        "--dispatcher-state-dir",
        type=Path,
        help="自律親のワーカー操作に使うbootstrapのdispatcher_state_dir",
    )
    root.add_argument(
        "--parent",
        help="担当する親Issue番号またはGitHub Issue URL",
    )
    commands = root.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser("register").add_argument(
        "--summary",
        help="sidebar summary (<= 24 display columns); required unless already saved",
    )
    commands.add_parser("summary").add_argument("--text", required=True)
    commands.add_parser("assignments")
    for command in (
        "status",
        "checking",
        "wait-supplement",
        "reconcile",
        "sync",
        "state-migrate",
    ):
        commands.add_parser(command)
    commands.add_parser("note").add_argument("--body-file", required=True)
    commands.add_parser("notify").add_argument("--spec", required=True)
    commands.add_parser("evidence").add_argument("--create", action="store_true")
    evidence_close = commands.add_parser(
        "evidence-close"
    ).add_mutually_exclusive_group()
    evidence_close.add_argument(
        "--dry-run", action="store_true", help="対象を表示する（既定）"
    )
    evidence_close.add_argument(
        "--apply", action="store_true", help="照合済みの証拠用Issueを閉じる"
    )
    publication = commands.add_parser("publish-decision-log")
    publication.add_argument("--dry-run", action="store_true")
    publication.add_argument("--retry", action="store_true")
    publication.add_argument(
        "--unassigned-parent",
        type=int,
        help="publish another unassigned parent's records as this active parent",
    )
    for name in ("worker-log-status", "publish-worker-log"):
        log = commands.add_parser(name)
        if name == "publish-worker-log":
            targets = log.add_mutually_exclusive_group(required=True)
            targets.add_argument("--child", type=int, help=WORK_ITEM_HELP)
            targets.add_argument("--all-parents", action="store_true")
            targets.add_argument("--adopt-orphan-prs", action="store_true")
            log.add_argument("--source-parent", type=int, action="append")
            log.add_argument("--pr", type=int, nargs="+")
        else:
            log.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
        log.add_argument("--turn", type=int)
        log.add_argument("--delegation-key")
        if name == "publish-worker-log":
            log.add_argument("--dry-run", action="store_true")
            log.add_argument(
                "--retry",
                action="store_true",
                help="recheck a repaired blocked publication without changing its frozen input",
            )
    from project_progress.schema import EVENTS, OWNER, PROJECT_NUMBER

    for command in ("project-setup", "project-sync"):
        project = commands.add_parser(command)
        project.add_argument("--owner", default=OWNER)
        project.add_argument("--project", type=int, default=PROJECT_NUMBER)
        mode = project.add_mutually_exclusive_group()
        mode.add_argument(
            "--apply", action="store_true", help="write the planned Project changes"
        )
        mode.add_argument(
            "--dry-run", action="store_true", help="print the plan (default)"
        )
        if command == "project-sync":
            project.add_argument("--event", choices=EVENTS, required=True)
            project.add_argument("--spec", required=True)
    commands.add_parser("workflow-report").add_argument("--spec", required=True)
    cancellation = commands.add_parser("record-cancellation")
    cancellation.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    cancellation.add_argument("--spec", required=True)
    for name in ("start-worker", "continue-worker", "inspect-worker", "stop-worker"):
        worker = commands.add_parser(name)
        worker.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
        if name in {"start-worker", "continue-worker"}:
            worker.add_argument(
                "--prompt-file",
                required=name == "start-worker",
                help="task/fix instructions; pending planning answers are sent automatically",
            )
            worker.add_argument(
                "--additional-instruction-file",
                help="extra instructions appended separately to a pending planning answer",
            )
            if name == "start-worker":
                worker.add_argument("--model", choices=models)
            else:
                worker.add_argument("--model", help="must match the saved worker model")
            worker.add_argument(
                "--planning",
                action="store_true",
                help="investigate and report before implementation",
            )
        if name == "start-worker":
            worker.add_argument("--branch")
            worker.add_argument("--worktree", type=Path)
            worker.add_argument(
                "--from",
                dest="base_ref",
                help="基準commitから専用branchとworktreeを準備する",
            )
        if name == "continue-worker":
            worker.add_argument("--evidence-file")
        if name == "inspect-worker":
            worker.add_argument("--result-id", help="通知IDで対象の系列とrunを指定する")
        if name == "stop-worker":
            worker.add_argument("--spec", required=True)
    commands.add_parser("ack-worker-result").add_argument("--id", required=True)
    inputs = commands.add_parser("basis-input")
    inputs.add_argument("--ignored-comments")
    inputs.add_argument("--context")
    commands.add_parser("basis-record").add_argument("--spec", required=True)
    candidate = commands.add_parser("basis-check")
    candidate.add_argument("--basis-sha256", required=True)
    candidate.add_argument("--generation", type=int, required=True)
    commands.add_parser("basis-revoke").add_argument("--reason-file", required=True)
    commands.add_parser("agreement-ignore-comments").add_argument(
        "--ignored-comments", required=True
    )
    release = commands.add_parser("release")
    release.add_argument("--ended", action="store_true")
    release_input = release.add_mutually_exclusive_group(required=True)
    release_input.add_argument("--note-file")
    release_input.add_argument(
        "--spec", help="structured acceptance and next improvements; requires --ended"
    )
    handoff = commands.add_parser("handoff")
    handoff.add_argument("--accept", action="store_true")
    handoff.add_argument(
        "--summary",
        help="sidebar summary for --accept; required unless already saved",
    )
    handoff.add_argument(
        "--recover",
        action="store_true",
        help="explicit takeover after inspecting an unexpectedly interrupted owner",
    )
    handoff.add_argument("--note-file", required=True)
    agree = commands.add_parser("agree")
    agree_input = agree.add_mutually_exclusive_group(required=True)
    agree_input.add_argument("--spec")
    agree_input.add_argument("--improvement-approval")
    agree.add_argument("--report", type=int)
    agree.add_argument("--proposal")
    commands.add_parser("create-child").add_argument("--spec", required=True)
    receipt = commands.add_parser("receive-proposal")
    receipt.add_argument("--report", type=int, required=True)
    receipt.add_argument("--proposal", required=True)
    delegate = commands.add_parser("delegate")
    delegate.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    delegate.add_argument("--agent", choices=("codex",), required=True)
    delegate.add_argument("--branch", required=True)
    delegate.add_argument(
        "--worktree",
        type=Path,
        required=True,
        help="メインcheckoutの .claude/worktrees 配下に作成済みの専用worktree",
    )
    delegate.add_argument("--dependencies", type=int, nargs="*")
    delegate.add_argument(
        "--restart-evidence-file",
        help="再予約または旧Astraからの引継ぎで、元の担当の終了と引継ぎ内容を記したファイル",
    )
    result = commands.add_parser("record-result")
    result.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    result.add_argument("--evidence-file", required=True)
    policy = commands.add_parser("configure-delegation")
    policy.add_argument(
        "--max-parallel-children", required=True, help="all or a positive integer"
    )
    policy.add_argument("--reason-file", required=True)
    ended = commands.add_parser("record-worker-ended")
    ended.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    ended.add_argument("--delegation-id", required=True)
    ended.add_argument("--evidence-file", required=True)
    manual = commands.add_parser("run-worker")
    manual.add_argument(
        "--from",
        dest="base_ref",
        help="新規担当のworktree準備・委任・初回起動をまとめる",
    )
    manual.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    manual.add_argument(
        "--prompt-file",
        type=Path,
        help="task/fix instructions; pending planning answers are sent automatically",
    )
    manual.add_argument("--additional-instruction-file")
    continuation = manual.add_mutually_exclusive_group()
    continuation.add_argument("--resume", action="store_true")
    continuation.add_argument(
        "--replace-session",
        action="store_true",
        help="start a new session with explicit evidence that the saved session cannot resume",
    )
    manual.add_argument(
        "--planning",
        action="store_true",
        help="investigate and report before implementation",
    )
    manual.add_argument("--restart-evidence-file")
    manual.add_argument("--repair-id")
    manual.add_argument("--repair-pr", type=int)
    manual.add_argument(
        "--model",
        help=f"initial model ({', '.join(models)}); resume inherits the saved model",
    )
    manual.add_argument(
        "--model-reason-file",
        help="optional note retained with the worker record",
    )
    cancel_launch = commands.add_parser("cancel-worker-launch")
    cancel_launch.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    cancel_launch.add_argument("--run-dir", type=Path, required=True)
    run_record = commands.add_parser("record-worker-run")
    run_record.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    run_record.add_argument("--run-dir", type=Path, required=True)
    run_record.add_argument(
        "--existing-pr", type=int, help="未登録の作成workerを既存PRと照合する"
    )
    wait = commands.add_parser(
        "wait-worker", help="指定ワーカーの終了・回収と手動委任の後続処理を待つ"
    )
    wait.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    wait.add_argument(
        "--after-run",
        metavar="RUN_DIR|none",
        help="手動担当の次のrunを待つ。初回は none、再開時は直前の run_dir",
    )
    wait.add_argument(
        "--timeout", type=float, help="finite positive seconds; default: no limit"
    )
    decision = commands.add_parser(
        "decide-worker-plan",
        help="bind a parent answer to the latest completed planning final",
    )
    decision.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    decision.add_argument(
        "--action", choices=("approve", "investigate", "reject"), required=True
    )
    decision.add_argument("--answer-file", required=True)
    refresh = commands.add_parser(
        "refresh-worker-plan",
        help="refresh the saved controller; normal continuation does this automatically",
    )
    refresh.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    refresh.add_argument("--evidence-file", required=True)
    for command in ("stop", "resume"):
        sub = commands.add_parser(command)
        sub.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
        sub.add_argument("--spec", required=True)
    improvement = commands.add_parser("improvement")
    improvement.add_argument("--child", type=int)
    improvement.add_argument("--key")
    improvement.add_argument("--spec", help="候補の詳細JSON。- は標準入力")
    improvement.add_argument("--purpose", help="改善の目的")
    improvement.add_argument("--evidence", help="観測した問題の根拠")
    improvement.add_argument("--scope", help="改善する範囲")
    commands.add_parser("improvement-propose")
    extract = commands.add_parser("improvement-extract")
    extract.add_argument("--candidates", nargs="+", required=True)
    expire = commands.add_parser("improvement-expire")
    expire.add_argument("--now")
    expire.add_argument("--dry-run", action="store_true")
    rotate_feedback = commands.add_parser("feedback-rotate")
    rotate_feedback.add_argument("--now", help="基準時刻（UTCオフセット付きISO 8601）")
    rotate_feedback.add_argument(
        "--dry-run", action="store_true", help="生成・終了の予定だけを表示する"
    )
    feedback = commands.add_parser("feedback").add_subparsers(
        dest="feedback_command", required=True
    )
    feedback.add_parser("periods", help="open・closedの期間と項目数を一覧する")
    feedback_list = feedback.add_parser("list", help="項目を共感数順に表示する")
    feedback_list.add_argument(
        "--issue", type=int, help="集約Issue番号。既定は現在期間"
    )
    feedback_add = feedback.add_parser("add", help="照合後に新しい観測項目を追加する")
    feedback_add.add_argument(
        "--snapshot", required=True, help="feedback list の snapshot"
    )
    feedback_add.add_argument("--spec", required=True, help="観測のJSON。- は標準入力")
    empathy = feedback.add_parser("empathize", help="既存項目に別の親の根拠を記録する")
    empathy.add_argument("--issue", type=int, required=True, help="集約Issue番号")
    empathy.add_argument("--item", type=int, required=True, help="項目のコメントID")
    empathy.add_argument(
        "--spec", required=True, help="evidenceとnoteを含むJSON。- は標準入力"
    )
    take = feedback.add_parser("take", help="担当中の親Issueを取り組み先として記録する")
    take.add_argument("--issue", type=int, required=True, help="集約Issue番号")
    take.add_argument("--items", required=True, help="選んだコメントIDをカンマで区切る")
    decide = commands.add_parser("improvement-decide")
    decide.add_argument("--candidate", action="append", required=True)
    decide.add_argument(
        "--action", choices=("approve", "hold", "decline", "revoke"), required=True
    )
    decide.add_argument("--spec", required=True)
    from .review_choice import add_arguments as review_choice_arguments

    inspection = commands.add_parser("review-inspect")
    inspection.add_argument("--prs", type=int, nargs="+", required=True)
    preflight = commands.add_parser("review-preflight")
    preflight.add_argument(
        "--operation",
        choices=("review-request", "merge-knowledge"),
        default="review-request",
    )
    preflight.add_argument("--prs", type=int, nargs="+", default=[])
    preflight.add_argument("--issues", type=int, nargs="+", default=[])
    preflight_evidence = preflight.add_mutually_exclusive_group()
    preflight_evidence.add_argument("--evidence-file")
    preflight_evidence.add_argument("--evidence-ref")
    request = commands.add_parser("review-request")
    request.add_argument("--prs", type=int, nargs="+", required=True)
    evidence = request.add_mutually_exclusive_group(required=True)
    evidence.add_argument(
        "--evidence-ref", help="この親のnoteが返したbody_sha256またはURL"
    )
    evidence.add_argument(
        "--evidence-file",
        help="受入条件・対象HEAD・テスト結果を記したファイル",
    )
    request.add_argument("--reason-file")
    instruction = request.add_mutually_exclusive_group(required=True)
    instruction.add_argument("--instruction", help="レビュー指示を直接指定")
    instruction.add_argument(
        "--instruction-file",
        help="原要件とレビューで確認すべき点を記したファイル",
    )
    request.add_argument(
        "--wait", action="store_true", help="最初の通知または完了まで待つ"
    )
    request.add_argument("--agent-exec", type=Path)
    request.add_argument("--agent-timeout", type=float, default=1800)
    request.add_argument("--cpu-tests-file", type=Path)
    request.add_argument("--isolation-proof", type=Path)
    review_choice_arguments(request)
    knowledge = commands.add_parser("merge-knowledge")
    knowledge.add_argument("--prs", type=int, nargs="+", required=True)
    knowledge_evidence = knowledge.add_mutually_exclusive_group(required=True)
    knowledge_evidence.add_argument(
        "--evidence-ref", help="受入確認JSONを記録したこの親のnoteのSHAまたはURL"
    )
    knowledge_evidence.add_argument(
        "--evidence-file", help="PR番号・完全HEAD・受入確認を記したversion 1 JSON"
    )
    knowledge.add_argument("--wait", action="store_true")
    status = commands.add_parser("merge-status")
    status.add_argument("--run-id")
    commands.add_parser("merge-parked")
    confirmation = commands.add_parser("merge-confirm")
    confirmation.add_argument("--prs", nargs="+", type=int, required=True)
    confirmation.add_argument("--wait", action="store_true")
    resume = commands.add_parser("merge-continue")
    resume.add_argument("--run-id")
    resume.add_argument(
        "--instruction-file",
        required=True,
        help="majorの対処・検証または続行理由。記録専用のマージ送信前は受入確認JSON",
    )
    resume_scope = resume.add_mutually_exclusive_group()
    resume_scope.add_argument("--prs", nargs="+", type=int)
    resume_scope.add_argument(
        "--retry-review",
        type=int,
        metavar="ROUND",
        help="失敗した正式レビューのラウンドを指定して再試行（--run-id 必須）",
    )
    resume.add_argument("--wait", action="store_true")
    rebind = commands.add_parser("merge-rebind")
    rebind.add_argument("--run-id", required=True)
    rebind.add_argument(
        "--spec", required=True, help="実行根拠・HEAD・base・閉鎖対象のversion 1 JSON"
    )
    waiting = commands.add_parser("wait-merge")
    waiting.add_argument("--run-id")
    waiting.add_argument("--after", type=int, default=0)
    waiting.add_argument("--timeout", type=float)
    for name in (
        "delegate",
        "run-worker",
        "cancel-worker-launch",
        "wait-worker",
        "record-worker-ended",
        "record-worker-run",
        "start-worker",
        "continue-worker",
        "inspect-worker",
        "stop-worker",
        "decide-worker-plan",
        "refresh-worker-plan",
        "worker-log-status",
        "publish-worker-log",
    ):
        commands.choices[name].add_argument(
            "--worker",
            help="統合担当はprimary、補助担当は委任時に付けた名前。複数担当の操作時に指定する",
        )
    for name in ("delegate", "start-worker"):
        commands.choices[name].add_argument(
            "--handoff-from-astra",
            metavar="DELEGATION_ID",
            help="終了した旧Astra担当の委任ID。同じPR・branch・worktreeを新しいSol担当へ移す",
        )
    commands.choices["start-worker"].add_argument(
        "--handoff-evidence-file",
        help="旧Astraからの引継ぎ理由・成果と未処理指摘の記録",
    )
    decision_capture.add_parsers(commands)
    for name in forwarding.OWNERS:
        # main() forwards these before parsing; reaching the parser means that
        # common options preceded the operation name.
        commands.add_parser(name, add_help=False).add_argument(
            "arguments", nargs=argparse.REMAINDER
        )
    configure(root, commands.choices)
    return root


def _runtime_info(
    args: argparse.Namespace,
    *,
    public_session_output: bool,
) -> tuple[dict[str, Any], skill_notice.Observation | None]:
    """The response's runtime block, and the Skill state its delivery saves."""
    info = runtime_response()
    if public_session_output:
        return {
            key: value
            for key, value in info.items()
            if key in {"mode", "generation", "source_sha"}
        }, None
    observation = None
    if info["mode"] == "generation":
        try:
            session = session_identity(os.environ)
        except ValueError:
            # Timer jobs and humans have no agent session that read the Skills.
            info["skill_notice"] = None
        else:
            observation = skill_notice.observe(
                args.state_dir or state_directory(), session
            )
            info["skill_notice"] = None if observation is None else observation.notice
    return info, observation


def _main(argv: argparse.Namespace | list[str] | None = None) -> int:
    args = argv if isinstance(argv, argparse.Namespace) else parser().parse_args(argv)
    capture_token = None
    continuation = None
    public_session_output = args.command in {"assignments", "summary"}

    unacknowledged: skill_notice.Observation | None = None
    worker_recipient: tuple[Store, str, str] | None = None

    def emit(value: dict[str, Any], *, indent: int | None = None) -> None:
        nonlocal unacknowledged
        if worker_recipient is not None:
            value = {
                **value,
                **worker_notifications.cli_response(
                    *worker_recipient, include_empty=args.command == "status"
                ),
            }
        print(
            json.dumps(
                {**value, "runtime": runtime_info},
                ensure_ascii=False,
                indent=indent,
                sort_keys=True,
            ),
            flush=True,
        )
        # The notice counts as delivered only once the response is written out.
        if unacknowledged is not None:
            skill_notice.acknowledge(unacknowledged)
            unacknowledged = None

    try:
        runtime_info, unacknowledged = _runtime_info(
            args, public_session_output=public_session_output
        )
        if args.command == "run-worker":
            require_runner_environment()
        if args.command == "publish-worker-log":
            if (args.source_parent and not args.all_parents) or (
                args.pr and not args.adopt_orphan_prs
            ):
                raise ValueError(
                    "--source-parent requires --all-parents; --pr requires --adopt-orphan-prs"
                )
            if (args.all_parents or args.adopt_orphan_prs) and (
                args.turn is not None
                or args.delegation_key is not None
                or args.worker is not None
                or args.retry
            ):
                raise ValueError(
                    "bulk recovery does not accept --turn, --delegation-key or --retry"
                )
        if args.command == "state-migrate":
            with Store(args.state_dir or state_directory()).locked() as migration_store:
                migration_store.migrate()
                emit(
                    {
                        "version": migration_store.version,
                        "parents": len(migration_store.parents),
                    }
                )
                return 0
        if args.command == "evidence-close":
            with closing(GitHub(args.repo)) as gh:
                parent = (
                    issue_number(args.parent, gh.repo)
                    if args.parent is not None
                    else None
                )
                results = gh.evidence_issues().reconcile_closed(
                    parent=parent, apply=args.apply
                )
                emit(
                    {
                        "repo": gh.repo,
                        "parent": parent,
                        "dry_run": not args.apply,
                        "results": results,
                    },
                    indent=2,
                )
            statuses = {row["status"] for row in results}
            if "error" in statuses or (
                parent is not None and "duplicate_binding" in statuses
            ):
                return 2
            return 3 if "binding_listing_mismatch" in statuses else 0
        if args.command == "handoff" and args.recover and not args.accept:
            raise ValueError("--recover requires handoff --accept")
        read_feedback = args.command == "feedback" and args.feedback_command in {
            "periods",
            "list",
        }
        if args.command == "feedback" and not read_feedback and args.parent is None:
            raise ValueError("--parent is required for feedback writes")
        # Missing identity is a configuration error before any network/state write.
        identity = (
            None
            if read_feedback
            or (
                args.command in {"publish-worker-log", "publish-decision-log"}
                and getattr(args, "dry_run", False)
                and getattr(args, "unassigned_parent", None) is None
            )
            or args.command
            in {
                "status",
                "basis-input",
                "basis-record",
                "basis-check",
                "wait-supplement",
                "wait-worker",
                "wait-merge",
                "merge-status",
                "merge-parked",
                "worker-log-status",
                "review-inspect",
                "review-preflight",
                "decision-log-status",
                "evidence",
                "improvement-expire",
                "feedback-rotate",
            }
            else session_identity(dict(os.environ))
        )
        agy_status = args.command == "status" and bool(os.environ.get(CONVERSATION_ENV))
        if agy_status:
            with suppress(AgyExcluded):
                identity = session_identity(dict(os.environ))
        if (
            identity is not None
            and identity.startswith("agy:")
            and (
                args.command == "register"
                or (args.command == "handoff" and args.accept)
            )
            and os.environ.get(AGY_LAUNCH_ENV) != "1"
        ):
            raise ValueError(
                "start agy with .agents/ops/herdr_labels/agy-parent.sh to enable the board hook"
            )
        args.state_dir = (args.state_dir or state_directory()).absolute()
        if args.command == "assignments":
            from .assignments import list_assignments

            if args.parent is not None:
                raise ValueError("assignments uses the current session; omit --parent")
            emit(
                {
                    "assignments": list_assignments(
                        Store(args.state_dir), nonempty(identity, "parent identity")
                    )
                },
                indent=2,
            )
            return 0
        if args.command == "summary" and args.parent is None:
            from herdr_labels.service import sync as sync_display

            from .session_records import update_summary

            with Store(args.state_dir).locked() as summary_store:
                summary_identity = nonempty(identity, "parent identity")
                summary = update_summary(
                    summary_store,
                    summary_identity,
                    args.text,
                    args.dispatcher_state_dir,
                )
            try:
                display = sync_display(dict(os.environ))
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                subprocess.SubprocessError,
            ):
                display = {"status": "error", "reason": "display_sync_failed"}
            emit(
                {
                    "display_summary": summary,
                    "display_sync": display,
                },
                indent=2,
            )
            return int(display["status"] == "error")
        workers = {"start-worker", "continue-worker", "inspect-worker", "stop-worker"}
        store: Store
        if args.command in workers | {
            "workflow-report",
            "record-cancellation",
            "improvement-decide",
        }:
            from .development import workflow_store

            store = workflow_store(args.state_dir, args.dispatcher_state_dir)
        else:
            store = Store(args.state_dir)
        gh = GitHub(
            args.repo,
            store=None
            if read_only(args) or read_feedback or args.command == "feedback-rotate"
            else store,
        )
        # Inspection and waiting have always used a fresh, unbound reader.
        # Other read-only commands keep their former per-transaction reuse.
        gh._read_only_cache = read_only(args) and args.command not in {
            "review-inspect",
            "wait-supplement",
            "wait-worker",
        }
        if args.command in {"feedback", "feedback-rotate"}:
            from datetime import datetime

            from .feedback import Feedback, lock_key, now

            feedback = Feedback(gh, store.directory)
            if args.command == "feedback-rotate":
                with (
                    nullcontext()
                    if args.dry_run
                    else store.operation(lock_key(gh.repo))
                ):
                    outcome = feedback.rotate(
                        now() if args.now is None else datetime.fromisoformat(args.now),
                        dry_run=args.dry_run,
                    )
            elif args.feedback_command == "periods":
                outcome = feedback.periods()
            elif args.feedback_command == "list":
                outcome = feedback.listing(
                    number(args.issue) if args.issue is not None else None
                )
            else:
                parent = issue_number(args.parent, gh.repo)
                with (
                    store.operation(lock_key(gh.repo)),
                    store.operation(f"{gh.repo.casefold()}#{parent}"),
                    store.locked(),
                    gh.fresh_reads(),
                ):
                    session = ParentSession(gh, store, parent, identity)
                    session.owner()
                    if args.feedback_command == "take":
                        items = [number(int(item)) for item in args.items.split(",")]
                        outcome = feedback.take(session, number(args.issue), items)
                    else:
                        gh.issue(parent)
                        spec = read_object(args.spec)
                        if args.feedback_command == "add":
                            outcome = feedback.add(session, args.snapshot, spec)
                        else:
                            outcome = feedback.empathize(
                                session, number(args.issue), number(args.item), spec
                            )
            emit(outcome, indent=2)
            return 0
        if args.command == "improvement-expire":
            from .improvement_proposals import expire
            from .improvements import lock_key

            with (
                store.operation(lock_key(gh.repo)),
                store.consistent_snapshot(),
            ):
                # Expiry only reads the registry for public-payload validation.
                # Its business state is canonical comments and creation receipts.
                # The snapshot read excludes peer saves; GitHub I/O runs after it.
                outcome = expire(
                    gh.detached(), store, now=args.now, dry_run=args.dry_run
                )
            emit(outcome)
            return 2 if outcome["errors"] else 0
        if args.command == "merge-parked":
            from lib.ops_review.merge_gate_impl import parked

            value = parked(
                store,
                gh.repo,
                issue_number(args.parent, gh.repo) if args.parent is not None else None,
            )
            emit(value, indent=2)
            return 2 if value["errors"] else 0
        if args.parent is None:
            raise ValueError("--parent is required for this command")
        parent = issue_number(args.parent, gh.repo)
        parent_key = f"{gh.repo.casefold()}#{parent}"
        recipient = identity
        if recipient is None:
            with suppress(ValueError):
                recipient = session_identity(os.environ)
        if recipient is not None and args.command != "wait-worker":
            worker_recipient = (store, parent_key, recipient)
            if args.command in {
                "status",
                "inspect-worker",
                "run-worker",
                "review-request",
            }:
                worker_notifications.reconcile(
                    os.environ, store, gh.repo, parent, recipient
                )

        def accept_worker_result(value: dict[str, Any]) -> None:
            identifier = value.get("worker_result_id")
            generation = value.get("worker_result_generation")
            if recipient is None or identifier is None or generation is None:
                return
            # The exact result has already been written to stdout.
            acknowledgement = worker_notifications.acknowledge(
                store, parent_key, recipient, identifier, expected_generation=generation
            )
            if acknowledgement.get("changed"):
                worker_notifications.project_display(
                    os.environ,
                    store,
                    gh.repo,
                    parent,
                    recipient,
                    acknowledgement["generation"],
                )

        if args.command in {"merge-status", "wait-merge"}:
            from lib.ops_review.merge_gate_impl import latest, view, wait

            path = latest(store, gh.repo, parent, args.run_id)
            value = (
                wait(path, after=args.after, timeout=args.timeout)
                if args.command == "wait-merge"
                else view(path, store=store)
            )
            emit(value, indent=2)
            return 0
        if args.command == "wait-worker":
            from .worker_wait import wait_worker

            code, value = wait_worker(
                store,
                parent_key,
                number(args.child),
                timeout=args.timeout,
                worker=args.worker,
                after_run=args.after_run,
                recipient=recipient,
                progress=lambda detail: print(
                    json.dumps({"wait_target": detail}, ensure_ascii=False),
                    file=sys.stderr,
                    flush=True,
                ),
            )
            emit(value, indent=2)
            if value["wait_state"] in {"ended", "followup_error"}:
                accept_worker_result(value)
            return code
        if args.command == "ack-worker-result":
            owner = nonempty(identity, "parent identity")
            acknowledgement = worker_notifications.acknowledge(
                store, parent_key, owner, args.id
            )
            display = worker_notifications.refresh_display(
                os.environ, store, gh.repo, parent, owner, acknowledgement["generation"]
            )
            emit({**acknowledgement, "display_sync": display}, indent=2)
            return 0
        continuation = Continuation(args, store, gh.repo, parent, identity)
        if args.command == "publish-worker-log" and (
            args.all_parents or args.adopt_orphan_prs
        ):
            from worker_logs.reconciliation import bulk_command

            root = repo_root()
            sources = set(args.source_parent or [])
            source = (
                next(iter(sources)) if len(sources) == 1 and not args.dry_run else None
            )
            source_owner = (
                store.read_record(f"{gh.repo.casefold()}#{source}") or {}
                if source is not None
                else {}
            )
            value = bulk_command(
                gh.repo, parent, identity, store=store, args=args, root=root
            )
            code = (
                2
                if value.get("error") or any(r.get("error") for r in value["logs"])
                else 0
            )
            continuation.recovery_visits(value)
            value = continuation.complete(args, value, exit_code=code)
            if source is not None:
                value = continuation.refresh_worker_resume(
                    value, root=root, source=source, source_owner=source_owner
                )
            emit(value)
            return 2 if value.get("error") else code
        if args.command == "publish-decision-log":
            from decision_logs.publication import Publisher
            from worker_logs.ownership import publication_owner
            from worker_logs.reconciliation import decision_journal

            from .log_publication import publish_decision_boundary, refresh_ended_exit

            # Publication bookkeeping never enters the capture adapter: an
            # otherwise successful publication must not create another batch.
            if args.unassigned_parent is not None:
                from .log_publication import publish_unassigned_decisions

                value = publish_unassigned_decisions(
                    args, continuation, root=repo_root()
                )
                code = 2 if value.get("error") or value.get("blocked") else 0
                emit(value)
                return code
            owner = store.read_record(f"{gh.repo.casefold()}#{parent}") or {}
            root = repo_root()
            if args.dry_run:
                value = Publisher(
                    root, decision_journal(gh.repo, parent, state_dir=store.directory)
                ).publish(dry_run=True, retry=args.retry)
                emit(value)
                return 2 if value["error"] or value["blocked"] else 0
            if identity is None or owner.get("session") != identity:
                raise ValueError("decision publication requires the assigned parent")
            current = publication_owner(
                store, gh.repo, parent, identity, continuation.generation
            )
            value = publish_decision_boundary(
                gh.repo,
                parent,
                state_dir=store.directory,
                root=root,
                retry=args.retry,
                owner_check=current,
            )
            code = 2 if value["error"] or value["blocked"] else 0
            value = continuation.complete(args, value, exit_code=code)
            value = refresh_ended_exit(
                value,
                repo=gh.repo,
                parent=parent,
                owner=owner,
                state_dir=store.directory,
                root=root,
                owner_check=current,
            )
            emit(value)
            return 2 if value.get("error") else code
        if args.command == "review-inspect":
            import importlib

            inspection_module = importlib.import_module(
                "lib.ops_review.review_inspection"
            )
            inspection = inspection_module.inspect_reviews(gh, store, parent, args.prs)
            emit(inspection, indent=2)
            return (
                2
                if inspection["errors"]
                or any(
                    pr["errors"] or any(run["errors"] for run in pr["history"])
                    for pr in inspection["prs"]
                )
                else 0
            )
        if args.command == "review-preflight":
            from .review_handoff import preflight

            with store.snapshot(), gh.history_read_scope():
                session = ParentSession(gh, store, parent, None)
                evidence = None
                evidence_error = None
                try:
                    if args.evidence_ref is not None:
                        evidence = saved_note(session, args.evidence_ref)
                    elif args.evidence_file is not None:
                        evidence = read_text(args.evidence_file)
                except (OSError, ValueError) as exc:
                    evidence_error = str(exc)
                outcome = preflight(
                    session, args.operation, args.prs, args.issues, evidence
                )
                if evidence_error is not None:
                    outcome["errors"].append(evidence_error)
                    outcome["ready"] = False
            emit(outcome, indent=2)
            return 0 if outcome["ready"] else 2
        if args.command in {"decision-log-status", "retry-decision-capture"}:
            from decision_logs.capture import status as capture_status
            from worker_logs.reconciliation import decision_resume_command

            if args.command == "retry-decision-capture":
                row = store.read_record(f"{gh.repo.casefold()}#{parent}") or {}
                if row.get("session") != identity:
                    raise ValueError(
                        "decision capture recovery requires the assigned parent"
                    )
            value = capture_status(
                store.directory,
                gh.repo,
                parent,
                retry=args.command == "retry-decision-capture",
            )
            with store.snapshot():
                row = store.parents.get(f"{gh.repo.casefold()}#{parent}", {})
                value["decision_resume_command"] = decision_resume_command(
                    gh.repo,
                    parent,
                    assigned=row.get("status") in {"active", "handoff_pending"},
                )
            continuation.sweep()
            emit(value)
            return 0 if value["status"] == "captured" else 2
        if args.command in BEFORE_WORKER:
            continuation.sweep()
        capture_source = not read_only(args)
        if args.command in {
            "improvement",
            "improvement-propose",
            "improvement-extract",
            "improvement-decide",
        }:
            owner = store.read_record(f"{gh.repo.casefold()}#{parent}") or {}
            capture_source = capture_source and (
                owner.get("status") == "active" and owner.get("session") == identity
            )
        if args.command != "run-worker":
            with metrics.timed("decision.capture"):
                capture_token = CURRENT.set(
                    decision_capture.begin(args, store, gh.repo, parent)
                    if capture_source
                    else None
                )
        if args.command == "merge-rebind":
            from lib.ops_review.merge_gate_impl import latest, view
            from lib.ops_review.progression_rebind import apply

            path = latest(store, gh.repo, parent, args.run_id)
            apply(
                path,
                store,
                nonempty(identity, "parent identity"),
                read_object(args.spec),
            )
            emit(continuation.complete(args, view(path)), indent=2)
            return 0
        if args.command == "merge-continue":
            from lib.ops_review.merge_gate_impl import (
                continue_progression,
                latest,
                view,
                wait,
            )

            if args.retry_review is not None and args.run_id is None:
                raise ValueError("--retry-review requires --run-id")
            path = latest(store, gh.repo, parent, args.run_id)
            after = len(view(path)["events"])
            continue_progression(
                path,
                store,
                nonempty(identity, "parent identity"),
                read_text(args.instruction_file),
                prs=args.prs,
                retry_review=args.retry_review,
            )
            value = wait(path, after=after) if args.wait else view(path)
            value = continuation.complete(args, value)
            emit(value, indent=2)
            return 0
        if args.command in {"worker-log-status", "publish-worker-log"}:
            from worker_logs.service import command as log_command

            log_result = log_command(
                gh,
                store,
                parent,
                number(args.child),
                identity,
                publish_logs=args.command == "publish-worker-log",
                sequence=number(args.turn) if args.turn is not None else None,
                key=args.delegation_key,
                worker=args.worker,
                dry_run=getattr(args, "dry_run", False),
                retry=getattr(args, "retry", False),
            )
            code = (
                2
                if log_result["unavailable_logs"]
                or any(
                    r.get("error")
                    and not (
                        args.command == "publish-worker-log"
                        and r.get("stage") == "not_started"
                        and r["error"] == "runner_not_started"
                    )
                    for r in log_result["logs"]
                )
                else 0
            )
            log_result = continuation.complete(args, log_result, exit_code=code)
            emit(log_result)
            return code
        if args.command == "wait-supplement":
            from .supplement import wait_supplement

            # Waiting does not need ownership, a registry transaction or an operation lock.
            emit(wait_supplement(gh, parent))
            return 0
        if args.command == "run-worker":
            from lib.repair_turn import request as repair_request

            from .manual_workers import run_worker

            capture_started = False

            def begin_capture() -> None:
                nonlocal capture_token, capture_started
                if not capture_started:
                    capture_started = True
                    capture_token = CURRENT.set(
                        decision_capture.begin(args, store, gh.repo, parent)
                    )

            try:
                code, worker_result = run_worker(
                    gh,
                    store,
                    parent,
                    nonempty(identity, "parent identity"),
                    child=number(args.child),
                    prompt=args.prompt_file,
                    base_ref=args.base_ref,
                    resume=args.resume,
                    worker=args.worker,
                    repair=repair_request(args.repair_id, args.repair_pr)
                    if args.repair_id is not None or args.repair_pr is not None
                    else None,
                    replace_session=args.replace_session,
                    planning=args.planning,
                    model=args.model,
                    model_reason=read_text(args.model_reason_file)
                    if args.model_reason_file
                    else None,
                    additional=read_original(args.additional_instruction_file)
                    if args.additional_instruction_file
                    else None,
                    restart_evidence=read_text(args.restart_evidence_file)
                    if args.restart_evidence_file
                    else None,
                    begin_capture=begin_capture,
                )
            except RunnerEnvironmentUnavailable:
                raise
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                subprocess.TimeoutExpired,
            ):
                begin_capture()
                raise
            begin_capture()
            worker_result = continuation.complete(args, worker_result, exit_code=code)
            emit(worker_result, indent=2)
            return code
        if args.command in workers:
            from .development import worker_command

            with (
                nullcontext()
                if args.command != "stop-worker"
                else store.operation(f"{gh.repo.casefold()}#{parent}")
            ):
                worker_result = worker_command(
                    args, gh, parent, nonempty(identity, "parent identity"), store
                )
            worker_result = continuation.complete(args, worker_result)
            emit(worker_result, indent=2)
            if args.command == "inspect-worker" or (
                args.command == "stop-worker"
                and worker_result.get("termination_confirmed")
            ):
                accept_worker_result(worker_result)
            return 0
        operation = (
            nullcontext()
            if read_only(args) or args.command == "reconcile"
            else store.operation(f"{gh.repo.casefold()}#{parent}")
        )
        project_operation = (
            store.operation(f"project:{args.owner.casefold()}#{args.project}")
            if args.command in {"project-setup", "project-sync"} and not read_only(args)
            else nullcontext()
        )
        ownership = (
            store.ownership()
            if args.command in {"register", "handoff", "release"}
            else nullcontext()
        )
        transaction = store.snapshot() if read_only(args) else store.locked()
        history_reads = gh.history_read_scope()
        handled_review_generation: int | None = None
        previous_display_owner: str | None = None
        sync_board_name = args.command != "summary"
        from .improvements import lock_key

        improvement_operation = (
            store.operation(lock_key(gh.repo))
            if args.command
            in {
                "improvement",
                "improvement-propose",
                "improvement-extract",
                "improvement-decide",
            }
            else nullcontext()
        )
        with (
            improvement_operation,
            operation,
            project_operation,
            ownership,
            transaction,
            history_reads,
        ):
            session = ParentSession(gh, store, parent, identity)
            if hasattr(args, "worker"):
                from .worker_slots import select

                session.worker = select(
                    session.row,
                    args.child,
                    args.worker,
                    creating=args.command == "delegate",
                )
            command = args.command
            result: Any
            if command in {"project-setup", "project-sync"}:
                from project_progress.operations import parent_command

                result = parent_command(
                    session,
                    command,
                    args.owner,
                    args.project,
                    args.apply,
                    args.event if command == "project-sync" else None,
                    read_object(args.spec) if command == "project-sync" else None,
                )
            elif command == "decide":
                result = decision_capture.decide(session, args.spec)
            elif command == "basis-input":
                ignored = (
                    json.loads(read_text(args.ignored_comments))
                    if args.ignored_comments
                    else []
                )
                if not isinstance(ignored, list):
                    raise ValueError("ignored comments must be a list")
                result = execution_input(
                    session,
                    ignored,
                    read_object(args.context) if args.context else None,
                )
            elif command == "basis-record":
                if any(
                    os.environ.get(name, "").strip()
                    for name in ("CLAUDE_CODE_SESSION_ID", "CODEX_SESSION_ID")
                ):
                    session.session = session_identity(dict(os.environ))
                result = record_autonomous(session, read_object(args.spec))
            elif command == "agreement-ignore-comments":
                result = record_ignored(
                    session, json.loads(read_text(args.ignored_comments))
                )
            elif command == "basis-revoke":
                result = session.revoke_basis(read_text(args.reason_file))
            elif command == "basis-check":
                result = validate_candidate(session, args.basis_sha256, args.generation)
            elif command == "register":
                result = session.register(
                    args.summary, dispatcher_directory=args.dispatcher_state_dir
                )
            elif command == "summary":
                from .session_records import session_assignments

                result = session.set_summary(
                    args.text, dispatcher_directory=args.dispatcher_state_dir
                )
                sync_board_name = (
                    len(
                        session_assignments(
                            store, nonempty(identity, "parent identity")
                        )
                    )
                    == 1
                )
            elif command == "status":
                # Status works outside a live session; disclose no raw session identifiers.
                session.session = recipient
                result = session.status()
            elif command == "checking":
                result = session.checking()
            elif command == "evidence":
                result = gh.evidence_issues().describe(
                    parent, session.login, create=args.create
                )
            elif command == "note":
                result = session.note(read_text(args.body_file))
                session.sync_progress()
            elif command == "notify":
                from .notifications import notify

                result = notify(session, read_object(args.spec))
            elif command == "workflow-report":
                from .development import load, report

                spec = load(Path(args.spec))
                if spec.get("schema_version") == 2 and "acceptance" in spec:
                    from .completion import submit

                    result = submit(session, spec, managed_report=True)
                else:
                    result = report(session, spec)
            elif command == "record-cancellation":
                from .development import load, record_cancellation

                result = record_cancellation(
                    session, number(args.child), load(Path(args.spec))
                )
            elif command == "agree":
                result = session.agree(
                    read_object(args.spec) if args.spec else None,
                    args.report,
                    args.proposal,
                    args.improvement_approval,
                )
            elif command == "release":
                with continuation.ending_assignment():
                    if args.spec:
                        if not args.ended:
                            raise ValueError(
                                "structured finish requires release --ended"
                            )
                        from .completion import release

                        spec = read_object(args.spec)
                        if spec.get("schema_version") == 2:
                            from .completion import submit

                            result = submit(session, spec, managed_report=False)
                        else:
                            result = release(session, spec)
                    else:
                        result = session.lifecycle(
                            "ended" if args.ended else "released",
                            read_text(args.note_file),
                        )
            elif command == "handoff":
                if args.summary is not None and not args.accept:
                    raise ValueError("handoff --summary requires --accept")
                note = read_text(args.note_file)
                result = (
                    session.accept(
                        note,
                        args.recover,
                        summary=args.summary,
                        dispatcher_directory=args.dispatcher_state_dir,
                    )
                    if args.accept
                    else session.lifecycle("handoff_pending", note)
                )
                if args.accept:
                    previous_display_owner = session.row.get(
                        "handoff_display_predecessor"
                    )
            elif command == "create-child":
                result = session.create_child(read_object(args.spec))
            elif command == "receive-proposal":
                result = receive(session, args.report, args.proposal)
            elif command == "reconcile":
                result = session.reconcile()
            elif command == "sync":
                session.owner()
                result = {
                    "progress": session.sync_progress(),
                    "launch_plan": session.launch_plan(),
                }
            elif command == "configure-delegation":
                if args.max_parallel_children != "all" and not re.fullmatch(
                    r"[1-9][0-9]*", args.max_parallel_children
                ):
                    raise ValueError(
                        "--max-parallel-children must be all or a positive integer"
                    )
                result = session.configure_delegation(
                    None
                    if args.max_parallel_children == "all"
                    else int(args.max_parallel_children),
                    read_text(args.reason_file),
                )
            elif command == "record-worker-ended":
                result = session.record_worker_ended(
                    number(args.child),
                    args.delegation_id,
                    read_text(args.evidence_file),
                )
            elif command == "record-worker-run":
                from .manual_workers import record_existing_pr_worker, record_worker_run

                child = number(args.child)
                result = (
                    record_worker_run(session, child, args.run_dir)
                    if args.existing_pr is None
                    else record_existing_pr_worker(
                        session, child, number(args.existing_pr), args.run_dir
                    )
                )
            elif command == "cancel-worker-launch":
                from .manual_workers import cancel_worker_launch

                result = cancel_worker_launch(session, number(args.child), args.run_dir)
            elif command == "delegate":
                result = session.delegate(
                    number(args.child),
                    args.agent,
                    args.branch,
                    args.worktree,
                    args.dependencies,
                    handoff_from_astra=args.handoff_from_astra,
                    restart=read_text(args.restart_evidence_file)
                    if args.restart_evidence_file
                    else None,
                )
            elif command in {"stop", "resume"}:
                result = session.stop_or_resume(
                    number(args.child), read_object(args.spec), command == "resume"
                )
            elif command == "improvement":
                if args.spec and any((args.purpose, args.evidence, args.scope)):
                    raise ValueError(
                        "choose --spec or --purpose / --evidence / --scope"
                    )
                candidate = (
                    read_object(args.spec)
                    if args.spec
                    else {
                        k: nonempty(getattr(args, k), "--" + k)
                        for k in ("purpose", "evidence", "scope")
                    }
                )
                result = session.improvement(
                    number(args.child) if args.child is not None else None,
                    candidate,
                    args.key,
                )
            elif command == "improvement-propose":
                from .improvement_proposals import propose

                result = propose(session)
            elif command == "improvement-extract":
                from .improvement_proposals import extract

                result = extract(session, args.candidates)
            elif command == "improvement-decide":
                from .improvements import decide

                result = decide(
                    session, args.candidate, args.action, read_object(args.spec)
                )
            elif command in {
                "decide-worker-plan",
                "refresh-worker-plan",
            }:
                from . import worker_preflight

                if command == "decide-worker-plan":
                    result = worker_preflight.decide(
                        session,
                        number(args.child),
                        args.action,
                        read_original(args.answer_file),
                    )
                else:
                    from .development import refresh_worker_plan

                    result = refresh_worker_plan(
                        session,
                        args.dispatcher_state_dir,
                        number(args.child),
                        read_text(args.evidence_file),
                    )
            elif command == "record-result":
                result = session.record_result(
                    number(args.child), read_text(args.evidence_file)
                )
            elif command == "review-request":
                from .review_choice import selection as review_choice
                from .review_handoff import request as handoff_review

                options = {"agent_timeout": args.agent_timeout}
                for name in (
                    "agent_exec",
                    "review_config_file",
                    "isolation_proof",
                    "dispatcher_state_dir",
                ):
                    if getattr(args, name) is not None:
                        options[name] = str(getattr(args, name).resolve())
                if args.cpu_tests_file:
                    options["cpu_tests"] = read_object(str(args.cpu_tests_file))
                with metrics.phase("review_prepare"):
                    result = handoff_review(
                        session,
                        args.prs,
                        args.instruction
                        if args.instruction is not None
                        else read_text(args.instruction_file),
                        saved_note(session, args.evidence_ref)
                        if args.evidence_ref is not None
                        else read_text(args.evidence_file),
                        read_text(args.reason_file) if args.reason_file else None,
                        review_selection=review_choice(session, args),
                        options=options,
                    )
                if result.get("acknowledged_worker_results"):
                    handled_review_generation = session.row["generation"]
            elif command == "merge-knowledge":
                from lib.ops_review.knowledge_progression import (
                    register as merge_knowledge,
                )

                result = merge_knowledge(
                    session,
                    args.prs,
                    saved_note(session, args.evidence_ref)
                    if args.evidence_ref is not None
                    else read_text(args.evidence_file),
                )
            elif command == "merge-confirm":
                from lib.ops_review.post_merge import register as confirm_merged

                result = confirm_merged(session, args.prs)
            else:
                raise ValueError("unknown parent command")
            if command in {
                "checking",
                "agree",
                "basis-revoke",
            }:
                session.sync_progress()
        if handled_review_generation is not None and recipient is not None:
            worker_notifications.project_display(
                os.environ, store, gh.repo, parent, recipient, handled_review_generation
            )
        if command in {"review-request", "merge-knowledge", "merge-confirm"}:
            from lib.ops_review.merge_gate_impl import start, state_path, wait

            path = state_path(store, result["review_run_id"])
            if not result["reused"]:
                with metrics.phase("review_start"):
                    start(path)
            if args.wait:
                with metrics.phase("review_wait"):
                    result = wait(path)
        integration_failed = False
        if command == "improvement-decide":
            from .improvement_runtime import reconcile_stop

            # The decision is durable before stopping; do not hold the source
            # operation or registry lock while a runner terminates.
            stops = [
                reconcile_stop(
                    GitHub(gh.repo, store=store),
                    store,
                    parent,
                    nonempty(identity, "recorder identity"),
                    candidate,
                    args.dispatcher_state_dir,
                )
                for candidate in args.candidate
            ]
            result["stop"] = (
                stops[0]
                if len(stops) == 1
                else {
                    "state": "stopping"
                    if any(s["state"] == "stopping" for s in stops)
                    else "stopped"
                    if any(s["state"] == "stopped" for s in stops)
                    else "not_requested",
                    "candidates": dict(zip(args.candidate, stops, strict=True)),
                }
            )
            integration_failed = result["stop"]["state"] == "stopping"
        if command == "release" and args.ended:
            from .improvements import candidates

            with store.locked():
                source_session = ParentSession(gh, store, parent, identity)
                result["unpublished_improvements"] = [
                    f"I-{parent}-{k}"
                    for k, r in candidates(source_session).items()
                    if r["proposal"] is None and r["publication"] is None
                ]
        if command == "status" and recipient is not None:
            from board.parent_bells import shared_registry
            from ci_watch.notify import status as main_ci_status

            if shared_registry(os.environ, store):
                result.update(main_ci_status(os.environ, recipient, gh.repo, parent))
        if command in {
            "register",
            "summary",
            "reconcile",
            "sync",
            "release",
            "handoff",
        }:
            # The mutation is durable and its registry lock is released. Sync
            # the caller and unnamed active peers before projecting the name.
            integration_failed |= "assignment_evidence" in result
            result = {**result, "parent_action_applied": True}
            from board.errors import BoardError
            from board.service import sync_parent

            name_sync: dict[str, Any] = {}
            if sync_board_name:
                try:
                    name_sync = sync_parent(dict(os.environ), gh.repo, parent)
                except BoardError as exc:
                    name_sync = {"status": "error", "error": str(exc)}
                    integration_failed = True
                except (
                    ValueError,
                    OSError,
                    KeyError,
                    TypeError,
                    subprocess.SubprocessError,
                ):
                    name_sync = {
                        "status": "error",
                        "error": "board name synchronization failed; inspect storage and parent configuration",
                    }
                    integration_failed = True
                if name_sync["status"] == "error":
                    integration_failed = True
                result = {**result, "board_sync": name_sync}
            from herdr_labels.service import display_error, sync_confirmed
            from herdr_labels.service import sync as sync_display

            try:
                display = sync_display(
                    dict(os.environ),
                    confirm_parent=command == "register"
                    or (command == "handoff" and args.accept),
                    refresh_inbox=command in {"release", "handoff"},
                )
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                subprocess.SubprocessError,
            ) as exc:
                destination_repair = (
                    "専用ランチャーで同じ会話を開き、tl parent register を再実行してから、"
                    if identity is not None and identity.startswith("agy:")
                    else "自分のpaneを確認して tl parent display bind を行ってから、"
                )
                display = {
                    "status": "error",
                    "error": (
                        "display synchronization failed"
                        if public_session_output
                        else display_error(exc)
                    ),
                    "repair": (
                        "担当操作は適用済みです。表示同期の失敗原因を解消してください。"
                        "表示先が未確認の場合は .agents/skills/parent-session/references/display.md の手順で "
                        f"{destination_repair}"
                        "tl parent display sync "
                        "で表示だけを再試行してください。"
                    ),
                }
                integration_failed = True
            result = {**result, "display_sync": display}
            if previous_display_owner is not None:
                try:
                    previous_display = sync_confirmed(
                        dict(os.environ), previous_display_owner
                    )
                except (
                    ValueError,
                    OSError,
                    KeyError,
                    TypeError,
                    subprocess.SubprocessError,
                ):
                    previous_display = {
                        "status": "error",
                        "reason": "previous_display_sync_failed",
                    }
                    integration_failed = True
                result = {**result, "previous_display_sync": previous_display}
            if name_sync.get("name") and (
                command == "register" or (command == "handoff" and args.accept)
            ):
                from board.lifecycle import restored

                try:
                    delivery = restored(dict(os.environ))
                except (
                    BoardError,
                    ValueError,
                    OSError,
                    KeyError,
                    TypeError,
                    subprocess.SubprocessError,
                ):
                    delivery = {
                        "status": "error",
                        "reason": "route_unavailable",
                    }
                if delivery["status"] == "error":
                    integration_failed = True
                result = {**result, "board_delivery": delivery}
            elif command == "handoff" and args.accept and recipient is not None:
                worker_notifications.reconcile(
                    os.environ, store, gh.repo, parent, recipient
                )
        result = continuation.complete(
            args, result, exit_code=1 if integration_failed else 0
        )
        emit(result, indent=2)
        return 1 if integration_failed else 0
    except RunnerEnvironmentUnavailable as exc:
        print(f"parent-session: {exc}", file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        with metrics.timed("decision.capture"):
            decision_capture.failed(exc)
        if continuation is not None:
            observed_exit = continuation.failed()
            if observed_exit is not None:
                emit(observed_exit)
        # Do not echo arbitrary gh payloads/registry contents containing local IDs.
        reason = f"{exc.reason}: " if isinstance(exc, RegistryStateError) else ""
        detail = str(exc)
        if public_session_output:
            if isinstance(exc, (StateFileError, RegistryStateError)):
                reason, detail = "", f"parent session state unavailable ({exc.reason})"
            elif isinstance(exc, RuntimeContextError):
                detail = f"parent CLI runtime unavailable ({exc.code})"
            elif isinstance(
                exc, (OSError, KeyError, TypeError, subprocess.TimeoutExpired)
            ):
                detail = "could not read or update parent session state"
        print(
            f"parent-session: {reason}{detail}\n操作の説明: parent {args.command} --help",
            file=sys.stderr,
        )
        return 2
    finally:
        if capture_token is not None:
            CURRENT.reset(capture_token)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in forwarding.OWNERS:
        return forwarding.forward(arguments[0], arguments[1:])
    with metrics.phase("parser_build"):
        root = parser()
    with metrics.phase("argument_parse"):
        args, extras = root.parse_known_args(argv)
    if args.command in forwarding.OWNERS:
        return forwarding.reject_common_options(args.command)
    if extras:
        root.error(f"unrecognized arguments: {' '.join(extras)}")
    destination = os.environ.get("PARENT_METRICS_FILE")
    with metrics.command(
        args.command, Path(destination) if destination else None
    ) as row:
        # Several consumers (including the audit capture) may read the same
        # input. Spool stdin once, preserving original bytes and path types.
        streams = [
            key
            for key, value in vars(args).items()
            if (key == "spec" or key.endswith("_file")) and str(value) == "-"
        ]
        if len(streams) > 1:
            print("parent: only one input may consume stdin (-)", file=sys.stderr)
            return 2
        with tempfile.TemporaryDirectory() if streams else nullcontext() as directory:
            if streams:
                key = streams[0]
                path = Path(str(directory)) / "stdin"
                path.write_bytes(sys.stdin.buffer.read())
                setattr(
                    args,
                    key,
                    path if isinstance(getattr(args, key), Path) else str(path),
                )
            result = _main(args)
        row["exit_code"] = result
        return result
