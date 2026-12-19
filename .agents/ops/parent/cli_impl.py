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

from . import command_attempt, forwarding, guidance, metrics, worker_notifications
from .agreement_comments import record_ignored
from .execution import execution_input, record_autonomous, validate_candidate
from .github import GitHub
from .log_publication import Continuation, read_only
from .policy import issue_number, nonempty, number, object_value
from .proposals import receive
from .session import ParentSession
from .state import RegistryConflict, RegistryStateError, Store, state_directory


def read_text(path: str) -> str:
    return nonempty(command_attempt.read_input(path), path)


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
    def unique_input(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len(pairs) != len(dict(pairs)):
            raise ValueError("duplicate keys in JSON input")
        return dict(pairs)

    try:
        return object_value(
            json.loads(command_attempt.read_input(path), object_pairs_hook=unique_input)
        )
    except json.JSONDecodeError as exc:
        raise guidance.Refusal(
            "invalid_json", exc.msg,
            "該当する行・列を修正し、JSONオブジェクトを1個だけ入力に渡す。",
            line=exc.lineno, column=exc.colno,
        ) from exc
    except ValueError as exc:
        raise guidance.Refusal(
            "invalid_json", str(exc), "UTF-8のJSONオブジェクトを、重複キーなしで1個だけ渡す。",
        ) from exc


class UsageError(ValueError):
    def __init__(self, reason: str, parser: argparse.ArgumentParser) -> None:
        super().__init__(reason)
        self.parser = parser


class ParentArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise UsageError(message, self)


WORK_ITEM_HELP = (
    "担当Issue番号。正式な子なしでは --parent と同じ番号を指定（子の新設ではない）"
)


def parser() -> argparse.ArgumentParser:
    from .cli_help import configure

    root = ParentArgumentParser(
        prog="tl parent",
        description="親Issueの担当、委任、正式レビュー、受入を管理。共通引数は操作名の前に指定する。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    try:
        implementation_models()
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
    commands.add_parser("inbox", help="この親の判断待ちと残件を一度に読む")
    for command in (
        "status",
        "wait-supplement",
        "state-migrate",
    ):
        commands.add_parser(command)
    commands.add_parser("checking").add_argument("--details", action="store_true")
    commands.add_parser("reconcile").add_argument(
        "--repair-progress", action="store_true", help="現在のIssueから進捗概要を修復する"
    )
    commands.add_parser("note").add_argument("--body-file", required=True)
    commands.add_parser("notify").add_argument("--spec", required=True)
    evidence = commands.add_parser("evidence")
    evidence.add_argument("--create", action="store_true")
    evidence.add_argument("--details", action="store_true", help="検証済みの記録URLも表示する")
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
    commands.add_parser("acceptance-template").add_argument(
        "--details", action="store_true", help="検証済み証拠を全件表示する"
    )
    commands.add_parser("maintain-publications")
    cancellation = commands.add_parser("record-cancellation")
    cancellation.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    cancellation.add_argument("--spec", required=True)
    for name in ("worker-diagnostics", "stop-worker"):
        worker = commands.add_parser(name)
        worker.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
        if name == "stop-worker":
            worker.add_argument("--spec", required=True)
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
        "--spec", help="acceptance-template の input。--ended と指定する"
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
    # tl lead shares the registry but owns its own review and progress reporting.
    for assignment in (release, handoff):
        assignment.add_argument(
            "--lead-assignment", action="store_true", help=argparse.SUPPRESS
        )
    agree = commands.add_parser("agree")
    agree_input = agree.add_mutually_exclusive_group(required=True)
    agree_input.add_argument("--spec")
    agree_input.add_argument("--improvement-approval")
    agree.add_argument("--report", type=int)
    agree.add_argument("--proposal")
    agree.add_argument("--details", action="store_true")
    commands.add_parser("agreement-template")
    commands.add_parser("create-child").add_argument("--spec", required=True)
    commands.add_parser("create-child-template")
    receipt = commands.add_parser("receive-proposal")
    receipt.add_argument("--report", type=int, required=True)
    receipt.add_argument("--proposal", required=True)
    delegate = commands.add_parser(
        "delegate", help="担当Issueからワーカーを準備して起動を確認する"
    )
    delegate.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    delegate.add_argument(
        "--agent", choices=("codex",), default="codex", help=argparse.SUPPRESS
    )
    delegate.add_argument("--branch")
    delegate.add_argument(
        "--worktree",
        type=Path,
        help="メインcheckoutの .claude/worktrees 配下に作成済みの専用worktree",
    )
    delegate.add_argument("--from", dest="base_ref", help="専用worktreeの基準commit")
    delegate.add_argument(
        "--instruction-file", type=Path, help="Issueにない追加の文脈または回答"
    )
    delegate.add_argument("--planning", action="store_true", help="調査だけを委任する")
    mode = delegate.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume",
        action="store_true",
        help="--result-id の結果から同じセッションを再開する",
    )
    mode.add_argument(
        "--reserve-only",
        action="store_true",
        help="研究の記録担当など、専用worktreeを予約する",
    )
    mode.add_argument(
        "--replace-session",
        action="store_true",
        help="--result-id と再開不能の証拠を指定してセッションを置換する",
    )
    delegate.add_argument(
        "--result-id", help="受領またはworker-diagnosticsで確認した継続元の結果ID"
    )
    delegate.add_argument("--plan-action", choices=("approve", "investigate", "reject"))
    delegate.add_argument("--reason", help="委任または続行の判断理由")
    delegate.add_argument("--model", help="初回のモデル。継続は保存したモデルを使う")
    delegate.add_argument("--model-reason-file", type=Path)
    delegate.add_argument("--dependencies", type=int, nargs="*")
    delegate.add_argument(
        "--restart-evidence-file",
        help="再予約または旧Astraからの引継ぎで、元の担当の終了と引継ぎ内容を記したファイル",
    )
    receive_worker = commands.add_parser(
        "receive-worker", help="担当中の次の出来事を待って受領する"
    )
    receive_worker.add_argument("--child", type=int, help=WORK_ITEM_HELP)
    receive_worker.add_argument("--worker")
    receive_worker.add_argument("--result-id")
    receive_worker.add_argument(
        "--details", action="store_true", help="ワーカーの最終報告の全文を表示する"
    )
    receive_worker.add_argument(
        "--run-id", help="指定したレビュー・マージ進行の出来事を受領する"
    )
    receive_worker.add_argument(
        "--timeout", type=float, help="待ち時間の秒数。0は即時確認"
    )
    receive_worker.add_argument(
        "--park", action="store_true", help="結果がなければ自律親の休止を記録する"
    )
    result = commands.add_parser("verify-result")
    result.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    result.add_argument("--evidence-file", required=True)
    result_target = result.add_mutually_exclusive_group()
    result_target.add_argument("--pr", type=int, help="検証証拠に対応するPRを指定する")
    result_target.add_argument(
        "--record-url",
        action="append",
        help="PRを持たない子の成果として親が照合したコメントURL。複数指定できる",
    )
    policy = commands.add_parser("configure-delegation")
    policy.add_argument(
        "--max-parallel-children", required=True, help="all or a positive integer"
    )
    policy.add_argument("--reason-file", required=True)
    ended = commands.add_parser("record-worker-ended")
    ended.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    ended.add_argument("--delegation-id", required=True)
    ended.add_argument("--evidence-file", required=True)
    cancel_launch = commands.add_parser("cancel-worker-launch")
    cancel_launch.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    cancel_launch.add_argument("--run-dir", type=Path, required=True)
    run_record = commands.add_parser("record-worker-run")
    run_record.add_argument("--child", type=int, required=True, help=WORK_ITEM_HELP)
    run_record.add_argument("--run-dir", type=Path, required=True)
    run_record.add_argument(
        "--existing-pr", type=int, help="未登録の作成workerを既存PRと照合する"
    )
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
    reason = request.add_mutually_exclusive_group()
    reason.add_argument("--reason", help="正式レビューを依頼する理由")
    reason.add_argument("--reason-file")
    instruction = request.add_mutually_exclusive_group()
    instruction.add_argument("--instruction", help="レビューで特に確認する点")
    instruction.add_argument(
        "--instruction-file", help="レビューで特に確認する点を書いたファイル"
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
    hold = commands.add_parser("merge-hold", help="自動進行を親の判断まで保留する")
    hold.add_argument("--run-id", required=True)
    hold.add_argument("--reason", required=True)
    abandon = commands.add_parser(
        "merge-abandon", help="未マージで閉じたPRの進行を終了する"
    )
    abandon.add_argument("--run-id", required=True)
    abandon.add_argument("--pr", type=int, required=True)
    withdrawal = abandon.add_mutually_exclusive_group(required=True)
    withdrawal.add_argument("--reason")
    withdrawal.add_argument("--reason-file")
    commands.add_parser("merge-parked")
    confirmation = commands.add_parser("merge-confirm")
    confirmation.add_argument("--prs", nargs="+", type=int, required=True)
    confirmation.add_argument("--wait", action="store_true")
    resume = commands.add_parser("merge-continue")
    resume.add_argument("--run-id")
    continuation_input = resume.add_mutually_exclusive_group(required=True)
    continuation_input.add_argument(
        "--instruction-file",
        help="中断後の続行理由。記録専用のマージ送信前は受入確認JSON",
    )
    continuation_input.add_argument(
        "--blocker-decisions", help="PR・指摘IDごとの判断を記したversion 1 JSON"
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
    rebind_mode = rebind.add_mutually_exclusive_group(required=True)
    rebind_mode.add_argument(
        "--spec", help="実行根拠・HEAD・base・閉鎖対象のversion 1 JSON"
    )
    rebind_mode.add_argument(
        "--template", action="store_true", help="現在の再結合入力を組み立てる"
    )
    for name in (
        "delegate",
        "cancel-worker-launch",
        "record-worker-ended",
        "record-worker-run",
        "worker-diagnostics",
        "stop-worker",
        "refresh-worker-plan",
        "worker-log-status",
        "publish-worker-log",
    ):
        commands.choices[name].add_argument(
            "--worker",
            help="統合担当はprimary、補助担当は委任時に付けた名前。複数担当の操作時に指定する",
        )
    delegate.add_argument(
        "--handoff-from-astra",
        metavar="DELEGATION_ID",
        help="終了確認済みの旧Astra担当と同じPR・branch・worktreeを引き継ぐ",
    )
    commands.choices["maintain-publications"].add_argument(
        "--service-exit", action="store_true", help="record the systemd service result"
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


def _main(args: argparse.Namespace, scope: guidance.Scope, attempt: command_attempt.Attempt) -> int:
    capture_token = None
    continuation = None
    gh: GitHub | None = None
    public_session_output = args.command in {"assignments", "summary"}

    unacknowledged: skill_notice.Observation | None = None
    worker_recipient: tuple[Store, str, str] | None = None

    def capture(store: Store, gh: GitHub, parent: int, enabled: bool = True) -> Any:
        if enabled and not attempt.audit_started:
            # Validate and pin the assignment before the detached audit GET.
            # The mutation must prepare against the same owner after that GET.
            with store.snapshot():
                key = f"{gh.repo.casefold()}#{parent}"
                attempt.observe(store.directory, key, store.parents.get(key, {}))
            attempt.audit = decision_capture.begin(args, store, gh.repo, parent, gh.detached().issue)
            attempt.audit_started = True
        return attempt.audit if enabled else None

    def emit(value: Any, *, indent: int | None = None, failed: bool = False) -> None:
        nonlocal unacknowledged
        value = guidance.response(args, scope, value, failed=failed)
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
        command_attempt.effect("response")
        # The notice counts as delivered only once the response is written out.
        if unacknowledged is not None:
            skill_notice.acknowledge(unacknowledged)
            unacknowledged = None

    try:
        runtime_info, unacknowledged = _runtime_info(
            args, public_session_output=public_session_output
        )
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
                "inbox",
                "acceptance-template",
                "agreement-template",
                "create-child-template",
                "maintain-publications",
                "basis-input",
                "basis-record",
                "basis-check",
                "wait-supplement",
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
        workers = {"worker-diagnostics", "stop-worker"}
        store: Store
        if args.command in workers | {
            "delegate",
            "receive-worker",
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
        }
        if args.command in {"feedback", "feedback-rotate"}:
            from datetime import datetime

            from .feedback import Feedback, now

            feedback = Feedback(gh)
            if args.command == "feedback-rotate":
                with nullcontext() if args.dry_run else feedback.operation():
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
                    feedback.operation(),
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
            return 2 if outcome.get("errors") else 0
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
        if args.command == "maintain-publications":
            from .publication_maintenance import maintain, record_service_exit

            if args.service_exit:
                if args.parent is not None:
                    raise ValueError("--service-exit applies to the repository sweep")
                result = record_service_exit(
                    gh.repo,
                    store.directory,
                    os.environ.get("INVOCATION_ID", ""),
                    os.environ.get("SERVICE_RESULT", ""),
                )
                if result is not None:
                    emit({"maintenance": result}, indent=2)
                return 0
            target = (
                issue_number(args.parent, gh.repo) if args.parent is not None else None
            )
            value = maintain(gh.repo, store, repo_root(), target)
            emit(value, indent=2)
            return 0 if value["maintenance"]["status"] == "completed" else 2
        if args.parent is None:
            raise ValueError("--parent is required for this command")
        parent = issue_number(args.parent, gh.repo)
        scope = guidance.Scope(
            gh.repo, parent, scope.state_dir, scope.dispatcher_state_dir, scope.original
        )
        parent_key = f"{gh.repo.casefold()}#{parent}"
        recipient = identity
        if recipient is None:
            with suppress(ValueError):
                recipient = session_identity(os.environ)
        if recipient is not None and args.command in {"status", "worker-diagnostics", "review-request", "handoff"}:
            worker_recipient = (store, parent_key, recipient)
            if args.command in {
                "status",
                "worker-diagnostics",
                "review-request",
            }:
                worker_notifications.reconcile(
                    os.environ, store, gh.repo, parent, recipient
                )

        if args.command == "receive-worker":
            from .development import accepted, report, require_receipt_owner
            from .worker_receipt import receive as receive_worker

            owner = nonempty(identity, "parent identity")
            row = store.read_record(parent_key) or {}
            generation = row.get("generation")
            managed = bool(row.get("dispatch"))
            if managed or args.park:
                with store.locked():
                    session = ParentSession(gh, store, parent, owner)
                    session.owner()
                    if args.park and (
                        not managed
                        or session.row["dispatch"].get("controller_mode") == "handoff"
                    ):
                        raise ValueError("--park requires a running autonomous parent")
                    require_receipt_owner(session, dict(os.environ))

            def park() -> dict[str, Any]:
                with store.operation(parent_key), store.locked():
                    session = ParentSession(gh, store, parent, owner)
                    if session.owner()["generation"] != generation:
                        raise ValueError("parent assignment changed before parking")
                    accepted(session, dict(os.environ))
                    return report(
                        session,
                        {
                            "schema_version": 1,
                            "state": "waiting",
                            "reason": "担当中のワーカーとレビュー進行の結果を待つ。",
                            "resume_condition": "判断が必要な結果または完了が確定したら受領する。",
                            "evidence": "担当中の結果を確認した。",
                        },
                    )

            return receive_worker(
                store,
                gh.repo,
                parent,
                owner,
                lambda value: emit(value, indent=2, failed=value["status"] == "timeout"),
                child=args.child,
                worker=args.worker,
                result_id=args.result_id,
                review_run=args.run_id,
                timeout=args.timeout,
                details=args.details,
                park=park if args.park else None,
            )
        if args.command == "delegate" and not args.reserve_only:
            from .delegation import delegate

            launch_logs = Continuation(args, store, gh.repo, parent, identity)
            capture_token = CURRENT.set(capture(store, gh, parent))
            code, value = delegate(
                args, gh, store, parent, nonempty(identity, "parent identity")
            )
            result = launch_logs.complete(args, value, exit_code=code)
            emit(result, indent=2, failed=code != 0)
            return code

        if args.command == "merge-status":
            from lib.ops_review.merge_gate_impl import latest, view

            path = latest(store, gh.repo, parent, args.run_id)
            emit(view(path, store=store), indent=2)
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
            code = (
                2
                if inspection["errors"]
                or any(
                    pr["errors"] or any(run["errors"] for run in pr["history"])
                    for pr in inspection["prs"]
                )
                else 0
            )
            emit(inspection, indent=2, failed=code != 0)
            return code
        if args.command == "review-preflight":
            from .review_handoff import preflight

            with store.snapshot(), gh.history_read_scope():
                session = ParentSession(gh, store, parent, None)
                evidence = None
                evidence_error = None
                try:
                    if args.operation == "review-request" and (
                        args.evidence_ref is not None or args.evidence_file is not None
                    ):
                        raise ValueError("evidence inputs belong to merge-knowledge")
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
            emit(outcome, indent=2, failed=not outcome["ready"])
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
        capture_source = not read_only(args)
        if args.command == "merge-abandon" and args.reason_file is not None:
            args.reason = read_text(args.reason_file)
        if args.command == "release" and args.ended != bool(args.spec):
            raise ValueError(
                "use release --ended --spec with acceptance-template input"
            )
        if args.command in {"release", "workflow-report"} and args.spec:
            args.submission = read_object(args.spec)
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
        with metrics.timed("decision.capture"):
            capture_token = CURRENT.set(capture(store, gh, parent, capture_source))
        if args.command == "merge-rebind":
            from lib.ops_review.merge_gate_impl import latest, view
            from lib.ops_review.progression_rebind import apply, template

            path = latest(store, gh.repo, parent, args.run_id)
            if args.template:
                with store.snapshot(), gh.history_read_scope():
                    session = ParentSession(gh, store, parent, identity)
                    result = template(path, session)
                emit(result, indent=2)
                return 0
            apply(
                path,
                store,
                nonempty(identity, "parent identity"),
                read_object(args.spec),
            )
            emit(continuation.complete(args, view(path)), indent=2)
            return 0
        if args.command == "merge-hold":
            from lib.ops_review.merge_gate_impl import hold_progression, latest, view

            path = latest(store, gh.repo, parent, args.run_id)
            hold_progression(
                path, store, nonempty(identity, "parent identity"), args.reason
            )
            emit(continuation.complete(args, view(path, store=store)), indent=2)
            return 0
        if args.command == "merge-abandon":
            from lib.ops_review.merge_gate_impl import abandon_progression, latest, view

            path = latest(store, gh.repo, parent, args.run_id)
            abandon_progression(
                path,
                store,
                nonempty(identity, "parent identity"),
                number(args.pr),
                args.reason,
            )
            emit(continuation.complete(args, view(path, store=store)), indent=2)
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
            path = latest(store, gh.repo, parent, args.run_id or attempt.review_run)
            attempt.review_run = path.parent.name
            after = len(view(path)["events"])
            continue_progression(
                path,
                store,
                nonempty(identity, "parent identity"),
                read_text(args.instruction_file) if args.instruction_file else "",
                prs=args.prs,
                retry_review=args.retry_review,
                blocker_decisions=(
                    read_object(args.blocker_decisions)
                    if args.blocker_decisions
                    else None
                ),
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
            if args.command == "stop-worker" and worker_result.get(
                "termination_confirmed"
            ):
                result_id = worker_result.get("worker_result_id")
                if result_id and recipient:
                    ack = worker_notifications.acknowledge(
                        store,
                        parent_key,
                        recipient,
                        result_id,
                        expected_generation=worker_result["worker_result_generation"],
                    )
                    if ack.get("changed"):
                        worker_notifications.project_display(
                            os.environ,
                            store,
                            gh.repo,
                            parent,
                            recipient,
                            ack["generation"],
                        )
            return 0
        operation = (
            nullcontext()
            if read_only(args) or (args.command == "reconcile" and not args.repair_progress)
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
            elif command == "inbox":
                from .inbox import inspect

                session.session = recipient
                result = inspect(session)
            elif command == "checking":
                result = session.checking()
            elif command == "evidence":
                result = gh.evidence_issues().describe(
                    parent, session.login, create=args.create
                )
                if args.details:
                    history = gh.record_history(parent, session.login)
                    history.require_valid()
                    result = {
                        "evidence_issue": result,
                        "records": [
                            {"event": record.payload.get("event"), "url": record.url}
                            for record in history.records if record.publisher_verified
                        ],
                    }
            elif command == "note":
                result = session.note(read_text(args.body_file))
                session.sync_progress()
            elif command == "notify":
                from .notifications import notify

                result = notify(session, read_object(args.spec))
            elif command == "workflow-report":
                from .development import report

                spec = args.submission
                if spec.get("schema_version") == 3:
                    from .completion import submit_acceptance

                    result = submit_acceptance(session, spec, managed_report=True)
                else:
                    result = report(session, spec)
            elif command in {"agreement-template", "create-child-template"}:
                from . import input_templates

                session.session = recipient
                create = input_templates.child if command == "create-child-template" else input_templates.agreement
                result = create(session)
            elif command == "acceptance-template":
                from .completion import acceptance_template

                session.session = recipient
                result = acceptance_template(session, details=args.details)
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
                        from .completion import submit_acceptance

                        result = submit_acceptance(
                            session, args.submission, managed_report=False
                        )
                    else:
                        result = session.lifecycle(
                            "released",
                            read_text(args.note_file),
                            sync_progress=not args.lead_assignment,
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
                    else session.lifecycle(
                        "handoff_pending", note, sync_progress=not args.lead_assignment
                    )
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
                if args.repair_progress:
                    session.owner()
                    result = {
                        "progress": session.sync_progress(),
                        "launch_plan": session.launch_plan(),
                    }
                else:
                    result = session.reconcile()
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
                if not args.branch or args.worktree is None:
                    raise ValueError("--reserve-only requires --branch and --worktree")
                if args.instruction_file or args.base_ref or args.planning:
                    raise ValueError(
                        "--reserve-only records a worktree without a worker turn"
                    )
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
            elif command == "refresh-worker-plan":
                from .development import refresh_worker_plan

                result = refresh_worker_plan(
                    session,
                    args.dispatcher_state_dir,
                    number(args.child),
                    read_text(args.evidence_file),
                )
            elif command == "verify-result" and args.record_url:
                from .result_records import record as record_without_pr

                result = record_without_pr(
                    session,
                    number(args.child),
                    read_text(args.evidence_file),
                    args.record_url,
                )
            elif command == "verify-result":
                result = session.record_result(
                    number(args.child),
                    read_text(args.evidence_file),
                    pr=number(args.pr) if args.pr is not None else None,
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
                        read_text(args.instruction_file)
                        if args.instruction_file is not None else args.instruction,
                        args.reason or (read_text(args.reason_file) if args.reason_file else None),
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
                    try:
                        start(path)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        raise guidance.Refusal(
                            "review_controller_start_failed",
                            str(exc),
                            "保存済みの進行で起動失敗の原因を確認する。原因を解消してから同じ進行を続ける。",
                            run_id=result["review_run_id"],
                        ) from exc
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
        if command == "release" and args.ended and result.get("state") != "incomplete":
            from .improvements import candidates

            with store.locked():
                source_session = ParentSession(gh, store, parent, identity)
                result["unpublished_improvements"] = [
                    f"I-{parent}-{k}"
                    for k, r in candidates(source_session).items()
                    if r["proposal"] is None and r["publication"] is None
                ]
        if command in {
            "register",
            "summary",
            "reconcile",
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
        emit(result, indent=2, failed=integration_failed)
        return 1 if integration_failed else 0
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        if isinstance(exc, RegistryConflict) and attempt.retryable:
            raise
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
                exc, (OSError, KeyError, TypeError, subprocess.SubprocessError)
            ):
                detail = "could not read or update parent session state"
        failure: Exception = exc
        if isinstance(exc, RegistryConflict):
            failure = guidance.Refusal(
                "registry_conflict",
                "parent registry changed during the operation",
                "現在の状態を照合し、保存済みの結果や進行から続ける。",
                attempts=attempt.index,
                **({"run_id": attempt.review_run} if attempt.review_run is not None else {}),
            )
            detail = str(failure)
        applied = [
            {key: item for key, item in record.items() if key != "task_marker"}
            for record in attempt.effects
            if record["kind"] != "response" and record["state"] != "rejected"
        ]
        outcome = guidance.refusal(args, scope, reason + detail, applied or "none", failure)
        print(json.dumps(outcome, ensure_ascii=False), file=sys.stderr)
        return 2
    finally:
        if capture_token is not None:
            CURRENT.reset(capture_token)
        if gh is not None:
            gh.close()


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in forwarding.OWNERS:
        return forwarding.forward(arguments[0], arguments[1:])
    try:
        with metrics.phase("parser_build"):
            root = parser()
        with metrics.phase("argument_parse"):
            args, extras = root.parse_known_args(argv)
        if extras and args.command not in forwarding.OWNERS:
            raise UsageError(f"unrecognized arguments: {' '.join(extras)}", root)
    except UsageError as exc:
        print(json.dumps({
            "error": "invalid_arguments",
            "reason": str(exc),
            "applied": "none",
            "repair": "操作と必須引数を確認して入力を修正する。",
            "usage": exc.parser.format_usage().strip(),
            "next_actions": [{"shell": exc.parser.prog + " --help", "purpose": "操作の引数を確認する。"}],
        }, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from None
    if args.command in forwarding.OWNERS:
        return forwarding.reject_common_options(args.command)
    args.original = tuple(arguments)
    destination = os.environ.get("PARENT_METRICS_FILE")
    with metrics.command(
        args.command, Path(destination) if destination else None
    ) as row:
        # Several consumers (including the audit capture) may read the same
        # input. Spool stdin once, preserving original bytes and path types.
        streams = [
            key
            for key, value in vars(args).items()
            if (key in {"spec", "blocker_decisions"} or key.endswith("_file"))
            and str(value) == "-"
        ]
        if len(streams) > 1:
            scope = guidance.Scope.from_args(args)
            error = guidance.Refusal(
                "multiple_stdin_inputs", "only one input may consume stdin (-)",
                "1つの入力に - を使い、他の入力はファイル名を指定する。",
            )
            print(json.dumps(guidance.refusal(args, scope, str(error), "none", error),
                             ensure_ascii=False), file=sys.stderr)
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
            scope = guidance.Scope.from_args(args)
            attempt = command_attempt.Attempt(args.command)
            token = command_attempt.ACTIVE.set(attempt)
            try:
                while True:
                    try:
                        result = _main(args, scope, attempt)
                        break
                    except RegistryConflict:
                        attempt.index += 1
            finally:
                command_attempt.ACTIVE.reset(token)
        row["exit_code"] = result
        return result
