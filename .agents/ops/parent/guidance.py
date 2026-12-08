"""Command suggestions and structured refusals at the parent CLI boundary."""

from __future__ import annotations

import argparse
import shlex
from dataclasses import dataclass
from typing import Any

TEMPLATES = {
    "agree": "agreement-template",
    "create-child": "create-child-template",
    "release": "acceptance-template",
    "workflow-report": "acceptance-template",
}

PURPOSES = {
    "acceptance-template": "現在のマージ・終了の証拠と、判定を記入する受入入力を確認する。",
    "agree": "人間が確認した要件を実行根拠として記録する。",
    "agreement-template": "現在のIssueから合意の入力を組み立てる。",
    "assignments": "このセッションの担当一覧を確認する。",
    "cancel-worker-launch": "起動していないワーカー予約を取り消す。",
    "create-child": "合意した作業を正式な子Issueとして作成する。",
    "create-child-template": "親と選べる先行子を照合し、子Issueの入力を組み立てる。",
    "delegate": "対象Issueをワーカーへ委任する。",
    "evidence": "この親の機械記録の保存先を確認する。",
    "inbox": "親の判断待ちと残件を一覧する。",
    "merge-abandon": "未マージで閉じたPRのレビュー進行を取り下げる。",
    "merge-confirm": "既にマージ済みのPRと終了したIssueを照合する。",
    "merge-continue": "保存済みのレビュー・マージ進行を続ける。",
    "merge-rebind": "現在の合意とPRを停止中のレビューrunに再結合する。",
    "merge-status": "レビュー・マージの保存状態と停止理由を確認する。",
    "project-setup": "現在のProject構成を読み、残る変更をプレビューする。",
    "project-sync": "現在のProject項目を読み、指定した節目の残りの変更をプレビューする。",
    "receive-worker": "対象のワーカー結果またはレビュー・マージ結果を受領する。",
    "reconcile": "現在のIssue、依存、既存PR、委任予約を照合する。",
    "register": "この親Issueの担当を登録する。",
    "release": "判定を記録し、全条件を満たしたときに担当を終了する。",
    "review-preflight": "対象PRと閉鎖予定Issueをレビュー依頼前に照合する。",
    "review-request": "対象PRの検証結果を正式レビューに渡し、マージ後の確認まで進める。",
    "status": "担当、実行根拠、各作業の詳細を確認する。",
    "wait-supplement": "Issue補足の確定を待つ。",
    "worker-diagnostics": "対象担当の予約・実行・終了証拠を照合する。",
    "worker-status": "対象のワーカーの稼働状況を確認する。",
    "workflow-report": "自律親の受入判定を記録する。",
}


class Refusal(ValueError):
    def __init__(self, code: str, reason: str, repair: str, **facts: Any) -> None:
        super().__init__(reason)
        self.code, self.repair, self.facts = code, repair, facts


def action(
    command: str, purpose: str | None = None, **arguments: Any
) -> dict[str, Any]:
    return {
        "command": command,
        "purpose": purpose or PURPOSES[command],
        "arguments": arguments,
    }


@dataclass(frozen=True)
class Scope:
    repo: str | None
    parent: int | str | None
    state_dir: Any = None
    dispatcher_state_dir: Any = None
    original: tuple[str, ...] = ()

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Scope:
        return cls(
            args.repo,
            args.parent,
            args.state_dir,
            args.dispatcher_state_dir,
            getattr(args, "original", ()),
        )

    def render(
        self, suggestion: dict[str, Any], args: argparse.Namespace
    ) -> dict[str, Any]:
        command = suggestion["command"]
        if (
            suggestion.get("repeat_request")
            and command == args.command
            and self.original
        ):
            return {
                **suggestion,
                "purpose": PURPOSES[command],
                "shell": shlex.join(["tl", "parent", *self.original]),
                **(
                    {
                        "required_input": {
                            "from": "original_stdin",
                            "fill": "初回と同じ入力を標準入力に渡す。",
                        }
                    }
                    if "-" in self.original
                    else {}
                ),
            }
        arguments = dict(suggestion.get("arguments", {}))
        parent = arguments.pop("parent", self.parent)
        repo = arguments.pop("repo", self.repo)
        prefix = ["tl", "parent"]
        if command == "worker-status":
            prefix = ["tl", "worker-status"]
        if command == "assignments":
            repo, parent = None, None
        for name, value in (
            ("repo", repo),
            ("parent", parent),
            ("state-dir", self.state_dir),
            ("dispatcher-state-dir", self.dispatcher_state_dir),
        ):
            if value is not None:
                prefix += [f"--{name}", str(value)]
        if command != "worker-status":
            prefix.append(command)
        if suggestion.get("repeat_request"):
            if command == "receive-worker":
                arguments.update(
                    (name, getattr(args, name))
                    for name in ("child", "worker", "run_id", "timeout")
                    if getattr(args, name, None) is not None
                )
            else:
                suggestion = action(
                    "worker-diagnostics", child=args.child, worker=args.worker
                )
                return self.render(suggestion, args)
        required = suggestion.get("required_input")
        if required is not None and required["option"] != "--summary":
            arguments[required["option"].removeprefix("--").replace("-", "_")] = "-"
        if command == "receive-worker" and not arguments.get("result_id"):
            arguments.setdefault("timeout", 300)
        for name, value in arguments.items():
            if value is None or value is False:
                continue
            prefix.append(f"--{name.replace('_', '-')}")
            if value is not True:
                prefix.extend(map(str, value if isinstance(value, list) else [value]))
        if command == "delegate" and arguments.get("resume"):
            prefix.extend(["--instruction-file", "-"])
            required = {
                "option": "--instruction-file",
                "format": "text",
                "fill": "続行の指示またはワーカーへの回答",
            }
        return {
            **suggestion,
            "purpose": suggestion.get("purpose") or PURPOSES[command],
            "shell": shlex.join(prefix),
            **({"required_input": required} if required is not None else {}),
        }


def wait_for_assignment_events() -> dict[str, Any]:
    return action(
        "receive-worker",
        "この担当のワーカー結果と、全レビュー・マージ進行の親待ち・異議・完了を待つ。",
        timeout=300,
    )


def review_actions(run: Any, status: str | None) -> list[dict[str, Any]]:
    if status in {"completed", "withdrawn"}:
        return [action("acceptance-template")]
    if status in {"transferred", "parent_wait"}:
        return [action("merge-status", run_id=run), action("inbox")]
    return [
        action(
            "receive-worker",
            "この進行の出来事を待つ。進行中の指摘対応表とPR取り下げも受領できる。",
            run_id=run,
            timeout=300,
        ),
        wait_for_assignment_events(),
    ]


def success(args: argparse.Namespace, value: dict[str, Any]) -> list[dict[str, Any]]:
    command = args.command
    if command == "wait-supplement":
        return [action("inbox")]
    if command == "merge-rebind":
        run = value["review_run_id"]
        if args.template:
            return [{
                **action("merge-rebind", run_id=run),
                "required_input": {"option": "--spec", "from": "input", "fill": value["fill"]},
            }]
        if not any(t.get("resume_stage") == "blocker_wait" for t in value["prs"]):
            return [{
                **action("merge-continue", run_id=run),
                "required_input": (
                    {"option": "--instruction-file", "from": "evidence", "format": "json"}
                    if "evidence" in value
                    else {"option": "--instruction-file", "fill": "現行の合意でレビュー・マージを続行する指示"}
                ),
            }]
        return review_actions(run, value.get("status"))
    if command in {
        "agreement-template",
        "create-child-template",
        "acceptance-template",
    }:
        if value.get("facts", {}).get("blocked"):
            return [action("inbox")]
        if command == "agreement-template":
            next_command, arguments, fill = "agree", {}, value["fill"]
        elif command == "create-child-template":
            next_command, arguments, fill = "create-child", {}, value["fill"]
        else:
            managed = value["facts"]["autonomous"]
            next_command = "workflow-report" if managed else "release"
            arguments = {} if managed else {"ended": True}
            fill = {
                "acceptance": "各行の state (met / unmet / unverified) と evidence を記入する。"
            }
        return [
            {
                **action(next_command, **arguments),
                "required_input": {"option": "--spec", "from": "input", "fill": fill},
            }
        ]
    if command in {
        "review-request",
        "merge-abandon",
        "merge-continue",
        "merge-confirm",
        "merge-knowledge",
    }:
        return review_actions(value.get("review_run_id"), value.get("status"))
    if command == "merge-status":
        return (
            [action("inbox")]
            if value["status"] in {"parent_wait", "transferred"}
            else review_actions(value["review_run_id"], value["status"])
        )
    if command in {
        "inbox",
        "status",
        "register",
        "checking",
        "agree",
        "handoff",
    }:
        if value.get("assignment") == "unassigned":
            return [
                {
                    **action("register", summary="要件の確認"),
                    "required_input": {
                        "option": "--summary",
                        "fill": "表示要約（全角12字以内）",
                    },
                }
            ]
        if (
            value.get("assignment") == "active"
            and value.get("current_session_is_owner") is False
        ):
            return [action("assignments")]
        if value.get("phase") in {"担当指定のみ", "要件確認中"} or command == "checking":
            return [action("agreement-template")]
        if command == "agree":
            ready = value.get("launch_plan", {}).get("launchable_children", [])
            if ready == [value.get("parent")]:
                return [
                    action("create-child-template"),
                    action(
                        "delegate",
                        "未分割のIssueを一つの作業として委任する。",
                        child=ready[0],
                    ),
                ]
            return [
                *(action("delegate", child=child) for child in ready[:3]),
                action("create-child-template"),
                action("inbox"),
            ]
        return [action("inbox")] if command != "inbox" else [action("status")]
    if command == "create-child":
        return [
            action("delegate", child=value["child"])
            if value.get("launchable")
            else action("inbox"),
            action("create-child-template"),
        ]
    if command == "delegate" and args.reserve_only:
        return [action("delegate", child=args.child, worker=args.worker)]
    if command == "reconcile":
        ready = value.get("launch_plan", {}).get("launchable_children", [])[:3]
        candidates = sorted(
            {
                pr["number"]
                for task in value.get("tasks", [])
                for pr in task["prs"]
                if pr["state"] == "open"
            }
        )
        return [
            *(action("delegate", child=child) for child in ready),
            *([action("review-preflight", prs=candidates)] if candidates else []),
            action("inbox"),
        ]
    if command in {"release", "workflow-report"}:
        return [
            action("inbox" if value.get("state") == "incomplete" else "assignments")
        ]
    if command == "assignments":
        return [
            action("inbox", parent=row["parent"], repo=row["repo"])
            for row in value["assignments"][:3]
        ]
    if (
        command == "review-preflight"
        and value.get("ready")
        and args.prs
        and args.operation == "review-request"
    ):
        return [action("review-request", prs=args.prs)]
    if command == "review-inspect" and value.get("review_candidates"):
        return [action("review-preflight", prs=args.prs)]
    return [action("inbox" if args.parent else "assignments")]


def refusal(
    args: argparse.Namespace,
    scope: Scope,
    reason: str,
    applied: Any,
    exc: Exception | None = None,
) -> dict[str, Any]:
    command = args.command
    error = exc if isinstance(exc, Refusal) else None
    code = error.code if error else "operation_failed"
    repair = (
        error.repair
        if error
        else "現在の状態を照合し、表示された原因を解消してから次の操作を選ぶ。"
    )
    if command == "project-setup":
        next_step = action("project-setup", dry_run=True, owner=args.owner, project=args.project)
        if applied != "none":
            repair = "現在のProject構成を取得し、適用された変更と残りの変更を照合する。"
    elif command == "project-sync":
        next_step = action(
            "project-sync", dry_run=True, owner=args.owner, project=args.project,
            event=args.event,
        )
        if args.spec in scope.original:
            next_step["arguments"]["spec"] = args.spec
        else:
            next_step["required_input"] = {
                "option": "--spec", "from": "original_stdin",
                "fill": "初回と同じProject同期JSONを標準入力に渡す。",
            }
        if applied != "none":
            repair = "同じ節目と入力でプレビューし、反映済みの項目と残る変更を照合する。"
    elif (code == "review_rebind_required" and error is not None) or (
        command == "merge-rebind" and not args.template and applied == "none"
    ):
        run = error.facts.get("run_id") if error else None
        next_step = action(
            "merge-rebind",
            "現在の合意・PRから再結合入力を取得する。",
            run_id=run or getattr(args, "run_id", None),
            template=True,
        )
    elif code == "not_assigned":
        next_step = action("inbox")
    elif code == "supplement_pending":
        next_step = action("wait-supplement")
    elif code == "notification_evidence_missing":
        next_step = action("evidence", details=True)
    elif code == "review_controller_start_failed" and error is not None:
        next_step = action("merge-status", run_id=error.facts["run_id"])
    elif code == "reservation_mismatch" and getattr(args, "child", None) is not None:
        next_step = action("reconcile")
    elif code in {"registry_conflict", "assignment_changed"}:
        run = getattr(args, "run_id", None) or (error.facts.get("run_id") if error else None)
        next_step = action("merge-status", run_id=run) if run else action("inbox")
    elif command in TEMPLATES and (applied == "none" or not applied):
        next_step = action(TEMPLATES[command])
        if error is None:
            repair = "現在の雛形を取得し、示された入力の不足・不一致を修正する。"
    elif command in {
        "review-request",
        "merge-continue",
        "merge-rebind",
        "merge-hold",
        "merge-abandon",
        "merge-knowledge",
        "merge-confirm",
    }:
        run = getattr(args, "run_id", None)
        if run is not None:
            next_step = action("merge-status", run_id=run)
        elif command == "review-request" and (prs := getattr(args, "prs", None)):
            next_step = action("review-preflight", prs=prs)
        else:
            next_step = action("inbox")
    else:
        next_step = action("inbox" if scope.parent is not None else "assignments")
    return {
        "error": code,
        "reason": reason,
        "applied": applied,
        "repair": repair,
        **({"facts": error.facts} if error and error.facts else {}),
        "next_actions": [scope.render(next_step, args)],
    }


def response(
    args: argparse.Namespace, scope: Scope, value: Any, *, failed: bool = False
) -> dict[str, Any]:
    value = value if isinstance(value, dict) else {"result": value}
    suggestions = value.get("next_actions")
    if failed:
        evidence = value.get("assignment_evidence") or {}
        reason = (
            value.get("reason")
            or value.get("error")
            or evidence.get("error")
            or (value.get("display_sync") or {}).get("error")
            or (value.get("errors") or [None])[0]
        )
        failure = refusal(
            args,
            scope,
            reason or "操作の一部を確認できませんでした。",
            value.get(
                "applied",
                "assignment" if value.get("parent_action_applied") else "unknown",
            ),
        )
        value = {
            **value,
            **failure,
            **{
                key: value[key]
                for key in ("error", "repair", "facts")
                if value.get(key)
            },
        }
        if evidence and args.command == "register":
            suggestions = [
                action(
                    "register",
                    "保存済みの担当の記録と表示を照合する。",
                    summary=args.summary,
                ),
                action("inbox"),
            ]
        elif suggestions is None:
            return value
    if (
        args.command == "receive-worker"
        and isinstance(event := value.get("event"), dict)
        and event.get("kind") == "completed"
    ):
        suggestions = [wait_for_assignment_events(), action("acceptance-template")]
    if suggestions is None:
        suggestions = success(args, value)
    if args.command in {"agree", "checking"} and not getattr(args, "details", False):
        fields = {
            "repo",
            "parent",
            "assignment",
            "current_session_is_owner",
            "phase",
            "display_summary",
            "execution_basis",
            "launch_plan",
            "publication_error",
            "publication_recovery",
            "error",
            "reason",
            "applied",
            "repair",
        }
        value = {key: item for key, item in value.items() if key in fields}
        if "launch_plan" in value:
            value["launch_plan"] = {
                key: value["launch_plan"][key]
                for key in (
                    "launchable_children",
                    "active_reservations",
                    "available_slots",
                )
            }
    return {
        **value,
        "next_actions": [scope.render(choice, args) for choice in suggestions],
    }
