"""Parent operations. No agent execution: delegation is a claim for the caller."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from issues import (
    CHILD_LABEL,
    PARENT_LABEL,
    STANDALONE_LABEL,
    TASKS_HEADING,
    ChildTask,
    Issue,
    ParentRef,
    child_title,
    index_proposals,
    parse_proposal_source,
    parse_sections,
    parse_title,
    render_child_tasks,
    task_status,
    validate_body,
    work_status,
)
from issues.cli import render_spec
from issues.format import WORK_STATUS_HEADING

from . import (
    command_attempt,
    execution,
    notification_owners,
    proposals,
    session_records,
    work_targets,
    worker_preflight,
    worker_slots,
)
from .github import GitHub
from .guidance import Refusal
from .launch import DEFAULT_LAUNCH_POLICY, launch_policy, plan_launches, reason
from .policy import (
    PHASES,
    assignment_capacity,
    child_stopped,
    closing_issues,
    dependencies,
    digest,
    legacy_review_state,
    marker,
    next_agreement_revision,
    nonempty,
    note_body,
    number,
    object_value,
    phase,
    raw_section,
    registration,
    replace_section,
)
from .state import (
    OwnerMode,
    RegistryConflict,
    Store,
    confirm_owner_mode,
    set_assignment_status,
    start_fresh_assignment,
)

TASK_MARKER = re.compile(
    r"(?m)^<!-- parent-task:v1 parent=([1-9][0-9]*) key=([a-z0-9][a-z0-9-]{0,63}) spec=([0-9a-f]{64}) -->$"
)
ASSIGNMENT_RETRIES = {
    "assigned": "retry parent register in the assigned session",
    "handoff": "retry parent handoff --accept with the original --note-file in the assigned session",
}


@dataclass(frozen=True)
class LaunchInputs:
    """Explicit inputs from one observation; never retained on a client/session."""

    family: dict[int, Issue]
    history: list[dict[str, Any]]
    pulls: list[dict[str, Any]]


def task_title(issue: Issue) -> str:
    """Public task name shown by worker status; recorded with the local task.

    Parent/child issues use the summary of their validated title. A standalone
    issue has no title convention, so its whole single-line title is the name.
    """
    if {PARENT_LABEL, CHILD_LABEL} & set(issue.labels):
        return parse_title(issue.title).summary
    return nonempty(issue.title, "issue title").strip()


def private_run_paths(task: dict[str, Any], directory: Path) -> set[str]:
    return {
        path
        for run in task.get("worker_runs", [])
        for path in (run["run_dir"], str((directory / run["run_dir"]).resolve()))
    } | {entry["stderr_file"] for entry in task.get("launch_failures", [])}


def visible_task(task: dict[str, Any], private_paths: set[str]) -> dict[str, Any]:
    """Runner locations are private registry data, including external paths."""
    paths = sorted(private_paths, key=len, reverse=True)

    def redact(value: Any) -> Any:
        if isinstance(value, str):
            for path in paths:
                value = value.replace(path, "[private run]")
        elif isinstance(value, dict):
            return {key: redact(item) for key, item in value.items()}
        elif isinstance(value, list):
            return [redact(item) for item in value]
        return value

    return {
        key: redact(value)
        for key, value in task.items()
        if key
        not in {
            "helpers",
            "astra_handoff",
            "worker_runs",
            "model_reason",
            "preflight",
            "launch_failures",
            "manual_launcher",
            "manual_followup_history",
            "repair_attempts",
        }
    } | (
        {"worker_phase": worker_preflight.summary(task)}
        if task.get("delegated")
        else {}
    )


class ParentSession:
    worker: str = worker_slots.PRIMARY

    def for_worker(self, name: str) -> ParentSession:
        session = copy.copy(self)
        session.worker = name
        return session

    def worker_task(self, child: int) -> dict[str, Any]:
        return worker_slots.record(self.row, child, self.worker)

    def creating_worker_task(self, child: int, entry: dict[str, Any]) -> dict[str, Any]:
        from .snapshot import git, validate_worktree

        task = self.row["tasks"].get(str(child), {})
        if (
            child not in entry["issues"]
            or not task.get("delegated")
            or task.get("agent") != "codex"
            or task.get("branch") != entry["branch"]
            or task.get("stopped")
            or task.get("adopted_pr", entry["number"]) != entry["number"]
        ):
            raise ValueError(
                f"PR #{entry['number']}: no matching creating Codex worker for Issue #{child}"
            )
        worktree = Path(task["worktree"])
        with self.gh.io_scope():
            validate_worktree(worktree, entry["branch"])
            if (
                git("rev-parse", "HEAD", cwd=worktree).decode().strip()
                != entry["head_sha"]
            ):
                raise ValueError(
                    f"PR #{entry['number']}: creating worker worktree HEAD differs from PR HEAD"
                )
        return task

    def require_unclaimed_worker_location(
        self, child: int, branch: str, worktree: Path, *, delegation: str | None = None
    ) -> None:
        active = (
            key
            for key, owner in self.store.ownership_index().items()
            if key == self.key or owner["status"] in {"active", "handoff_pending"}
        )
        for owner_key, tasks in self.store.worker_tasks(active):
            for n, name, assigned in worker_slots.workers(tasks):
                if (owner_key, n, name) == (self.key, child, self.worker):
                    continue
                if (
                    owner_key.rpartition("#")[0] == self.key.rpartition("#")[0]
                    and assigned.get("branch") == branch
                ) or assigned.get("worktree") == str(worktree.resolve()):
                    raise ValueError("each worker requires a dedicated branch/worktree")
                if (
                    delegation is not None
                    and assigned.get("delegation_id") == delegation
                ):
                    raise ValueError(
                        "runner task ID is already registered to another worker"
                    )

    def __init__(
        self,
        gh: GitHub,
        store: Store,
        parent: int,
        session: str | None,
        *,
        worker: str = worker_slots.PRIMARY,
    ) -> None:
        self.worker = worker
        self.gh, self.store, self.parent, self.session = gh, store, parent, session
        self.key = f"{gh.repo.casefold()}#{parent}"
        self.endpoint = f"repos/{gh.repo}/issues/{parent}"
        self.gh.parent = parent
        self.gh.evidence_directory = store.directory / "evidence-issues"
        self.store.focus(self.key)
        if attempt := command_attempt.ACTIVE.get():
            attempt.observe(self.store.directory, self.key, self.row)
        self.login = gh.authenticated_login()

    def detached(self) -> ParentSession:
        """Retain frozen local context with an explicit registry-external client."""
        session = copy.copy(self)
        session.gh = self.gh.detached()
        return session

    @contextmanager
    def unlocked(self) -> Iterator[ParentSession]:
        with self.gh.io_scope():
            yield self.detached()

    @contextmanager
    def observation(self, *, fresh: bool = False) -> Iterator[ParentSession]:
        """Share reads in one unlocked observation; fresh starts a new one."""
        if self.gh.observing and not fresh:
            self.gh._require_scope()
            yield self
            return
        with self.unlocked() as external, external.gh.read_observation():
            yield external

    @property
    def row(self) -> dict[str, Any]:
        return object_value(self.store.parents.get(self.key, {}))

    def owner(self) -> dict[str, Any]:
        row = self.row
        if not row or row["session"] != self.session or row["status"] != "active":
            raise Refusal(
                "not_assigned",
                f"{self.key}: 担当未指定・別セッション・終了済み・引継ぎ待ち ({row.get('status', 'unassigned')})",
                "担当状態を照合する。未担当なら登録し、別担当なら引継ぎを確認する。",
                assignment=row.get("status", "unassigned"),
            )
        return row

    def history(self) -> list[dict[str, Any]]:
        return self.gh.record_history(self.parent, self.login).session_events()

    def agreed(self) -> dict[str, Any]:
        row = self.owner()
        self.gh.issue(self.parent)
        execution.current_basis(self)
        return row

    def run_paths(self) -> set[str]:
        return {
            path
            for _, tasks in self.store.worker_tasks()
            for _, _, task in worker_slots.workers(tasks)
            for path in private_run_paths(task, self.store.directory)
        }

    def public(self, value: Any) -> None:
        serialized = json.dumps(value, ensure_ascii=False)
        secrets = {self.session.partition(":")[2]} if self.session else set()
        secrets.add(str(self.store.directory))
        secrets.update(
            row["session"].partition(":")[2]
            for row in self.store.ownership_index().values()
        )
        for _, tasks in self.store.worker_tasks():
            for _, _, task in worker_slots.workers(tasks):
                secrets.add(task.get("worktree", ""))
                secrets.update(private_run_paths(task, self.store.directory))
        if any(secret and secret in serialized for secret in secrets):
            raise ValueError(
                "public payload contains private session/worktree information"
            )

    def post(self, event: dict[str, Any], text: str) -> dict[str, Any]:
        from .record_writer import write_record

        data = {"parent": self.parent, **event}
        body = marker(data) + "\n\n" + text
        self.public(body)
        response = write_record(self, body)
        from decision_logs.parent_sources import comment

        comment(self, data, body, response)
        return response

    def note(self, body: str) -> dict[str, Any]:
        row = self.owner()
        text = note_body(body)
        sha = digest(text)
        response = self.post(
            {"event": "note", "generation": row["generation"], "body_sha256": sha},
            text,
        )
        from .record_writer import url

        return {"parent": self.parent, "body_sha256": sha, "url": url(self, response)}

    def _save_assignment(
        self, row: dict[str, Any], mode: OwnerMode, summary: str, *, changed: bool
    ) -> None:
        with session_records.save_session(
            self.store, row["session"], mode, summary
        ) as record:
            role_changed = confirm_owner_mode(row, mode)
            if changed and mode == "manual":
                # The native registry requires bound role evidence on all
                # active/pending siblings. Older migrated rows may lack it.
                for key in session_records.session_assignments(
                    self.store, row["session"]
                ).keys() - {self.key}:
                    role_changed |= confirm_owner_mode(self.store.parents[key], mode)
            summary_changed = session_records.project_summary(row, record)
            if changed or role_changed or summary_changed:
                self.store.save()

    def register(
        self, summary: str | None = None, *, dispatcher_directory: Path | None = None
    ) -> dict[str, Any]:
        if self.session is None:
            raise ValueError("session identity missing")
        if self.gh.issue(self.parent)["state"] != "open":
            raise ValueError("cannot assign a closed parent issue")
        mode = session_records.owner_mode(
            self.store, self.session, dispatcher_directory, target=self.key
        )
        owners = self.store.ownership_index()
        registration(owners, self.key, self.session, allow_multiple=mode == "manual")
        self._require_session_board(owners, self.session)
        row = self.row
        summary = session_records.assignment_summary(
            self.store, self.session, row, summary
        )
        new_assignment = row.get("status") != "active"
        if new_assignment:
            row = start_fresh_assignment(
                row,
                self.session,
                row.get("generation", 0) + 1,
                origin="register",
                owner_mode=mode,
            )
            self.store.parents[self.key] = row
        runtime_changed = self.capture_owner_runtime()
        self._save_assignment(
            row, mode, summary, changed=new_assignment or runtime_changed
        )
        if self._assignment_record_event() != "assigned":
            return self._finish_assignment()
        return self._finish_assignment(
            {"event": "assigned"},
            "担当開始。担当指定と要件合意は別段階です。要件を確認してから分割・委任します。",
        )

    def _require_session_board(
        self, owners: dict[str, dict[str, Any]], identity: str
    ) -> None:
        if not (session_records.assignments_for(owners, identity).keys() - {self.key}):
            return
        from board.errors import BoardError
        from board.storage import Store as BoardStore
        from board.storage import directory, session_schema

        # Activation migrates before publishing the generation. Check here too
        # so a dev launch or a missing/replaced DB cannot commit a v7 conflict.
        try:
            with BoardStore(directory(os.environ)).read() as connection:
                if session_schema(connection):
                    return
        except (BoardError, OSError):
            raise ValueError("could not verify the session board schema") from None
        raise ValueError("multiple assignments require board schema 8")

    def _finish_assignment(
        self, event: dict[str, Any] | None = None, text: str = ""
    ) -> dict[str, Any]:
        # The owner has already been saved. Reporting a failed evidence step
        # must still let the CLI confirm the display destination for this owner.
        row = self.row
        receipt = {
            "repo": self.gh.repo,
            "parent": self.parent,
            "assignment": row["status"],
            **session_records.summary_fields(self.store, row),
            "current_session_is_owner": row["session"] == self.session,
            "phase": None,
        }
        try:
            if event is not None:
                self.post({**event, "generation": row["generation"]}, text)
                if event["event"] == "handoff":
                    return {**receipt, **self.reconcile()}
            history = self.history()
            self.require_assignment_record(history)
            receipt["phase"] = PHASES[phase(history)]
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            attempt = command_attempt.ACTIVE.get()
            if isinstance(exc, RegistryConflict) and attempt is not None and attempt.retryable:
                raise
            receipt["assignment_evidence"] = {
                "status": "error",
                "error": str(exc),
                "retry": ASSIGNMENT_RETRIES[
                    self._assignment_record_event() or "assigned"
                ],
            }
        return receipt

    def _assignment_record_event(
        self, history: list[dict[str, Any]] | None = None
    ) -> str | None:
        row = self.row
        origin = row.get("assignment_origin")
        if origin is not None:
            return {"register": "assigned", "handoff": "handoff", "dispatcher": None}[
                origin
            ]
        generation = row["generation"]
        handoff = row.get("handoff_generation")
        if handoff == generation:
            return "handoff"
        if handoff is None and "handoff_note_sha256" in row:
            # Older registers could retain an earlier handoff's note. Use
            # current-generation history to recognize a completed re-register.
            events = {
                e["event"] for e in history or () if e.get("generation") == generation
            }
            return (
                "assigned"
                if "assigned" in events and "handoff" not in events
                else "handoff"
            )
        dispatch = row.get("dispatch")
        if (
            dispatch is not None
            and dispatch.get("candidate", {}).get("generation", generation)
            == generation
        ):
            return None
        return "assigned"

    def _missing_assignment_record(self, history: list[dict[str, Any]]) -> str | None:
        row = self.row
        if row.get("status") != "active":
            return None
        required = self._assignment_record_event(history)
        if required is not None and not any(
            event["event"] == required and event.get("generation") == row["generation"]
            for event in history
        ):
            return ASSIGNMENT_RETRIES[required]
        return None

    def require_assignment_record(self, history: list[dict[str, Any]]) -> None:
        if retry := self._missing_assignment_record(history):
            raise execution.ExecutionBasisStale(f"assignment record missing; {retry}")

    def capture_owner_runtime(self) -> bool:
        from lib.identity import native_runtime

        runtime = native_runtime()
        bound = (
            None
            if runtime is None
            else {
                **runtime,
                "session": self.row["session"],
                "generation": self.row["generation"],
            }
        )
        previous = self.row.pop("owner_runtime", None)
        if bound is not None:
            self.row["owner_runtime"] = bound
        return bool(previous != bound)

    def set_summary(
        self, text: str, *, dispatcher_directory: Path | None = None
    ) -> dict[str, Any]:
        row = self.owner()
        summary = session_records.update_summary(
            self.store, row["session"], text, dispatcher_directory
        )
        return {"parent": self.parent, "display_summary": summary}

    def status(self) -> dict[str, Any]:
        from lib.ops_review.progression_notify import notifications
        from worker_logs.reconciliation import (
            AUTOMATIC_RECOVERY,
            decision_resume_command,
            remaining_publications,
        )

        from .notifications import publication_status
        from .publication_maintenance import status as maintenance_status

        row = self.row
        notices = (
            [
                item
                for item in notifications(self.store, self.key, row)
                if not item["acknowledged"]
            ]
            if row.get("session") == self.session
            else []
        )
        _, items = self.work_items()
        history = self.history()
        assignment_retry = self._missing_assignment_record(history)
        run_paths = self.run_paths()
        try:
            publications = remaining_publications(
                self.gh.repo, self.parent, state_dir=self.store.directory
            )
            inventory_error = (
                "journal_unavailable"
                if any("journal_reason" in item for item in publications)
                else None
            )
        except (ValueError, OSError, KeyError, TypeError):
            publications = None
            inventory_error = "journal_unavailable"
        maintenance = maintenance_status(
            self.gh.repo, self.store.directory, self.parent
        )
        return {
            "repo": self.gh.repo,
            "parent": self.parent,
            "remaining_publications": publications,
            "publication_inventory_error": inventory_error,
            **({"publication_maintenance": maintenance} if maintenance else {}),
            "publication_recovery": dict(AUTOMATIC_RECOVERY)
            if publications or inventory_error else None,
            "decision_resume_command": decision_resume_command(
                self.gh.repo,
                self.parent,
                assigned=row.get("status") in {"active", "handoff_pending"},
            ),
            "assignment": row.get("status", "unassigned"),
            **session_records.summary_fields(self.store, row),
            "current_session_is_owner": bool(row and row["session"] == self.session),
            "phase": PHASES[phase(history)],
            **(
                {
                    "assignment_evidence": {
                        "status": "missing",
                        "retry": assignment_retry,
                    }
                }
                if assignment_retry
                else {}
            ),
            "notifications": publication_status(
                self.gh.record_history(self.parent, self.login)
            ),
            **({"progression_notifications": notices} if notices else {}),
            "tasks": {
                n: {
                    **visible_task(task, run_paths),
                    "helpers": {
                        name: visible_task(helper, run_paths)
                        for name, helper in task.get("helpers", {}).items()
                    },
                    "worker_phase": worker_preflight.observe(
                        self.for_worker(worker_slots.PRIMARY), int(n)
                    )
                    if int(n) in items
                    else worker_preflight.summary(task),
                    "current_work_target": int(n) in items,
                }
                for n, task in row.get("tasks", {}).items()
            },
            "launch_plan": self.launch_plan(),
            "review": self.review_status(history),
            "proposal_receipts": proposals.receipts(history),
            "proposal_agreements": proposals.agreed_receipts(history),
            "input_changes": execution.input_changes(self),
            "improvements": self.improvement_status(),
            "completion": self.completion_status(),
            "execution_basis": next(
                (
                    e["basis"]
                    if e["event"] == "execution_basis"
                    else execution.human_basis(e)
                    for e in reversed(history)
                    if e["event"] in {"execution_basis", "agreed"}
                ),
                None,
            ),
        }

    def review_status(self, history: list[dict[str, Any]]) -> Any:
        if not self.row.get("reviews"):
            return "未指示"
        run = self.row["reviews"][-1]
        if run["request"].get("schema_version") == 4:
            from lib.ops_review.merge_gate_impl import state_path, view

            return [view(state_path(self.store, run["request"]["review_run_id"]))]
        public_state = legacy_review_state(history, run["request"])
        return [
            {
                **run,
                "state": public_state or run["state"],
                "public_recorded": public_state is not None,
                "historical_only": True,
            }
        ]

    def improvement_status(self) -> list[dict[str, Any]]:
        from .improvements import status

        return status(self)

    def completion_status(self) -> dict[str, Any]:
        from .completion import status

        return status(self)

    def lifecycle(
        self,
        action: str,
        note: str,
        *,
        completion_ref: str | None = None,
        sync_progress: bool = True,
    ) -> dict[str, Any]:
        row = self.row
        nonempty(note, "handoff/release note")
        self.public(note)
        if not (row.get("status") == action and row.get("session") == self.session):
            row = self.owner()
        event = {"event": action, "generation": row["generation"]}
        if action == "ended":
            from .notifications import completion

            if completion_ref is None or completion(self, completion_ref) is None:
                raise ValueError("ending requires the current published completion")
            event["completion_ref"] = completion_ref
            note = f"担当終了。全体の成果・未達・残件: {completion_ref}"
        if row.get("status") == action and row.get("session") == self.session:
            if not any(
                e["body"] == marker({"parent": self.parent, **event}) + "\n\n" + note
                for e in self.history()
            ):
                raise ValueError("lifecycle retry differs from its recorded evidence")
        else:
            self.owner()
            self.post(event, note)
            set_assignment_status(row, action)
            self.store.save()
        if sync_progress:
            self.sync_progress()
        return self.status()

    def accept(
        self,
        note: str,
        recover: bool = False,
        *,
        summary: str | None = None,
        dispatcher_directory: Path | None = None,
    ) -> dict[str, Any]:
        if self.session is None:
            raise ValueError("session identity missing")
        row = self.row
        same_retry = (
            row
            and row["status"] == "active"
            and row["session"] == self.session
            and self._assignment_record_event() == "handoff"
            and row.get("handoff_note_sha256") == digest(note)
        )
        if same_retry:
            mode = session_records.owner_mode(
                self.store, self.session, dispatcher_directory, target=self.key
            )
            summary = session_records.assignment_summary(
                self.store, self.session, row, summary
            )
            self._save_assignment(row, mode, summary, changed=False)
            return self._finish_assignment(
                {
                    "event": "handoff",
                    "recovery": row.get("handoff_recovery", False),
                },
                note,
            )
        recoverable = bool(
            row
            and row["status"] == "active"
            and row["session"] != self.session
            and recover
        )
        if not row or (
            row["status"] not in {"handoff_pending", "ended", "released"}
            and not recoverable
        ):
            raise ValueError(
                "handoff --accept requires a released/ended/pending assignment; unexpected interruption requires explicit --recover and inspected handoff evidence"
            )
        mode = session_records.owner_mode(
            self.store, self.session, dispatcher_directory, target=self.key
        )
        owners = self.store.ownership_index()
        assignment_capacity(
            owners, self.key, self.session, allow_multiple=mode == "manual"
        )
        self._require_session_board(owners, self.session)
        nonempty(note, "handoff note")
        self.public(note)
        inherited_authority = None
        if row.get("dispatch") is not None:
            try:
                inherited_authority = execution.observed_authorization(self)
            except execution.ExecutionBasisStale:
                inherited_authority = (
                    None  # Ownership transfers; execution stays suspended.
                )
        summary = session_records.assignment_summary(
            self.store, self.session, row, summary
        )
        # A retry after a failed comment must keep the claim and reconcile; it must not switch owners.
        generation = row["generation"] + 1
        predecessor = row["session"]
        notification_owners.transfer(row, self.session, generation)
        row.update(
            session=self.session,
            generation=generation,
            assignment_origin="handoff",
            handoff_note_sha256=digest(note),
            handoff_recovery=recover,
        )
        if predecessor != self.session:
            row["handoff_display_predecessor"] = predecessor
        else:
            row.pop("handoff_display_predecessor", None)
        set_assignment_status(row, "active", mode=mode)
        row.pop("handoff_generation", None)
        self.capture_owner_runtime()
        if row.get("dispatch") is not None:
            from .development import transfer_controller

            if inherited_authority is not None:
                inherited_authority = {
                    **inherited_authority,
                    "generation": row["generation"],
                }
            transfer_controller(row, inherited_authority, note, takeover=True)
        self._save_assignment(row, mode, summary, changed=True)
        return self._finish_assignment({"event": "handoff", "recovery": recover}, note)

    def checking(self) -> dict[str, Any]:
        self.owner()
        from .supplement import require_final

        require_final(self.gh, self.parent)
        history = self.history()
        self.require_assignment_record(history)
        latest = next(
            (
                e
                for e in reversed(history)
                if e["event"]
                in {"checking", "agreed", "execution_basis", "basis_revoked"}
            ),
            {},
        )
        if latest.get("event") == "checking":
            return self.status()
        self.post(
            {
                "event": "checking",
                "generation": self.row["generation"],
                "revision": next_agreement_revision(history),
            },
            "要件確認中。目的・範囲・期待する動作・受入条件と不明点を人間と認識合わせします。",
        )
        return self.status()

    def revoke_basis(self, reason: str) -> dict[str, Any]:
        self.owner()
        reason = nonempty(reason, "revocation reason")
        history = self.history()
        latest = next(
            (
                e
                for e in reversed(history)
                if e["event"]
                in {"checking", "agreed", "execution_basis", "basis_revoked"}
            ),
            {},
        )
        revision = (
            latest["revision"]
            if latest.get("event") == "basis_revoked"
            and latest.get("reason") == reason
            and latest.get("generation") == self.row["generation"]
            else max(
                (e["revision"] for e in history if e["event"] == "basis_revoked"),
                default=0,
            )
            + 1
        )
        self.post(
            {
                "event": "basis_revoked",
                "generation": self.row["generation"],
                "reason": reason,
                "revision": revision,
            },
            "実行根拠を取り消しました。人間との要件確認・合意まで自律着手しません。\n\n"
            + reason,
        )
        return self.status()

    def agree(
        self,
        agreement: dict[str, Any] | None,
        report: int | None = None,
        pid: str | None = None,
        improvement_approval: str | None = None,
    ) -> dict[str, Any]:
        self.owner()
        from .supplement import require_final

        require_final(self.gh, self.parent)
        from . import improvements

        binding = improvements.require(self)
        if improvement_approval is not None:
            if agreement is not None or report is not None or pid is not None:
                raise ValueError(
                    "use an improvement approval reference without a second agreement spec"
                )
            agreement, binding = improvements.agreement(self, improvement_approval)
        elif binding is not None:
            raise ValueError(
                "agree requires --improvement-approval; a generic agreement cannot bypass the candidate decision"
            )
        if agreement is None:
            raise ValueError(
                "agreement spec or improvement approval reference is required"
            )
        if (report is None) != (pid is None):
            raise ValueError("proposal agreement requires both --report and --proposal")
        from .input_templates import AGREEMENT_FIELDS as fields

        if set(agreement) != fields:
            raise Refusal(
                "agreement_fields",
                f"agreement requires exactly {sorted(fields)}",
                "雛形の input にある項目を使い、合意した内容と人間の元発言・出典を記入する。",
                missing=sorted(fields - agreement.keys()),
                unexpected=sorted(agreement.keys() - fields),
            )
        from .board_sources import verify_confirmation

        confirmation = agreement["human_confirmation"]
        agreement = {k: nonempty(v, k) for k, v in agreement.items()}
        if verify_confirmation(self, confirmation):
            agreement["human_confirmation"] = confirmation
        history = self.history()
        self.require_assignment_record(history)
        sha = digest(agreement)
        last_phase = next(
            (
                e
                for e in reversed(history)
                if e.get("event") in {"agreed", "checking", "basis_revoked"}
            ),
            {},
        )
        if report is not None and pid is not None:
            self.agreed()
            source = proposals.selected_source(self, report, pid)
            receipt = proposals.require_receipt(self, source)
            if receipt in proposals.agreed_receipts(history):
                previous = next(
                    e
                    for e in reversed(history)
                    if e.get("event") == "proposal_agreed"
                    and e.get("source") == receipt["source"]
                )
                if previous["agreement_sha256"] != sha:
                    raise ValueError(
                        "proposal agreement changed; run basis-revoke before revising requirements"
                    )
            event = {
                "event": "proposal_agreed",
                **receipt,
                "revision": last_phase.get("revision"),
            }
        else:
            if phase(history) == "agreed" and last_phase.get("agreement_sha256") == sha:
                self.agreed()  # Retrying agree must not silently accept new comments.
                if binding is not None:
                    from decision_logs.parent_sources import (
                        improvement_approval as capture_approval,
                    )

                    capture_approval(self, binding)
                return self.status()
            from .agreement_comments import snapshot as comment_inputs

            event = {
                "event": "agreed",
                "revision": next_agreement_revision(history),
                "comment_inputs": comment_inputs(self),
                "requirements_sha256": digest(
                    execution.requirement_body(
                        self.gh.issue(self.parent).get("body") or ""
                    )
                ),
                "acceptance_snapshot": {
                    heading: raw_section(
                        self.gh.issue(self.parent).get("body") or "", heading
                    )
                    for heading in ("全体の完了条件", "Acceptance checklist")
                    if raw_section(
                        self.gh.issue(self.parent).get("body") or "", heading
                    )
                },
            }
            if binding is not None:
                event["improvement_approval"] = binding
        titles = {
            "purpose": "目的",
            "scope": "範囲",
            "behavior": "期待する動作",
            "acceptance": "受入条件",
        }
        text = "## 要件合意\n\n" + "\n\n".join(
            f"{title}: {agreement[k]}" for k, title in titles.items()
        )
        text += "\n\n人間の確認（原文と出典）\n" + "\n".join(
            "> " + line for line in agreement["human_confirmation"].splitlines()
        )
        if report is not None:
            text = f"対象提案: #{report} / `{pid}`\n\n" + text
        require_final(self.gh, self.parent)
        self.post(
            {
                **event,
                "agreement_sha256": sha,
                "agreement": agreement,
            },
            text,
        )
        self.agreed()
        if binding is not None:
            from decision_logs.parent_sources import (
                improvement_approval as capture_approval,
            )

            capture_approval(self, binding)
        return self.status()

    def family(
        self, snapshot: dict[int, Issue] | None = None
    ) -> tuple[Issue, dict[int, Issue]]:
        family = self.gh.family(self.parent) if snapshot is None else snapshot
        from issues.evidence import require_work_issue

        for item in family.values():
            require_work_issue({"labels": item.labels, "body": item.body})
        parent = family[self.parent]
        return parent, {n: family[n] for n in parent.children}

    def reviewed_targets(self) -> set[int]:
        from lib.ops_review.merge_gate_impl import knowledge_states

        reviewed_targets: set[int] = set()
        for review in self.row.get("reviews", []):
            if review["request"].get("schema_version") == 4:
                reviewed_targets.update(
                    n for pr in review["request"]["prs"] for n in pr["issues"]
                )
                continue
            requirements = {int(n) for n in review["request"].get("requirements", {})}
            if requirements:
                reviewed_targets.update(requirements - {self.parent} or {self.parent})
        for state in knowledge_states(self.store, self.row):
            reviewed_targets.update(
                n for pr in state["request"]["prs"] for n in pr["related_issues"]
            )
        return reviewed_targets

    def work_items(
        self, snapshot: dict[int, Issue] | None = None
    ) -> tuple[Issue, dict[int, Issue]]:
        parent, children = self.family(snapshot)
        items = work_targets.resolve(
            parent,
            children,
            self.row.get("tasks", {}),
            managed="dispatch" in self.row,
            reviewed_targets=self.reviewed_targets(),
        )
        return parent, items

    def update_body(self, n: int, body: str, expected_body: str) -> None:
        from .supplement import require_final

        self.public(body)
        raw = require_final(self.gh, n)
        if raw["body"] != expected_body and raw["body"] != body:
            raise ValueError(
                f"#{n}: body changed during the operation; reconcile before retry"
            )
        labels = {x["name"] for x in raw["labels"]}
        errors = validate_body(
            body,
            is_parent=PARENT_LABEL in labels,
            is_child=CHILD_LABEL in labels,
        )
        if errors:
            raise ValueError(f"#{n}: invalid issue body: {errors}")
        if raw["body"] != body:
            self.gh.write("PATCH", f"repos/{self.gh.repo}/issues/{n}", {"body": body})

    def sync_progress(self, *, plan: dict[str, Any] | None = None) -> dict[int, str]:
        parent, children = self.work_items()
        if PARENT_LABEL not in parent.labels:
            if parent.children:
                raise ValueError(
                    "parent role label missing; migrate explicitly using issues"
                )
            if parent.parent is not None:
                return {t["child"]: t["state"] for t in self.launch_plan()["tasks"]}
        plan = self.launch_plan() if plan is None else plan
        states = {t["child"]: t["state"] for t in plan["tasks"]}
        tasks = [
            ChildTask(
                n,
                parse_title(child.title).summary
                if PARENT_LABEL in parent.labels
                else child.title,
                task_status(child),
            )
            for n, child in children.items()
        ]
        # Keep the observed names of existing local tasks for read-only status
        # views. Formal children without a local task are not added here.
        renamed = False
        for task in tasks:
            local = self.row["tasks"].get(str(task.number))
            if local is not None and local.get("title") != task.title:
                local["title"] = task.title
                renamed = True
        if renamed:
            self.store.save()
        # Self-work is not a GitHub sub-issue, nor a row in its own checklist.
        body = (
            replace_section(parent.body, TASKS_HEADING, render_child_tasks(tasks))
            if parent.children
            else parent.body
        )
        labels = {
            "continue": "継続",
            "stopped": "停止",
            "held": "依存保留",
            "completed": "完了",
            "cancelled": "取消",
        }
        reservations = ", ".join(f"#{n}" for n in plan["active_reservations"]) or "なし"
        limit = plan["policy"]["max_parallel_children"]
        subject = "担当Issue" if self.parent in children else "子"
        lines = [
            f"{subject}の起動予約: {reservations}。上限: {limit if limit is not None else '全対象'}。"
        ]
        for task in plan["tasks"]:
            detail = " / ".join(
                r["message"].replace("\n", " ") for r in task["reasons"]
            )
            if not detail:
                detail = "起動可能"
                if task["stacked_on"]:
                    detail += (
                        "（stacked branch: "
                        + ", ".join(f"PR #{p['pr']}" for p in task["stacked_on"])
                        + "）"
                    )
            lines.append(f"- #{task['child']}: {labels[task['state']]} — {detail}")
        if self.parent in children:
            lines.insert(
                0,
                f"未分割。自身 #{self.parent} を作業対象として進める。全体受入は別途照合する。",
            )
        summary = "\n".join(lines) if states else "未分割（子issue未作成）"
        from .notifications import progress_lines

        history = self.gh.record_history(self.parent, self.login)
        summary = "\n".join(progress_lines(self, history)) + "\n\n" + summary
        start, end = "<!-- parent-progress:v1 -->", "<!-- /parent-progress -->"
        current = raw_section(body, "進捗概要")
        block = start + "\n" + summary + "\n" + end
        if start in current or end in current:
            if (
                current.count(start) != 1
                or current.count(end) != 1
                or current.index(start) > current.index(end)
            ):
                raise ValueError("invalid managed progress block; reconcile explicitly")
            current = (
                current[: current.index(start)]
                + block
                + current[current.index(end) + len(end) :]
            )
        else:
            current = block + (
                "\n\n既存の記述（自動更新の対象外）:\n" + current.strip()
                if current.strip()
                else ""
            )
        self.update_body(
            self.parent, replace_section(body, "進捗概要", current), parent.body
        )
        return states

    def child_creation_context(self) -> tuple[ParentRef, dict[int, Issue]]:
        parent, children = self.family()
        if parent.state != "open":
            raise ValueError("parent issue is not open for creating new children")
        previous_self = self.row["tasks"].get(str(self.parent))
        if self.parent in self.reviewed_targets() or (
            previous_self is not None
            and not work_targets.stopped_self_work(previous_self)
        ):
            raise work_targets.WorkTargetsChanged(
                "cannot split an issue with existing self-work; stop the worker and "
                "explicitly reconcile its execution/results and PR ownership first"
            )
        if (
            parent.parent is None
            and not children
            and any(
                self.parent in closing_issues(p.get("body") or "", self.gh.repo)
                for p in self.gh.pulls({self.parent})
            )
        ):
            raise work_targets.WorkTargetsChanged(
                "cannot split an issue with an existing self-work PR; reconcile it first"
            )
        if STANDALONE_LABEL in parent.labels:
            raise ValueError(
                f"migrate the parent using issues and remove {STANDALONE_LABEL} before splitting"
            )
        if PARENT_LABEL not in parent.labels or validate_body(
            parent.body, is_parent=True, is_child=parent.parent is not None
        ):
            raise ValueError("migrate the parent using issues before splitting")
        identifier = parse_title(parent.title).identifier
        if identifier is None:
            raise ValueError("parent title requires an identifier before splitting")
        return ParentRef(identifier, self.parent), children

    def create_child(self, value: dict[str, Any]) -> dict[str, Any]:
        self.agreed()  # Must precede render, search and every possible write.
        auth = execution.authorization(self)
        if (
            set(value) - {"key", "spec", "dependencies"}
            or not {"key", "spec"} <= value.keys()
        ):
            raise ValueError(
                "child manifest requires key/spec, optional dependencies only"
            )
        key = nonempty(value["key"], "task key")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", key):
            raise ValueError("invalid task key")
        spec = object_value(value["spec"])
        parent_ref, children = self.child_creation_context()
        if spec.get("role") != "child" or spec.get("parent") != {
            "identifier": parent_ref.identifier,
            "number": parent_ref.number,
        }:
            raise ValueError("child spec must name this parent and its identifier")
        try:
            draft = object_value(render_spec(spec))
        except ValueError as exc:
            raise Refusal(
                "child_spec_invalid", str(exc),
                "雛形にある spec の項目を使い、該当箇所を修正する。",
            ) from exc
        deps = value.get("dependencies", dependencies(draft["body"]))
        if (
            not isinstance(deps, list)
            or any(type(dep) is not int or dep <= 0 for dep in deps)
            or len(deps) != len(set(deps))
        ):
            raise Refusal(
                "child_dependency_invalid",
                "dependencies must be unique issue numbers",
                "dependencies に既存の直属子の番号を整数で並べる。先行子がなければ空配列を使う。",
                eligible=sorted(children),
            )
        if invalid := sorted(set(deps) - children.keys()):
            raise Refusal(
                "child_dependency_invalid",
                "new child dependency is not an existing child",
                "dependencies には eligible の番号だけを指定する。他のIssueへの参照は具体的な変更内容に書く。",
                invalid=invalid, eligible=sorted(children),
            )
        if "dependencies" in value:
            draft["body"] = replace_section(
                draft["body"],
                "依存関係",
                "\n".join(f"- #{n}" for n in deps) or "なし。",
            )
        sha = digest(value)
        task_marker = (
            f"<!-- parent-task:v1 parent={self.parent} key={key} spec={sha} -->"
        )
        body = draft["body"].rstrip() + "\n\n" + task_marker + "\n"
        self.public({**draft, "body": body})
        found = []
        existing = self.gh.issue_rows()
        endpoint = f"repos/{self.gh.repo}/issues"
        created = command_attempt.created_issue(endpoint, task_marker)
        if created is not None and not any(issue["number"] == created for issue in existing):
            confirmed = self.gh.issue(created)
            if task_marker not in (confirmed.get("body") or "").splitlines():
                raise ValueError("created child no longer matches its saved task marker")
            existing.append(confirmed)
        source = parse_proposal_source(body)
        if source is not None:
            proposals.require_source(self, source)
            proposal_index = index_proposals(
                [(number(raw["number"]), raw.get("body") or "") for raw in existing]
            )
            previous_number = proposal_index.get(
                (source.report_number, source.proposal_id)
            )
            if previous_number is not None:
                previous_body = next(
                    raw["body"] for raw in existing if raw["number"] == previous_number
                )
                if parse_proposal_source(previous_body) != source:
                    raise ValueError(
                        f"proposal already exists as #{previous_number} with a different option"
                    )
                markers = list(TASK_MARKER.finditer(previous_body))
                if len(markers) > 1 or any(
                    int(m[1]) == self.parent and m[2] == key and m[3] != sha
                    for m in markers
                ):
                    raise ValueError(
                        "existing task key has a different spec or duplicate metadata"
                    )
                previous_parent = self.gh.get(
                    f"repos/{self.gh.repo}/issues/{previous_number}/parent",
                    missing_parent=True,
                )
                # A renamed/reparented existing proposal remains the same work.
                # Do not silently move it or recreate it under another task key.
                if previous_parent is not None:
                    actual_parent = self.gh.identity(previous_parent)
                    reused: dict[str, Any] = {
                        "child": previous_number,
                        "reused": True,
                        "actual_parent": actual_parent,
                    }
                    try:
                        reused["progress"] = self.sync_progress()
                    except work_targets.WorkTargetsChanged as exc:
                        if actual_parent == self.parent:
                            raise
                        # This is an identity lookup for already reparented
                        # work, not admission to execute in the old parent.
                        reused.update(progress={}, target_conflict=str(exc))
                    return reused
                if not any(
                    int(m[1]) == self.parent and m[2] == key
                    for m in TASK_MARKER.finditer(previous_body)
                ):
                    raise ValueError(
                        f"proposal already exists as #{previous_number}; reconcile/migrate the orphan before retry"
                    )
        for raw in existing:
            matches = list(TASK_MARKER.finditer(raw.get("body") or ""))
            for match in matches:
                if int(match[1]) == self.parent and match[2] == key:
                    if match[3] != sha or len(matches) != 1:
                        raise ValueError(
                            "existing task key has a different spec or duplicate metadata"
                        )
                    found.append(raw)
        if len(found) > 1:
            raise ValueError("duplicate existing task key")
        if found:
            child = self.gh.issue(number(found[0]["number"]))
            if child["title"] != child_title(
                parent_ref, str(spec["summary"])
            ):
                raise ValueError("existing child title no longer matches its spec")
        else:
            if execution.authorization(self) != auth:
                raise ValueError("execution basis changed before child creation")
            if source is not None:
                proposals.require_source(self, source)
            child = self.gh.write(
                "POST",
                endpoint,
                {"title": draft["title"], "body": body, "labels": draft["labels"]},
            )
        n = number(child["number"])
        base = f"repos/{self.gh.repo}/issues/{n}"
        current_parent = self.gh.get(base + "/parent", missing_parent=True)
        if (
            current_parent is not None
            and self.gh.identity(current_parent) != self.parent
        ):
            raise ValueError("existing child belongs to another parent")
        current_labels = {label["name"] for label in child["labels"]}
        labels = (current_labels | set(draft["labels"])) - {STANDALONE_LABEL}
        if labels != current_labels:
            self.gh.write("PATCH", base, {"labels": sorted(labels)})
        if current_parent is None:
            self.gh.write(
                "POST",
                self.endpoint + "/sub_issues",
                {"sub_issue_id": number(child["id"])},
            )
            # The relation write invalidates the parent. Also discard the
            # child's cached "no parent" when no label PATCH was needed.
            self.gh.invalidate(base)
        task = self.row["tasks"].setdefault(str(n), {})
        task["dependencies"] = deps
        task["title"] = parse_title(child["title"]).summary
        task.setdefault("creation_authorization", auth)
        self.store.save()
        plan = self.launch_plan()
        states = self.sync_progress(plan=plan)
        if source is not None:
            proposals.require_source(self, source)
        return {
            "child": n,
            "reused": bool(found),
            "progress": states,
            "launchable": n in plan["launchable_children"],
        }

    def launch_inputs(self) -> LaunchInputs:
        family = self.gh.family(self.parent)
        return LaunchInputs(family, self.history(), self.gh.pulls(set(family)))

    def launch_plan(
        self,
        overrides: dict[int, list[int]] | None = None,
        restart_child: int | None = None,
        *,
        inputs: LaunchInputs | None = None,
    ) -> dict[str, Any]:
        # Family validation and PR discovery use one observation. In a fresh
        # admission check, re-traversing the same family here used to bypass the
        # GET cache a second time without establishing a new freshness boundary.
        inputs = self.launch_inputs() if inputs is None else inputs
        parent, items = self.work_items(inputs.family)
        children, external_deps = work_targets.dependency_graph(parent, items)
        standalone_deps: list[int] | None = None
        blockers = []
        if self.parent in items:
            standalone_deps = external_deps
            if (
                overrides
                and list(overrides.get(self.parent, standalone_deps)) != standalone_deps
            ):
                raise ValueError(
                    "revise standalone dependencies and its execution basis before delegating"
                )
            for dep in standalone_deps:
                raw = self.gh.issue(dep)
                if raw["state"] != "closed" or raw.get("state_reason") != "completed":
                    blockers.append(
                        reason(
                            "dependency_not_completed",
                            f"先行依存 #{dep} のclosed/completedを確認する。",
                        )
                    )
            overrides = None
        if self.row.get("status") != "active":
            blockers.append(reason("parent_assignment", "親の担当がactiveでない。"))
        elif retry := self._missing_assignment_record(inputs.history):
            blockers.append(reason("assignment_record_missing", retry))
        if parent.state != "open" and restart_child is None:
            blockers.append(reason("parent_closed", "親issueがopenでない。"))
        if phase(inputs.history) not in {"agreed", "autonomous"}:
            blockers.append(
                reason("execution_basis_required", "親の有効な実行根拠を記録する。")
            )
        pulls = inputs.pulls
        work_targets.require_separate_self_prs(parent, pulls, self.gh.repo)
        plan = plan_launches(
            children,
            self.row.get("tasks", {}),
            pulls,
            self.gh.repo,
            launch_policy(self.row.get("launch_policy", DEFAULT_LAUNCH_POLICY)),
            blockers,
            overrides,
            restart_child,
        )
        if standalone_deps is not None:
            plan["tasks"][0]["dependencies"] = standalone_deps
        return plan

    def configure_delegation(self, limit: int | None, evidence: str) -> dict[str, Any]:
        row = self.owner()
        policy = launch_policy(
            {
                "schema_version": 1,
                "max_parallel_children": limit,
                "reason": nonempty(evidence, "child launch limit reason"),
            }
        )
        self.public(policy)
        row["launch_policy"] = policy
        self.store.save()
        self.sync_progress()
        return {"launch_plan": self.launch_plan()}

    def record_worker_ended(
        self, child: int, delegation_id: str, evidence: str
    ) -> dict[str, Any]:
        row = self.owner()
        task = worker_slots.record(row, child, self.worker)
        if (
            not task.get("delegated")
            or task.get("delegation_id", "legacy") != delegation_id
        ):
            raise ValueError("worker-end evidence must match the current delegation_id")
        task["worker_ended"] = {
            "delegation_id": delegation_id,
            "evidence": nonempty(evidence, "worker-end evidence"),
        }
        self.store.save()
        self.sync_progress()
        return {"child": child, "launch_plan": self.launch_plan()}

    def reconcile(self, *, inputs: LaunchInputs | None = None) -> dict[str, Any]:
        self.owner()
        inputs = self.launch_inputs() if inputs is None else inputs
        _, children = self.work_items(inputs.family)
        initial_plan = self.launch_plan(inputs=inputs)
        states = {t["child"]: t["state"] for t in initial_plan["tasks"]}
        prs = inputs.pulls
        run_paths = self.run_paths()
        from .policy import closing_issues

        result = []
        for n, child in sorted(children.items()):
            task = {
                **self.row["tasks"].get(str(n), {}),
                "dependencies": next(
                    t["dependencies"] for t in initial_plan["tasks"] if t["child"] == n
                ),
            }
            matching = [
                p for p in prs if n in closing_issues(p.get("body") or "", self.gh.repo)
            ]
            if task.get("branch") and any(
                p["head"]["ref"] != task["branch"]
                for p in matching
                if p["state"] == "open"
            ):
                raise ValueError(
                    f"#{n}: PR branch differs from recorded worktree branch"
                )
            result.append(
                {
                    "child": n,
                    "state": states[n],
                    "assignment": visible_task(task, run_paths),
                    "prs": [
                        {
                            "number": p["number"],
                            "state": p["state"],
                            "merged": p.get("merged_at") is not None,
                            "branch": p["head"]["ref"],
                        }
                        for p in matching
                    ],
                    "verification": parse_sections(child.body).get(
                        "成果物・関連PR", "未記録"
                    ),
                    "worker_phase": worker_preflight.observe(
                        self.for_worker(worker_slots.PRIMARY), n
                    ),
                    "artifacts_accepted": bool(
                        task.get("verification", {}).get("evidence")
                    ),
                    "artifact_status": "成果の検証記録を照合する",
                    "commits_since_planning": self._planning_commits(task),
                }
            )
        plan = self.launch_plan(inputs=inputs)
        for task, planned in zip(result, plan["tasks"], strict=True):
            if task["child"] != planned["child"]:
                raise ValueError("child set changed during reconciliation")
            task.update({k: planned[k] for k in ("action", "reasons", "stacked_on")})
        return {
            "parent": self.parent,
            "phase": PHASES[phase(inputs.history)],
            "tasks": result,
            "launch_plan": plan,
            "review": self.review_status(inputs.history),
        }

    def _planning_commits(self, task: dict[str, Any]) -> bool | None:
        value = task.get("preflight", {})
        turns = value.get("turns", [])
        if not turns or not task.get("worktree"):
            return None
        from .snapshot import git

        start = turns[-1].get("head_at_start")
        with self.gh.io_scope():
            return (
                git("rev-parse", "HEAD", cwd=Path(task["worktree"])).decode().strip()
                != start
                if start
                else None
            )

    def delegate(
        self,
        child: int,
        agent: str,
        branch: str,
        worktree: Path,
        deps: list[int] | None,
        restart: str | None,
        *,
        continue_existing: bool = False,
        base_ref: str | None = None,
        handoff_from_astra: str | None = None,
        deferred: list[Callable[[], None]] | None = None,
    ) -> dict[str, Any]:
        self.agreed()
        auth = execution.authorization(self)
        inputs = self.launch_inputs()
        parent, children = self.work_items(inputs.family)
        if child not in children:
            raise ValueError("delegate requires a direct child or the standalone issue")
        from .improvements import require as require_improvement

        require_improvement(self, child)
        from .adopted_tasks import check_task_adoptions

        check_task_adoptions(self.gh, parent.body)
        check_task_adoptions(self.gh, children[child].body)
        source = parse_proposal_source(children[child].body)
        if source is not None:
            proposals.require_source(self, source)
        if deps is not None:
            if len(deps) != len(set(deps)):
                raise ValueError("dependencies must be unique")
            for dep in deps:
                number(dep)
        override = {child: deps} if deps is not None else None
        initial_plan = self.launch_plan(override, inputs=inputs)
        states = {t["child"]: t["state"] for t in initial_plan["tasks"]}
        if states[child] != "continue" and not (
            continue_existing and states[child] == "completed"
        ):
            raise ValueError(f"#{child} cannot be delegated: {states[child]}")
        if (
            continue_existing or handoff_from_astra is not None
        ) and self.worker == worker_slots.PRIMARY:
            from .worker_prs import require_current_pr

            require_current_pr(self.gh.repo, child, branch, inputs.pulls)
        reconciled = next(
            t for t in self.reconcile(inputs=inputs)["tasks"] if t["child"] == child
        )
        helper = self.worker != worker_slots.PRIMARY
        previous = self.worker_task(child)
        if helper and not self.row["tasks"].get(str(child), {}).get("delegated"):
            raise ValueError("reserve the primary integration worker before a helper")
        predecessor = None
        if handoff_from_astra is not None:
            from lib.agent_settings import RETIRED_ASTRA_MODELS
            from lib.ops_review.progression_workers import source as creator_source

            from .review_handoff import runner_ended

            if (
                helper
                or not previous.get("delegated")
                or previous["delegation_id"] != handoff_from_astra
            ):
                raise ValueError(
                    "handoff requires the current primary Astra delegation ID"
                )
            runner_ended(self, child)
            predecessor = creator_source(self, child, allow_failed=True)
            previous_model = predecessor["contract"]["settings"]["selected"]["model"]
            if previous_model not in RETIRED_ASTRA_MODELS:
                raise ValueError("only a retired Astra worker can hand off")
            continue_existing = True
            restart = nonempty(restart, "retired Astra handoff evidence")
            if any(pr["branch"] != branch for pr in reconciled["prs"]):
                raise ValueError("handoff requires the same closing PR branch")
        if helper and deps is not None:
            raise ValueError("a helper inherits the issue dependencies")
        if reconciled["prs"] and not continue_existing and not helper:
            raise ValueError(
                "existing PR: reconcile instead of starting another worker"
            )
        if continue_existing and (
            not restart
            or not previous.get("delegated")
            or previous.get("worker_ended", {}).get("delegation_id")
            != previous.get("delegation_id")
            or previous.get("branch") != branch
            or previous.get("worktree") != str(worktree.resolve())
            or previous.get("agent") != agent
        ):
            raise ValueError(
                "continuation requires the ended worker, same worktree and restart evidence"
            )
        if previous.get("delegated") and not restart:
            raise ValueError(
                "already delegated; reconcile the existing worker/worktree before an explicit restart"
            )
        if restart:
            nonempty(restart, "restart evidence")
            previous_id = previous.get("delegation_id", "legacy")
            launched = any(
                r["delegation_id"] == previous_id
                for r in previous.get("worker_runs", [])
            ) or any(
                job.get("delegation_id") == previous_id
                for job in (self.row.get("dispatch") or {}).get("jobs", {}).values()
            )
            if launched and (
                previous.get("worker_ended", {}).get("delegation_id")
                != previous.get("delegation_id", "legacy")
            ):
                raise ValueError(
                    "confirm termination of the previous worker before restarting"
                )
        planned = next(
            t
            for t in self.launch_plan(
                override, child if restart else None, inputs=inputs
            )["tasks"]
            if t["child"] == child
        )
        if continue_existing or helper:
            plan = self.launch_plan(override, child, inputs=inputs)
            limit = plan["policy"]["max_parallel_children"]
            if limit is not None and len(plan["active_reservations"]) >= limit:
                raise ValueError("implementation reservation limit reached")
        reasons = [
            r
            for r in planned["reasons"]
            if not (
                (helper and r["code"] in {"existing_pr", "already_delegated"})
                or continue_existing
                and r["code"] in {"existing_pr", "completed", "parent_closed"}
            )
        ]
        if reasons:
            raise ValueError(
                f"#{child} cannot be delegated: "
                + "; ".join(r["message"] for r in reasons)
            )
        if agent != "codex" or not branch.startswith("codex/"):
            raise ValueError("agent/branch prefix mismatch")
        from .snapshot import git, validate_worktree

        primary = self.row["tasks"].get(str(child), {})
        with self.gh.io_scope():
            if base_ref is not None:
                from .snapshot import prepare_worker_tree

                prepare_worker_tree(worktree, branch, base_ref, self.store.directory)
            validate_worktree(worktree, branch)
            base_commit = git("rev-parse", "HEAD", cwd=worktree).decode().strip()
            if helper:
                # An old primary reservation has a branch but no pinned base.
                base_commit = (
                    primary.get("base_commit")
                    or git("merge-base", primary["branch"], "HEAD", cwd=worktree)
                    .decode()
                    .strip()
                )
                git("merge-base", "--is-ancestor", base_commit, "HEAD", cwd=worktree)
            for base in planned["stacked_on"]:
                git(
                    "merge-base",
                    "--is-ancestor",
                    base["head_sha"],
                    "HEAD",
                    cwd=worktree,
                )
        task = {
            **previous,
            "title": task_title(children[child]),
            "agent": agent,
            "branch": branch,
            "worktree": str(worktree.resolve()),
            "base_commit": previous.get("base_commit", base_commit),
            "delegated": True,
            "delegation_id": uuid.uuid4().hex,
            "worker_runs": previous.get("worker_runs", []),
            "stacked_on": planned["stacked_on"],
            "dependencies": deps if deps is not None else planned["dependencies"],
            "stopped": False,
            "authorization": auth,
            "requirements_sha256": digest(
                execution.requirement_body(
                    replace_section(
                        children[child].body,
                        "依存関係",
                        "\n".join(f"- #{n}" for n in deps) or "なし。",
                    )
                    if deps is not None
                    else children[child].body
                )
            ),
        }
        if continue_existing and predecessor is None:
            previous_phase = copy.deepcopy(worker_preflight.state(previous))
            previous_phase["continuations"].append(
                {"from": previous_phase["delegation_id"], "to": task["delegation_id"]}
            )
            previous_phase["delegation_id"] = task["delegation_id"]
            task["preflight"] = previous_phase
        else:
            task["preflight"] = worker_preflight.new(task["delegation_id"])
        if predecessor is not None:
            task["astra_handoff"] = {
                "from": previous["delegation_id"],
                "to": task["delegation_id"],
                "source": predecessor,
                "preflight": previous.get("preflight"),
                "prs": [pr["number"] for pr in reconciled["prs"]],
                "evidence": restart,
            }
        if restart:
            task["restart_evidence"] = restart
        task.pop("worker_ended", None)
        # A new delegation makes its own selection. Historical runs retain theirs.
        task.pop("model", None)
        task.pop("model_reason", None)
        # The final admission check must observe edits made during local validation.
        with self.gh.fresh_reads():
            # Local git validation separates two independent observations. Read
            # each input again here, then pass that same response to consumers
            # within this check instead of issuing duplicate fresh GETs.
            fresh_inputs = self.launch_inputs()
            fresh_parent, fresh_children = self.work_items(fresh_inputs.family)
            if source is not None:
                proposals.require_source(self, source)
            check_task_adoptions(self.gh, fresh_parent.body)
            if child not in fresh_children:
                raise ValueError("child launch inputs changed before delegation")
            check_task_adoptions(self.gh, fresh_children[child].body)
            if (
                execution.authorization(
                    self, history=fresh_inputs.history, parent=fresh_parent
                )
                != auth
            ):
                raise ValueError("execution basis changed before delegation")
            fresh = next(
                (
                    t
                    for t in self.launch_plan(
                        override, child if restart else None, inputs=fresh_inputs
                    )["tasks"]
                    if t["child"] == child
                ),
                None,
            )
        if fresh != planned:
            raise ValueError(
                "child launch inputs changed before delegation; reconcile before retry"
            )
        self.require_unclaimed_worker_location(child, branch, worktree)
        # Claim durably before returning permission to launch; crash never causes automatic relaunch.
        if helper:
            self.row["tasks"][str(child)].setdefault("helpers", {})[self.worker] = task
        else:
            self.row["tasks"][str(child)] = task
        if deferred is None:
            self.store.save()
        if helper:
            return {
                "action": "launch",
                "parent": self.parent,
                "child": child,
                "worker": self.worker,
                "assignment": visible_task(task, self.run_paths()),
            }
        content = raw_section(children[child].body, "成果物・関連PR")
        assignment = f"担当: {agent}\n\nbranch: `{branch}`\n\nPR・検証結果: 未作成。既存の委任記録を照合して再開する。"
        body = children[child].body
        if deps is not None:
            body = replace_section(
                body, "依存関係", "\n".join(f"- #{n}" for n in deps) or "なし。"
            )
        body = replace_section(
            body,
            "成果物・関連PR",
            (content + "\n\n" + assignment).strip(),
        )

        def announce() -> None:
            self.update_body(child, body, children[child].body)
            self.sync_progress()

        if deferred is not None:
            deferred.append(announce)
            return {"action": "launch", "child": child}
        announce()
        return {
            "action": "launch",
            "child": child,
            "assignment": visible_task(task, self.run_paths()),
            "parent": parent.number,
            "launch_plan": self.launch_plan(),
        }

    def stop_or_resume(
        self, child: int, detail: dict[str, Any], resume: bool
    ) -> dict[str, Any]:
        self.owner()
        conflict = None
        try:
            _, children = self.work_items()
        except work_targets.WorkTargetsChanged as exc:
            # A concurrent split must not prevent stopping the already saved
            # self-worker. This grants no permission to resume or launch work.
            if resume or child != self.parent or str(child) not in self.row["tasks"]:
                raise
            parent, _ = self.family()
            children = {self.parent: parent}
            conflict = str(exc)
        existing = self.row["tasks"].get(str(child), {})
        if child not in children or not (
            task_status(children[child]) == "open"
            or (
                task_status(children[child]) == "completed"
                and existing.get("delegated")
            )
        ):
            raise ValueError(
                "stop/resume requires an open target or a completed target with an existing worker"
            )
        required = set(work_status.DETAIL_FIELDS)
        if set(detail) != required:
            raise ValueError(f"stop/resume requires exactly {sorted(required)}")
        detail = {
            key: "\n".join(nonempty(value, key).splitlines())
            for key, value in detail.items()
        }
        task = self.row["tasks"].setdefault(str(child), {})
        detail_sha = work_status.detail_sha256(detail)
        operation = {"resume": resume, "detail_sha256": detail_sha}
        if (
            resume
            and not child_stopped(children[child].body, task.get("stopped", False))
            and task.get("last_operation") != operation
        ):
            raise ValueError("child is not stopped")
        state = "resumed" if resume else "stopped"
        action = work_status.ACTIONS[state]
        current = raw_section(children[child].body, WORK_STATUS_HEADING)
        latest = work_status.last_record(current)
        already_recorded = (
            latest is not None
            and latest.end == len(current.splitlines())
            and latest.state == state
            and latest.detail == detail
        )
        operation_number = len(
            re.findall(r"(?m)^<!-- parent-task-status:v1 ", current)
        ) + (0 if already_recorded else 1)
        self.update_body(
            child,
            replace_section(
                children[child].body,
                WORK_STATUS_HEADING,
                current
                if already_recorded
                else "\n\n".join(
                    filter(None, (current, work_status.render(detail, state)))
                ),
            ),
            children[child].body,
        )
        # Save after the detailed record, before parent notification: retries can repair progress.
        task["stopped"] = not resume
        task["last_status"] = detail
        task["last_operation"] = operation
        self.store.save()
        states = self.sync_progress() if conflict is None else {}
        held = (
            ", ".join(f"#{n}" for n, state in states.items() if state == "held")
            or "なし"
        )
        continuing = (
            ", ".join(f"#{n}" for n, state in states.items() if state == "continue")
            or "なし"
        )
        self.post(
            {
                "event": "child_resumed" if resume else "child_stopped",
                "child": child,
                "detail_sha256": detail_sha,
                "operation": operation_number,
            },
            f"{action}: #{child} — {detail['reason']}\n\n全体への影響: 依存保留 {held}。継続 {continuing}。\n\n次の対応: {detail['next_action']}。詳細・再開条件は #{child}。",
        )
        return {
            "child": child,
            "progress": states,
            **({"target_conflict": conflict} if conflict else {}),
        }

    def improvement(
        self, child: int | None, value: dict[str, Any], key: str | None = None
    ) -> dict[str, Any]:
        from .improvements import record

        return record(self, child, value, key)

    def record_result(
        self, child: int, evidence: str, *, pr: int | None = None
    ) -> dict[str, Any]:
        return self.record_results([child], evidence, only_pr=pr)[0]

    def result_prs(
        self, parent: Issue, selected: list[int]
    ) -> dict[int, list[dict[str, Any]]]:
        """Read and validate the PR inputs shared by result recording and preflight."""
        pulls = self.gh.pulls()
        work_targets.require_separate_self_prs(parent, pulls, self.gh.repo)
        tasks = self.row.get("tasks", {})
        by_issue = {}
        errors = []
        for child in selected:
            prs = [
                pr
                for pr in pulls
                if child in closing_issues(pr.get("body") or "", self.gh.repo)
            ]
            if not prs:
                errors.append(
                    "no related PR; record a PR closing this child first, or, "
                    "for an outcome without a PR, name the checked comment "
                    "with verify-result --record-url"
                )
            branch = tasks.get(str(child), {}).get("branch")
            if branch and any(
                p["head"]["ref"] != branch for p in prs if p["state"] == "open"
            ):
                errors.append("result PR branch differs from delegated branch")
            by_issue[child] = prs
        if errors:
            raise ValueError("\n".join(dict.fromkeys(errors)))
        return by_issue

    def record_results(
        self,
        selected: list[int],
        evidence: str | dict[int, str],
        *,
        reviewed_heads: dict[int, str] | None = None,
        only_pr: int | None = None,
    ) -> list[dict[str, Any]]:
        """Accept a group with one family/PR observation and one progress update."""
        self.owner()
        parent, children = self.work_items()
        if not selected or not set(selected) <= set(children):
            raise ValueError("result requires a direct child or the standalone issue")
        by_issue = self.result_prs(parent, selected)
        accepted_turns = {
            child: worker_preflight.require_implementation(self, child)
            for child in selected
        }
        # During checking this remains a factual record, without implementation
        # authorization. In an execution phase, stale inputs are an explicit error.
        auth = (
            execution.authorization(self)
            if phase(self.history()) in {"agreed", "autonomous"}
            else None
        )
        with self.gh.fresh_reads():
            if set(self.work_items()[1]) != set(children):
                raise work_targets.WorkTargetsChanged(
                    "work targets changed before result registration"
                )
        results = []
        observed = isinstance(evidence, dict)
        for child in selected:
            proof = nonempty(
                evidence[child] if isinstance(evidence, dict) else evidence,
                "verification evidence",
            )
            prs = [
                p
                for p in by_issue[child]
                if (reviewed_heads is None or p["number"] in reviewed_heads)
                and (only_pr is None or p["number"] == only_pr)
            ]
            if not prs:
                raise ValueError(f"#{child}: result no longer matches any selected PR")
            body = children[child].body
            if not observed:
                refs = ", ".join(
                    f"#{p['number']} ({p['state']})"
                    for p in sorted(prs, key=lambda p: p["number"])
                )
                quoted = "\n".join("> " + line for line in proof.splitlines())
                text = f"成果PR: {refs}\n\n検証結果:\n{quoted}"
                current = raw_section(body, "成果物・関連PR")
                if not current.endswith(text):
                    self.update_body(
                        child,
                        replace_section(
                            body, "成果物・関連PR", (current + "\n\n" + text).strip()
                        ),
                        body,
                    )
            self.row["tasks"].setdefault(str(child), {})["verification"] = {
                "prs": [p["number"] for p in prs],
                "evidence": proof,
                "authorization": auth,
                "requirements_sha256": digest(execution.requirement_body(body)),
            }
            recorded = self.row["tasks"][str(child)]
            if recorded.get("delegated") and "preflight" in recorded:
                recorded["preflight"]["accepted_turn_id"] = accepted_turns[child]
            self.store.save()
            from decision_logs.parent_sources import verification

            verification(
                self,
                child,
                heads={p["number"]: reviewed_heads[p["number"]] for p in prs}
                if reviewed_heads is not None
                else (
                    {p["number"]: p["head"]["sha"] for p in prs}
                    if only_pr is not None
                    else None
                ),
            )
            results.append({"child": child, "prs": [p["number"] for p in prs]})
        progress = {} if observed else self.sync_progress()
        return [{**result, "progress": progress} for result in results]
