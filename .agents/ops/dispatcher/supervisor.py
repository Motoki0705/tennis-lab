"""Durable reservations and runtime events in the existing parent registry."""

from __future__ import annotations

import copy
import hashlib
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

from lib.agent_settings import check_saved_implementation_model, implementation_model
from lib.d_capacity import REFUSED, CapacityError, require_capacity
from lib.state_files import StateFileError, read_state_text
from parent import session_records, worker_preflight, worker_prs, worker_slots
from parent.adopted_tasks import check_task_adoptions
from parent.execution import (
    authorization,
    validate_authorization,
    validate_candidate,
)
from parent.github import GitHub
from parent.policy import ACTIVE, digest, nonempty, number, object_value
from parent.session import ParentSession
from parent.state import (
    RegistryConflict,
    Store,
    confirm_owner_mode,
    session_identity,
    set_assignment_status,
    start_fresh_assignment,
)
from parent.worker_instruction import prepare_instruction
from worker_logs import service as worker_logs
from worker_logs import sources as log_sources
from worker_logs.ownership import publication_owner

from . import judgement, worker_followups
from .collect import (
    assert_material_fresh,
    collect,
    history_owner,
    material,
    source_references,
)
from .diagnostics import DispatcherError, report_failure
from .outcomes import read_result
from .records import read_json
from .runtime import Runtime, alive, capacity_refusal, gate, load, process_identity
from .schedule import Schedule, latest_slot, next_slot
from .state import DispatchStore, client_for, progression_reads, require_client

PHASES = {
    "reserved",
    "running",
    "waiting",
    "resume_pending",
    "failed",
    "stopped",
    "completed",
    "recovery_required",
}
JOB_PHASES = {"reserved", "starting", "ended", "recovery_required"}
REPAIR_REGISTRY_RETRIES = 3


def managed(row: dict[str, Any]) -> dict[str, Any] | None:
    if "dispatch" not in row:
        return None
    value = row["dispatch"]
    if (
        not isinstance(value, dict)
        or type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("phase") not in PHASES
        or not isinstance(value.get("jobs"), dict)
        or not isinstance(value.get("events"), list)
        or type(value.get("child_limit")) is not int
        or value["child_limit"] < 1
        or not isinstance(value.get("assignment_id"), str)
        or not value["assignment_id"]
        or not isinstance(value.get("session"), str)
    ):
        raise ValueError(
            "malformed dispatcher assignment or owner changed; reconcile explicitly"
        )
    validate_authorization(value.get("authorization"))
    if value.get("active_job") not in value["jobs"]:
        raise ValueError("active parent runtime is missing")
    for key, job in value["jobs"].items():
        if (
            not isinstance(job, dict)
            or job.get("id") != key
            or job.get("phase") not in JOB_PHASES
            or job.get("role") not in {"parent", "implementation"}
            or not all(
                isinstance(job.get(k), str) and job[k]
                for k in ("directory", "cwd", "runner", "task_id")
            )
        ):
            raise ValueError("invalid managed runtime record")
    return value


def parent_task_id(key: str, generation: int) -> str:
    return f"development:{key}:generation:{generation}"


def parent_runtime_directory(
    key: str,
    row: dict[str, Any],
    job: dict[str, Any],
    env: Mapping[str, str] | None,
    dispatcher_directory: Path | None,
) -> Path:
    dispatch = managed(row)
    if dispatch is None:
        raise ValueError("no saved dispatcher parent reservation")
    reservation = f"dispatcher-reservation:{dispatch['assignment_id']}"
    unaccepted = row["session"].startswith("dispatcher-reservation:")
    generation = number(job["authorization"]["generation"])
    # A job resuming the accepted root keeps its original authorization.
    # verify_parent_runner still binds its runtime to the current root.
    continuing = (
        not unaccepted
        and job.get("resume_from") is not None
        and job["authorization"] == dispatch["authorization"]
    )
    root = Path(
        nonempty(job.get("dispatcher_state_dir"), "saved dispatcher state directory")
    )
    directory = root / "workers" / dispatch["assignment_id"] / job["id"] / "runtime"
    if (
        not root.is_absolute()
        or (
            dispatcher_directory is not None and dispatcher_directory.absolute() != root
        )
        or row["status"] not in ACTIVE
        or dispatch["session"] != row["session"]
        or dispatch.get("controller_mode") == "handoff"
        or dispatch["active_job"] != job["id"]
        or job["role"] != "parent"
        or job["child"] is not None
        or job["assignment_id"] != dispatch["assignment_id"]
        or (generation != row["generation"] and not continuing)
        or job["task_id"] != parent_task_id(key, generation)
        or Path(job["directory"]) / "runtime" != directory
        or (
            env is not None
            and (
                row["status"] != "active"
                or env.get("AGENT_RUNTIME_RUN_DIR") != str(directory)
                or env.get("AGENT_RUNTIME_TASK_ID") != job["task_id"]
            )
        )
        or (unaccepted and row["session"] != reservation)
    ):
        raise ValueError(
            "dispatcher parent runtime does not match its saved reservation"
        )
    return directory


def verify_parent_runner(
    row: dict[str, Any],
    job: dict[str, Any],
    record: dict[str, Any],
    *,
    identity: str | None = None,
) -> str:
    Supervisor._check_contract(job, record)
    run = nonempty(record.get("run_id"), "saved runner run ID")
    if (
        type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
        or record.get("result") not in {"running", "completed", "failed"}
        or (
            identity is not None
            and (job["phase"] != "starting" or record.get("result") != "running")
        )
        or job.get("runtime_run_id") not in (None, run)
        or job.get("observation", {}).get("run_id") not in (None, run)
    ):
        raise ValueError(
            "dispatcher parent runner record does not match the running job"
        )
    actual = object_value(record.get("runtime")).get("session_id")
    if (
        not isinstance(actual, str)
        or not actual
        or any(ord(character) < 33 for character in actual)
        or (identity is not None and identity != f"claude:{actual}")
        or (
            not row["session"].startswith("dispatcher-reservation:")
            and row["session"] != f"claude:{actual}"
        )
    ):
        raise ValueError("dispatcher parent identity must match the runner root")
    return f"claude:{actual}"


def _parent_runner_record(directory: Path) -> dict[str, Any]:
    return object_value(read_json(read_state_text(directory / "result.json")))


def require_one_autonomous_assignment(store: Store, key: str, identity: str) -> None:
    if any(
        other != key and owner["session"] == identity and owner["status"] in ACTIVE
        for other, owner in store.ownership_index().items()
    ):
        raise ValueError("runtime already owns another parent")


def resolve_parent_runtime(
    store: Store,
    identity: str,
    env: Mapping[str, str],
    dispatcher_directory: Path | None,
) -> str:
    """Return the parent bound to the actual root, including before bootstrap accept."""
    task_id, run_dir = (
        env.get("AGENT_RUNTIME_TASK_ID"),
        env.get("AGENT_RUNTIME_RUN_DIR"),
    )
    if not task_id or not run_dir:
        raise ValueError(
            "dispatcher parent runtime requires both runner environment references"
        )
    prefix = "development:"
    key, separator, _ = task_id.removeprefix(prefix).rpartition(":generation:")
    try:
        row = (
            store.parents.get(key) if task_id.startswith(prefix) and separator else None
        )
        dispatch = managed(row) if row is not None else None
        if row is None or dispatch is None:
            raise ValueError("no saved dispatcher parent reservation")
        job = dispatch["jobs"][dispatch["active_job"]]
        directory = parent_runtime_directory(key, row, job, env, dispatcher_directory)
        verify_parent_runner(
            row, job, _parent_runner_record(directory), identity=identity
        )
    except FileNotFoundError as exc:
        raise ValueError("dispatcher parent runner record is missing") from exc
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(
            "dispatcher parent reservation, runner record or root identity did not match"
        ) from exc
    require_one_autonomous_assignment(store, key, identity)
    return key


def reject_dispatcher_root_without_environment(store: Store, identity: str) -> None:
    """Check the saved parent jobs even when the caller has no runner references."""
    if not identity.startswith("claude:"):
        return  # Dispatcher parent jobs run Claude.
    for key, owner in store.ownership_index().items():
        if owner["status"] not in ACTIVE:
            continue
        unaccepted = owner["session"].startswith("dispatcher-reservation:")
        if not unaccepted and not owner["session"].startswith("claude:"):
            continue
        try:
            row = store.parents[key]
            dispatch = managed(row)
            if dispatch is None:
                if not unaccepted:
                    continue
                raise ValueError("dispatcher reservation has no parent job")
            if dispatch.get("controller_mode") == "handoff":
                continue
            job = dispatch["jobs"][dispatch["active_job"]]
            if not unaccepted and job["phase"] == "ended":
                continue
            directory = parent_runtime_directory(key, row, job, None, None)
            if job["phase"] in {"reserved", "ended"} and unstarted(job):
                continue
            record = _parent_runner_record(directory)
            if (
                job["phase"] == "ended"
                and record.get("agent_spawned") is False
                and record.get("cleanup_complete") is True
                and record.get("result") in {"completed", "failed"}
                and object_value(record.get("runtime")).get("session_id") is None
            ):
                continue
            reserved_root = verify_parent_runner(row, job, record)
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(
                "could not verify a dispatcher parent reservation; retry after it is reconciled"
            ) from exc
        if identity == reserved_root:
            raise ValueError(
                "dispatcher parent runtime is missing runner environment references"
            )


def children_pending(row: dict[str, Any]) -> list[int]:
    # Reuse the reservation/end-evidence contract from parent.launch. A stopped
    # or closed task still counts until the current delegation has ended.
    pending = set()
    for key, name, task in worker_slots.workers(row["tasks"]):
        if not task.get("delegated"):
            continue
        ended = task.get("worker_ended")
        if ended is None:
            pending.add((number(int(key)), name))
        elif (
            not isinstance(ended, dict)
            or set(ended) != {"delegation_id", "evidence"}
            or ended["delegation_id"] != task.get("delegation_id", "legacy")
        ):
            raise ValueError("stale or malformed child end evidence")
        else:
            nonempty(ended["evidence"], "worker-end evidence")
    dispatch = managed(row)
    if dispatch:
        # Keep old runtime records as well: replacing a delegation must never
        # erase a live worker from the capacity calculation.
        pending.update(
            (job["child"], job.get("worker_name", "primary"))
            for job in dispatch["jobs"].values()
            if job["role"] == "implementation" and job["phase"] != "ended"
        )
    return [n for n, _ in sorted(pending)]


def occupies(row: dict[str, Any]) -> bool:
    value = managed(row)
    return bool(
        value
        and (
            children_pending(row)
            or any(j["phase"] != "ended" for j in value["jobs"].values())
            or value["phase"] in {"reserved", "running", "recovery_required"}
        )
    )


def check_handoff_capacity(
    rows: Mapping[str, Any], schedule: Schedule, key: str
) -> None:
    """An idle handed-off owner must reacquire the parent execution slot."""
    dispatch = managed(rows[key])
    if dispatch and dispatch.get("controller_mode") == "handoff":
        used = sum(occupies(row) for other, row in rows.items() if other != key)
        if used >= schedule.read()["config"]["max_parents"]:
            raise ValueError(
                "parent execution slots are occupied; wait before continuing the saved worker"
            )


def event(dispatch: dict[str, Any], kind: str, **detail: Any) -> None:
    dispatch["events"].append(
        {"sequence": len(dispatch["events"]) + 1, "event": kind, **detail}
    )


def unstarted(job: dict[str, Any]) -> bool:
    directory = Path(job["directory"])
    return bool(
        job["worker"] is None
        and job["runner_exit"] is None
        and not any(
            (directory / name).exists() or (directory / name).is_symlink()
            for name in ("runtime", "runner.stdout", "runner.stderr")
        )
    )


def resume_job(row: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any] | None:
    """Find the executed job behind any confirmed pre-launch cancellations."""
    jobs = row["dispatch"]["jobs"]
    while previous.get("cancelled_before_start"):
        if (
            previous["phase"] != "ended"
            or previous.get("runtime_run_id") is not None
            or not unstarted(previous)
        ):
            raise ValueError(
                "cancelled runtime has launch evidence; reconcile explicitly before resuming"
            )
        source = previous["resume_from"]
        if source is None:
            return None
        matches = [
            j
            for j in jobs.values()
            if str(Path(j["directory"]) / "runtime") == source
            and j["role"] == previous["role"]
            and j["child"] == previous["child"]
            and j.get("worker_name", "primary")
            == previous.get("worker_name", "primary")
            and j["sequence"] < previous["sequence"]
        ]
        if len(matches) != 1:
            raise ValueError("cancelled reservation has no unique saved resume source")
        previous = matches[0]
    if previous["phase"] != "ended":
        raise ValueError("reconcile the previous runtime before resuming")
    return previous


def released_reservation(row: dict[str, Any]) -> bool:
    dispatch = managed(row)
    return bool(
        dispatch
        and row["status"] == "released"
        and row["session"] == f"dispatcher-reservation:{dispatch['assignment_id']}"
        and not row["tasks"]
        and all(
            j["phase"] == "ended" and j.get("cancelled_before_start") and unstarted(j)
            for j in dispatch["jobs"].values()
        )
    )


def job_snapshot(row: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    dispatch = row["dispatch"]
    return copy.deepcopy(
        {
            "owner": {k: row[k] for k in ("session", "status", "generation")},
            "dispatch": {
                k: dispatch.get(k)
                for k in (
                    "assignment_id",
                    "session",
                    "authorization",
                    "active_job",
                    "phase",
                    "controller_mode",
                )
            },
            "job": job,
            "task": {
                k: v
                for k, v in worker_slots.job_record(row, job).items()
                if k != "helpers"
            }
            if job["child"] is not None
            else None,
        }
    )


def current_job(
    store: Store,
    key: str,
    expected: dict[str, Any],
    *,
    run_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    row = store.parents.get(key)
    job = ((row or {}).get("dispatch") or {}).get("jobs", {}).get(expected["job"]["id"])
    actual = job_snapshot(row, job) if row is not None and job is not None else None
    comparison = copy.deepcopy(expected)
    # The worker may report its exit while status is in flight. This fact does
    # not change which runtime was inspected and must be preserved.
    if actual is not None:
        actual["job"].pop("runner_exit", None)
    comparison["job"].pop("runner_exit", None)
    if actual != comparison:
        store.conflict("worker job/run/delegation or owner changed during observation")
    assert row is not None and job is not None
    if run_id is None:
        run_id = expected["job"].get("observation", {}).get("run_id")
    if run_id is not None:
        try:
            current_run = load(Path(job["directory"]) / "runtime/result.json")["run_id"]
        except (ValueError, OSError, KeyError, TypeError):
            store.conflict("runtime run could not be revalidated")
        if current_run != run_id:
            store.conflict("runtime run changed before applying its observation")
    if job.get("cancelled_before_start") and not unstarted(job):
        store.conflict("cancelled job acquired launch evidence during observation")
    return row, job


def observation_intent(
    store: Store, row: dict[str, Any], job: dict[str, Any], kind: str
) -> dict[str, Any]:
    path = Path(job["directory"]) / "runtime/result.json"
    run_id = (
        nonempty(load(path).get("run_id"), "runtime run ID") if path.exists() else None
    )
    if job.get("runtime_run_id") is not None and job["runtime_run_id"] != run_id:
        store.conflict("saved runtime run identity changed")
    kind = "stop" if kind == "stop" else "status"
    previous = job.get("observation", {})
    if previous.get("kind") != kind or previous.get("run_id") != run_id:
        job["observation"] = {"id": uuid.uuid4().hex, "kind": kind, "run_id": run_id}
    store.save()
    return job_snapshot(row, job)


def check_observation(job: dict[str, Any], evidence: dict[str, Any]) -> None:
    if job["observation"]["run_id"] != evidence["record"]["run_id"]:
        raise ValueError("runtime run changed during observation")


class Supervisor:
    def __init__(self, gh: GitHub, store: Store, schedule: Schedule) -> None:
        if not isinstance(store, DispatchStore) or store.schedule.path != schedule.path:
            raise ValueError(
                "dispatcher requires the supplied DispatchStore and its schedule"
            )
        require_client(gh, store)
        self.gh, self.store, self.schedule = gh, store, schedule
        # Reservations whose last launch ended unstarted, reported once each.
        self.launch_failures: set[str] = set()
        self.worker_wait_observers: dict[str, Callable[[], dict[str, Any] | None]] = {}

    def _session(
        self, key: str, row: dict[str, Any], worker: str = "primary"
    ) -> ParentSession:
        if key.rpartition("#")[0] != self.gh.repo.casefold():
            raise ValueError("managed repository mismatch")
        return ParentSession(
            client_for(self.gh, self.store, targeted_history=progression_reads(row)),
            self.store,
            number(int(key.rpartition("#")[2])),
            row["session"],
            worker=worker,
        )

    def _authorized(self, key: str, row: dict[str, Any]) -> None:
        dispatch = managed(row)
        if not dispatch or dispatch["session"] != row["session"]:
            raise ValueError("managed controller differs from the current owner")
        authorization(self._session(key, row))

    def _validate_completion_resume(
        self,
        session: ParentSession,
        row: dict[str, Any],
        job: dict[str, Any],
        issue: dict[str, Any],
    ) -> None:
        """Resume an accepted standalone parent only to verify its merged work."""
        if issue.get("state_reason") != "completed" or job["resume_from"] is None:
            raise ValueError(
                "closed parent requires completed merge evidence and an accepted resume source"
            )
        _, items = session.work_items()
        if set(items) != {session.parent}:
            raise ValueError(
                "closed parent recovery requires the standalone implementation target"
            )
        parents = [
            previous
            for previous in row["dispatch"]["jobs"].values()
            if previous["role"] == "parent" and previous["sequence"] < job["sequence"]
        ]
        if not parents:
            raise ValueError("closed parent has no accepted parent runtime")
        previous_parent = max(parents, key=lambda j: j["sequence"])
        if (
            previous_parent["authorization"] != job["authorization"]
            or previous_parent["assignment_id"] != job["assignment_id"]
            or self.resume_source(row, previous_parent) != job["resume_from"]
        ):
            raise ValueError(
                "closed parent resume source differs from the accepted session"
            )
        implementations = [
            previous
            for previous in row["dispatch"]["jobs"].values()
            if previous["role"] == "implementation"
            and previous["child"] == session.parent
        ]
        task = row["tasks"].get(str(session.parent), {})
        if not implementations:
            if task.get("delegated"):
                raise ValueError(
                    "closed parent has no implementation delegation to reconcile"
                )
            # Direct implementation has no worker runtime to invent. The same
            # gate journal, review, close and acceptance checks still apply.
            from parent.development import verify_completion

            verify_completion(session)
            return
        previous = max(implementations, key=lambda j: j["sequence"])
        if (
            not task.get("delegated")
            or not task.get("delegation_id")
            or task["delegation_id"] != previous["delegation_id"]
            or task.get("authorization") != job["authorization"]
            or previous["authorization"] != job["authorization"]
            or previous["assignment_id"] != job["assignment_id"]
            or task.get("worktree") != previous["cwd"]
            or task.get("branch") != previous["branch"]
        ):
            raise ValueError(
                "closed parent implementation delegation/generation changed"
            )
        from parent.development import verify_completion

        verify_completion(session)

    def _validate_repair_registration(
        self, key: str, row: dict[str, Any], job: dict[str, Any]
    ) -> None:
        from .repairs import require_registration

        registration = require_registration(self, key, row, job["progression_id"])
        if (
            job["child"] != registration["child"]
            or job["repair"]["pr"] != registration["pr"]
        ):
            raise ValueError("repair job differs from its registered target")

    def _validate_start(
        self, key: str, row: dict[str, Any], job: dict[str, Any]
    ) -> None:
        if not unstarted(job):
            raise ValueError("reserved runtime already has launch evidence")
        dispatch = managed(row)
        if (
            not dispatch
            or dispatch["phase"] in {"stopped", "recovery_required"}
            or job["assignment_id"] != dispatch["assignment_id"]
            or job["candidate_sha256"] != digest(dispatch["candidate"])
        ):
            raise ValueError(
                "runtime assignment/generation/authorization changed or stopped"
            )
        self._authorized(key, row)
        session = self._session(key, row, job.get("worker_name", "primary"))
        if "repair" in job:
            self._validate_repair_registration(key, row, job)
        if job["role"] == "parent" and dispatch.get("controller_mode") == "handoff":
            raise ValueError("parent runtime was handed off to the current owner")
        issue = self.gh.issue(session.parent)
        if job["role"] == "parent" and issue["state"] == "closed":
            self._validate_completion_resume(session, row, job, issue)
        else:
            session.agreed()
        check_task_adoptions(self.gh, self.gh.issue(session.parent)["body"])
        if job["role"] == "parent":
            if dispatch["active_job"] != job["id"]:
                raise ValueError("parent reservation was superseded")
        else:
            task = worker_slots.job_record(row, job)
            if (
                not task.get("delegated")
                or task.get("delegation_id") != job["delegation_id"]
                or task.get("worker_ended")
                or task.get("stopped")
                or task.get("authorization") != job["authorization"]
                or task.get("agent") != "codex"
                or task.get("worktree") != job["cwd"]
                or task.get("branch") != job["branch"]
            ):
                raise ValueError("current child delegation changed or stopped")
            parent, children = session.work_items()
            child = children.get(job["child"])
            if child is None:
                raise ValueError(
                    "delegated child requirements or formal parent changed"
                )
            check_task_adoptions(self.gh, child.body)
            worker_preflight.check_admission(
                session,
                job["child"],
                job.get("preflight"),
                current=worker_preflight.context(
                    session,
                    job["child"],
                    authorized=job["authorization"],
                    work_items=(parent, children),
                ),
            )
            planned = next(
                t
                for t in session.launch_plan(restart_child=job["child"])["tasks"]
                if t["child"] == job["child"]
            )
            reasons = planned["reasons"]
            if session.worker != "primary":
                reasons = [r for r in reasons if r["code"] != "existing_pr"]
            elif (
                job["resume_from"] is not None
                or task.get("astra_handoff", {}).get("to") == job["delegation_id"]
            ) and task.get("restart_evidence"):
                repair = job.get("repair")
                worker_prs.require_current_pr(
                    self.gh.repo,
                    job["child"],
                    job["branch"],
                    self.gh.pulls({job["child"]}),
                    repair_pr=repair["pr"] if repair else None,
                )
                reasons = [
                    r
                    for r in reasons
                    if r["code"] not in {"existing_pr", "completed", "parent_closed"}
                ]
            if reasons:
                raise ValueError(
                    "child launch is blocked: "
                    + "; ".join(r["message"] for r in reasons)
                )
        snapshot = load(Path(job["directory"]) / "start-input.json")
        sources = dispatch["candidate"]["sources"]
        if (
            digest(material(snapshot, session.parent, sources))
            != job["start_input_sha256"]
        ):
            raise ValueError("reserved runtime input digest changed")
        if job["role"] != "parent" or job["resume_from"] is not None:
            return  # The active parent interprets changes; do not gate an entire family on prose.
        cited_issues, _, _ = source_references(self.gh.repo.casefold(), sources)
        current = collect(
            self.gh,
            self.store,
            Path(self.schedule.read()["config"]["cwd"]),
            [session.parent, *(history_owner(snapshot, n) for n in cited_issues)],
        )
        # The dispatcher itself changes this row while binding/finishing jobs.
        # Its authorization and the current delegation were checked above;
        # all external inputs and other owners remain part of freshness.
        current["owners"].pop(str(session.parent), None)
        if str(session.parent) in snapshot["owners"]:
            current["owners"][str(session.parent)] = snapshot["owners"][
                str(session.parent)
            ]
        assert_material_fresh(snapshot, current, session.parent, sources)

    def _rollback_admission(
        self,
        key: str,
        expected: dict[str, Any],
        reason: str,
        *,
        claimed: bool = False,
        retry: bool = False,
        registry_conflict: bool = False,
        next_actions: list[dict[str, Any]] | None = None,
    ) -> None:
        """Rollback only this unstarted job, using no remote authorization."""
        with (
            self.store.ownership()
            if expected["job"]["role"] == "parent"
            else nullcontext(),
            self.store.locked(),
        ):
            row = self.store.parents.get(key)
            saved = expected["job"]
            dispatch = managed(row) if row else None
            job = dispatch["jobs"].get(saved["id"]) if dispatch else None
            if (
                job is None
                or row is None
                or dispatch is None
                or row["session"] != expected["owner"]["session"]
                or row["generation"] != expected["owner"]["generation"]
                or dispatch["assignment_id"] != saved["assignment_id"]
                or job["delegation_id"] != saved["delegation_id"]
                or job["phase"] != ("starting" if claimed else "reserved")
                or job["worker"] != saved["worker"]
            ):
                self.store.conflict(
                    "admission reservation changed; reconcile the saved job"
                )
            assert row is not None and dispatch is not None and job is not None
            if claimed:
                if (Path(job["directory"]) / "runtime").exists():
                    self.store.conflict("launch evidence appeared during admission")
                job["worker"] = None
            if registry_conflict and "repair" in job and unstarted(job):
                retries = job.get("registry_retries", 0)
                if retries < REPAIR_REGISTRY_RETRIES:
                    job["registry_retries"] = retries + 1
                    retry = True
                else:
                    reason = (
                        "repair_registry_busy: parent registry conflicts continued after "
                        f"{retries} retries. Let the pending updates finish, then use "
                        "merge-continue to continue the review."
                    )
            if retry:
                if not unstarted(job):
                    self.store.conflict(
                        "launch evidence appeared during admission refusal"
                    )
                job.update(phase="reserved", diagnostic=reason)
                event(dispatch, "runtime_deferred", job_id=job["id"], reason=reason)
                self.store.save()
                return
            self.cancel_reservation(row, job, reason)
            if next_actions:
                job["admission_next_actions"] = next_actions
            if (
                job["role"] == "parent"
                and job["phase"] == "ended"
                and dispatch["phase"] != "stopped"
            ):
                dispatch.update(phase="failed", reason=reason)
                if (
                    row["session"] == f"dispatcher-reservation:{job['assignment_id']}"
                    and row["generation"] == job["authorization"]["generation"]
                ):
                    set_assignment_status(row, "released")
            self.store.save()

    def claim(self, key: str, job_id: str) -> dict[str, Any] | None:
        with self.store.operation(f"dispatcher:{key}"):
            return self._claim(key, job_id)

    def _claim(self, key: str, job_id: str) -> dict[str, Any] | None:
        """Observe with the bound client, then acquire the current reservation."""
        expected = None
        try:
            with self.store.locked(), self.gh.fresh_reads():
                row = self.store.parents[key]
                dispatch = managed(row)
                job = dispatch["jobs"].get(job_id) if dispatch else None
                if (
                    job is None
                    or job["phase"] != "reserved"
                    or not self.schedule.read()["enabled"]
                ):
                    return None
                expected = job_snapshot(row, job)
                self._validate_start(key, row, job)
                if not self.schedule.read()["enabled"]:
                    self.store.conflict("dispatcher disabled before claim")
                job.update(phase="starting", worker=process_identity(os.getpid()))
                event(dispatch, "runtime_starting", job_id=job_id)
                self.store.save()
                return copy.deepcopy(job)
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            if expected is None:
                raise
            if isinstance(exc, worker_prs.OpenPRConflict):
                self._rollback_admission(
                    key, expected, str(exc), next_actions=exc.next_actions
                )
            else:
                self._rollback_admission(
                    key,
                    expected,
                    f"{exc}; 次の予定回または明示実行で再判断する",
                    registry_conflict=isinstance(exc, RegistryConflict),
                )
            if isinstance(exc, RegistryConflict):
                raise
            return None

    @contextmanager
    def launch_admission(self, key: str, job_id: str) -> Iterator[None]:
        """Keep the final Popen fence; rollback pre-Popen failures in a new transaction."""
        from parent.improvements import lock_key, require

        expected = None
        admitted = False
        try:
            with (
                self.store.operation(lock_key(self.gh.repo)),
                self.store.operation(f"dispatcher:{key}"),
                self.store.locked(),
                self.gh.fresh_reads(),
            ):
                row = self.store.parents[key]
                dispatch = row["dispatch"]
                job = dispatch["jobs"][job_id]
                expected = job_snapshot(row, job)
                if (
                    not self.schedule.read()["enabled"]
                    or dispatch["phase"] in {"stopped", "recovery_required"}
                    or job["phase"] != "starting"
                ):
                    raise ValueError("claimed runtime stopped before launch")
                session = self._session(key, row)
                binding = require(session, fresh=True)
                current_auth = authorization(session)
                if binding is not None and current_auth != job["authorization"]:
                    raise ValueError("human improvement approval changed after claim")
                if job["child"] is not None:
                    require(session, job["child"], fresh=True)
                    task = worker_slots.job_record(row, job)
                    if (
                        task.get("stopped")
                        or task.get("delegation_id") != job["delegation_id"]
                    ):
                        raise ValueError("claimed implementation stopped before launch")
                if "repair" in job:
                    from parent.repair_admission import require_repair_labels

                    self._validate_repair_registration(key, row, job)
                    require_repair_labels(session, job["child"], job["repair"]["pr"])
                if not self.schedule.read()["enabled"]:
                    self.store.conflict("dispatcher disabled before launch")
                require_capacity()
                admitted = True
                yield
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            if not admitted and expected is not None:
                self._rollback_admission(
                    key,
                    expected,
                    str(exc),
                    claimed=True,
                    retry=isinstance(exc, CapacityError),
                    registry_conflict=isinstance(exc, RegistryConflict),
                )
            raise

    def resume_source(
        self, row: dict[str, Any], previous: dict[str, Any]
    ) -> str | None:
        source = resume_job(row, previous)
        if source is None:
            return None
        directory = Path(source["directory"]) / "runtime"
        record = load(directory / "result.json")
        session = record["runtime"].get("session_id")
        if not session or (
            source["role"] == "parent" and row["session"] != f"claude:{session}"
        ):
            raise ValueError("previous runtime has no matching resumable session")
        return str(directory)

    @staticmethod
    def cancel_reservation(
        row: dict[str, Any], job: dict[str, Any], reason: str
    ) -> None:
        dispatch = row["dispatch"]
        if not unstarted(job):
            job.update(
                phase="recovery_required",
                diagnostic="予約に起動証拠があるため実プロセスを照合する",
            )
            dispatch.update(phase="recovery_required", reason=job["diagnostic"])
            return
        job.update(phase="ended", cancelled_before_start=True, diagnostic=reason)
        if job["role"] == "implementation" and not job.get("repair"):
            job["finished_at"] = time.time()
            worker_followups.wake(dispatch)
        event(dispatch, "runtime_cancelled", job_id=job["id"], reason=reason)
        task = worker_slots.job_record(row, job)
        if (
            "preflight" in job
            and "preflight" in task
            and task.get("delegation_id") == job["delegation_id"]
        ):
            phase = worker_preflight.state(task)
            for turn in phase["turns"]:
                if turn["snapshot"]["turn_id"] == job["preflight"]["turn_id"]:
                    turn["cancelled"] = True
                    for decision in phase["decisions"]:
                        if decision["delivered_turn_id"] == turn["snapshot"]["turn_id"]:
                            decision["delivered_turn_id"] = None
        if (
            job["child"] is not None
            and task.get("delegation_id") == job["delegation_id"]
        ):
            task["worker_ended"] = {
                "delegation_id": job["delegation_id"],
                "evidence": "dispatcher cancelled reservation before the worker could claim/start the runner: "
                + reason,
            }

    def _job(
        self,
        key: str,
        row: dict[str, Any],
        *,
        child: int | None = None,
        worker: str = "primary",
        delegation_id: str | None = None,
        prompt: str | None = None,
        model: str | None = None,
        resume_from: str | None = None,
    ) -> dict[str, Any]:
        dispatch = row["dispatch"]
        config = self.schedule.read()["config"]
        gh = client_for(self.gh, self.store, targeted_history=progression_reads(row))
        task = worker_slots.record(row, child, worker) if child is not None else {}
        cwd = (
            config["cwd"]
            if child is None
            else nonempty(task.get("worktree"), "delegated worktree")
        )
        branch = (
            None if child is None else nonempty(task.get("branch"), "delegated branch")
        )
        if not Path(cwd).is_absolute():
            raise ValueError("delegated worktree must be absolute")
        parent = number(int(key.rpartition("#")[2]))
        sources = dispatch["candidate"]["sources"]
        if row["session"].startswith("dispatcher-reservation:") and child is None:
            run = next(
                r
                for r in self.schedule.read()["runs"]
                if r["id"] == dispatch["source_run"]
            )
            snapshot = load(Path(run["directory"]) / "input.json")
        else:
            previous = dispatch["jobs"][dispatch["active_job"]]
            snapshot = load(Path(previous["directory"]) / "start-input.json")
            cited_issues, _, _ = source_references(self.gh.repo.casefold(), sources)
            snapshot = collect(
                gh,
                self.store,
                Path(config["cwd"]),
                [parent, *(history_owner(snapshot, n) for n in cited_issues)],
            )
        job_id = uuid.uuid4().hex
        directory = (
            self.schedule.directory / "workers" / dispatch["assignment_id"] / job_id
        )
        directory.mkdir(parents=True, mode=0o700, exist_ok=False)
        job = {
            "id": job_id,
            "sequence": len(dispatch["jobs"]) + 1,
            "phase": "reserved",
            "role": "implementation" if child is not None else "parent",
            "child": child,
            "worker_name": worker,
            "delegation_id": delegation_id,
            "directory": str(directory),
            "runner": config["runner"],
            "dispatcher_state_dir": str(self.schedule.directory),
            "cwd": cwd,
            "branch": branch,
            "task_id": parent_task_id(key, row["generation"])
            + (f":child:{child}" if child is not None else "")
            + (f":worker:{worker}" if worker != "primary" else ""),
            "model": model,
            "resume_from": resume_from,
            "worker": None,
            "runner_exit": None,
            "diagnostic": None,
            "targeted_history": gh.targeted_history,
            "authorization": dict(dispatch["authorization"]),
            "assignment_id": dispatch["assignment_id"],
            "candidate_sha256": digest(dispatch["candidate"]),
            "start_input_sha256": digest(material(snapshot, parent, sources)),
        }
        if child is not None:
            phase = worker_preflight.state(task)
            if not phase["turns"] or phase["turns"][-1]["source"] is not None:
                raise ValueError(
                    "reserve the current planning/implementation turn before start-child"
                )
            job["preflight"] = copy.deepcopy(phase["turns"][-1]["snapshot"])
            prompt_sha = hashlib.sha256(
                log_sources.original(prompt).encode("utf-8")
            ).hexdigest()
            if phase["turns"][-1].get("prompt_sha256", prompt_sha) != prompt_sha:
                raise ValueError(
                    "worker instruction differs from the saved planning turn"
                )
            phase["turns"][-1]["prompt_sha256"] = prompt_sha
            phase["turns"][-1]["source"] = str(directory / "runtime")
            if resume_from is not None:
                # Authority may change, but the resumed runner task is immutable.
                job["task_id"] = load(Path(resume_from) / "result.json")["contract"][
                    "task_id"
                ]
            log_path = phase["turns"][-1].get("log", {}).get("journal")
            if log_path:
                log_sources.bind(
                    Path(log_path),
                    directory / "runtime",
                    job["task_id"],
                    resume=resume_from is not None,
                )
                job["log_journal"] = log_path
        Store.write_json(directory / "start-input.json", snapshot)
        from decision_logs.observations import bind_job

        bind_job(self.store, key, row, job)
        if child is None:
            inputs = {
                "schema_version": 1,
                "repo": self.gh.repo.casefold(),
                "parent": number(int(key.rpartition("#")[2])),
                "assignment_id": dispatch["assignment_id"],
                "job_id": job_id,
                "authorization": dispatch["authorization"],
                "candidate": dispatch["candidate"],
                "parent_state_dir": str(self.store.directory.resolve()),
                "dispatcher_state_dir": str(self.schedule.directory),
                "runtime_dir": str(directory / "runtime"),
                "max_implementation_children": dispatch["child_limit"],
            }
            Store.write_json(directory / "input.json", inputs)
            prompt = (
                Path(__file__)
                .with_name("parent_bootstrap.md")
                .read_text(encoding="utf-8")
            )
            prompt += f"\n\nbootstrap_input: {directory / 'input.json'}\n"
        (directory / "prompt.md").write_bytes(
            (
                log_sources.original(prompt)
                if child is not None
                else nonempty(prompt, "runtime prompt")
            ).encode("utf-8")
        )
        dispatch["jobs"][job_id] = job
        if child is None:
            dispatch.update(active_job=job_id, phase="reserved", wake_requested=False)
        event(
            dispatch,
            "runtime_reserved",
            job_id=job_id,
            child=child,
            resume_from=resume_from,
        )
        return job

    def assign(self) -> list[int]:
        """No model invocation. Consume only committed candidates, in priority order."""
        assigned: list[int] = []
        with self.store.ownership(), self.store.locked():
            state = self.schedule.read()
            if not state["enabled"]:
                return assigned
            for run in state["runs"]:
                if run["phase"] != "recorded":
                    continue
                directory = Path(run["directory"])
                result = read_result(directory)
                if result["result"] != "recorded":
                    raise ValueError("candidate journal differs from recorded judgment")
                snapshot = load(directory / "input.json")
                for candidate in sorted(
                    result["candidates"], key=lambda c: c["priority"]
                ):
                    n = number(candidate["parent"])
                    status = run["candidates"].get(str(n))
                    if status and status["state"] != "capacity_wait":
                        continue
                    key = f"{self.gh.repo.casefold()}#{n}"
                    row = self.store.parents.get(key)
                    # A crash after the registry save but before schedule save is
                    # repaired from the registry; never reserve a second parent.
                    if (
                        row
                        and managed(row)
                        and row["dispatch"].get("source_run") == run["id"]
                    ):
                        run["candidates"][str(n)] = {
                            "state": "assigned",
                            "reason": "registry予約済み",
                        }
                        continue
                    if row and not released_reservation(row):
                        run["candidates"][str(n)] = {
                            "state": "existing_owner",
                            "reason": "既存担当は自動移管しない",
                        }
                        continue
                    if (
                        sum(occupies(r) for r in self.store.parents.values())
                        >= state["config"]["max_parents"]
                    ):
                        run["candidates"][str(n)] = {
                            "state": "capacity_wait",
                            "reason": "開発親の実行枠待ち",
                        }
                        continue
                    try:
                        # Required order, in this SAME Store.locked interval.
                        judgement.assert_candidate_fresh(
                            self.gh,
                            self.store,
                            Path(state["config"]["cwd"]),
                            snapshot,
                            candidate,
                        )
                        session = ParentSession(
                            client_for(self.gh, self.store), self.store, n, None
                        )
                        auth = validate_candidate(
                            session, candidate["basis_sha256"], candidate["generation"]
                        )
                    except RegistryConflict:
                        raise
                    except ValueError as exc:
                        run["candidates"][str(n)] = {
                            "state": "stale",
                            "reason": f"{exc}; 次の予定回または明示実行で再判断する",
                        }
                        continue
                    assignment_id = uuid.uuid4().hex
                    reservation = f"dispatcher-reservation:{assignment_id}"
                    row = start_fresh_assignment(
                        row or {},
                        reservation,
                        candidate["generation"],
                        origin="dispatcher",
                        owner_mode="autonomous",
                    )
                    row.update(
                        launch_policy={
                            "schema_version": 1,
                            "max_parallel_children": state["config"]["max_children"],
                            "reason": "自律ループの実行枠に合わせた予約上限。実runtime上限はdispatcherが別途検査する。",
                        },
                        dispatch={
                            "schema_version": 1,
                            "assignment_id": assignment_id,
                            "source_run": run["id"],
                            "phase": "reserved",
                            "session": reservation,
                            "candidate": candidate,
                            "authorization": auth,
                            "child_limit": state["config"]["max_children"],
                            "jobs": {},
                            "active_job": None,
                            "events": [],
                            "reason": "起動予約済み",
                        },
                    )
                    self._job(key, row)
                    self.store.parents[key] = row
                    self.store.save()
                    run["candidates"][str(n)] = {
                        "state": "assigned",
                        "reason": "registryへ予約保存済み",
                    }
                    assigned.append(n)
            self.schedule.write(state)
        return assigned

    def accept(self, inputs: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
        identity = session_identity(env)
        if (
            set(inputs)
            != {
                "schema_version",
                "repo",
                "parent",
                "assignment_id",
                "job_id",
                "authorization",
                "candidate",
                "parent_state_dir",
                "dispatcher_state_dir",
                "runtime_dir",
                "max_implementation_children",
            }
            or type(inputs["schema_version"]) is not int
            or inputs["schema_version"] != 1
            or inputs["repo"] != self.gh.repo.casefold()
        ):
            raise ValueError("invalid bootstrap input schema")
        with self.store.locked():
            key = f"{self.gh.repo.casefold()}#{number(inputs['parent'])}"
            row = self.store.parents[key]
            dispatch = managed(row)
            if (
                not dispatch
                or inputs["schema_version"] != 1
                or inputs["repo"] != self.gh.repo.casefold()
            ):
                raise ValueError("invalid bootstrap assignment")
            job = dispatch["jobs"][dispatch["active_job"]]
            if (
                dispatch["assignment_id"] != inputs["assignment_id"]
                or dispatch["authorization"] != inputs["authorization"]
                or dispatch["candidate"] != inputs["candidate"]
                or inputs["parent_state_dir"] != str(self.store.directory.resolve())
                or inputs["dispatcher_state_dir"] != str(self.schedule.directory)
                or inputs["runtime_dir"] != str(Path(job["directory"]) / "runtime")
                or type(inputs["max_implementation_children"]) is not int
                or inputs["max_implementation_children"] != dispatch["child_limit"]
                or job["id"] != inputs["job_id"]
                or job["phase"] != "starting"
            ):
                raise ValueError("bootstrap runtime/assignment mismatch")
            directory = parent_runtime_directory(
                key, row, job, env, self.schedule.directory
            )
            expected = observation_intent(self.store, row, job, "accept")
        evidence = Runtime(Path(job["runner"])).inspect(directory)
        check_observation(expected["job"], evidence)
        with self.store.ownership(), self.store.locked():
            row, job = current_job(self.store, key, expected)
            verify_parent_runner(row, job, evidence["record"], identity=identity)
            if not evidence["summary"]["agent_alive"]:
                raise ValueError(
                    "bootstrap identity must match the live Claude runtime"
                )
            self._authorized(key, row)
            row, job = current_job(self.store, key, expected)
            dispatch = row["dispatch"]
            try:
                record = _parent_runner_record(directory)
            except (OSError, ValueError) as exc:
                raise ValueError(
                    "bootstrap runner record could not be revalidated"
                ) from exc
            verify_parent_runner(row, job, record, identity=identity)
            require_one_autonomous_assignment(self.store, key, identity)
            new_owner = row["session"] != identity
            row["session"] = dispatch["session"] = identity
            if new_owner:
                set_assignment_status(row, "active", mode="autonomous")
            else:
                confirm_owner_mode(row, "autonomous")
            dispatch.update(phase="running", reason="runtime identity確認済み")
            event(dispatch, "parent_accepted", job_id=job["id"])
            saved = session_records.read_session(self.store, identity)
            summary = (
                session_records.Summary(
                    saved.display_summary if saved is not None else None
                )
                if new_owner or saved is not None
                else session_records.summary_for(self.store, row)
            )
            with session_records.save_session(
                self.store, identity, "autonomous", summary.text
            ) as record:
                if new_owner or (saved is None and summary.reason is None):
                    session_records.project_summary(row, record)
                self.store.save()
            return {
                "parent": inputs["parent"],
                "accepted": True,
                "authorization": dispatch["authorization"],
            }

    @staticmethod
    def _check_contract(job: dict[str, Any], record: dict[str, Any]) -> None:
        contract = record.get("contract", {})
        settings = contract.get("settings", {})
        if (
            contract.get("cwd") != job["cwd"]
            or contract.get("task_id") != job["task_id"]
            or contract.get("mode") != "write"
            or settings.get("role") != job["role"]
            or settings.get("profile") is not None
            or settings.get("agent")
            != ("claude" if job["role"] == "parent" else "codex")
        ):
            raise ValueError("runner contract does not match the reserved job")
        if contract.get("repair") != job.get("repair"):
            raise ValueError("runner repair contract does not match the reserved job")
        if job["role"] == "implementation":
            model = nonempty(
                settings.get("selected", {}).get("model"), "saved worker model"
            )
            check_saved_implementation_model(model)
            if job.get("model") and job["model"] != model:
                raise ValueError("worker runtime model differs from its reservation")
        if "repair" in contract:
            from lib.repair_turn import validate_contract

            validate_contract(contract)

    def start_repair(
        self, parent: int, progression_id: str, repair_id: str, details: str
    ) -> str:
        from .repairs import reserve

        bounded = Supervisor(
            client_for(self.gh, self.store, targeted_history=True),
            self.store,
            self.schedule,
        )
        return reserve(bounded, parent, progression_id, repair_id, details)

    def start_child(
        self,
        parent: int,
        child: int,
        delegation_id: str,
        prompt: str,
        env: dict[str, str],
        model: str | None = None,
        *,
        worker: str | None = None,
        request_id: str | None = None,
    ) -> str:
        with self.store.locked():
            key = f"{self.gh.repo.casefold()}#{parent}"
            row = self.store.parents[key]
            dispatch = managed(row)
            if (
                not dispatch
                or row["session"] != session_identity(env)
                or (
                    dispatch["phase"] != "running"
                    and not (
                        dispatch.get("controller_mode") == "handoff"
                        and dispatch["phase"] == "waiting"
                    )
                )
            ):
                raise ValueError(
                    "only the accepted running parent may launch implementation workers"
                )
            self._authorized(key, row)
            check_handoff_capacity(self.store.parents, self.schedule, key)
            worker = worker_slots.select(row, child, worker)
            task = worker_slots.record(row, child, worker)
            if request_id is not None:
                for job in dispatch["jobs"].values():
                    if job.get("launch_request_id") == request_id:
                        return str(job["id"])
                pending_launch = task.get("pending_worker_launch")
                if pending_launch and pending_launch["id"] != request_id:
                    raise ValueError(
                        "the prepared worker turn belongs to another launch"
                    )
            if (
                not task.get("delegated")
                or task.get("delegation_id") != delegation_id
                or task.get("worker_ended")
                or task.get("stopped")
                or task.get("authorization") != dispatch["authorization"]
                or task.get("agent") != "codex"
            ):
                raise ValueError("current Codex delegation reservation is required")
            related = [
                j
                for j in dispatch["jobs"].values()
                if j["child"] == child and j.get("worker_name", "primary") == worker
            ]
            if any(j["phase"] != "ended" for j in related):
                raise ValueError(
                    "previous child runtime is still reserved/live/unreconciled"
                )
            if any(j["delegation_id"] == delegation_id for j in related):
                raise ValueError(
                    "delegation already ran; explicitly re-delegate after checking its result"
                )
            runtime_count = sum(
                j["role"] == "implementation" and j["phase"] != "ended"
                for j in dispatch["jobs"].values()
            )
            if runtime_count >= dispatch["child_limit"]:
                raise ValueError("implementation runtime limit reached")
            # Unlaunched reservations are counted by launch_plan, while this
            # check independently enforces the actual worker limit.
            if len(children_pending(row)) > dispatch["child_limit"]:
                raise ValueError("implementation reservation limit exceeded")
            resume_from = None
            if related and task.get("astra_handoff", {}).get("to") != delegation_id:
                previous = max(related, key=lambda j: j["sequence"])
                resume_from = self.resume_source(row, previous)
            if resume_from is None:
                implementation_model(model)
            else:
                settings = load(Path(resume_from) / "result.json")["contract"][
                    "settings"
                ]
                implementation_model(
                    model,
                    previous=nonempty(
                        settings["selected"]["model"], "saved worker model"
                    ),
                )
                model = settings["overrides"].get("model")
            cwd = nonempty(task.get("worktree"), "delegated worktree")
            nonempty(task.get("branch"), "delegated branch")
            if not Path(cwd).is_absolute():
                raise ValueError("delegated worktree must be absolute")
            phase = worker_preflight.state(task)
            if not phase["turns"]:
                # The dispatcher CLI is also an initial entry, never a planning bypass.
                session = self._session(key, row, worker)
                prepared, specific = worker_preflight.prepare_turn(
                    session, child, prompt, resume=False
                )
                with session.gh.io_scope():
                    turn = worker_preflight.commit_turn(task, prepared)
                _, items = session.work_items()
                prepared_instruction = prepare_instruction(
                    parent,
                    child,
                    Path(task["worktree"]),
                    task["branch"],
                    items[child].body,
                    specific,
                    turn,
                    worker=session.worker,
                )
                prompt = prepared_instruction.text
                worker_logs.capture(
                    session, child, items[child].body, prepared_instruction
                )
            else:
                expected = phase["turns"][-1].get("prompt_sha256")
                if (
                    expected
                    and hashlib.sha256(prompt.encode("utf-8")).hexdigest() != expected
                ):
                    raise ValueError(
                        "dispatcher prompt differs from the reserved worker turn"
                    )
            worker_preflight.check_admission(
                self._session(key, row, worker),
                child,
                phase["turns"][-1]["snapshot"]
                if phase["turns"]
                else task["preflight"]["turns"][-1]["snapshot"],
            )
            job = self._job(
                key,
                row,
                child=child,
                delegation_id=delegation_id,
                worker=worker,
                prompt=prompt,
                model=model,
                resume_from=resume_from,
            )
            pending = task.pop("pending_worker_launch", None)
            if pending is not None:
                job["launch_request_id"] = pending["id"]
            elif request_id is not None:
                job["launch_request_id"] = request_id
            self.store.save()
            return str(job["id"])

    def resume(self, parent: int, reason: str) -> None:
        with self.store.locked():
            key = f"{self.gh.repo.casefold()}#{parent}"
            row = self.store.parents[key]
            dispatch = managed(row)
            if not dispatch or dispatch["phase"] not in {
                "waiting",
                "failed",
                "stopped",
            }:
                raise ValueError("resume requires an idle managed parent")
            if dispatch.get("controller_mode") == "handoff":
                self._authorized(key, row)
                dispatch.update(
                    phase="waiting", reason=nonempty(reason, "resume reason")
                )
                event(dispatch, "owner_resume_requested", reason=reason)
                self.store.save()
                return
            self._authorized(key, row)
            previous = dispatch["jobs"][dispatch["active_job"]]
            if self.resume_source(row, previous) is None or row["session"].startswith(
                "dispatcher-reservation:"
            ):
                raise ValueError(
                    "no accepted session to resume; never create a replacement implicitly"
                )
            dispatch.update(
                phase="resume_pending", reason=nonempty(reason, "resume reason")
            )
            event(dispatch, "resume_requested", reason=reason)
            self.store.save()

    def _finish(
        self,
        key: str,
        row: dict[str, Any],
        job: dict[str, Any],
        evidence: dict[str, Any],
    ) -> None:
        dispatch = row["dispatch"]
        record = evidence["record"]
        self._check_contract(job, record)
        expected = job_snapshot(row, job)
        response = None
        diagnostic = None
        if (
            job["role"] != "implementation"
            and dispatch.get("controller_mode") != "handoff"
            and job["id"] == dispatch["active_job"]
            and job["authorization"]["generation"] == row["generation"]
            and dispatch["phase"] != "stopped"
            and record["result"] == "completed"
            and not row["session"].startswith("dispatcher-reservation:")
        ):
            try:
                response = load(Path(job["directory"]) / "runtime/final.md")
                if (
                    set(response)
                    != {"schema_version", "state", "reason", "resume_condition"}
                    or type(response["schema_version"]) is not int
                    or response["schema_version"] != 1
                    or response["state"] not in {"waiting", "completed", "failed"}
                ):
                    raise ValueError("invalid parent event schema")
                nonempty(response["reason"], "parent event reason")
                nonempty(response["resume_condition"], "parent resume condition")
                if response["state"] == "completed":
                    from parent.completion import require_report_receipt

                    self._authorized(key, row)
                    require_report_receipt(
                        row, job, response, authorization(self._session(key, row))
                    )
                    if children_pending(row):
                        raise ValueError(
                            "cannot finish a parent while child reservations/runtimes remain"
                        )
            except RegistryConflict:
                raise
            except (ValueError, OSError, KeyError, TypeError) as exc:
                diagnostic = str(exc)

        # Authorization releases registry.lock for GitHub I/O. Revalidate the
        # observed runtime after the LAST such read, before applying any result.
        row, job = current_job(
            self.store,
            key,
            expected,
            run_id=nonempty(record.get("run_id"), "runtime run ID"),
        )
        dispatch = row["dispatch"]
        job["runtime_run_id"] = record["run_id"]
        job["phase"] = "ended"
        event(
            dispatch,
            "runtime_ended",
            job_id=job["id"],
            child=job["child"],
            reason=record["turn_end_reason"],
        )
        if job["role"] == "implementation":
            task = worker_slots.job_record(row, job)
            if task.get("delegation_id") == job["delegation_id"]:
                task["worker_ended"] = {
                    "delegation_id": job["delegation_id"],
                    "evidence": f"dispatcher runtime {record['run_id']}: terminal result, cleanup_complete, no live runner/CLI/group",
                }
            if job.get("repair") and job.get("progression_id"):
                # The progression consumes the repair report; it wakes the
                # parent only for a decision or final notification.
                return
            if worker_followups.record(job, record):
                worker_followups.wake(dispatch)
            return
        if (
            dispatch.get("controller_mode") == "handoff"
            or job["id"] != dispatch["active_job"]
            or job["authorization"]["generation"] != row["generation"]
        ):
            event(dispatch, "previous_parent_ended", job_id=job["id"])
            return
        if dispatch["phase"] == "stopped":
            return
        if record["result"] != "completed" or row["session"].startswith(
            "dispatcher-reservation:"
        ):
            dispatch.update(
                phase="failed",
                reason="親runtime失敗または担当未受理。記録を確認して明示再開する",
            )
            return
        if diagnostic is not None:
            dispatch.update(phase="failed", reason=diagnostic)
            return
        assert response is not None
        dispatch.update(
            phase=response["state"],
            reason=response["reason"],
            resume_condition=response["resume_condition"],
        )
        if response["state"] == "waiting" and dispatch.get("wake_requested"):
            dispatch.update(
                phase="resume_pending", reason="子runtimeの終了イベントを確認する"
            )
        if response["state"] == "completed":
            set_assignment_status(row, "ended")
            row["publication_exit_pending"] = {
                "generation": row["generation"],
                "root": job["cwd"],
            }
        event(
            dispatch,
            "parent_" + response["state"],
            job_id=job["id"],
            reason=response["reason"],
        )

    def _requeue_capacity_refusal(
        self, key: str, row: dict[str, Any], job: dict[str, Any], *, stop: bool
    ) -> None:
        dispatch = row["dispatch"]
        directory = Path(job["directory"])
        # Reconciliation can resume after any of the moves. The registry keeps
        # the job claimed until all launch evidence is out of the active paths.
        run_id = str(uuid.UUID(job["capacity_refusal"]))
        archive = directory / "capacity-refusals" / run_id
        runtime = directory / "runtime"
        source = runtime if runtime.exists() else archive / "runtime"
        record = load(source / "result.json")
        reason = capacity_refusal(record)
        if (
            reason is None
            or record["run_id"] != run_id
            or record["run_dir"] != str(runtime)
        ):
            self.store.conflict("capacity refusal evidence changed before requeue")
        self._check_contract(job, record)
        archive.mkdir(parents=True, exist_ok=True, mode=0o700)
        for name in ("runner.stdout", "runner.stderr", "runtime"):
            active, saved = directory / name, archive / name
            if active.exists() or active.is_symlink():
                if saved.exists() or saved.is_symlink():
                    self.store.conflict(
                        "duplicate evidence while archiving capacity refusal"
                    )
                active.rename(saved)
        for path in (archive, archive.parent, directory):
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        job.pop("capacity_refusal")
        job.pop("observation", None)
        job.update(
            phase="reserved",
            worker=None,
            runner_exit=None,
            runtime_run_id=None,
            diagnostic=reason,
        )
        if stop or dispatch["phase"] == "stopped" or job.get("stop_requested"):
            self.cancel_reservation(row, job, "cancelled after capacity refusal")
        else:
            if job.get("decision_capture"):
                from decision_logs.observations import bind_job

                bind_job(self.store, key, row, job)
            event(
                dispatch,
                "runtime_deferred",
                job_id=job["id"],
                run_id=run_id,
                reason=reason,
            )
        self.store.save()

    def _observe_job(
        self, key: str, identifier: str, *, stop: bool
    ) -> tuple[Path, Callable[[], bool]] | None:
        with self.store.operation(f"dispatcher:{key}"):
            return self._observe_job_locked(key, identifier, stop=stop)

    def _observe_job_locked(
        self, key: str, identifier: str, *, stop: bool
    ) -> tuple[Path, Callable[[], bool]] | None:
        with self.store.locked():
            row = self.store.parents[key]
            dispatch = managed(row)
            job = dispatch["jobs"].get(identifier) if dispatch else None
            if job is None or job["phase"] in {"ended", "reserved"}:
                return None
            if job.get("capacity_refusal"):
                self._requeue_capacity_refusal(key, row, job, stop=stop)
                return None
            expected = observation_intent(
                self.store, row, job, "stop" if stop else "status"
            )
        saved = expected["job"]
        directory = Path(saved["directory"])
        evidence = None
        runtime = Runtime(Path(saved["runner"]))
        if saved["observation"]["run_id"] is not None:
            evidence = runtime.inspect(directory / "runtime", stop=stop)
            check_observation(saved, evidence)
            self._check_contract(saved, evidence["record"])
        elif stop and alive(saved["worker"]):
            os.kill(saved["worker"]["pid"], signal.SIGTERM)
        with gate(directory / "lifetime.lock") as fd:
            busy = fd is None
        worker_alive = alive(saved["worker"])
        terminated = (
            evidence is not None
            and runtime.ended(evidence)
            and not busy
            and not worker_alive
        )
        if terminated and evidence is not None and capacity_refusal(evidence["record"]):
            with self.store.locked():
                row, job = current_job(self.store, key, expected)
                if job["runner_exit"] in (None, REFUSED):
                    job["capacity_refusal"] = evidence["record"]["run_id"]
                    self.store.save()
                    self._requeue_capacity_refusal(key, row, job, stop=stop)
                    return None
        if terminated and saved.get("log_journal"):
            assert evidence is not None
            worker_logs.finish(Path(saved["log_journal"]), evidence, publish_now=False)
        with (
            self.store.ownership()
            if terminated and saved["role"] != "implementation"
            else nullcontext(),
            self.store.locked(),
        ):
            row, job = current_job(self.store, key, expected)
            dispatch = row["dispatch"]
            if evidence is None:
                if not busy and not worker_alive:
                    job.update(
                        phase="recovery_required",
                        diagnostic="起動結果欠落。別sessionを起動せず実プロセスを照合する",
                    )
                    dispatch.update(phase="recovery_required", reason=job["diagnostic"])
            else:
                if terminated:
                    self._finish(key, row, job, evidence)
                else:
                    job["runtime_run_id"] = evidence["record"]["run_id"]
            self.store.save()
            if terminated and saved.get("log_journal"):
                return (
                    Path(saved["log_journal"]),
                    publication_owner(
                        self.store,
                        key.rpartition("#")[0],
                        int(key.rpartition("#")[2]),
                        row["session"],
                        row["generation"],
                    ),
                )
        return None

    def reconcile(self, *, stop: bool = False, parent: int | None = None) -> None:
        from board.parent_bells import shared_registry
        from board.retirement import reconcile_departed

        publications = []
        exits = []
        with self.store.locked():
            keys = [
                key
                for key in self.store.parents
                if (parent is None or key == f"{self.gh.repo.casefold()}#{parent}")
                and managed(self.store.parents[key])
            ]
            if stop:
                for key in keys:
                    row = self.store.parents[key]
                    dispatch = row["dispatch"]
                    dispatch.update(phase="stopped", reason="明示停止。担当は保持する")
                    event(dispatch, "stop_requested")
                    for job in dispatch["jobs"].values():
                        if job["phase"] == "reserved":
                            self.cancel_reservation(
                                row, job, "cancelled before runtime launch"
                            )
                        elif job["phase"] != "ended":
                            job["stop_requested"] = True
                self.store.save()
            jobs = [
                (key, job["id"])
                for key in keys
                for job in self.store.parents[key]["dispatch"]["jobs"].values()
                if job["phase"] not in {"ended", "reserved"}
            ]
        for key, identifier in jobs:
            publication = self._observe_job(key, identifier, stop=stop)
            if publication:
                publications.append((key, *publication))
        if keys and not stop:
            worker_followups.observe(self, keys, self.worker_wait_observers)
        # The owner change is durable. Reconcile the common board before any
        # fallible publication, and retry on subsequent reconciliation passes.
        if shared_registry(os.environ, self.store):
            try:
                reconcile_departed(os.environ)
            except (OSError, ValueError):
                report_failure(
                    DispatcherError(
                        "board_retirement_failed",
                        "Board name retirement could not be synchronized.",
                        "Check the board database and parent registry before retrying.",
                    )
                )
        for key in keys:
            with self.store.locked(), self.gh.fresh_reads():
                state = self.schedule.read()
                row = self.store.parents[key]
                dispatch = managed(row)
                if dispatch is None:
                    continue  # An ended dispatcher assignment may have been archived.
                if (
                    not stop
                    and state["enabled"]
                    and dispatch["phase"] == "resume_pending"
                ):
                    used = sum(
                        occupies(r) for k, r in self.store.parents.items() if k != key
                    )
                    if used < state["config"]["max_parents"]:
                        try:
                            self._authorized(key, row)
                            previous = dispatch["jobs"][dispatch["active_job"]]
                            resume_from = self.resume_source(row, previous)
                            if resume_from is None:
                                raise ValueError(
                                    "previous runtime has no resumable session"
                                )
                            self._job(key, row, resume_from=resume_from)
                        except RegistryConflict:
                            raise
                        except (ValueError, OSError) as exc:
                            if isinstance(exc, StateFileError):
                                report_failure(exc)
                            dispatch.update(phase="failed", reason=str(exc))
                        self.store.save()
                if (
                    row.get("publication_exit_pending")
                    and key.rpartition("#")[0] == self.gh.repo.casefold()
                ):
                    exits.append((key, dict(row["publication_exit_pending"])))
        # GitHub/Git publication must not hold a registry/parent-operation lock.
        exiting = {key for key, _ in exits}
        transferred: set[str] = set()
        for key, path, owner_check in publications:
            if key not in exiting | transferred:
                result = worker_logs.publish(
                    path, owner_check=owner_check, milestone=False
                )
                if result.get("error") == "log_owner_mismatch":
                    transferred.add(key)
        for key, pending in exits:
            from worker_logs.lifecycle import finish_supervised

            _, _, number = key.rpartition("#")

            def exit_publication_owner(
                owner_key: str = key,
                marker: dict[str, Any] = pending,
                source_parent: int = int(number),
            ) -> tuple[bool, int | str]:
                with self.store.operation(owner_key), self.store.locked():
                    current = self.store.parents.get(owner_key, {})
                    return (
                        current.get("generation") == marker["generation"]
                        and current.get("status") == "ended"
                        and current.get("publication_exit_pending") == marker,
                        source_parent
                        if current.get("status") == "active"
                        else "unassigned",
                    )

            # The capture namespace retains the spelling frozen by its producer.
            checkpoint = finish_supervised(
                self.gh.repo,
                int(number),
                pending["generation"],
                state_dir=self.store.directory,
                root=Path(pending["root"]),
                owner_check=exit_publication_owner,
            )
            with self.store.locked():
                row = self.store.parents.get(key, {})
                if row.get("publication_exit_pending") == pending:
                    if row.get("generation") == pending["generation"]:
                        row["publication_exit"] = checkpoint
                    # This marker belongs to the old generation. Preserve the
                    # private checkpoint without attaching it to a successor.
                    row.pop("publication_exit_pending")
                    self.store.save()

    def launch_reserved(self) -> None:
        with self.store.locked():
            if not self.schedule.read()["enabled"]:
                return
            jobs = [
                (key, copy.deepcopy(job))
                for key, row in self.store.parents.items()
                if (dispatch := managed(row))
                and dispatch["phase"] not in {"stopped", "recovery_required"}
                for job in dispatch["jobs"].values()
                if job["phase"] == "reserved"
            ]
        for key, job in jobs:
            # The worker itself rechecks enable/configuration, capacity, owner
            # and delegation at claim and again at final Popen admission.
            require_capacity()
            status = Runtime(Path(job["runner"])).spawn(
                self.store.directory.resolve(),
                key,
                job["id"],
                Path(job["directory"]),
                schedule_dir=self.schedule.directory,
            )
            if not status:
                self.launch_failures.discard(job["id"])
            elif job["id"] not in self.launch_failures:
                # Still reserved: the next cycle launches it again. A refused
                # duplicate unit means another launch holds the reservation.
                self.launch_failures.add(job["id"])
                print(
                    f"dispatcher: worker launch {job['id']} exited with status "
                    f"{status} before it was seen in its scope; see its worker.log",
                    file=sys.stderr,
                )

    def status(self, now: datetime) -> dict[str, Any]:
        with self.store.locked():
            state = self.schedule.read()
            parents = []
            for key, row in self.store.parents.items():
                dispatch = managed(row)
                if dispatch:
                    parents.append(
                        {
                            "parent": key,
                            "assignment": row["status"],
                            "phase": dispatch["phase"],
                            "occupies_slot": occupies(row),
                            "children_pending": children_pending(row),
                            "max_implementation_children": dispatch["child_limit"],
                            "reason": dispatch["reason"],
                            "publication_exit": row.get("publication_exit"),
                            "jobs": [
                                {
                                    "id": j["id"],
                                    "role": j["role"],
                                    "child": j["child"],
                                    "phase": j["phase"],
                                }
                                for j in dispatch["jobs"].values()
                            ],
                        }
                    )
            return {
                "schema_version": 1,
                "enabled": state["enabled"],
                "max_development_parents": state["config"]["max_parents"],
                "default_max_implementation_children": state["config"]["max_children"],
                "used_parent_slots": sum(
                    occupies(r) for r in self.store.parents.values()
                ),
                "last_slot": state["cursor"],
                "next_slot": next_slot(now).isoformat(),
                "due_slot": latest_slot(now).isoformat()
                if latest_slot(now).isoformat() > state["cursor"]
                else None,
                "active_judgement": state["active"],
                "judgements": [
                    {
                        **{
                            k: r[k]
                            for k in (
                                "id",
                                "slot",
                                "explicit",
                                "phase",
                                "diagnostic",
                                "candidates",
                            )
                        },
                        "deferred": read_result(Path(r["directory"]))["deferred"]
                        if (Path(r["directory"]) / "result.json").exists()
                        else None,
                    }
                    for r in state["runs"]
                ],
                "parents": parents,
            }
