"""Explicit manual-worker launches with durable, private runner provenance."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import subprocess
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dispatcher.runtime import (
    INSPECT_TIMEOUT,
    Runtime,
    capacity_refusal,
    load,
    process_identity,
)
from lib.agent_settings import (
    DEFAULT_CONFIG,
    check_saved_implementation_model,
    execution_contract,
    implementation_model,
    resolve,
    session_contract,
)
from lib.d_capacity import REFUSED
from lib.repair_turn import instruction as repair_instruction
from lib.repair_turn import validate_contract as validate_repair_contract
from lib.repair_turn import validate_request as validate_repair_request
from runtime.context import ChildCommand, current, ops_root, runner_command
from worker_logs import service as worker_logs
from worker_logs.ownership import publication_owner
from worker_logs.sources import original as original_text
from worker_logs.sources import read_original
from worker_status.records import json_record

from . import (
    notification_owners,
    worker_followup,
    worker_notifications,
    worker_preflight,
    worker_prs,
    worker_result,
    worker_slots,
)
from .execution import authorization, requirement_body
from .github import GitHub
from .guidance import Refusal
from .launch import DEFAULT_LAUNCH_POLICY, active_reservations, launch_policy
from .policy import (
    child_stopped,
    closing_references,
    dependencies,
    digest,
    nonempty,
    object_value,
)
from .session import ParentSession
from .session_records import dispatcher_owned
from .snapshot import git, validate_worktree
from .state import RegistryConflict, Store, unique_object
from .worker_instruction import PreparedInstruction, prepare_instruction

RUNNER_LIB = ops_root() / "lib"
RUNNER = RUNNER_LIB / "agent_exec.sh"
MANUAL_REPAIR_TIMEOUT = 1800
SUMMARY_KEYS = {
    "schema_version",
    "run_id",
    "result",
    "turn_end_reason",
    "exit_code",
    "task_success",
}
RUN_KEYS = {"delegation_id", "run_dir", "kind", "recorded_at"}
MODEL_KEYS = {"model", "model_reason"}


class WorkerCapacityUnavailable(ValueError):
    """A later admission can succeed when another reservation ends."""


class RunnerEnvironmentUnavailable(ValueError):
    """A required runner file is missing or inaccessible."""


def require_runner_environment() -> None:
    # agent_exec.sh forwards to the launcher that started this process.
    for file in (RUNNER, current().runtime_home / "bin/tl"):
        if not file.is_file() or not os.access(file, os.X_OK):
            raise RunnerEnvironmentUnavailable(
                f"common runner requires an executable file: {file}"
            )
    entrypoint = RUNNER_LIB / "agent_runtime.py"
    if not entrypoint.is_file() or not os.access(entrypoint, os.R_OK):
        raise RunnerEnvironmentUnavailable(
            f"common runner requires a readable file: {entrypoint}"
        )


def current_task(session: ParentSession, child: int) -> dict[str, Any]:
    return reserved_task(session.owner(), child, session.worker)


def reserved_task(
    row: dict[str, Any], child: int, worker: str = "primary"
) -> dict[str, Any]:
    """Validate a manual reservation, also for readers without ownership."""
    if row.get("dispatch") is not None:
        raise ValueError("manual worker commands cannot change dispatcher workers")
    task: dict[str, Any] = object_value(worker_slots.record(row, child, worker))
    if (
        not task.get("delegated")
        or task.get("agent") != "codex"
        or not isinstance(task.get("delegation_id"), str)
        or not re.fullmatch(r"[0-9a-f]{32}", task["delegation_id"])
        or not isinstance(task.get("worktree"), str)
        or not task["worktree"]
        or not isinstance(task.get("branch"), str)
        or not task["branch"].startswith("codex/")
    ):
        raise Refusal(
            "reservation_mismatch",
            "manual worker requires the current Codex delegation reservation",
            "担当Issue・ワーカー名と現在の予約を照合する。未委任の対象は、既存PR・予約を確認したうえで委任する。",
            child=child, worker=worker, reserved=bool(task.get("delegated")),
        )
    return task


def worker_runs(task: dict[str, Any]) -> list[dict[str, Any]]:
    runs = task.get("worker_runs", [])
    if not isinstance(runs, list):
        raise ValueError("malformed private worker run records")
    for run in runs:
        if (
            not isinstance(run, dict)
            or set(run)
            not in (
                RUN_KEYS,
                RUN_KEYS | MODEL_KEYS,
                RUN_KEYS | {"preflight"},
                RUN_KEYS | MODEL_KEYS | {"preflight"},
            )
            or not isinstance(run["delegation_id"], str)
            or not re.fullmatch(r"[0-9a-f]{32}", run["delegation_id"])
            or not isinstance(run["run_dir"], str)
            or not run["run_dir"]
            or run["kind"] not in {"initial", "resume", "registered", "replacement"}
            or not isinstance(run["recorded_at"], str)
            or (
                "model" in run
                and (
                    not isinstance(run["model"], str)
                    or not run["model"]
                    or (
                        run["model_reason"] is not None
                        and (
                            not isinstance(run["model_reason"], str)
                            or not run["model_reason"].strip()
                        )
                    )
                )
            )
        ):
            raise ValueError("malformed private worker run records")
        if "preflight" in run:
            worker_preflight.validate_snapshot(run["preflight"])
        try:
            stamp = datetime.fromisoformat(run["recorded_at"])
            if stamp.utcoffset() != UTC.utcoffset(stamp):
                raise ValueError("non-UTC worker run timestamp")
        except ValueError:
            raise ValueError("malformed private worker run timestamp") from None
    return runs


def run_directory(store: Store, run: dict[str, Any]) -> Path:
    path = Path(run["run_dir"])
    resolved = (Path(store.directory) / path).resolve()
    if not path.is_absolute() and not resolved.is_relative_to(
        store.directory.resolve()
    ):
        raise ValueError("private worker run escapes the parent state directory")
    return resolved


def run_directories(store: Store, task: dict[str, Any]) -> list[Path]:
    return [
        run_directory(store, run)
        for run in worker_runs(task)
        if run["delegation_id"] == task["delegation_id"]
    ]


def current_runs(session: ParentSession, task: dict[str, Any]) -> list[Path]:
    directories = run_directories(session.store, task)
    if not directories:
        raise ValueError("no recorded run for the current manual worker delegation")
    return directories


def latest_run(session: ParentSession, task: dict[str, Any]) -> Path:
    return current_runs(session, task)[-1]


def repair_for_run(task: dict[str, Any], directory: Path) -> dict[str, Any] | None:
    for attempt in task.get("repair_attempts", {}).values():
        if attempt["delegation_id"] != task["delegation_id"]:
            continue
        command = attempt["command"]
        if command[command.index("--run-dir") + 1] == str(directory):
            return object_value(attempt)
    return None


def repair_result_id(attempt: dict[str, Any], directory: Path) -> str | None:
    # The controller can stop after the runtime ends but before it saves its
    # receipt. Callers confirm the runner's termination before using this ID.
    if attempt["launch_state"] not in {"starting", "ended"}:
        return None
    return digest(
        [
            "manual-repair-result",
            attempt["delegation_id"],
            attempt["request"]["repair_id"],
            directory.name,
        ]
    )


def matching_contract(task: dict[str, Any], record: dict[str, Any]) -> None:
    contract = object_value(record.get("contract"))
    cwd = contract.get("cwd")
    if (
        contract.get("task_id") != task["delegation_id"]
        or not isinstance(cwd, str)
        or not Path(cwd).is_absolute()
        or Path(cwd).resolve() != Path(task["worktree"]).resolve()
        or contract.get("branch") != task["branch"]
    ):
        raise ValueError("runner contract does not match the current delegation")


def model_settings(task: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Read evidence, never infer a legacy run's model from today's defaults."""
    matching_contract(task, record)
    contract = object_value(record.get("contract"))
    settings: dict[str, Any] = object_value(contract.get("settings"))
    selected = object_value(settings.get("selected"))
    overrides = object_value(settings.get("overrides"))
    model = nonempty(selected.get("model"), "saved worker model")
    check_saved_implementation_model(model)
    if "repair" in contract:
        validate_repair_contract(contract)
    if (
        contract.get("mode") != "write"
        or settings.get("agent") != "codex"
        or settings.get("role") != "implementation"
        or settings.get("profile") is not None
        or selected.get("effort") != ("high" if "repair" in contract else "max")
        or overrides.get("model", model) != model
        or (task.get("model") is not None and task["model"] != model)
    ):
        raise ValueError("saved worker model/settings do not match the delegation")
    return settings


def validate_run(task: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Check every available contract; invocation alone covers an in-flight run."""
    try:
        settings = None
        for name in ("result.json", "invocation.json"):
            path = directory / name
            if path.exists() or path.is_symlink():
                record = load(path)
                if (
                    type(record.get("schema_version")) is not int
                    or record["schema_version"] != 1
                ):
                    raise ValueError("unsupported runner record")
                observed = model_settings(task, record)
                if settings is not None and settings != observed:
                    raise ValueError("conflicting saved model settings")
                settings = observed
        if settings is None:
            raise ValueError("runner records missing")
        return settings
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(
            "runner records unavailable or do not match the current delegation"
        ) from None


def validate_result(record: dict[str, Any]) -> None:
    """Check the runner's termination evidence independently of liveness."""
    result = record.get("result")
    reason, code = record.get("turn_end_reason"), record.get("exit_code")
    if (
        not SUMMARY_KEYS.issubset(record)
        or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1
        or not isinstance(record.get("run_id"), str)
        or not re.fullmatch(r"[A-Za-z0-9._-]+", record["run_id"])
        or result not in {"running", "completed", "failed"}
        or record["task_success"] is not None
        or type(record.get("cleanup_complete")) is not bool
    ):
        raise ValueError("invalid runner result evidence")
    if result == "running":
        if reason is not None or code is not None or record["cleanup_complete"]:
            raise ValueError("invalid running evidence")
    elif (
        type(code) is not int
        or not isinstance(reason, str)
        or not re.fullmatch(r"[a-z_]+", reason)
        or type(record.get("finished_at")) not in {int, float}
        or not math.isfinite(record["finished_at"])
        or (result == "completed" and (code != 0 or reason != "completed"))
        or (result == "failed" and (code == 0 or reason == "completed"))
    ):
        raise ValueError("invalid runner termination evidence")


def confirmed_result(
    task: dict[str, Any],
    directory: Path,
    proof: dict[str, Any] | None = None,
    *,
    timeout: float = INSPECT_TIMEOUT,
) -> dict[str, Any]:
    result, _ = json_record(directory / "result.json")
    validate_result(result)
    if (
        result["result"] == "running"
        or not result["cleanup_complete"]
        or result.get("run_dir") != str(directory)
    ):
        raise ValueError("runner termination or cleanup is unconfirmed")
    settings = validate_run(task, directory)
    runtime = Runtime(RUNNER)
    observed = (
        proof if proof is not None else runtime.inspect(directory, timeout=timeout)
    )
    if (
        observed["record"] != result
        or model_settings(task, result) != settings
        or not runtime.ended(observed)
    ):
        raise ValueError("runner termination or cleanup is unconfirmed")
    return result


def refused_launch_turn(
    store: Store,
    task: dict[str, Any],
    directories: list[Path],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Bind pre-start evidence to the reserved turn before releasing its slot."""
    directory = directories[-1]
    run = worker_runs(task)[-1]
    turn = worker_preflight.state(task)["turns"][-1]
    previous = directories[-2] if run["kind"] == "resume" else None
    if (
        run["delegation_id"] != task["delegation_id"]
        or run_directory(store, run) != directory
        or directory.parent
        != store.directory.resolve() / "worker-runs" / task["delegation_id"]
        or not re.fullmatch(r"[0-9a-f]{32}", directory.name)
        or run["kind"] == "registered"
        or turn.get("source") != str(directory)
        or turn.get("cancelled")
        or turn["snapshot"] != run.get("preflight")
        or result["previous_run"] != (str(previous) if previous is not None else None)
        or result["contract"].get("repair") is not None
        or "repair" in turn
        or result["prompt_sha256"] != turn["prompt_sha256"]
    ):
        raise ValueError("capacity refusal does not match the manual reservation")
    return turn


@dataclass(frozen=True)
class FollowupRecovery:
    followup: dict[str, Any]
    notice: dict[str, Any] | None


def recover_followup(
    store: Store,
    key: str,
    row: dict[str, Any],
    child: int,
    worker: str,
    *,
    proof: dict[str, Any] | None = None,
    timeout: float = INSPECT_TIMEOUT,
) -> FollowupRecovery | None:
    """Settle an abandoned follow-up using the latest run's terminal evidence."""
    try:
        task = worker_slots.record(row, child, worker)
        followup = worker_followup.current(task)
        if (
            row.get("dispatch") is not None
            or dispatcher_owned(row)
            or followup is None
            or followup["state"] not in worker_followup.ACTIVE
            or not worker_followup.inherited_owner(row, followup)
        ):
            return None
        require_launcher_exited({"process": followup["process"]})
        reserved_task(row, child, worker)
        directories = run_directories(store, task)
        if not directories or followup["run_dir"] != str(directories[-1]):
            return None
        directory = directories[-1]
        result = confirmed_result(task, directory, proof, timeout=timeout)
        capacity_reason = capacity_refusal(result)
        previous_ended = None
        turn = None
        if result["turn_end_reason"] == "capacity_blocked":
            if not capacity_reason or followup["state"] != "running":
                return None
            turn = refused_launch_turn(store, task, directories, result)
            if len(directories) > 1:
                confirmed_result(task, directories[-2], timeout=timeout)
                previous_ended = {
                    "delegation_id": task["delegation_id"],
                    "evidence": "Common runner confirmed termination and cleanup.",
                }
    except (
        OSError,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        OverflowError,
        subprocess.SubprocessError,
    ):
        return None

    with store.operation(key), store.locked():
        current = store.parents.get(key, {})
        target = worker_slots.record(current, child, worker)
        if (
            notification_owners.assignment(current)
            != notification_owners.assignment(row)
            or current.get("dispatch") is not None
            or dispatcher_owned(current)
            or target != task
            or not worker_followup.inherited_owner(current, followup)
        ):
            return None
        try:
            latest, _ = json_record(directory / "result.json")
        except (ValueError, OverflowError):
            return None
        if latest != result:
            return None
        recovered = target["manual_followup"]
        if turn is not None and capacity_reason is not None:
            rollback_launch(
                store,
                target,
                directory,
                code=REFUSED,
                stderr=capacity_reason.encode(),
                reason="capacity_blocked",
                evidence="Common runner confirmed the worker was not started.",
                previous_ended=previous_ended,
                capacity_reason=capacity_reason,
            )
            worker_logs.reject_unstarted(turn.get("log", {}).get("journal"), directory)
        else:
            if worker_runs(target)[-1]["kind"] == "replacement" and result.get(
                "runtime", {}
            ).get("session_id"):
                worker_preflight.bind_runtime(
                    target["preflight"], result, directory=directory
                )
            worker_followup.finish_orphan(recovered, directory, result["exit_code"])
            target["worker_ended"] = {
                "delegation_id": task["delegation_id"],
                "evidence": "Common runner confirmed termination and cleanup.",
            }
            if target.get("manual_launcher", {}).get("directory") == str(directory):
                target.pop("manual_launcher")
        notice = worker_followup.terminal_notice(
            current, recovered, child, worker, recovered=True
        )
        store.save()
    return FollowupRecovery(recovered, notice)


def append_run(
    session: ParentSession,
    task: dict[str, Any],
    directory: Path,
    kind: str,
    model: str,
    model_reason: str | None,
    turn: dict[str, Any] | None = None,
    *,
    persist: bool = True,
) -> None:
    root = session.store.directory.resolve()
    path = directory.resolve()
    stored = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    task["worker_runs"] = [
        *worker_runs(task),
        {
            "delegation_id": task["delegation_id"],
            "run_dir": stored,
            "kind": kind,
            "recorded_at": datetime.now(UTC).isoformat(),
            "model": model,
            "model_reason": model_reason,
            **({"preflight": turn} if turn is not None else {}),
        },
    ]
    task.update(model=model, model_reason=model_reason)
    if persist:
        session.store.save()


def record_worker_run(
    session: ParentSession, child: int, directory: Path
) -> dict[str, Any]:
    task = current_task(session, child)
    path = directory.resolve()
    settings = validate_run(task, path)
    model = settings["selected"]["model"]
    reason = task.get("model_reason")
    if not any(
        r["delegation_id"] == task["delegation_id"]
        and run_directory(session.store, r) == path
        for r in worker_runs(task)
    ):
        worker_followup.check_admission(session.row, task, None)
        append_run(session, task, path, "registered", model, reason)
    else:
        task.update(model=model, model_reason=reason)
        session.store.save()
    return {
        "child": child,
        "delegation_id": task["delegation_id"],
        "result": "recorded",
    }


def require_creating_worker_result(
    session: ParentSession,
    child: int,
    pr: int,
    directory: Path,
    record: dict[str, Any],
    head: str,
) -> None:
    """Match the original delegated turn and its captured result to this PR."""
    from worker_logs.reconciliation import worker_paths, worker_row

    repo = session.gh.repo
    matches = []
    for path in worker_paths(
        repo, session.parent, state_dir=session.store.directory, issue=child
    ):
        row = worker_row(path, repo)
        if row["source"].get("run_directory") == str(directory):
            matches.append(row)
    reason = "no saved worker delegation and PR result for the current Issue and HEAD"
    if len(matches) != 1:
        raise ValueError(reason)
    source = matches[0]["source"]
    receipt = matches[0].get("receipt") or {}
    contract = record["contract"]
    if (
        source["parent"] != session.parent
        or source["issue"] != child
        or source.get("phase") != "implementing"
        or source.get("task_id") != contract["task_id"]
        or source.get("worktree") != contract["cwd"]
        or source.get("worker_branch") != contract["branch"]
        or source.get("prompt_sha256") != record.get("prompt_sha256")
        or receipt.get("record") != record
        or receipt.get("head_at_finish") != head
    ):
        raise ValueError(reason)
    final = (directory / "final.md").read_bytes().decode("utf-8")
    pr_url = re.escape(f"https://github.com/{repo}/pull/{pr}")
    # Require an explicit PR and full HEAD in the saved result, as the log
    # receipt may have been recovered after the worktree was reused.
    if (
        final != receipt.get("final")
        or hashlib.sha256(final.encode()).hexdigest() != receipt.get("final_sha256")
        or not re.search(rf"(?<![\w/]){pr_url}(?![\w/-])", final, re.I)
        or not re.search(rf"(?<![a-f0-9]){head}(?![a-f0-9])", final)
    ):
        raise ValueError(reason)


def record_existing_pr_worker(
    session: ParentSession, child: int, number: int, directory: Path
) -> dict[str, Any]:
    """Register an ended manual runner on a closing PR's existing checkout."""
    from .review_handoff import require_followup_ended
    from .work_targets import require_separate_self_prs

    row = session.agreed()
    if row.get("dispatch") is not None or session.worker != worker_slots.PRIMARY:
        raise ValueError("existing PR registration requires a manual primary worker")
    auth = authorization(session)
    session.gh.targeted_history = True
    parent, items = session.work_items()
    item = items.get(child)
    previous = session.worker_task(child)
    if item is None:
        raise ValueError("existing PR worker requires a current work Issue")
    if (
        child_stopped(item.body, previous.get("stopped", False))
        or "needs-human" in item.labels
    ):
        raise ValueError(f"Issue #{child} is stopped or requires a human decision")
    require_followup_ended(row, child)
    path = directory.resolve(strict=True)
    if previous.get("delegated") and (
        previous.get("adopted_pr") != number or latest_run(session, previous) != path
    ):
        raise ValueError("a different worker is already registered for the issue")

    def observe_pr() -> dict[str, Any]:
        pr = object_value(session.gh.get(f"repos/{session.gh.repo}/pulls/{number}"))
        repo = session.gh.repo.casefold()
        refs = closing_references(pr.get("body") or "", repo)
        closing = {n for name, n in refs if name == repo}
        if (
            pr.get("number") != number
            or pr.get("state") != "open"
            or pr.get("merged")
            or child not in closing
            or closing - items.keys()
            or any(name != repo for name, _ in refs)
            or any(
                pr[side]["repo"]["full_name"].casefold() != repo
                for side in ("head", "base")
            )
        ):
            raise ValueError(
                "existing PR must be open, same-repository and close the work Issue"
            )
        require_separate_self_prs(parent, [pr], session.gh.repo)
        return pr

    pr = observe_pr()
    with session.gh.io_scope():
        runner = Runtime(RUNNER)
        proof = runner.inspect(path)
        record = proof["record"]
        if (
            not runner.ended(proof)
            or record.get("result") != "completed"
            or record.get("recovery_error")
        ):
            raise ValueError("creating worker termination and cleanup are unconfirmed")
        contract = object_value(record["contract"])
        branch = nonempty(contract.get("branch"), "creating worker branch")
        tree = Path(nonempty(contract.get("cwd"), "creating worker worktree"))
        delegation = nonempty(contract.get("task_id"), "creating worker task ID")
        if (
            not tree.is_absolute()
            or not branch.startswith("codex/")
            or not re.fullmatch(r"[0-9a-f]{32}", delegation)
            or branch != pr["head"]["ref"]
        ):
            raise ValueError(
                "runner contract does not match the existing PR branch or task"
            )
        validate_worktree(tree, branch)
        head = git("rev-parse", "HEAD", cwd=tree).decode().strip()
        if head != pr["head"]["sha"]:
            raise ValueError("creating worker worktree HEAD differs from the PR HEAD")
        saved = saved_session(record)
        if (
            Path(saved["latest_run"]).resolve() != path
            or saved["session_id"]
            != worker_preflight.runtime_binding(record)["session_id"]
        ):
            raise ValueError("creating worker run is not the current saved session")
        require_creating_worker_result(session, child, number, path, record, head)
        base = git("merge-base", pr["base"]["sha"], head, cwd=tree).decode().strip()
        task = {
            **previous,
            "agent": "codex",
            "branch": branch,
            "worktree": str(tree.resolve()),
            "base_commit": base,
            "delegated": True,
            "delegation_id": delegation,
            "dependencies": previous.get("dependencies", dependencies(item.body)),
            "authorization": auth,
            "requirements_sha256": digest(requirement_body(item.body)),
            "adopted_pr": number,
        }
        settings = validate_run(task, path)
        if previous.get("delegated") and any(
            task[key] != previous[key]
            for key in ("delegation_id", "branch", "worktree")
        ):
            raise ValueError("creating worker no longer matches the saved registration")

    with session.gh.fresh_reads():
        current_pr = observe_pr()
        current_item = session.work_items()[1].get(child)
        if (
            any(pr[k] != current_pr[k] for k in ("head", "base", "body"))
            or authorization(session) != auth
            or current_item is None
            or requirement_body(current_item.body) != requirement_body(item.body)
            or "needs-human" in current_item.labels
        ):
            raise ValueError("creating worker inputs changed during registration")
    session.require_unclaimed_worker_location(
        child, branch, tree, delegation=delegation
    )
    if not previous.get("delegated"):
        append_run(
            session,
            task,
            path,
            "registered",
            settings["selected"]["model"],
            None,
            persist=False,
        )
        task["worker_ended"] = {
            "delegation_id": delegation,
            "evidence": "Existing PR worktree and completed common runner were verified.",
        }
        row["tasks"][str(child)] = task
        session.store.save()
    return {
        "child": child,
        "pr": number,
        "delegation_id": delegation,
        "result": "recorded",
    }


def saved_session(record: dict[str, Any]) -> dict[str, Any]:
    """Read the runner's own latest-run/session receipt without repairing it."""
    try:
        root = Path(nonempty(record.get("session_root"), "session root"))
        if not root.is_absolute():
            raise ValueError("relative session root")
        value: dict[str, Any] = load(root / "session.json")
        if (
            type(value.get("schema_version")) is not int
            or value["schema_version"] != 1
            or "session_id" not in value
            or (
                value["session_id"] is not None
                and (
                    not isinstance(value["session_id"], str)
                    or not value["session_id"].strip()
                )
            )
            or not Path(nonempty(value.get("latest_run"), "latest run")).is_absolute()
        ):
            raise ValueError("invalid session receipt")
        return value
    except (OSError, ValueError, TypeError):
        raise ValueError(
            "saved worker session metadata is unavailable or malformed"
        ) from None


def termination_reference(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    raw = (directory / "result.json").read_bytes()
    if json.loads(raw, object_pairs_hook=unique_object) != record:
        raise ValueError("worker termination evidence changed during inspection")
    return {
        "directory": str(directory),
        "run_id": record["run_id"],
        "result_sha256": hashlib.sha256(raw).hexdigest(),
        "termination": {
            key: record.get(key)
            for key in (
                "result",
                "turn_end_reason",
                "cleanup_complete",
                "finished_at",
                "runner_lost",
                "recovery_error",
                "cleanup_confirmation",
            )
        },
    }


def replacement_evidence(
    session: ParentSession, task: dict[str, Any], evidence: str | None
) -> dict[str, Any]:
    """Authorize a new session from terminal, unrecoverable lineage evidence.

    A separately registered takeover is retained as historical work. It cannot
    supply the saved instruction or make a resumable lineage replaceable.
    """
    evidence = nonempty(evidence, "session replacement restart evidence")
    entries = [
        r for r in worker_runs(task) if r["delegation_id"] == task["delegation_id"]
    ]
    directories = current_runs(session, task)
    value = worker_preflight.state(task)
    retry = None
    if (
        value["schema_version"] == 3
        and value["turns"]
        and all(t.get("cancelled") for t in value["turns"])
        and value["session_replacements"][-1].get("cancelled")
    ):
        retry = value["session_replacements"][-1]
        turn = None
        source = Path(
            nonempty(retry["from_run"].get("directory"), "saved replacement source")
        )
    else:
        turn = worker_preflight.result_turn(task)
        source = Path(turn["source"]) if turn is not None else directories[-1]
    if source not in directories:
        raise ValueError("saved worker turn has no registered run for replacement")
    source_index = directories.index(source)
    if any(
        r["kind"] != "registered" or "preflight" in r
        for r in entries[source_index + 1 :]
    ):
        raise ValueError("replacement source is not the latest saved worker turn")
    runtime = Runtime(RUNNER)
    records = []
    for directory in directories:
        validate_run(task, directory)
        proof = runtime.inspect(directory)
        if not runtime.ended(proof):
            raise ValueError(
                "worker termination and cleanup must be confirmed before session replacement"
            )
        records.append(proof["record"])
    record = records[source_index]
    source_reference = termination_reference(source, record)
    if retry is not None and source_reference != retry["from_run"]:
        raise ValueError("saved replacement source changed after rejected launch")
    saved = saved_session(record)
    if Path(saved["latest_run"]).resolve() != source:
        raise ValueError("replacement source is not the latest session run")
    if record.get("runner_lost"):
        from lib.agent_runtime_impl import validate_cleanup_confirmation

        confirmation = record.get("cleanup_confirmation")
        if not isinstance(confirmation, dict):
            raise ValueError("saved worker cleanup confirmation is missing")
        validate_cleanup_confirmation(confirmation, record)
    session_id = object_value(record.get("runtime")).get("session_id")
    if session_id is not None:
        session_id = nonempty(session_id, "saved worker session")
    if session_id is not None and saved["session_id"] not in (None, session_id):
        raise ValueError("saved worker session metadata conflicts with its runtime")
    binding = {
        "contract_sha256": digest(session_contract(record["contract"])),
        "session_id": session_id or saved["session_id"],
    }
    if binding["session_id"] is None and value["runtime"] is not None:
        binding["session_id"] = value["runtime"]["session_id"]
    legacy = {**binding, "contract_sha256": digest(record["contract"])}
    if value["runtime"] is not None and value["runtime"] not in (binding, legacy):
        raise ValueError("replacement source differs from the planning lineage")
    if turn is not None and record.get("prompt_sha256") != turn.get("prompt_sha256"):
        raise ValueError("replacement source does not match the saved worker turn")
    recovery_error = record.get("recovery_error")
    if recovery_error is not None:
        nonempty(recovery_error, "saved recovery error")
    if recovery_error:
        reason = "recovery_error"
    elif saved["session_id"] is None:
        reason = "missing_session_id"
    else:
        raise ValueError(
            "no saved non-resumable session evidence; inspect recovery or use --resume"
        )
    for registered in records[source_index + 1 :]:
        registered_session = saved_session(registered)
        latest = Path(registered_session["latest_run"]).resolve()
        if latest not in directories[source_index + 1 :]:
            raise ValueError("registered takeover is not the latest session run")
        last_record = records[directories.index(latest)]
        if (
            Path(last_record["session_root"]).resolve()
            != Path(registered["session_root"]).resolve()
        ):
            raise ValueError(
                "registered takeover session metadata conflicts with its latest run"
            )
        registered_id = object_value(registered.get("runtime")).get("session_id")
        if (
            registered_id is not None
            and registered_id != registered_session["session_id"]
        ):
            raise ValueError(
                "registered takeover session metadata conflicts with its runtime"
            )
        if session_contract(registered["contract"]) != session_contract(
            record["contract"]
        ):
            raise ValueError(
                "registered takeover contract differs from the planning lineage"
            )
        if binding["session_id"] is not None and registered_id == binding["session_id"]:
            raise ValueError(
                "registered continuation belongs to the old session; inspect its latest run"
            )
    return {
        "replacement_id": uuid.uuid4().hex,
        "recorded_at": datetime.now(UTC).isoformat(),
        "reason": reason,
        "restart_evidence": evidence,
        "from_run": source_reference,
        "from_runtime": binding,
        "previous_runtime": copy.deepcopy(value["runtime"]),
        "registered_runs": [
            termination_reference(directory, registered)
            for directory, registered in zip(
                directories[source_index + 1 :],
                records[source_index + 1 :],
                strict=True,
            )
        ],
        "to_runtime": None,
    }


@dataclass(frozen=True)
class PreparedRun:
    launch: ChildCommand
    delegation: str
    instruction: str
    log: tuple[str, PreparedInstruction] | None = None
    previous_result_id: str | None = None


def capture_run(
    session: ParentSession, child: int, body: str, instruction: PreparedInstruction
) -> None:
    phase = session.worker_task(child)["preflight"]
    # Log capture annotates legacy turns. Preserve replaced lineages.
    old_turns = (
        copy.deepcopy(phase["turns"][:-1])
        if phase.get("session_replacements")
        else None
    )
    with session.unlocked() as external:
        worker_logs.capture(external, child, body, instruction)
    if old_turns is not None:
        phase["turns"][:-1] = old_turns


def prepare_run(
    session: ParentSession,
    child: int,
    prompt: Path | None,
    resume: bool,
    restart_evidence: str | None,
    model: str | None = None,
    model_reason: str | None = None,
    additional: str | None = None,
    planning: bool = False,
    replace_session: bool = False,
    repair: dict[str, Any] | None = None,
    automatic: str | None = None,
    *,
    persist: bool = True,
) -> PreparedRun:
    task = current_task(session, child)
    worker_followup.check_admission(session.row, task, automatic)
    if automatic is not None:
        followup = worker_followup.current(task)
        assert followup is not None
        if str(latest_run(session, task)) != followup["run_dir"]:
            raise ValueError("automatic resume source is no longer the latest run")
        if any(
            not d["invalidated"] and d["delivered_turn_id"] is None
            for d in worker_preflight.state(task)["decisions"]
        ):
            raise ValueError(
                "automatic resume cannot deliver a pending parent decision"
            )
        if task.get("stopped") or session.row["tasks"][str(child)].get("stopped"):
            raise ValueError("worker follow-up was stopped")
        if not task.get("worker_ended"):
            raise ValueError("automatic resume requires saved worker-end evidence")
        # The parent operation lock serializes admission and the slot claim.
        # Check local capacity before doing GitHub preflight for a busy parent.
        policy = launch_policy(session.row.get("launch_policy", DEFAULT_LAUNCH_POLICY))
        limit = policy["max_parallel_children"]
        if (
            limit is not None
            and len(active_reservations(session.row["tasks"])) >= limit
        ):
            raise WorkerCapacityUnavailable("implementation reservation limit reached")
    if repair is not None:
        validate_repair_request(repair)
        if (
            not resume
            or planning
            or replace_session
            or prompt is None
            or additional is not None
        ):
            raise ValueError("repair requires resume and a failure/gate prompt only")
        saved = task.get("repair_attempts", {}).get(repair["repair_id"])
        if saved is not None:
            if (
                saved["request"] != repair
                or saved["delegation_id"] != task["delegation_id"]
                or saved["details_sha256"]
                != hashlib.sha256(read_original(prompt).encode("utf-8")).hexdigest()
            ):
                raise ValueError(
                    "repair ID is already bound to another request/delegation"
                )
            implementation_model(model, previous=task["model"])
            if saved["launch_state"] not in {
                "cancelled_unstarted",
                "capacity_deferred",
            }:
                return PreparedRun(
                    ChildCommand(list(saved["command"])),
                    task["delegation_id"],
                    saved["instruction"],
                )
            command = saved["command"]
            if (
                str(latest_run(session, task))
                != command[command.index("--resume-from") + 1]
            ):
                raise ValueError("repair retry must resume the same worker run")
    if replace_session and resume:
        raise ValueError("--replace-session and --resume are mutually exclusive")
    if replace_session:
        nonempty(restart_evidence, "session replacement restart evidence")
        if prompt is None:
            raise ValueError("session replacement requires --prompt-file")
    continuation = resume or replace_session
    worker_preflight.observe(session, child, persist=True)
    session.agreed()
    parent, items = session.work_items()
    if child not in items:
        raise ValueError(
            "manual worker requires a direct child or the standalone issue"
        )
    from .adopted_tasks import check_task_adoptions

    check_task_adoptions(session.gh, parent.body)
    check_task_adoptions(session.gh, items[child].body)
    try:
        instruction = read_original(prompt) if prompt is not None else None
    except OSError:
        raise ValueError("worker instruction file unavailable") from None
    instruction_digest = (
        hashlib.sha256(instruction.encode("utf-8")).hexdigest()
        if instruction is not None
        else None
    )
    ended = task.get("worker_ended")
    retry_unstarted = bool(task.get("launch_failures")) and not any(
        r["delegation_id"] == task["delegation_id"] for r in worker_runs(task)
    )
    if ended and not continuation and not retry_unstarted:
        raise ValueError(
            "ended delegation requires an explicit resume with restart evidence"
        )
    plan = session.launch_plan(restart_child=child)
    if ended and automatic is None:
        limit = plan["policy"]["max_parallel_children"]
        if limit is not None and len(plan["active_reservations"]) >= limit:
            raise ValueError("implementation reservation limit reached")
    planned = next(t for t in plan["tasks"] if t["child"] == child)
    reasons = [
        r
        for r in planned["reasons"]
        if not (
            (
                (
                    session.worker != "primary"
                    or task.get("astra_handoff", {}).get("to") == task["delegation_id"]
                )
                and r["code"] == "existing_pr"
            )
            or continuation
            and r["code"] in {"existing_pr", "completed", "parent_closed"}
            or automatic is not None
            and r["code"] == "parallel_limit"
        )
    ]
    if reasons:
        raise ValueError(
            "manual worker is blocked: " + "; ".join(r["message"] for r in reasons)
        )
    migration = task.get("astra_handoff", {}).get("to") == task["delegation_id"]
    if (continuation or migration) and session.worker == "primary":
        worker_prs.require_current_pr(
            session.gh.repo,
            child,
            task["branch"],
            session.gh.pulls({child}),
            repair_pr=repair["pr"] if repair else None,
        )
    with session.gh.io_scope():
        validate_worktree(Path(task["worktree"]), task["branch"])
        for base in planned["stacked_on"]:
            git(
                "merge-base",
                "--is-ancestor",
                base["head_sha"],
                "HEAD",
                cwd=Path(task["worktree"]),
            )
    previous: Path | None = None
    previous_result_id = None
    previous_record = None
    replacement = None
    runner_model: str | None
    unstarted_migration = bool(
        worker_preflight.state(task).get("migration_unstarted")
    ) and not any(
        r["delegation_id"] == task["delegation_id"] for r in worker_runs(task)
    )
    if not continuation or (unstarted_migration and not replace_session):
        if any(r["delegation_id"] == task["delegation_id"] for r in worker_runs(task)):
            raise ValueError("worker already has a run; inspect it and use --resume")
        if restart_evidence is not None and not resume:
            raise ValueError("restart evidence requires --resume")
        model = implementation_model(model)
        if model_reason is None:
            model_reason = "通常の実装として agents.conf の既定モデルを選択。"
        runner_model = model
    else:
        directories = current_runs(session, task)
        previous = directories[-1]
        with session.gh.io_scope():
            settings = validate_run(task, previous)
        model = implementation_model(model, previous=settings["selected"]["model"])
        if replace_session:
            # The delegation keeps its model, but a replacement starts a new session.
            implementation_model(model)
        # A legacy default run has no model override. Adding one would change
        # the runner's frozen selection_sources/overrides even for the same model.
        runner_model = settings["overrides"].get("model")
        if model_reason is None:
            model_reason = task.get("model_reason")
        with session.gh.io_scope():
            proof = Runtime(RUNNER).inspect(previous)
        previous_record = proof["record"]
        if model_settings(task, proof["record"]) != settings:
            raise ValueError("saved model settings changed during inspection")
        if not Runtime(RUNNER).ended(proof):
            raise ValueError(
                "worker termination and cleanup must be confirmed before resume"
            )
        if (source_repair := repair_for_run(task, previous)) and (
            previous_record["contract"].get("repair") != source_repair["request"]
        ):
            raise ValueError("repair runtime does not match the saved request")
        if resume and previous_record.get("recovery_error"):
            raise ValueError(
                "previous turn evidence is unconfirmed; inspect stop recovery or use --replace-session"
            )
        if replace_session:
            with session.gh.io_scope():
                replacement = replacement_evidence(session, task, restart_evidence)
            current_settings = resolve(
                DEFAULT_CONFIG, "codex", None, runner_model, None, "write"
            )
            if (
                execution_contract({"settings": current_settings})["settings"]
                != session_contract(previous_record["contract"])["settings"]
            ):
                raise ValueError(
                    "current worker settings differ from the saved replacement contract"
                )
        if automatic is None and repair is None:
            source = (
                Path(replacement["from_run"]["directory"]) if replacement else previous
            )
            previous_result_id = worker_notifications.for_run(
                session.row,
                session.session,
                child,
                session.worker,
                worker_followup.for_run(task, directories, directories.index(source)),
                source,
            )
        if replace_session:
            previous = None
            previous_record = None
    directory = (
        session.store.directory
        / "worker-runs"
        / task["delegation_id"]
        / uuid.uuid4().hex
    )
    args = []
    if previous is not None:
        args += ["resume", "--resume-from", str(previous)]
    args += [
        "--role",
        "implementation",
        "--mode",
        "write",
        "--task-id",
        task["delegation_id"],
        "--cwd",
        task["worktree"],
        "--branch",
        task["branch"],
        # The same standard instruction as managed workers, sent on stdin.
        "--prompt-file",
        "-",
        "--run-dir",
        str(directory),
    ]
    if runner_model is not None:
        args += ["--model", runner_model]
    if repair is not None:
        if previous is None:
            raise ValueError("repair requires the creating worker's existing runtime")
        args += [
            "--repair-id",
            repair["repair_id"],
            "--repair-pr",
            str(repair["pr"]),
            "--effort",
            "high",
            "--timeout",
            str(MANUAL_REPAIR_TIMEOUT),
        ]
        instruction = repair_instruction(repair, original_text(instruction))
    launch = runner_command(RUNNER, *args)
    if model_reason is not None:
        model_reason = nonempty(model_reason, "model selection reason")
    if replacement is not None:
        replacement["to_run"] = str(directory.resolve())
    phase, instruction = worker_preflight.prepare_turn(
        session,
        child,
        instruction,
        resume=continuation,
        additional=additional,
        previous_record=previous_record,
        planning=planning,
        replacement=replacement,
        previous_directory=previous,
    )
    if repair is not None:
        if phase["phase"] != "implementing":
            raise ValueError("repair requires an implementation turn")
        phase["turns"][-1]["repair"] = dict(repair)
    with session.gh.io_scope():
        turn = worker_preflight.commit_turn(task, phase, directory)
    prepared_instruction = prepare_instruction(
        session.parent,
        child,
        Path(task["worktree"]),
        task["branch"],
        items[child].body,
        instruction,
        turn,
        worker=session.worker,
    )
    text = prepared_instruction.text
    if persist:
        require_runner_environment()
        capture_run(session, child, items[child].body, prepared_instruction)
    task["preflight"]["turns"][-1]["prompt_sha256"] = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
    # Claim a released slot and save the run in one transaction, before execution.
    if ended:
        task.pop("worker_ended")
    if restart_evidence is not None:
        task["restart_evidence"] = nonempty(restart_evidence, "restart evidence")
    task.update(
        authorization=authorization(session),
        requirements_sha256=phase["context"]["requirements"],
    )
    if repair is not None:
        task.setdefault("repair_attempts", {})[repair["repair_id"]] = {
            "request": dict(repair),
            "delegation_id": task["delegation_id"],
            "command": launch.argv,
            "instruction": text,
            "details_sha256": instruction_digest,
            "launch_state": "reserved",
        }
    else:
        worker_followup.reserve(session.row, task, directory, automatic, turn["phase"])
    append_run(
        session,
        task,
        directory,
        "replacement"
        if replace_session
        else "resume"
        if previous is not None
        else "initial",
        model,
        model_reason,
        turn,
        persist=persist,
    )
    return PreparedRun(
        launch,
        task["delegation_id"],
        text,
        (items[child].body, prepared_instruction) if not persist else None,
        previous_result_id,
    )


def rollback_launch(
    store: Store,
    task: dict[str, Any],
    directory: Path,
    *,
    code: int | None,
    stderr: bytes,
    reason: str,
    evidence: str,
    previous_ended: dict[str, Any] | None = None,
    capacity_reason: str | None = None,
) -> None:
    runs = worker_runs(task)
    phase = worker_preflight.state(task)
    turn = phase["turns"][-1]
    turn["cancelled"] = True
    if runs[-1]["kind"] == "replacement":
        replacement = phase["session_replacements"][-1]
        replacement["cancelled"] = True
        phase["runtime"] = replacement["previous_runtime"]
    for decision in phase["decisions"]:
        if decision["delivered_turn_id"] == turn["snapshot"]["turn_id"]:
            decision["delivered_turn_id"] = None
    failure = directory.parent / "rejected" / directory.name
    failure.mkdir(parents=True, exist_ok=True, mode=0o700)
    (failure / "stderr.txt").write_bytes(stderr)
    task["worker_runs"] = runs[:-1]
    task.setdefault("launch_failures", []).append(
        {
            "attempt": directory.name,
            "exit_code": code,
            "stderr_file": str(failure / "stderr.txt"),
            **(
                {"runtime_dir": str(directory), "reason": capacity_reason}
                if capacity_reason
                else {}
            ),
        }
    )
    if not task.get("worker_ended"):
        if previous_ended is not None:
            task["worker_ended"] = previous_ended
        elif capacity_reason is None:
            task["worker_ended"] = {
                "delegation_id": task["delegation_id"],
                "evidence": evidence,
            }
    if task.get("manual_launcher", {}).get("directory") == str(directory):
        task.pop("manual_launcher")
    followup = worker_followup.current(task)
    if followup and followup["run_dir"] == str(directory):
        automatic = followup["id"] != directory.name
        previous = (
            run_directory(store, runs[-2])
            if automatic
            and len(runs) > 1
            and runs[-2]["delegation_id"] == task["delegation_id"]
            else None
        )
        if capacity_reason:
            reason = "capacity_blocked"
        elif automatic:
            reason += ": " + stderr.decode(errors="replace")
        worker_followup.reject_reserved_launch(
            followup, directory, previous, automatic=automatic, reason=reason
        )


def directory_absent(directory: Path) -> bool:
    try:
        directory.lstat()
    except FileNotFoundError:
        return True
    return False


def require_launcher_exited(launcher: dict[str, Any]) -> None:
    process = launcher.get("process")
    # A fast-exiting launcher may already be gone before /proc is sampled.
    reaped = type(launcher.get("exit_code")) is int
    unknown = "manual launcher liveness is unconfirmed"
    if process is None and reaped:
        return
    if (
        not isinstance(process, dict)
        or set(process) != {"pid", "start_ticks", "boot_id"}
        or type(process.get("pid")) is not int
        or process["pid"] <= 0
        or not isinstance(process.get("start_ticks"), str)
        or not process["start_ticks"].isascii()
        or not process["start_ticks"].isdecimal()
        or not isinstance(process.get("boot_id"), str)
        or not process["boot_id"]
    ):
        raise ValueError(unknown)
    pid = process["pid"]
    try:
        observed = process_identity(pid)
        if observed is None and not reaped:
            # A missing /proc observation alone can also mean a hidden PID.
            os.kill(pid, 0)
    except ProcessLookupError:
        return
    except (OSError, ValueError, IndexError, OverflowError):
        raise ValueError(unknown) from None
    if observed is None and not reaped:
        raise ValueError(unknown)
    if observed == process:
        raise ValueError("manual launcher is still alive")


def cancel_worker_launch(
    session: ParentSession, child: int, directory: Path
) -> dict[str, Any]:
    """Cancel the latest manual reservation while holding the parent operation lock."""
    task = current_task(session, child)
    directory = directory.absolute()
    runs = worker_runs(task)
    if (
        not runs
        or runs[-1]["delegation_id"] != task["delegation_id"]
        or runs[-1]["kind"] == "registered"
        or (session.store.directory / runs[-1]["run_dir"]) != directory
        or directory.parent
        != session.store.directory / "worker-runs" / task["delegation_id"]
        or directory.parent.resolve() != directory.parent
        or not re.fullmatch(r"[0-9a-f]{32}", directory.name)
    ):
        raise ValueError("--run-dir must match the latest manual launch reservation")
    phase = worker_preflight.state(task)
    turns = phase["turns"]
    if (
        not turns
        or turns[-1].get("source") != str(directory)
        or turns[-1].get("cancelled")
        or turns[-1]["snapshot"] != runs[-1].get("preflight")
    ):
        raise ValueError("no matching manual worker turn to cancel")
    attempt = repair_for_run(task, directory)
    launcher = object_value(task.get("manual_launcher", {}))
    unclaimed = unclaimed_repair(task, directory)
    if "repair" in turns[-1] and (
        attempt is None
        or attempt["request"] != turns[-1]["repair"]
        or not (
            unclaimed
            or (attempt["launch_state"] == "starting" and attempt.get("launch_claim"))
        )
    ):
        raise ValueError("no matching repair reservation to cancel")
    if not unclaimed:
        if launcher.get("directory") != str(directory):
            raise ValueError("manual launcher liveness is unconfirmed")
        require_launcher_exited(launcher)
    # The common runner creates this directory before starting the worker CLI.
    # Check after confirming exit so the launcher cannot create it later.
    if not directory_absent(directory):
        raise ValueError("run directory exists; inspect runtime and cleanup")
    log_path = turns[-1].get("log", {}).get("journal")
    log_result = worker_logs.reject_unstarted(log_path, directory)
    if log_path is not None and log_result.get("stage") != "not_started":
        raise ValueError(
            "could not confirm unstarted worker log; inspect the journal before retrying"
        )
    evidence = (
        "Repair reservation was never claimed for launch."
        if unclaimed
        else "Manual launcher exited without creating the reserved run directory."
    )
    if attempt is not None:
        attempt["launch_state"] = "cancelled_unstarted"
        attempt.pop("launch_claim", None)
        attempt.pop("claim_process", None)
    rollback_launch(
        session.store,
        task,
        directory,
        code=None if unclaimed else launcher.get("exit_code"),
        stderr=evidence.encode(),
        reason="cancelled_unstarted",
        evidence=evidence,
    )
    session.store.save()
    return {
        "child": child,
        "worker": session.worker,
        "delegation_id": task["delegation_id"],
        "result": "cancelled_unstarted",
        "log_publication": log_result,
    }


def unclaimed_repair(task: dict[str, Any], directory: Path) -> bool:
    attempt = repair_for_run(task, directory)
    return bool(
        attempt
        and attempt["delegation_id"] == task["delegation_id"]
        and attempt["launch_state"] == "reserved"
        and not attempt.get("launch_claim")
        and not attempt.get("claim_process")
        and task.get("manual_launcher", {}).get("directory") != str(directory)
        and directory_absent(directory)
    )


def run_worker(
    gh: GitHub,
    store: Store,
    parent: int,
    identity: str,
    *,
    child: int,
    prompt: Path | None,
    resume: bool,
    base_ref: str | None = None,
    restart_evidence: str | None,
    model: str | None = None,
    model_reason: str | None = None,
    additional: str | None = None,
    planning: bool = False,
    replace_session: bool = False,
    repair: dict[str, Any] | None = None,
    worker: str | None = None,
    automatic: str | None = None,
    begin_capture: Callable[[], None] | None = None,
    location: tuple[str, Path] | None = None,
    expected_generation: int | None = None,
    prepare_decision: Callable[[ParentSession], None] | None = None,
    on_reservation: Callable[[dict[str, Any]], None] | None = None,
    launch_guard: Callable[[dict[str, Any]], bool] | None = None,
) -> tuple[int, dict[str, Any]]:
    if automatic is not None and (not resume or repair or replace_session):
        raise ValueError("automatic follow-up requires a normal session resume")
    require_runner_environment()
    if repair is not None:
        gh.targeted_history = True
    announcements: list[Callable[[], None]] = []
    with store.operation(f"{gh.repo.casefold()}#{parent}"), store.locked():
        session = ParentSession(gh, store, parent, identity)
        worker = worker_slots.select(
            session.row,
            child,
            worker,
            creating=base_ref is not None or location is not None,
        )
        session.worker = worker
        if automatic is None:
            session.agreed()
        if (
            expected_generation is not None
            and session.row["generation"] != expected_generation
        ):
            raise ValueError("parent assignment changed before worker launch")
        if prepare_decision is not None:
            prepare_decision(session)
        previous_task = copy.deepcopy(session.worker_task(child))
        if base_ref is not None or location is not None:
            from .snapshot import worker_location

            if (
                session.row.get("dispatch")
                or resume
                or replace_session
                or repair
                or restart_evidence
            ):
                raise ValueError(
                    "--from is for a new manual worker; continue an existing session with --resume"
                )
            implementation_model(model)
            branch, tree = location or worker_location(parent, child, worker)
            existing = session.worker_task(child)
            if not existing.get("delegated"):
                session.delegate(
                    child,
                    "codex",
                    branch,
                    tree,
                    None,
                    None,
                    base_ref=base_ref,
                    deferred=announcements,
                )
            elif (
                existing.get("worker_runs")
                or existing.get("worktree") != str(tree)
                or existing.get("branch") != branch
            ):
                raise ValueError(
                    "worker already reserved or started; receive its result before continuing"
                )
            elif base_ref is not None:
                from .snapshot import prepare_worker_tree

                with session.gh.io_scope():
                    prepare_worker_tree(
                        tree,
                        branch,
                        base_ref,
                        store.directory,
                    )
        previous_ended = copy.deepcopy(current_task(session, child).get("worker_ended"))
        prepared = prepare_run(
            session,
            child,
            prompt,
            resume,
            restart_evidence,
            model,
            model_reason,
            additional,
            planning,
            replace_session,
            repair,
            automatic,
            persist=False,
        )
        command, delegation, instruction = (
            prepared.launch.argv,
            prepared.delegation,
            prepared.instruction,
        )
        if repair is not None:
            attempt = current_task(session, child)["repair_attempts"][
                repair["repair_id"]
            ]
            if attempt["launch_state"] != "reserved":
                return 0, repair_receipt(child, delegation, command, attempt)
        reserved_owner = {
            k: session.row[k] for k in ("session", "status", "generation")
        }
        reserved_task = copy.deepcopy(session.worker_task(child))
        reserved_run = copy.deepcopy(worker_runs(reserved_task)[-1])
        reserved_turn = copy.deepcopy(reserved_task["preflight"]["turns"][-1])
        reserved_replacement = (
            copy.deepcopy(reserved_task["preflight"]["session_replacements"][-1])
            if replace_session
            else None
        )
    committed = prepared.log is None
    log_path = reserved_turn.get("log", {}).get("journal")
    missing = object()

    def apply_reservation() -> None:
        if launch_guard is not None and not launch_guard(session.owner()):
            raise ValueError("progression_held")
        if prepared.log is None:
            return
        store.focus(session.key)
        row = session.owner()
        live = session.worker_task(child)
        changed = {
            key
            for key in previous_task.keys() | reserved_task.keys()
            if previous_task.get(key, missing) != reserved_task.get(key, missing)
        }
        if (
            any(row.get(k) != v for k, v in reserved_owner.items())
            or live.get("delegation_id") != previous_task.get("delegation_id")
            or any(
                live.get(k, missing) != previous_task.get(k, missing) for k in changed
            )
        ):
            raise RegistryConflict("worker changed before launch reservation")
        if not live.get("delegated") or live.get("worker_ended"):
            policy = launch_policy(row.get("launch_policy", DEFAULT_LAUNCH_POLICY))
            limit = policy["max_parallel_children"]
            if limit is not None and len(active_reservations(row["tasks"])) >= limit:
                raise WorkerCapacityUnavailable(
                    "implementation reservation limit reached"
                )
        primary = row["tasks"].setdefault(str(child), {})
        live = (
            primary
            if worker == "primary"
            else primary.setdefault("helpers", {}).setdefault(worker, {})
        )
        for key in changed:
            if key in reserved_task:
                live[key] = reserved_task[key]
            else:
                live.pop(key)

    def commit_reservation(admitted: bool) -> None:
        nonlocal committed, log_path
        if begin_capture is not None:
            begin_capture()
        if not admitted and not previous_task.get("delegated"):
            return
        if prepared.log is not None:
            capture_run(session, child, *prepared.log)
            turn = session.worker_task(child)["preflight"]["turns"][-1]
            reserved_turn.clear()
            reserved_turn.update(copy.deepcopy(turn))
            log_path = turn.get("log", {}).get("journal")
            store.save()
            committed = True
        if admitted and on_reservation is not None:
            on_reservation(
                {
                    "run_dir": str(run_directory(store, reserved_run)),
                    "turn_id": reserved_turn["snapshot"]["turn_id"],
                    "delegation_id": delegation,
                    "branch": reserved_task["branch"],
                    "base_commit": reserved_task.get("base_commit"),
                }
            )
        for announce in announcements:
            announce()
        from decision_logs.observations import bind_worker_task

        bind_worker_task(session.worker_task(child))

    # A foreground runner must not hold a registry or parent operation lock.
    # Bytes in both directions: the runner reads UTF-8 and the locale may not be.
    from .improvement_runtime import execute_manual

    admission = execute_manual(
        gh,
        store,
        parent,
        identity,
        child,
        prepared.launch,
        instruction,
        delegation,
        generation=reserved_owner["generation"],
        worker=worker,
        reserved_run=reserved_run,
        reserved_turn=reserved_turn,
        apply_reservation=apply_reservation,
        commit_reservation=commit_reservation,
    )
    proc = admission.completed
    code = proc.returncode if proc.returncode >= 0 else 128 - proc.returncode
    directory = Path(command[command.index("--run-dir") + 1])
    if repair is not None and admission.reused:
        with store.locked():
            session = ParentSession(gh, store, parent, identity)
            session.worker = worker
            attempt = current_task(session, child)["repair_attempts"][
                repair["repair_id"]
            ]
            return 0, repair_receipt(child, delegation, command, attempt)
    refused = None
    capacity_reason = None
    if admission.spawned and code == REFUSED and (directory / "result.json").is_file():
        saved = load(directory / "result.json")
        if reason := capacity_refusal(saved):
            runtime = Runtime(RUNNER)
            proof = runtime.inspect(directory)
            if runtime.ended(proof) and proof["record"] == saved:
                model_settings(reserved_task, saved)
                previous = (
                    command[command.index("--resume-from") + 1]
                    if "--resume-from" in command
                    else None
                )
                if (
                    saved.get("run_dir") != str(directory)
                    or saved.get("previous_run") != previous
                    or saved.get("contract", {}).get("repair") != repair
                    or saved.get("prompt_sha256")
                    != hashlib.sha256(instruction.encode("utf-8")).hexdigest()
                ):
                    raise ValueError(
                        "capacity refusal does not match the manual reservation"
                    )
                refused = {key: proof["summary"][key] for key in SUMMARY_KEYS}
                capacity_reason = reason
    if not admission.spawned or capacity_reason:
        repair_conflict = repair is not None and admission.retryable_conflict
        cancel_unstarted = repair_conflict or admission.repair_held
        if not committed:
            return code, {
                "child": child,
                "delegation_id": delegation,
                "exit_code": code,
                "launch_state": "rejected_before_start",
                "reason": proc.stderr.decode(errors="replace"),
                **(
                    {"retryable_conflict": True} if admission.retryable_conflict else {}
                ),
            }
        if repair is not None and not capacity_reason and not cancel_unstarted:
            with store.operation(f"{gh.repo.casefold()}#{parent}"), store.locked():
                store.focus(session.key)
                row = store.parents.get(session.key, {})
                current = worker_slots.record(row, child, worker)
                attempt = current["repair_attempts"][repair["repair_id"]]
                if (
                    any(row.get(k) != reserved_owner[k] for k in reserved_owner)
                    or current.get("delegation_id") != delegation
                    or worker_runs(current)[-1] != reserved_run
                    or current["preflight"]["turns"][-1] != reserved_turn
                ):
                    raise RegistryConflict(
                        "repair reservation changed after rejected launch"
                    )
                if (
                    admission.repair_claim is not None
                    and attempt.get("launch_claim") == admission.repair_claim
                ):
                    attempt["launch_state"] = "reserved"
                    attempt.pop("launch_claim")
                    attempt.pop("claim_process", None)
                elif attempt["launch_state"] != "reserved":
                    return 0, repair_receipt(child, delegation, command, attempt)
                store.save()
            failure = directory.parent / "rejected" / directory.name
            failure.mkdir(parents=True, exist_ok=True, mode=0o700)
            (failure / "stderr.txt").write_bytes(proc.stderr)
            return code, {
                **repair_receipt(child, delegation, command, attempt),
                "exit_code": code,
                "launch_state": "rejected_before_start",
                "next_action": "retry_same_operation",
                "reason": proc.stderr.decode("utf-8", errors="replace"),
            }
        with store.operation(f"{gh.repo.casefold()}#{parent}"), store.locked():
            # Roll back locally even when every GitHub request is failing. Never
            # construct ParentSession here: its login lookup is network I/O.
            store.focus(session.key)
            row = store.parents.get(session.key, {})
            current = worker_slots.record(row, child, worker)
            runs = worker_runs(current)
            turns = current.get("preflight", {}).get("turns", [])
            if (
                any(row.get(k) != reserved_owner[k] for k in reserved_owner)
                or current.get("delegation_id") != delegation
                or not runs
                or runs[-1] != reserved_run
                or not turns
                or turns[-1] != reserved_turn
                or (
                    replace_session
                    and (
                        current["preflight"]["session_replacements"][-1]
                        != reserved_replacement
                        or current["preflight"]["runtime"] is not None
                    )
                )
            ):
                raise RegistryConflict(
                    "worker reservation changed after rejected launch"
                )
            if repair is not None and (capacity_reason or cancel_unstarted):
                attempt = current["repair_attempts"][repair["repair_id"]]
                if cancel_unstarted:
                    expected_state = (
                        "reserved" if admission.repair_claim is None else "starting"
                    )
                    if (
                        attempt["launch_state"] != expected_state
                        or attempt.get("launch_claim") != admission.repair_claim
                    ):
                        return 0, repair_receipt(child, delegation, command, attempt)
                    if not directory_absent(directory):
                        raise ValueError(
                            "repair acquired runtime evidence during admission"
                        )
                elif attempt.get("launch_claim") != admission.repair_claim:
                    raise RegistryConflict(
                        "repair claim changed after capacity refusal"
                    )
                attempt["launch_state"] = (
                    "cancelled_unstarted" if cancel_unstarted else "capacity_deferred"
                )
                attempt.pop("launch_claim", None)
                attempt.pop("claim_process", None)
            rollback_launch(
                store,
                current,
                directory,
                code=code,
                stderr=proc.stderr,
                reason="rejected_before_start",
                evidence="Runtime admission rejected this attempt before Popen; no worker started.",
                previous_ended=previous_ended,
                capacity_reason=capacity_reason,
            )
            notice = worker_followup.terminal_notice(
                row, worker_followup.current(current), child, worker
            )
            store.save()
        worker_notifications.publish(
            os.environ, store, gh.repo, parent, identity, notice
        )
        log_result = worker_logs.reject_unstarted(log_path, directory)
        return code, {
            "child": child,
            "delegation_id": delegation,
            "exit_code": code,
            "runner_summary": refused,
            "launch_state": "capacity_deferred"
            if capacity_reason
            else "rejected_before_start",
            "next_action": "continue_review"
            if admission.repair_held
            else "retry_same_operation",
            "log_publication": log_result,
            **({"retryable_conflict": True} if repair_conflict else {}),
            "reason": capacity_reason
            or proc.stderr.decode(errors="replace")
            or "worker rejected before starting",
            **({"refused_run_dir": str(directory)} if capacity_reason else {}),
        }
    if directory_absent(directory):
        # Retain the reservation. The parent may cancel after checking that the
        # exact launch has exited and that its directory is still absent.
        with store.operation(session.key), store.locked():
            store.focus(session.key)
            row = store.parents.get(session.key, {})
            launcher = worker_slots.record(row, child, worker).get(
                "manual_launcher", {}
            )
            if all(
                row.get(k) == reserved_owner[k] for k in reserved_owner
            ) and launcher.get("directory") == str(directory):
                launcher["exit_code"] = code
                store.save()
        return code or 2, {
            "child": child,
            "delegation_id": delegation,
            "exit_code": code or 2,
            "run_dir": str(directory),
            "runner_summary": None,
            "launch_state": "runtime_unconfirmed",
            "next_action": "inspect_or_cancel_worker_launch",
        }
    summary = None
    if proc.stdout.strip():
        try:
            summary = object_value(
                json.loads(proc.stdout, object_pairs_hook=unique_object)
            )
            if (
                set(summary) != SUMMARY_KEYS
                or type(summary["schema_version"]) is not int
                or summary["schema_version"] != 1
                or not isinstance(summary["run_id"], str)
                or not re.fullmatch(r"[A-Za-z0-9._-]+", summary["run_id"])
                or summary["result"] not in {"completed", "failed"}
                or not isinstance(summary["turn_end_reason"], str)
                or not re.fullmatch(r"[a-z_]+", summary["turn_end_reason"])
                or type(summary["exit_code"]) is not int
                or summary["exit_code"] != code
                or summary["task_success"] is not None
            ):
                raise ValueError("invalid runner summary")
        except (ValueError, TypeError, KeyError):
            raise ValueError(
                "common runner returned an invalid summary; inspect private records"
            ) from None
    elif code == 0:
        raise ValueError("common runner returned no summary; inspect private records")
    followup = notice = None
    handled = False
    if summary is not None:
        from .review_handoff import runner_ended

        with store.operation(f"{gh.repo.casefold()}#{parent}"), store.locked():
            session = ParentSession(gh, store, parent, identity)
            session.worker = worker
            current = current_task(session, child)
            if (
                notification_owners.assignment(session.row)
                != notification_owners.assignment(reserved_owner)
                or current["delegation_id"] != delegation
                or latest_run(session, current) != directory
            ):
                raise ValueError("worker reservation changed during execution")
            runner_ended(session, child)
            if replace_session:
                proof = Runtime(RUNNER).inspect(directory)
                if proof["record"].get("runtime", {}).get("session_id"):
                    worker_preflight.bind_runtime(
                        current["preflight"], proof["record"], directory=directory
                    )
            current.pop("manual_launcher", None)
            if repair is not None:
                current["repair_attempts"][repair["repair_id"]]["launch_state"] = (
                    "ended"
                )
            else:
                followup = worker_followup.current(current)
                if followup is None:
                    raise ValueError("worker follow-up reservation missing")
                if followup["reason"] != "worker_stopped":
                    code = worker_followup.finish(followup, directory, code)
                    notice = worker_followup.terminal_notice(
                        session.row, followup, child, worker
                    )
                if summary["result"] == "completed":
                    handled = worker_notifications.mark_handled(
                        session.row, identity, prepared.previous_result_id
                    )
            store.save()
    worker_notifications.publish(os.environ, store, gh.repo, parent, identity, notice)
    if handled:
        worker_notifications.project_display(
            os.environ, store, gh.repo, parent, identity, reserved_owner["generation"]
        )
    log_result = worker_logs.finish_manual(
        log_path,
        Path(command[command.index("--run-dir") + 1]),
        RUNNER,
        owner_check=publication_owner(
            store, gh.repo, parent, identity, reserved_owner["generation"]
        ),
    )
    if followup and followup["state"] == "waiting" and automatic is None:
        from .worker_monitor import Monitor, start

        try:
            start(store, gh.repo, parent, child, worker, followup["id"])
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            monitor = Monitor(store, gh.repo, parent, child, worker, followup["id"])
            # A lost launcher response can follow a successful service claim.
            reason = f"monitor_start_failed: {exc}"
            if monitor.fail(reason, unclaimed_only=True):
                followup.update(state="error", reason=reason)
                code = 2
    return code, {
        "child": child,
        "delegation_id": delegation,
        "exit_code": code,
        "run_dir": str(directory),
        "runner_summary": summary,
        "log_publication": log_result,
        **({"followup": worker_followup.public_view(followup)} if followup else {}),
        **({"repair": dict(repair)} if repair is not None else {}),
        "final_file": str(directory / "final.md")
        if (directory / "final.md").exists()
        else None,
    }


def inspect_manual(
    session: ParentSession, child: int, *, stop: bool, result_id: str | None = None
) -> dict[str, Any]:
    """The caller holds the parent operation lock while stopping a specific run."""

    def locate(task: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
        directories = current_runs(session, task)
        indices = (
            [len(directories) - 1]
            if result_id is None
            else range(len(directories) - 1, -1, -1)
        )
        for index in indices:
            directory = directories[index]
            followup = worker_followup.for_run(task, directories, index)
            if followup is not None and followup["run_dir"] != str(directory):
                followup = None
            identifier = worker_notifications.for_run(
                session.row, session.session, child, session.worker, followup, directory
            )
            if result_id is None or result_id == identifier:
                return directory, {
                    **(
                        {"followup": worker_followup.public_view(followup)}
                        if followup
                        else {}
                    ),
                    **(
                        {
                            "worker_result_id": identifier,
                            "worker_result_generation": session.row["generation"],
                        }
                        if identifier is not None
                        else {}
                    ),
                }
        raise ValueError("worker result does not match a run of the current worker")

    with session.store.snapshot():
        task = current_task(session, child)
        directory, result_fields = locate(task)
        delegation = task["delegation_id"]
        generation = session.row["generation"]
        if not stop and directory_absent(directory):
            return {
                "child": child,
                "worker": session.worker,
                "delegation_id": delegation,
                "termination_confirmed": False,
                "result": "runtime_unconfirmed",
                "run_dir": str(directory),
                "final_file": None,
                **(
                    {
                        "next_actions": [
                            {
                                "command": "cancel-worker-launch",
                                "arguments": {
                                    "parent": session.parent,
                                    "child": child,
                                    "worker": session.worker,
                                    "run_dir": str(directory),
                                },
                            }
                        ],
                    }
                    if unclaimed_repair(task, directory)
                    else {}
                ),
                **result_fields,
            }
        validate_run(task, directory)
    runtime = Runtime(RUNNER)
    proof = runtime.inspect(directory, stop=stop)
    notice = None
    with session.store.locked() if stop else session.store.snapshot():
        task = current_task(session, child)
        observed_directory, result_fields = locate(task)
        if (
            task["delegation_id"] != delegation
            or session.row["generation"] != generation
            or observed_directory != directory
        ):
            raise RegistryConflict("manual worker changed during inspection")
        matching_contract(task, proof["record"])
        terminated = runtime.ended(proof)
        if stop and terminated:
            stopped = worker_followup.stop(task, directory)
            notice = worker_followup.terminal_notice(
                session.row, stopped, child, session.worker
            )
            task["worker_ended"] = {
                "delegation_id": delegation,
                "evidence": "Runner confirmed termination and cleanup.",
            }
            session.store.save()
            _, result_fields = locate(task)
        response = {
            "child": child,
            "worker": session.worker,
            "delegation_id": delegation,
            "termination_confirmed": terminated,
            "result": proof["record"]["result"],
            "run_dir": str(directory),
            **result_fields,
            "final_file": str(directory / "final.md")
            if (directory / "final.md").is_file()
            else None,
        }
        if not stop and terminated and (repair := repair_for_run(task, directory)):
            record = confirmed_result(task, directory, proof)
            if record["contract"].get("repair") != repair["request"]:
                raise ValueError("repair runtime does not match the saved request")
            if worker_result.has_resumable_session(record) and (
                identifier := repair_result_id(repair, directory)
            ):
                response.update(
                    worker_result_id=identifier,
                    worker_result_generation=generation,
                )
    if notice is not None:
        # Keep the caller's operation lock through the delivery receipt update.
        # The original launcher may still be recording the same termination.
        worker_notifications.publish(
            os.environ,
            session.store,
            session.gh.repo,
            session.parent,
            nonempty(session.session, "parent identity"),
            notice,
        )
    return response


def repair_receipt(
    child: int, delegation: str, command: list[str], attempt: dict[str, Any]
) -> dict[str, Any]:
    directory = Path(command[command.index("--run-dir") + 1])
    return {
        "child": child,
        "delegation_id": delegation,
        "repair": dict(attempt["request"]),
        "run_dir": str(directory),
        "launch_state": attempt["launch_state"],
        "next_action": "read_repair_report"
        if attempt["launch_state"] == "ended"
        else "inspect_reserved_runtime",
        "final_file": str(directory / "final.md")
        if (directory / "final.md").is_file()
        else None,
    }
