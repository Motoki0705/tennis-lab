"""Start a manual worker in a user service and return its startup receipt."""

from __future__ import annotations

if globals().get("__spec__") is None:  # File-path launches have no module spec.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    from runtime.entry import require

    require()

from decision_logs.capture import CURRENT, Operation  # noqa: E402
from dispatcher.runtime import alive, process_identity  # noqa: E402
from lib.state_files import read_state_text  # noqa: E402
from runtime.context import (  # noqa: E402
    GENERATION_FD_ENV,
    HOME_ENV,
    child_command,
    current,
    detached_environment,
)

from . import worker_slots  # noqa: E402
from .github import GitHub  # noqa: E402
from .manual_workers import (  # noqa: E402
    WorkerCapacityUnavailable,
    directory_absent,
    run_worker,
)
from .policy import digest, object_value  # noqa: E402
from .state import RegistryConflict, Store  # noqa: E402
from .worker_prs import OpenPRConflict  # noqa: E402

START_TIMEOUT = 120.0
POLL_SECONDS = 0.1
RETRIES = 4
FORWARDED_ENV = (
    "PATH",
    "CODEX_HOME",
    "GH_CONFIG_DIR",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "TRAINING_QUEUE_DIR",
    "PARENT_LOCAL_JOBS_DIR",
)


def read_record(path: Path) -> dict[str, Any] | None:
    try:
        return object_value(json.loads(read_state_text(path)))
    except FileNotFoundError:
        return None


def started(directory: Path) -> dict[str, Any] | None:
    record = read_record(directory / "result.json")
    if (
        record
        and record.get("agent_spawned") is True
        and record.get("run_dir") == str(directory)
        and record.get("run_id")
    ):
        return record
    return None


def next_action(parent: int, child: int, worker: str) -> dict[str, Any]:
    return {
        "command": "receive-worker",
        "arguments": {"parent": parent, "child": child, "worker": worker},
    }


def inspect_action(parent: int, child: int, worker: str) -> dict[str, Any]:
    return {
        "command": "worker-diagnostics",
        "arguments": {"parent": parent, "child": child, "worker": worker},
    }


def _request_directory(store: Store, request_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", request_id):
        raise ValueError("invalid worker launch request ID")
    return store.directory / "worker-launches" / request_id


def request_key(request: dict[str, Any]) -> str:
    # An implicit base is fixed by the first launch, even if main advances
    # before a caller retries after losing the startup receipt.
    return digest(
        {
            **request,
            "base_ref": request["base_ref"] if request["explicit_base"] else None,
        }
    )


def _start_service(store: Store, request_id: str) -> subprocess.CompletedProcess[str]:
    context = current()
    command = child_command("parent-worker-launch", str(store.directory), request_id)
    return subprocess.run(
        [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            "--service-type=exec",
            f"--unit=tennis-lab-worker-launch-{request_id}",
            "--property=UMask=0077",
            f"--property=UnsetEnvironment={GENERATION_FD_ENV}",
            f"--property=WorkingDirectory={context.repo_root}",
            f"--setenv={HOME_ENV}={context.runtime_home}",
            *(f"--setenv={name}" for name in FORWARDED_ENV if name in os.environ),
            "--",
            *command.argv,
        ],
        env=detached_environment(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=35,
        check=False,
    )


def _cancelled_reservation(
    store: Store, request: dict[str, Any], receipt: dict[str, Any]
) -> bool:
    # Use the rollback already committed by cancel-worker-launch. Updating a
    # second file there would leave an unrecoverable gap after a crash.
    if not receipt.get("run_dir") or not (
        receipt["launch_state"] == "runtime_unconfirmed"
        or (receipt["launch_state"] == "starting" and not alive(receipt["launcher"]))
    ):
        return False
    key = f"{request['repo'].casefold()}#{request['parent']}"
    row = store.read_record(key) or {}
    if (
        row.get("session") != request["identity"]
        or row.get("generation") != request["generation"]
        or row.get("status") != "active"
    ):
        return False
    task = worker_slots.record(row, request["child"], request["worker"])
    directory = Path(receipt["run_dir"])
    delegation = receipt["delegation_id"]
    return (
        task.get("delegation_id") == delegation
        and directory.parent == store.directory / "worker-runs" / delegation
        and any(
            failure["attempt"] == directory.name
            for failure in task.get("launch_failures", [])
        )
        and any(
            turn.get("cancelled")
            and turn.get("source") == str(directory)
            and turn["snapshot"]["turn_id"] == receipt["turn_id"]
            for turn in task.get("preflight", {}).get("turns", [])
        )
        and directory_absent(directory)
    )


def launch(store: Store, request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    # Continuation inputs and the source turn form the idempotency key. The
    # capture operation belongs to the first invocation of that same request.
    request_id = request_key(request)
    directory = _request_directory(store, request_id)
    state_path = directory / "receipt.json"
    inspect = inspect_action(request["parent"], request["child"], request["worker"])
    base = {
        "schema_version": 1,
        "child": request["child"],
        "worker": request["worker"],
        "branch": request["branch"],
        "worktree": request["worktree"],
        "launch_id": request_id,
        "next_actions": [
            next_action(request["parent"], request["child"], request["worker"])
        ],
    }
    with store.operation(f"worker-launch:{request_id}"):
        saved = read_record(directory / "request.json")
        state = read_record(state_path)
        if saved is None:
            operation = CURRENT.get()
            Store.write_json(
                directory / "request.json",
                {
                    "request": request,
                    "operation": str(operation.path) if operation is not None else None,
                },
            )
        retry = state is not None and (
            state["launch_state"] in {"rejected_before_start", "capacity_deferred"}
            or (state["launch_state"] == "preparing" and not alive(state["launcher"]))
            or _cancelled_reservation(store, request, state)
        )
        if state is None or retry:
            Store.write_json(state_path, {"launch_state": "requested"})
        start_service = state is None or retry or state["launch_state"] == "requested"
    service_error = None
    if start_service:
        try:
            process = _start_service(store, request_id)
            if process.returncode:
                service_error = (
                    process.stderr.strip()[:400] or "worker launch service refused"
                )
        except (OSError, subprocess.TimeoutExpired) as exc:
            service_error = str(exc)

    deadline = time.monotonic() + START_TIMEOUT
    while True:
        receipt = read_record(state_path) or {}
        value = {**base, **{k: v for k, v in receipt.items() if k != "launcher"}}
        if run_dir := receipt.get("run_dir"):
            record = started(Path(run_dir))
            if (
                record
                and record.get("contract", {}).get("task_id")
                == receipt["delegation_id"]
            ):
                return 0, {
                    **value,
                    "launch_state": "started",
                    "applied": "started",
                    "run_id": record["run_id"],
                }
        phase = receipt.get("launch_state")
        if phase in {
            "rejected_before_start",
            "runtime_unconfirmed",
            "capacity_deferred",
        }:
            actions = receipt.get("next_actions") or (
                [inspect]
                if phase == "runtime_unconfirmed"
                or phase == "rejected_before_start"
                and (request["resume"] or request["replace_session"])
                else [{"command": "delegate", "repeat_request": True}]
            )
            return int(receipt.get("exit_code") or 2), {
                **value,
                "next_actions": actions,
            }
        if phase == "finished":
            return 2, {
                **value,
                "launch_state": "runtime_unconfirmed",
                "applied": "reserved",
                "next_actions": [inspect],
            }
        if receipt.get("launcher") and not alive(receipt["launcher"]):
            return 2, {
                **value,
                "launch_state": "runtime_unconfirmed",
                "applied": "reserved" if run_dir else "request_saved",
                "reason": "launch service exited before confirming startup",
                "next_actions": [inspect]
                if run_dir
                else [{"command": "delegate", "repeat_request": True}],
            }
        if service_error and phase == "requested":
            return 2, {
                **value,
                "launch_state": "runtime_unconfirmed",
                "applied": "request_saved",
                "reason": service_error,
                "next_actions": [{"command": "delegate", "repeat_request": True}],
            }
        if time.monotonic() >= deadline:
            return 124, {
                **value,
                "launch_state": "startup_timeout",
                "applied": "reserved" if receipt.get("run_dir") else "request_saved",
                "reason": "startup confirmation pending",
                "next_actions": [{"command": "delegate", "repeat_request": True}],
            }
        time.sleep(POLL_SECONDS)


def _run(store: Store, request_id: str) -> int:
    from .delegation import prepare_continuation

    directory = _request_directory(store, request_id)
    state_path = directory / "receipt.json"
    with store.operation(f"worker-launch:{request_id}"):
        saved = read_record(directory / "request.json")
        state = read_record(state_path)
        if saved is None or request_key(saved["request"]) != request_id:
            raise ValueError("worker launch request changed")
        if state != {"launch_state": "requested"}:
            return 0
        Store.write_json(
            state_path,
            {"launch_state": "preparing", "launcher": process_identity(os.getpid())},
        )

    request = saved["request"]
    token = CURRENT.set(
        Operation.load(Path(saved["operation"])) if saved["operation"] else None
    )
    reservation: dict[str, Any] = {}

    def reserved(value: dict[str, Any]) -> None:
        reservation.update(value)
        Store.write_json(
            state_path,
            {
                "launch_state": "starting",
                "applied": "reserved",
                "launcher": process_identity(os.getpid()),
                **reservation,
            },
        )

    instruction = None if request["plan_action"] else request["instruction"]
    prompt = None
    if instruction is not None:
        # This is a private copy of the exact input checked by the caller.
        from lib.state_files import atomic_state_writer

        prompt = directory / "instruction.md"
        with atomic_state_writer(prompt) as output:
            output.write(instruction)
    location = (
        (request["branch"], Path(request["worktree"]))
        if request["worktree"] and not (request["resume"] or request["replace_session"])
        else None
    )
    try:
        for attempt in range(RETRIES):
            try:
                code, result = run_worker(
                    GitHub(request["repo"], store=store),
                    store,
                    request["parent"],
                    request["identity"],
                    child=request["child"],
                    worker=request["worker"],
                    prompt=prompt,
                    resume=request["resume"],
                    replace_session=request["replace_session"],
                    base_ref=request["base_ref"],
                    location=location,
                    restart_evidence=request["restart_evidence"],
                    model=request["model"],
                    model_reason=request["model_reason"],
                    planning=request["planning"],
                    expected_generation=request["generation"],
                    prepare_decision=lambda session: prepare_continuation(
                        session, request
                    ),
                    on_reservation=reserved,
                )
            except RegistryConflict as exc:
                code, result = 2, {"reason": str(exc), "retryable_conflict": True}
            except WorkerCapacityUnavailable as exc:
                code, result = (
                    75,
                    {"reason": str(exc), "launch_state": "capacity_deferred"},
                )
            except OpenPRConflict as exc:
                code, result = 2, {"reason": str(exc), "next_actions": exc.next_actions}
            except (
                ValueError,
                OSError,
                KeyError,
                TypeError,
                subprocess.SubprocessError,
            ) as exc:
                code, result = 2, {"reason": str(exc)}
            if (
                not result.get("retryable_conflict")
                or reservation
                or attempt + 1 == RETRIES
            ):
                break
            time.sleep(POLL_SECONDS * (2**attempt))
        launch_state = result.get("launch_state")
        if launch_state is None:
            launch_state = (
                "finished"
                if result.get("runner_summary")
                else ("runtime_unconfirmed" if reservation else "rejected_before_start")
            )
        applied = "reserved" if reservation else "request_saved"
        if reservation and launch_state in {
            "rejected_before_start",
            "capacity_deferred",
        }:
            applied = "reservation_exists"  # The failed turn was rolled back.
        elif not reservation and request["base_ref"]:
            setup = (
                store.directory
                / "worker-setup"
                / (digest(request["worktree"]) + ".json")
            )
            if read_record(setup) == {
                "branch": request["branch"],
                "worktree": request["worktree"],
                "base": request["base_ref"],
            }:
                applied = "worktree_setup_started"
        Store.write_json(
            state_path,
            {
                **reservation,
                "launch_state": launch_state,
                "applied": applied,
                "exit_code": code,
                "reason": result.get("reason"),
                **(
                    {"next_actions": result["next_actions"]}
                    if "next_actions" in result
                    else {}
                ),
            },
        )
        return code
    finally:
        CURRENT.reset(token)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_dir", type=Path)
    parser.add_argument("request_id")
    args = parser.parse_args()
    if (
        not os.environ.get("INVOCATION_ID")
        or Path.cwd() != current().repo_root.resolve()
    ):
        parser.error(
            "worker launch requires its configured repository and user service"
        )
    try:
        return _run(Store(args.state_dir), args.request_id)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"worker launch: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
