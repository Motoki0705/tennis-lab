#!/usr/bin/env python3
"""Offline common-runner boundary: assert durable admission before any work."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import os
import socket
import sys
from pathlib import Path


def main() -> int:
    args = sys.argv[1:]

    def opt(name: str) -> str:
        return args[args.index(name) + 1]

    directory = Path(opt("--run-dir"))
    if args[0] in {"status", "stop"}:
        record = json.loads((directory / "result.json").read_text())
        if args[0] == "stop":
            assert record["result"] in {"completed", "failed"}
        if address := os.environ.get("MANUAL_STATUS_SOCKET"):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as gate:
                try:
                    gate.connect(address)
                except (ConnectionRefusedError, FileNotFoundError):
                    pass
                else:
                    gate.sendall(directory.name.encode())
                    assert gate.recv(1) == b"C"
        print(
            json.dumps(
                {
                    **{key: record[key] for key in SUMMARY_KEYS},
                    "runner_alive": False,
                    "agent_alive": record["result"] == "running"
                    or bool(os.environ.get("MANUAL_AGENT_ALIVE")),
                    "agent_group_alive": record["result"] == "running",
                }
            )
        )
        return 0

    # The parent's final spawn lock is released before it delivers the prompt.
    # This is the work boundary, rather than Python interpreter startup.
    source = opt("--prompt-file")
    raw = sys.stdin.buffer.read() if source == "-" else Path(source).read_bytes()
    prompt = raw.decode("utf-8")
    state_dir = Path(os.environ["MANUAL_STATE_DIR"])
    for path in [state_dir / "registry.lock", *state_dir.glob("operation-*.lock")]:
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    store = importlib.import_module("parent.state").Store(state_dir)
    row = store.read_data()["parents"][os.environ.get("MANUAL_PARENT_KEY", "o/r#1")]
    task = next(
        t
        for issue in row["tasks"].values()
        for t in [issue, *issue.get("helpers", {}).values()]
        if t.get("delegation_id") == opt("--task-id")
    )
    saved = task["worker_runs"][-1]
    assert saved["delegation_id"] == opt("--task-id") == task["delegation_id"]
    assert state_dir / saved["run_dir"] == directory
    assert "worker_ended" not in task
    assert opt("--role") == "implementation" and opt("--mode") == "write"
    assert opt("--branch") == task["branch"] and opt("--cwd") == task["worktree"]
    repair = None
    if "--repair-id" in args:
        repair = importlib.import_module("lib.repair_turn").request(
            opt("--repair-id"), int(opt("--repair-pr"))
        )
        assert opt("--effort") == "high" and args[0] == "resume"
    else:
        assert "--effort" not in args
    resolver = importlib.import_module("lib.agent_settings")
    previous = None
    model = opt("--model") if "--model" in args else None
    saved_model = None
    if args[0] == "resume":
        previous = json.loads((Path(opt("--resume-from")) / "result.json").read_text())
        saved_settings = previous["contract"]["settings"]
        saved_model = saved_settings["selected"]["model"]
        assert model in (None, saved_model)
        model = saved_settings["overrides"].get("model")
    settings = resolver.resolve(
        resolver.DEFAULT_CONFIG,
        "codex",
        None,
        model,
        None,
        "write",
        repair=repair,
        saved_model=saved_model,
    )
    assert task["model"] == saved["model"] == settings["selected"]["model"]
    assert task["model_reason"] == saved["model_reason"]
    with Path(os.environ["MANUAL_RUNNER_CALLS"]).open("a") as stream:
        stream.write(json.dumps(args) + "\n")
    # Read the instruction as the real runner does (UTF-8 file or stdin).
    if os.environ.get("MANUAL_RUNNER_PROMPTS"):  # Only the producer tests inspect it.
        with Path(os.environ["MANUAL_RUNNER_PROMPTS"]).open("a") as stream:
            stream.write(json.dumps({"prompt_file": source, "prompt": prompt}) + "\n")
    if os.environ.get("MANUAL_PREFLIGHT_FAILURE"):
        print(str(directory), file=sys.stderr)  # Must stay private at the boundary.
        return 2
    if repair is not None and os.environ.get("MANUAL_REPAIR_SOCKET"):
        with socket.socket(socket.AF_UNIX) as connection:
            connection.connect(os.environ["MANUAL_REPAIR_SOCKET"])
            connection.sendall(b"started")
            assert connection.recv(1) == b"x"
    capacity_refused = os.environ.get("MANUAL_CAPACITY_RUN") == str(
        len(task["worker_runs"])
    )
    startup_failed = os.environ.get("MANUAL_STARTUP_FAILED") == "1"
    code = (
        75
        if capacity_refused
        else 127
        if startup_failed
        else int(os.environ.get("MANUAL_RUNNER_EXIT", "0"))
    )
    contract = {
        "task_id": opt("--task-id"),
        "cwd": opt("--cwd"),
        "branch": opt("--branch"),
        "mode": "write",
        "settings": settings,
    }
    if repair is not None:
        contract["repair"] = repair
    session_id = "offline-private-session-" + directory.name
    session_root = directory
    if previous is not None:
        assert resolver.session_contract(
            previous["contract"]
        ) == resolver.session_contract(contract)
        session_id = previous["runtime"]["session_id"]
        session_root = Path(previous["session_root"])
    summary = {
        "schema_version": 1,
        "run_id": directory.name,
        "result": "failed" if code else "completed",
        "turn_end_reason": (
            "capacity_blocked"
            if capacity_refused
            else "startup_failed"
            if startup_failed
            else "cli_error"
            if code
            else "completed"
        ),
        "exit_code": code,
        "task_success": None,
    }
    directory.mkdir(parents=True, mode=0o700)
    (directory / "prompt.md").write_bytes(raw)
    (directory / "result.json").write_text(
        json.dumps(
            {
                **summary,
                "run_dir": str(directory),
                "previous_run": opt("--resume-from") if previous is not None else None,
                "session_root": str(session_root),
                "contract": contract,
                "prompt_sha256": hashlib.sha256(raw).hexdigest(),
                "cleanup_complete": True,
                "runner": None,
                "process": None,
                "agent_spawned": not (capacity_refused or startup_failed),
                "cli_exit_code": None if capacity_refused or startup_failed else code,
                "cli_exit_signal": None,
                "error": "fixture launch capacity unavailable"
                if capacity_refused
                else None,
                "started_at": 1794013200,
                "finished_at": 1794013201,
                "runtime": {
                    "session_id": session_id,
                    "runtime_errors": [],
                    "effective": {
                        key: {
                            "status": "observed",
                            "value": settings["selected"][key],
                            "source": "offline fixture",
                        }
                        for key in ("model", "effort")
                    },
                },
            }
        )
    )
    if address := os.environ.get("MANUAL_STARTUP_SOCKET"):
        # Keep the worker running after the startup record is observable.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(address)
            connection.sendall(b"started\n")
            assert connection.recv(1) == b"F"
    if capacity_refused:
        print(json.dumps(summary))
        return code
    (directory / "invocation.json").write_text(
        json.dumps({"schema_version": 1, "contract": contract})
    )
    (session_root / "session.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "session_id": session_id,
                "latest_run": str(directory),
                "last_turn_id": None,
            }
        )
    )
    headings = (
        "確認した根拠",
        "指示との不一致",
        "実装案",
        "テスト設計",
        "制約・未確認事項",
        "親に決めてほしい点",
    )
    final = os.environ.get(
        "MANUAL_PLANNING_FINAL", "\n\n".join(f"## {h}\n\nなし" for h in headings)
    )
    if sequence := os.environ.get("MANUAL_FINAL_SEQUENCE"):
        final = json.loads(sequence)[len(task["worker_runs"]) - 1]
    elif repair is not None and (blocker := os.environ.get("MANUAL_BLOCKER_REPORT")):
        final = json.dumps({**json.loads(blocker), "repair_id": repair["repair_id"]})
    elif repair is None and final.strip():
        final += '\n\nPARENT_RESULT {"schema_version":1,"state":"done","wait":null}\n'
    (directory / "final.md").write_text(final, encoding="utf-8")
    if repair is None and (pr := os.environ.get("MANUAL_PR_AFTER_START")):
        github = Path(os.environ["PARENT_GH_STATE"])
        state = json.loads(github.read_text())
        state["prs"].append(json.loads(pr))
        store.write_json(github, state)
    if previous is not None and (
        updates := os.environ.get("MANUAL_PR_UPDATES_SEQUENCE")
    ):
        patch = json.loads(updates).get(str(len(task["worker_runs"])))
        if patch is not None:
            github = Path(os.environ["PARENT_GH_STATE"])
            state = json.loads(github.read_text())
            for existing in state["prs"]:
                if existing["number"] == patch["number"]:
                    existing.update(patch)
            store.write_json(github, state)
    print(json.dumps(summary))
    return code


SUMMARY_KEYS = (
    "schema_version",
    "run_id",
    "result",
    "turn_end_reason",
    "exit_code",
    "task_success",
)

if __name__ == "__main__":
    raise SystemExit(main())
