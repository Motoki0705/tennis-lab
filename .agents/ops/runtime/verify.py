"""Check a candidate runtime before the stable core can activate it."""

from __future__ import annotations

import argparse
import fcntl
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .context import (
    GENERATION_FD_ENV,
    LAUNCH_PID_ENV,
    RuntimeContext,
    current,
    detached_environment,
)
from .entries import read, runnable_source, session_migration_enabled


def _entry_help(context: RuntimeContext) -> int:
    modules = read(context.code_root)
    for module in modules.values():
        runnable_source(context.code_root, module)
    # Each entry is a launch of its own, as tl starts it: no launch PID to
    # inherit and, for a generation, the selected directory held open with
    # the shared lock that require() checks for.
    env = detached_environment()
    env.pop(LAUNCH_PID_ENV, None)
    held: int | None = None
    if context.generation is not None:
        held = os.open(context.code_root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        fcntl.flock(held, fcntl.LOCK_SH)
        env[GENERATION_FD_ENV] = str(held)
    try:
        for entry, module in modules.items():
            result = subprocess.run(
                [sys.executable, "-P", "-B", "-m", module, "--help"],
                env=env,
                pass_fds=() if held is None else (held,),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            if result.returncode != 0 or "usage:" not in result.stdout.casefold():
                detail = result.stderr.strip()[-1500:]
                raise ValueError(
                    f"{entry} ({module}) --help returned {result.returncode}: {detail}"
                )
    finally:
        if held is not None:
            os.close(held)
    return len(modules)


def _self_test(context: RuntimeContext) -> None:
    # This import needs both the archived src/__init__.py and src/utils.
    from src.utils import training_queue

    source = Path(inspect.getfile(training_queue)).resolve()
    if not source.is_relative_to(context.code_root.resolve()):
        raise ValueError("src.utils.training_queue resolved outside the candidate")
    job = "1_verify.job"
    evidence = {
        "version": 1,
        "job": job,
        "state": "done",
        "time_source": "recorded",
        "finished_at_ns": 1,
        "retention_started_at_ns": 1,
    }
    if training_queue.parse_completion(json.dumps(evidence).encode(), job) != evidence:
        raise ValueError("queue completion self-test returned unexpected evidence")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a JSON result")
    parser.add_argument("--board-migration-protocol", type=int, choices=[1])
    parser.add_argument("--migrate-board", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.dont_write_bytecode = True

    from .dependencies import DependencyMismatch
    from .dependencies import check as check_dependencies

    started = time.monotonic()
    checks: dict[str, Any] = {}
    code, reason = 0, "passed"
    detail = None
    try:
        context = current()
        if not args.migrate_board:
            checks["dependencies"] = check_dependencies(context.code_root)

        from .state_contract import (
            BOARD_STATE,
            RegistryLockBusy,
            StateIncompatible,
            check_for_activation,
            migrate_board,
        )

        try:
            session_migration = session_migration_enabled(context.code_root)
            if args.migrate_board:
                if context.generation is None or args.board_migration_protocol is None:
                    raise ValueError(
                        "board migration requires the activation Supervisor"
                    )
                if session_migration:
                    counts = migrate_board(session_migration=True)
                    if counts is not None:
                        checks["board_session_activation"] = counts
                else:
                    migrate_board()
                checks["board_migration"] = "passed"
            else:
                checked, migration_required, counts = check_for_activation(
                    session_migration=session_migration
                )
                checks["state"] = checked
                if migration_required and args.board_migration_protocol is None:
                    raise StateIncompatible(
                        f"{BOARD_STATE}: install a Stable Core with board migration support "
                        "and run tl-runtime update --recheck"
                    )
                if args.board_migration_protocol is not None:
                    checks["board_migration_required"] = migration_required
                if counts is not None:
                    checks["board_session_migration"] = counts
                checks["entries"] = _entry_help(context)
                _self_test(context)
                checks["self_test"] = "passed"
        except RegistryLockBusy as exc:
            code, reason, detail = 75, "registry_lock_busy", str(exc)
        except StateIncompatible as exc:
            code, reason, detail = 3, "state_incompatible", str(exc)
    except DependencyMismatch as exc:
        code, reason, detail = 4, "dependency_mismatch", str(exc)
    except Exception as exc:
        code, reason, detail = 1, "verification_failed", str(exc)

    result = {
        "schema_version": 1,
        "status": "passed" if code == 0 else "failed",
        "reason": reason,
        "checks": checks,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    if detail is not None:
        result["detail"] = detail
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
