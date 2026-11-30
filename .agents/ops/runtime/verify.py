"""Check a candidate runtime before the stable core can activate it."""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .context import RuntimeContext, current
from .entries import read, runnable_source


def _entry_help(context: RuntimeContext) -> int:
    modules = read(context.code_root)
    for module in modules.values():
        runnable_source(context.code_root, module)
    for entry, module in modules.items():
        result = subprocess.run(
            [sys.executable, "-P", "-B", "-m", module, "--help"],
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
    parser.parse_args()
    sys.dont_write_bytecode = True

    from .dependencies import DependencyMismatch
    from .dependencies import check as check_dependencies

    started = time.monotonic()
    checks: dict[str, Any] = {}
    code, reason = 0, "passed"
    detail = None
    try:
        context = current()
        checks["dependencies"] = check_dependencies(context.code_root)

        from .state_contract import StateIncompatible
        from .state_contract import check as check_state

        try:
            checks["state"] = check_state()
        except StateIncompatible as exc:
            code, reason, detail = 3, "state_incompatible", str(exc)
        else:
            checks["entries"] = _entry_help(context)
            _self_test(context)
            checks["self_test"] = "passed"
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
