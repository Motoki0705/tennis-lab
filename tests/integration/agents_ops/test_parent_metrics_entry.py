"""The parent entry measures nothing until ``PARENT_METRICS_FILE`` is set.

The actual entry and ``lib.checkout_lock`` run in a copied checkout whose
implementation module only reports what it sees. A probe ``sitecustomize``
counts every clock read by the ``.agents/ops`` file that made it. This lives
in the integration layer because the e2e conftest puts its own sitecustomize
first on every child's path.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.support.agents_ops.checkout_cli import PARENT, environment, install_cli

CLOCK_PROBE = """
import sys
import time

_reads = {}


def _wrap(name):
    original = getattr(time, name)

    def read():
        caller = sys._getframe(1).f_code.co_filename
        key = caller.split("/.agents/ops/", 1)[1] if "/.agents/ops/" in caller else "other"
        _reads[key] = _reads.get(key, 0) + 1
        return original()

    setattr(time, name, read)


for _name in (
    "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns", "thread_time",
    "thread_time_ns", "process_time", "process_time_ns", "time", "time_ns",
):
    _wrap(_name)


def reads():
    return dict(_reads)
"""
REPORT = """
import json
import sys


def main():
    checkout = sys.modules["lib.checkout_lock"]
    metrics = sys.modules.get("parent.metrics")
    callers = set()
    frame = sys._getframe()
    while frame is not None:
        callers.add(frame.f_code.co_name)
        frame = frame.f_back
    print(json.dumps({
        "probe": sys.modules["sitecustomize"].__file__,
        "reads": sys.modules["sitecustomize"].reads(),
        "metrics_imported": metrics is not None,
        "measuring": metrics is not None and metrics.enabled(),
        "lock_records": checkout._lock_records is not None,
        "import_timer": any(type(f).__name__ == "_ImportTimer" for f in sys.meta_path),
        "own_stack": "run_on_own_stack" in callers,
    }), flush=True)
    return 0
"""


@pytest.mark.parametrize("setting", ["unset", "empty", "enabled"])
def test_parent_entry_reads_no_clock_and_records_no_lock_unless_metrics_are_on(
    tmp_path: Path, setting: str
) -> None:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    install_cli(repo, PARENT, project=REPORT)
    probe = repo / ".agents/ops/sitecustomize.py"
    probe.write_text(CLOCK_PROBE)
    env = environment(repo)
    env.pop("PARENT_METRICS_FILE", None)
    env.pop("TL_RUNTIME_LAUNCH_NS", None)
    if setting != "unset":
        env["PARENT_METRICS_FILE"] = (
            "" if setting == "empty" else str(tmp_path / "metrics.jsonl")
        )
    result = subprocess.run(
        [*PARENT.command(repo), "--parent", "1", "status"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report.pop("probe") == str(probe)
    ops_reads = {k: v for k, v in report.pop("reads").items() if k != "other"}
    if setting == "enabled":
        # Positive control: the probe sees the guard's clocks and lock records,
        # and the command runs on the recorder's own frame stack.
        assert ops_reads["parent/__main__.py"] == 2
        assert ops_reads["lib/checkout_lock.py"] >= 3
        assert ops_reads["parent/metrics.py"] >= 1
        assert set(report.values()) == {True}
        return
    # Only the entry's first statement reads clocks; nothing else is measured.
    assert ops_reads == {"parent/__main__.py": 2}
    assert set(report.values()) == {False}
