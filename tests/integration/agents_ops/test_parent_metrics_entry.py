"""The parent entry measures nothing until ``PARENT_METRICS_FILE`` is set.

The actual entry, ``runtime.entry`` and ``parent.metrics`` run in a copied
tree, launched with the variables ``tl`` sets. Its implementation module only
reports what it sees. A probe ``sitecustomize`` counts every clock read by the
``.agents/ops`` file that made it. This lives in the integration layer because
the e2e conftest puts its own sitecustomize first on every child's path.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.support.agents_ops.runtime_dev import dev_source

ROOT = Path(__file__).resolve().parents[3]
OPS = ROOT / ".agents/ops"
SOURCES = (
    "runtime/__init__.py",
    "runtime/context.py",
    "runtime/entry.py",
    "parent/__init__.py",
    "parent/__main__.py",
    "parent/metrics.py",
)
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
    metrics = sys.modules.get("parent.metrics")
    measuring = metrics is not None and metrics.enabled()
    callers = set()
    frame = sys._getframe()
    while frame is not None:
        callers.add(frame.f_code.co_name)
        frame = frame.f_back
    print(json.dumps({
        "probe": sys.modules["sitecustomize"].__file__,
        "reads": sys.modules["sitecustomize"].reads(),
        "phases": list(metrics._process.phases) if measuring else None,
        "launch_source": metrics._process.launch_source if measuring else None,
        "flags": {
            "metrics_imported": metrics is not None,
            "measuring": measuring,
            "import_timer": any(
                type(f).__name__ == "_ImportTimer" for f in sys.meta_path
            ),
            "own_stack": "run_on_own_stack" in callers,
        },
    }), flush=True)
    return 0
"""


def copied_tree(root: Path) -> Path:
    for relative in SOURCES:
        target = root / ".agents/ops" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(OPS / relative, target)
    (root / ".agents/ops/parent/cli_impl.py").write_text(REPORT)
    (root / ".agents/ops/sitecustomize.py").write_text(CLOCK_PROBE)
    return root


@pytest.mark.parametrize("launch", ["generation", "dev_environment"])
@pytest.mark.parametrize("setting", ["unset", "empty", "enabled"])
def test_parent_entry_reads_no_clock_and_adds_no_frame_unless_metrics_are_on(
    tmp_path: Path, setting: str, launch: str
) -> None:
    tree = copied_tree(tmp_path / "tree")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("TL_RUNTIME_") and key != "PARENT_METRICS_FILE"
    }
    # As tl does: the launched tree and a clean import path, no bytecode here.
    env.update(
        dev_source(tree),
        PYTHONPATH=os.pathsep.join(map(str, (tree / ".agents/ops", tree))),
        PYTHONDONTWRITEBYTECODE="1",
    )
    guard: tuple[int, ...] = ()
    if launch == "generation":
        # A generation launch of tl also names the generation and its source,
        # and passes the descriptor of the selected tree.
        guard = (os.open(tree, os.O_RDONLY | os.O_DIRECTORY),)
        env.update(
            TL_RUNTIME_GENERATION="000001-0123456789ab",
            TL_RUNTIME_GENERATION_FD=str(guard[0]),
            TL_RUNTIME_SOURCE_SHA="0123456789ab" + "0" * 28,
            TL_RUNTIME_LAUNCH_NS=str(time.monotonic_ns()),
        )
    if setting != "unset":
        env["PARENT_METRICS_FILE"] = (
            "" if setting == "empty" else str(tmp_path / "metrics.jsonl")
        )
    try:
        result = subprocess.run(
            [sys.executable, "-P", "-m", "parent", "--parent", "1", "status"],
            cwd=tmp_path,
            env=env,
            pass_fds=guard,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    finally:
        for fd in guard:
            os.close(fd)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["probe"] == str(tree / ".agents/ops/sitecustomize.py")
    ops_reads = {k: v for k, v in report["reads"].items() if k != "other"}
    if setting == "enabled":
        # Positive control: the probe sees the entry's clocks around the launch
        # check, and the command runs on the recorder's own frame stack.
        assert ops_reads["parent/__main__.py"] == 2
        assert ops_reads["runtime/entry.py"] == 4
        assert ops_reads["parent/metrics.py"] >= 1
        assert set(report["flags"].values()) == {True}
        assert report["phases"] == [
            "entry_import",
            "runtime_validate",
            "metrics_import",
            "implementation_import",
        ]
        # T0 starts at tl when it set its launch time, else at the process start.
        assert report["launch_source"] == (
            "tl_runtime" if launch == "generation" else "proc_stat"
        )
        return
    # Only the entry's first statement reads clocks; nothing else is measured.
    assert ops_reads == {"parent/__main__.py": 2}
    assert set(report["flags"].values()) == {False}
