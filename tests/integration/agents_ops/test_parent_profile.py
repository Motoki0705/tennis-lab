"""The parent profile benchmark still runs every command end to end.

It measures the committed HEAD of this checkout (not uncommitted edits) at a
tiny state scale: one bench parent, no latency, one warm batch per command and
one cProfile batch per command.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tests/benchmarks/agents_ops/parent_profile.py"
COMMANDS = (
    "status",
    "register",
    "delegate",
    "review-request",
    "wait-worker",
    "merge-status",
)


def test_batch_labels_stay_distinct_when_a_condition_matches_the_overhead_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = importlib.util.spec_from_file_location("parent_profile", SCRIPT)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "parent_profile", driver)
    spec.loader.exec_module(driver)
    args = argparse.Namespace(
        condition=[(1, 0, "warm", 2)],
        commands=["status"],
        no_metrics_repeats=2,
        profile_concurrency=1,
        profile_latency_ms=0,
    )
    labels = [batch.label for batch in driver.batches(args)]
    assert len(labels) == len(set(labels)) == 2 + 2 * 2 + 1
    assert "status-c1-l0-warm-0" in labels
    assert "status-c1-l0-warm-0-overhead" in labels
    assert "status-c1-l0-warm-0-overhead-nometrics" in labels


def test_profile_runs_each_command_with_v2_breakdown(tmp_path: Path) -> None:
    output = tmp_path / "profile"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--checkout",
            str(ROOT),
            "--output",
            str(output),
            "--state-scale",
            "0.002",
            "--concurrency",
            "1",
            "--latency-ms",
            "0",
            "--cache",
            "warm",
            "--repeats",
            "1",
            "--profile-concurrency",
            "1",
            "--profile-latency-ms",
            "0",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert json.loads(result.stdout)["errors"] == 0
    rows = [
        json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()
    ]
    assert {(r["command"], r["profiled"]) for r in rows} == {
        (command, profiled) for command in COMMANDS for profiled in (False, True)
    }
    by_command = {r["command"]: r for r in rows if not r["profiled"]}
    assert by_command["wait-worker"]["exit_code"] == 124
    for row in by_command.values():
        metric = row["metrics"]
        assert metric["schema_version"] == 2 and metric["entry"] is True
        # The clone is not a linked worktree, so the real checkout lock is taken.
        assert metric["locks"]["ops-code:sh"]["acquisitions"] >= 1
    assert by_command["register"]["metrics"]["locks"]["registry:ex"]["acquisitions"]
    # Requests reach the in-process fake GitHub; no per-request gh process.
    assert by_command["status"]["batch_github_responses"]
    assert "gh" not in by_command["status"]["metrics"]["subprocesses"]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["state"]["records"] == 59
    assert {c["command"] for c in summary["conditions"]} == set(COMMANDS)
    profile = json.loads((output / "profile.json").read_text())
    assert set(profile) == {f"{c}-c1-l0-warm-0-prof" for c in COMMANDS}
    assert all(p["groups"]["import"]["seconds"] > 0 for p in profile.values())
