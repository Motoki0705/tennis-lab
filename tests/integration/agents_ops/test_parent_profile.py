"""The parent profile benchmark still runs every command end to end.

It measures the committed HEAD of this checkout (not uncommitted edits) at a
tiny state scale: one bench parent, no latency, one warm batch per command and
one cProfile batch of ``status`` on the CPU clock with injected latency.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.native_registry import REGISTRY_BINARY

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tests/benchmarks/agents_ops/parent_profile.py"
COMMANDS = (
    "status",
    "register",
    "delegate",
    "create-child",
    "review-request",
    "receive-worker",
    "merge-status",
)


def driver_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    spec = importlib.util.spec_from_file_location("parent_profile", SCRIPT)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "parent_profile", driver)
    spec.loader.exec_module(driver)
    return driver


def test_batch_labels_stay_distinct_when_a_condition_matches_the_overhead_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver = driver_module(monkeypatch)
    args = argparse.Namespace(
        condition=[(1, 0, "warm", 2)],
        commands=["status"],
        no_metrics_repeats=2,
        profile_concurrency=1,
        profile_latency_ms=0,
        profile_commands=[],
        profile_clocks=["cpu", "wall"],
    )
    labels = [batch.label for batch in driver.batches(args)]
    assert len(labels) == len(set(labels)) == 2 + 2 * 2 + 2
    assert "status-c1-l0-warm-0" in labels
    assert "status-c1-l0-warm-0-overhead" in labels
    assert "status-c1-l0-warm-0-overhead-nometrics" in labels
    assert {"status-c1-l0-warm-0-prof-cpu", "status-c1-l0-warm-0-prof-wall"} < set(
        labels
    )


def test_summary_keeps_the_overhead_check_and_profiles_out_of_conditions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver = driver_module(monkeypatch)

    def row(cpu: float, *, overhead: bool = False, clock: str | None = None) -> Any:
        return {
            "revision": "r",
            "command": "status",
            "concurrency": 1,
            "latency_ms": 0,
            "cache": "warm",
            "overhead": overhead,
            "metrics_enabled": True,
            "profile_clock": clock,
            "error": False,
            "wall_seconds": cpu + 1,
            "cpu_seconds": cpu,
            "wait4_maxrss_kib": 1024,
            "wait4_minflt": 100,
            "metrics": None,
        }

    # Same settings: the explicit condition, the overhead check and a profile.
    rows = [row(1.0), row(3.0), row(10.0, overhead=True), row(99.0, clock="cpu")]
    conditions = driver.summarize(rows)["conditions"]
    by_overhead = {c["overhead"]: c for c in conditions}
    assert len(conditions) == 2
    assert by_overhead[False]["processes"] == 2
    # Linear interpolation over the two explicit rows only: 1 + 0.95 * 2.
    assert by_overhead[False]["cpu_p95"] == pytest.approx(2.9)
    assert by_overhead[True]["cpu_p95"] == 10.0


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
            "--registry-binary",
            str(REGISTRY_BINARY),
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
            "100",
            "--profile-commands",
            "status",
            "--profile-clocks",
            "cpu",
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
    assert sorted((r["command"], r["profile_clock"] or "") for r in rows) == sorted(
        [(command, "") for command in COMMANDS] + [("status", "cpu")]
    )
    by_command = {r["command"]: r for r in rows if not r["profiled"]}
    assert by_command["receive-worker"]["exit_code"] == 124
    assert all(r["wait4_minflt"] > 0 for r in rows)
    for row in by_command.values():
        metric = row["metrics"]
        assert metric["schema_version"] == 2 and metric["entry"] is True
        # The clone runs as a development launch: the launch check, no checkout lock.
        assert "runtime_validate" in metric["phases"]
        assert not any(kind.startswith("ops-code") for kind in metric["locks"])
    assert by_command["register"]["metrics"]["locks"]["registry:ex"]["acquisitions"]
    for command in ("create-child", "review-request"):
        metric = by_command[command]["metrics"]
        sections = metric["wall_breakdown_seconds"]
        assert sections["github"] > 0
        assert sections["lock_wait"] > 0
        assert sections["publication"] > 0
        assert sum(sections.values()) == pytest.approx(metric["elapsed_seconds"])
    assert by_command["review-request"]["metrics"]["phases"]["review_prepare"]
    # merge-status reads the progression that review-request left.
    assert by_command["merge-status"]["metrics"]["files"]["progression_state"]["count"]
    # Requests reach the in-process fake GitHub; no per-request gh process.
    assert by_command["status"]["batch_github_responses"]
    assert "gh" not in by_command["status"]["metrics"]["subprocesses"]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["state"]["records"] == 59
    assert summary["driver"]["path"] == "tests/benchmarks/agents_ops/parent_profile.py"
    assert {c["command"] for c in summary["conditions"]} == set(COMMANDS)
    # Every summary value is recomputed from the saved compact rows.
    recomputed = subprocess.run(
        [sys.executable, str(SCRIPT), "--summarize", str(output / "rows.jsonl")],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert json.loads(recomputed.stdout)["conditions"] == summary["conditions"]
    # The CPU clock leaves out the injected HTTP latency that wall time keeps.
    (profiled,) = [r for r in rows if r["profiled"]]
    profile = json.loads((output / "profile.json").read_text())
    (status,) = profile.values()
    assert status["clock"] == "cpu" and status["processes"] == 1
    waited = 0.1 * profiled["metrics"]["github_requests"]
    assert waited >= 1.0
    assert status["total_tottime"] <= profiled["cpu_seconds"]
    assert profiled["wall_seconds"] >= status["total_tottime"] + 0.9 * waited
    assert status["groups"]["import"]["seconds"] > 0
