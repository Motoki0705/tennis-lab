"""The weekly audit must report every failure and skip, and never pass without a JUnit report."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from scripts.ci_metrics.audit_summary import (
    ListingError,
    main,
    read_excluded,
    read_junit,
)

ROOT = Path(__file__).resolve().parents[4]
JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" tests="6">
  <testcase classname="tests.integration.test_a" name="test_ok" time="0.1"/>
  <testcase classname="tests.integration.test_a" name="test_bad[x]" time="0.1">
    <failure message="AssertionError: assert 2 == 3">long traceback</failure>
  </testcase>
  <testcase classname="tests.e2e.test_b" name="test_setup" time="0.0">
    <error message="failed on setup with &quot;FileNotFoundError&quot;">trace</error>
  </testcase>
  <testcase classname="" name="tests.e2e.test_broken" time="0.0">
    <error message="collection failure">ImportError: no module</error>
  </testcase>
  <testcase classname="tests.e2e.test_b" name="test_gpu" time="0.0">
    <skipped type="pytest.skip" message="CUDA is required">skip</skipped>
  </testcase>
  <testcase classname="tests.e2e.test_b" name="test_gpu_too" time="0.0">
    <skipped type="pytest.skip" message="CUDA is required">skip</skipped>
  </testcase>
</testsuite></testsuites>
"""
COLLECTED = """tests/integration/test_a.py::test_gpu[cpu]
tests/e2e/test_b.py::TestLocal::test_assets

2/40 tests collected (38 deselected) in 3.10s
"""


def _audit(tmp_path: Path, *, junit: bool, collected: str = COLLECTED) -> tuple[int, str]:
    if junit:
        (tmp_path / "junit.xml").write_text(JUNIT, encoding="utf-8")
    (tmp_path / "excluded.txt").write_text(collected, encoding="utf-8")
    summary = tmp_path / "summary.md"
    status = main([
        "--shard", "remaining", "--junit", str(tmp_path / "junit.xml"),
        "--excluded", str(tmp_path / "excluded.txt"), "--markers", "cuda or local_data",
        "--summary", str(summary),
    ])
    return status, summary.read_text(encoding="utf-8")


def test_junit_outcomes_keep_failures_errors_and_skip_reasons_apart(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(JUNIT, encoding="utf-8")
    outcomes = read_junit(path)
    assert outcomes.passed == 1
    assert outcomes.failed == [("tests.integration.test_a::test_bad[x]", "AssertionError: assert 2 == 3")]
    assert [name for name, _ in outcomes.errors] == ["tests.e2e.test_b::test_setup", "tests.e2e.test_broken"]
    assert outcomes.skipped == {"CUDA is required": 2}
    assert outcomes.total == 6
    excluded = tmp_path / "excluded.txt"
    excluded.write_text(COLLECTED, encoding="utf-8")
    assert read_excluded(excluded) == [
        "tests/integration/test_a.py::test_gpu[cpu]", "tests/e2e/test_b.py::TestLocal::test_assets",
    ]


def test_summary_lists_each_problem_and_warns_about_skips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    status, summary = _audit(tmp_path, junit=True)
    # pytest's exit status fails the job. The summary itself succeeds once both inputs exist.
    assert status == 0
    assert "Excluded by marker `cuda or local_data`: **2** tests" in summary
    assert "| 6 | 1 | 1 | 2 | 2 |" in summary
    assert "`tests.integration.test_a::test_bad[x]`: AssertionError: assert 2 == 3" in summary
    assert "`tests.e2e.test_broken`: collection failure" in summary
    assert "| 2 | CUDA is required |" in summary
    assert "::warning title=Skipped tests in remaining::2 tests were skipped" in capsys.readouterr().out


def test_missing_junit_fails_the_summary(tmp_path: Path) -> None:
    status, summary = _audit(tmp_path, junit=False)
    assert status == 1
    assert "pytest produced no JUnit report" in summary


@pytest.mark.parametrize(
    "collected",
    [
        "no tests collected (6257 deselected) in 0.36s\n",
        "\nno tests collected (40 deselected) in 75.12s (0:01:15)\n\n",
    ],
)
def test_a_shard_without_excluded_tests_reports_zero(tmp_path: Path, collected: str) -> None:
    (tmp_path / "excluded.txt").write_text(collected, encoding="utf-8")
    assert read_excluded(tmp_path / "excluded.txt") == []
    status, summary = _audit(tmp_path, junit=True, collected=collected)
    assert status == 0
    assert "Excluded by marker `cuda or local_data`: **0** tests" in summary


@pytest.mark.parametrize(
    "collected,reason",
    [
        # Below verbosity -1, pytest prints file counts and no summary line.
        ("tests/integration/test_a.py: 1\ntests/e2e/test_b.py: 1\n", "not pytest's collection summary"),
        # Without addopts' --disable-warnings, a warnings summary precedes the count.
        ("tests/integration/test_a.py::test_gpu[cpu]\n\n=== warnings summary ===\nsrc/a.py:1\n  DeprecationWarning: old\n\n"
         "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html\n1/40 tests collected (39 deselected) in 3.10s\n",
         "not node IDs"),
        ("tests/integration/test_a.py::test_gpu[cpu]\n\n2/40 tests collected (38 deselected) in 3.10s\n",
         "reported 2 selected tests but listed 1"),
        ("tests/integration/test_a.py::test_gpu[cpu]\n\n1/40 tests collected (39 deselected), 1 error in 3.10s\n",
         "collection errors"),
        ("no tests collected in 0.02s\n", "collected no tests"),
        ("ERROR: file or directory not found: tests/integration/missing\n", "not pytest's collection summary"),
        ("", "not pytest's collection summary"),
    ],
)
def test_a_listing_that_is_not_a_complete_collection_fails(tmp_path: Path, collected: str, reason: str) -> None:
    (tmp_path / "excluded.txt").write_text(collected, encoding="utf-8")
    with pytest.raises(ListingError, match=reason):
        read_excluded(tmp_path / "excluded.txt")
    status, summary = _audit(tmp_path, junit=True, collected=collected)
    # The JUnit report exists, but a listing failure must not read as zero exclusions.
    assert status == 1
    assert "The marker exclusion list could not be read" in summary and "**0** tests" not in summary


def _workflow() -> dict[str, Any]:
    workflow = yaml.safe_load((ROOT / ".github/workflows/integration-e2e-audit.yml").read_text(encoding="utf-8"))
    # PyYAML treats the unquoted key `on` as a YAML 1.1 boolean.
    workflow["on"] = workflow.pop(True)
    return cast(dict[str, Any], workflow)


def test_audit_never_runs_for_pull_requests_and_covers_each_test_once() -> None:
    workflow = _workflow()
    assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}
    assert workflow["concurrency"]["cancel-in-progress"] is True
    excluded = set(workflow["env"]["EXCLUDED_MARKERS"].split(" or "))
    assert excluded == {"cuda", "local_data"}
    job = workflow["jobs"]["audit"]
    assert job["timeout-minutes"] <= 60 and job["strategy"]["fail-fast"] is False
    shards = {entry["shard"]: entry for entry in job["strategy"]["matrix"]["include"]}
    arguments = {name: shlex.split(entry["paths"]) for name, entry in shards.items()}
    remaining = arguments["remaining"]
    ignored = {arg.removeprefix("--ignore=") for arg in remaining if arg.startswith("--ignore=")}
    split = {path for name in ("integration-tasks", "integration-scene") for path in arguments[name]}
    # The complement shard ignores exactly the split directories, so a new directory still runs.
    assert [arg for arg in remaining if not arg.startswith("--")] == ["tests/integration", "tests/e2e"]
    assert ignored == split and all(path.startswith("tests/integration/") for path in split)
    assert shards["web"]["paths"] == "src/tennis_web/tests"
    # Only the postgres shard has a database, and it runs what each directory shard leaves out for that reason.
    assert {name: entry["select"] for name, entry in shards.items()} == {
        "integration-tasks": "not postgres", "integration-scene": "not postgres", "remaining": "not postgres",
        "web": "(integration or e2e) and not postgres", "postgres": "postgres", "storage-boundaries": "",
    }
    assert [name for name, entry in shards.items() if entry["database"]] == ["postgres"]
    assert arguments["postgres"] == ["tests/integration", "tests/e2e", "src/tennis_web/tests"]
    assert {name: entry["storage_boundaries"] for name, entry in shards.items() if entry["storage_boundaries"] != "sample"} == {
        "storage-boundaries": "all",
    }
    steps = {step["name"]: step for step in job["steps"]}
    programs = steps["Install the pinned ffmpeg and rclone"]
    assert programs["if"] == "matrix.system_deps" and "install_system_deps.sh" in programs["run"]
    directory = {path: name for name in ("integration-tasks", "integration-scene") for path in arguments[name]}
    needing = {
        directory.get("/".join(path.relative_to(ROOT).parts[:3]), "remaining")
        for root in ("tests/integration", "tests/e2e")
        for path in (ROOT / root).rglob("test_*.py")
        if "@pytest.mark.system_deps" in path.read_text(encoding="utf-8")
    }
    assert needing <= {name for name, entry in shards.items() if entry["system_deps"]}
    connect = steps["Point the tests at the PostgreSQL service"]
    assert connect["if"] == "matrix.database" and "CI_REQUIRE_POSTGRES=1" in connect["run"]
    assert job["services"]["postgres"]["image"] == "${{ matrix.database && 'postgres:17' || '' }}"
    assert "if" not in steps["Test"] and "if" not in steps["List the tests excluded by marker"]
    for name in ("Summarize the audit", "Upload JUnit and logs"):
        assert steps[name]["if"] == "always()"
    upload = steps["Upload JUnit and logs"]["with"]
    # Writing results into the checkout changes the tree that source-integrity tests compare.
    assert upload["path"].startswith("${{ runner.temp }}/")
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    assert runs.count("$AUDIT_DIR") == runs.count("$RUNNER_TEMP/$AUDIT_DIR") == 4
    # The listing fixes the verbosity last; addopts and PYTEST_ADDOPTS cannot change its format.
    command = steps["List the tests excluded by marker"]["run"].replace("\\\n", " ")
    listing = shlex.split(command.split("-m pytest", 1)[1].split(">", 1)[0])
    assert listing[-1] == "--verbosity=-1" and "--collect-only" in listing
    assert not {"-q", "-qq", "-v", "--quiet", "--verbose"} & set(listing)
    assert upload["if-no-files-found"] == "error"
    assert all(part in upload["name"] for part in ("matrix.shard", "github.run_id", "github.run_attempt"))
