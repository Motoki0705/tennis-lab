"""Bounded excerpts of GitHub Actions job logs for the automatic repair prompt."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
STAMP = "2026-11-29T06:42:30.0720219Z "


@pytest.fixture
def ci_log(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("lib.ci_log")


def github_log(*lines: str) -> str:
    return "".join(STAMP + line + "\n" for line in lines)


def pytest_lines(failures: int = 1) -> list[str]:
    lines = ["[gw1] PASSED tests/test_a.py::test_ok"] * 3
    lines.append("=" * 20 + " FAILURES " + "=" * 20)
    for i in range(failures):
        lines += [
            "_" * 8 + f" test_bad_{i} " + "_" * 8,
            f"    def test_bad_{i}() -> None:",
            ">       assert value == 2",
            "E       assert 1 == 2",
            f"tests/test_a.py:{i + 10}: AssertionError",
        ]
    lines += [
        "=" * 10 + " warnings summary " + "=" * 10,
        "DeprecationWarning: noise",
        "=" * 20 + " short test summary info " + "=" * 20,
        *(
            f"FAILED tests/test_a.py::test_bad_{i} - assert 1 == 2"
            for i in range(failures)
        ),
        "=" * 10 + f" {failures} failed, 3 passed in 9.00s " + "=" * 10,
        "##[error]Process completed with exit code 1.",
        "Post job cleanup.",
    ]
    return lines


def test_pytest_excerpt_puts_the_summary_first_and_keeps_traceback_indentation(
    ci_log: Any,
) -> None:
    excerpt = ci_log.failure_excerpt(github_log(*pytest_lines()), 10_000)
    assert excerpt.kind == "pytest" and not excerpt.truncated
    summary, details = excerpt.text.split("\n\n")
    assert summary.splitlines() == [
        "=" * 20 + " short test summary info " + "=" * 20,
        "FAILED tests/test_a.py::test_bad_0 - assert 1 == 2",
        "=" * 10 + " 1 failed, 3 passed in 9.00s " + "=" * 10,
    ]
    assert ">       assert value == 2\nE       assert 1 == 2" in details
    for noise in ("PASSED", "warnings summary", "Post job cleanup", STAMP.strip()):
        assert noise not in excerpt.text
    assert excerpt.failed_tests == ["tests/test_a.py::test_bad_0"]
    assert excerpt.failed_tests_total == 1


def test_large_logs_are_cut_at_the_limit_after_the_summary(ci_log: Any) -> None:
    excerpt = ci_log.failure_excerpt(github_log(*pytest_lines(500)), 5_000)
    assert excerpt.truncated
    assert len(excerpt.text) == 5_000
    assert excerpt.text.startswith("=" * 20 + " short test summary info")
    assert excerpt.text.endswith(ci_log.TRUNCATED)
    assert len(excerpt.failed_tests) == ci_log.TESTS_LIMIT
    assert excerpt.failed_tests_total == 500


def test_a_log_without_pytest_sections_shows_the_output_before_each_error(
    ci_log: Any,
) -> None:
    lines = [f"setup {i}" for i in range(100)]
    lines += [
        "src/a.py:3:1: F401 unused import",
        "##[error]Process completed with exit code 1.",
    ]
    lines += [f"between {i}" for i in range(100)]
    lines += ["##[error]Second step failed."]
    excerpt = ci_log.failure_excerpt(github_log(*lines), 10_000)
    assert excerpt.kind == "error_context"
    shown = excerpt.text.splitlines()
    first = shown.index("##[error]Process completed with exit code 1.")
    assert first == ci_log.ERROR_CONTEXT_LINES
    assert shown[first - 1] == "src/a.py:3:1: F401 unused import"
    assert shown[first + 1] == "…"
    assert shown[-1] == "##[error]Second step failed."
    assert "setup 0" not in shown and "between 0" not in shown
    assert excerpt.failed_tests == []


def test_a_log_without_failure_markers_shows_its_tail(ci_log: Any) -> None:
    lines = [f"line {i}" for i in range(100)]
    excerpt = ci_log.failure_excerpt(github_log(*lines), 10_000)
    assert excerpt.kind == "log_tail"
    assert excerpt.text.splitlines() == lines[-ci_log.TAIL_LINES :]


@pytest.mark.parametrize("limit", [999, 1_000.0, True])
def test_the_limit_must_leave_room_for_evidence(ci_log: Any, limit: Any) -> None:
    with pytest.raises(ValueError, match="at least 1000"):
        ci_log.failure_excerpt("log", limit)


def test_worker_instruction_refuses_input_above_the_codex_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    api = importlib.import_module("parent.worker_instruction")

    def prepare(size: int) -> Any:
        return api.prepare_instruction(1, 2, tmp_path, "b", "", "x" * size)

    fixed = len(prepare(0).text)
    room = api.CODEX_INPUT_LIMIT - fixed
    assert len(prepare(room).text) == api.CODEX_INPUT_LIMIT
    with pytest.raises(api.InstructionTooLarge, match="at most 1048576"):
        prepare(room + 1)
