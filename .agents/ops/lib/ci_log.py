"""GitHub Actions job logs: shared line patterns and a bounded failure excerpt."""

from __future__ import annotations

import re
from dataclasses import dataclass

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# A pytest result line, e.g. "FAILED tests/x.py::test_y - AssertionError: ...".
TEST = re.compile(r"\b(?:FAILED|ERROR)\s+(.+?\.py(?:::.+?)?)(?:\s+-\s+(.*))?$")
# GitHub prefixes every line with one timestamp and one space. The indentation
# after it belongs to the output (tracebacks), so only that prefix is removed.
LINE_TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\dT[0-9:.]+Z ")
SECTION = re.compile(r"^=+ (.+?) =+$")
RESULT = re.compile(r"\b\d+ (?:failed|passed|errors?|skipped)\b")
SUMMARY_SECTION = "short test summary info"
DETAIL_SECTIONS = {"FAILURES", "ERRORS"}
ERROR_MARKER = "##[error]"
ERROR_CONTEXT_LINES = 40
TAIL_LINES = 40
TESTS_LIMIT = 50
MIN_EXCERPT_CHARS = 1_000
TRUNCATED = "\n…[truncated; read log_file for the full log]"


@dataclass(frozen=True)
class Excerpt:
    """``kind`` names the rule that chose ``text``: pytest, error_context or log_tail."""

    kind: str
    text: str
    truncated: bool
    failed_tests: list[str]
    failed_tests_total: int


def output_lines(log: str) -> list[str]:
    return [
        LINE_TIMESTAMP.sub("", ANSI.sub("", line), count=1).rstrip()
        for line in log.splitlines()
    ]


def _sections(lines: list[str]) -> tuple[list[list[str]], list[list[str]]]:
    headers = [(i, m[1]) for i, line in enumerate(lines) if (m := SECTION.match(line))]
    summaries: list[list[str]] = []
    details: list[list[str]] = []
    for k, (start, title) in enumerate(headers):
        end = headers[k + 1][0] if k + 1 < len(headers) else len(lines)
        block = lines[start:end]
        if title == SUMMARY_SECTION:
            # The run's result line closes the summary; keep it with the list.
            if k + 1 < len(headers) and RESULT.search(headers[k + 1][1]):
                block.append(lines[end])
            summaries.append(block)
        elif title in DETAIL_SECTIONS:
            details.append(block)
    return summaries, details


def _error_context(lines: list[str]) -> list[str]:
    errors = [i for i, line in enumerate(lines) if ERROR_MARKER in line]
    keep: set[int] = set()
    for index in errors:
        keep.update(range(max(0, index - ERROR_CONTEXT_LINES), index + 1))
    out: list[str] = []
    previous = None
    for index in sorted(keep):
        if previous is not None and index != previous + 1:
            out.append("…")
        out.append(lines[index])
        previous = index
    return out


def _bounded(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[: limit - len(TRUNCATED)] + TRUNCATED, True


def failure_excerpt(log: str, limit: int) -> Excerpt:
    """Select the failure evidence of one job log within ``limit`` characters.

    pytest's summary comes first because it lists every failure compactly; the
    tracebacks follow until the budget ends. A log without pytest sections
    shows the output before each ``##[error]`` marker, or else its tail.
    """
    if type(limit) is not int or limit < MIN_EXCERPT_CHARS:
        raise ValueError(f"excerpt limit must be at least {MIN_EXCERPT_CHARS}")
    lines = output_lines(log)
    summaries, details = _sections(lines)
    if summaries or details:
        kind = "pytest"
        selected = ["\n".join(block) for block in summaries + details]
        source = [line for block in summaries for line in block] or lines
    elif context := _error_context(lines):
        kind, selected, source = "error_context", ["\n".join(context)], lines
    else:
        kind, selected, source = "log_tail", ["\n".join(lines[-TAIL_LINES:])], lines
    tests = list(
        dict.fromkeys(m[1].strip() for line in source if (m := TEST.search(line)))
    )
    text, truncated = _bounded("\n\n".join(selected), limit)
    return Excerpt(kind, text, truncated, tests[:TESTS_LIMIT], len(tests))
