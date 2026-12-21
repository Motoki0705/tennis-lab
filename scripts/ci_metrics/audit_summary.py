"""Summarize one shard of the weekly Integration and E2E audit.

The audit procedure is in ``tests/README.md`` (CI 外の試験の監査). pytest's exit
status decides the job. This summary only reports what ran, what failed, what was
skipped and which tests the marker expression left out, and fails when the shard
produced no JUnit report.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

LISTED_FAILURES = 50


@dataclass
class Outcomes:
    passed: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)

    @property
    def total(self) -> int:
        return self.passed + len(self.failed) + len(self.errors) + sum(self.skipped.values())


def _first_line(text: str | None) -> str:
    lines = (text or "").strip().splitlines()
    return lines[0][:300] if lines else ""


def read_junit(path: Path) -> Outcomes:
    outcomes = Outcomes()
    for case in ET.parse(path).iter("testcase"):
        name = "::".join(part for part in (case.get("classname"), case.get("name")) if part)
        failure, error, skipped = (case.find(tag) for tag in ("failure", "error", "skipped"))
        if error is not None:
            outcomes.errors.append((name, _first_line(error.get("message") or error.text)))
        elif failure is not None:
            outcomes.failed.append((name, _first_line(failure.get("message") or failure.text)))
        elif skipped is not None:
            outcomes.skipped[_first_line(skipped.get("message") or skipped.text) or "(no reason)"] += 1
        else:
            outcomes.passed += 1
    return outcomes


def read_excluded(path: Path) -> list[str]:
    """Node IDs printed by ``pytest --collect-only -qq`` for the excluded markers."""
    return [line for line in path.read_text(encoding="utf-8").splitlines() if "::" in line and not line.startswith(" ")]


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


def render(shard: str, markers: str, outcomes: Outcomes | None, excluded: list[str] | None) -> str:
    lines = [f"### Integration and E2E audit: {shard}", ""]
    if excluded is None:
        lines.append("The marker exclusion list is missing: the listing step did not finish.")
    else:
        lines.append(f"Excluded by marker `{markers}`: **{len(excluded)}** tests, listed in `excluded.txt`.")
    if outcomes is None:
        lines += ["", "**pytest produced no JUnit report.** See the job log and `pytest.log`."]
        return "\n".join(lines) + "\n"
    lines += [
        "",
        "| Run | Passed | Failed | Errors | Skipped |",
        "|---:|---:|---:|---:|---:|",
        f"| {outcomes.total} | {outcomes.passed} | {len(outcomes.failed)} | {len(outcomes.errors)} | {sum(outcomes.skipped.values())} |",
    ]
    for title, rows in (("Failed", outcomes.failed), ("Errors", outcomes.errors)):
        if rows:
            lines += ["", f"#### {title}", ""]
            lines += [f"- `{name}`: {_escape(message)}" for name, message in rows[:LISTED_FAILURES]]
            if len(rows) > LISTED_FAILURES:
                lines.append(f"- … {len(rows) - LISTED_FAILURES} more in `junit.xml`")
    if outcomes.skipped:
        lines += ["", "#### Skip reasons", "", "| Tests | Reason |", "|---:|---|"]
        lines += [f"| {count} | {_escape(reason)} |" for reason, count in outcomes.skipped.most_common()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True)
    parser.add_argument("--junit", required=True, type=Path)
    parser.add_argument("--excluded", required=True, type=Path)
    parser.add_argument("--markers", required=True, help="marker expression that excluded the listed tests")
    parser.add_argument("--summary", required=True, type=Path, help="Markdown file to append to")
    args = parser.parse_args(argv)
    outcomes = read_junit(args.junit) if args.junit.is_file() else None
    excluded = read_excluded(args.excluded) if args.excluded.is_file() else None
    with args.summary.open("a", encoding="utf-8") as summary:
        summary.write(render(args.shard, args.markers, outcomes, excluded))
    if outcomes is not None and outcomes.skipped:
        # A workflow command makes skipped tests visible on the run page, not only in the summary.
        print(f"::warning title=Skipped tests in {args.shard}::{sum(outcomes.skipped.values())} tests were skipped")
    return 0 if outcomes is not None and excluded is not None else 1


if __name__ == "__main__":
    sys.exit(main())
