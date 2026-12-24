"""Summarize one shard of the weekly Integration and E2E audit.

The audit procedure is in ``tests/README.md`` (CI 外の試験の監査). pytest's exit
status decides the job. This summary only reports what ran, what failed, what was
skipped and which tests the marker expression left out. It fails when the shard
produced no JUnit report or when the exclusion list is missing or unreadable.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

LISTED_FAILURES = 50
# The last line of ``pytest --collect-only --verbosity=-1``. The workflow fixes the
# verbosity, because node IDs are printed only at -1 and the default comes from addopts.
COLLECTED = re.compile(
    r"(?:(?P<selected>\d+)/(?P<total>\d+) tests? collected|(?P<all>\d+) tests? collected|(?P<none>no tests collected))"
    r"(?: \((?P<deselected>\d+) deselected\))?(?P<rest>,[^()]*)? in [0-9.]+s(?: \([0-9:]+\))?"
)


class ListingError(ValueError):
    """The marker listing is not the output of a successful node ID collection."""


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
    """Node IDs printed by ``pytest --collect-only --verbosity=-1`` for the excluded markers.

    The count in pytest's last line must equal the listed node IDs. A collection
    error, another output format or a run that collected nothing raises
    ``ListingError``, so a failed listing is never reported as zero exclusions.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines or not (summary := COLLECTED.fullmatch(lines[-1].strip("= "))):
        raise ListingError(f"the last line is not pytest's collection summary: {lines[-1] if lines else '(empty)'!r}")
    if summary["rest"] and "error" in summary["rest"]:
        raise ListingError(f"pytest reported collection errors: {lines[-1]!r}")
    if summary["none"] and summary["deselected"] is None:
        raise ListingError("pytest collected no tests in the shard's paths")
    body = lines[:-1]
    if body and not body[-1].strip():
        body.pop()
    nodes = [line for line in body if "::" in line and not line.startswith(" ")]
    if len(nodes) != len(body):
        raise ListingError(f"the listing has lines that are not node IDs, such as {next(line for line in body if line not in nodes)!r}")
    expected = 0 if summary["none"] else int(summary["selected"] or summary["all"])
    if len(nodes) != expected:
        raise ListingError(f"pytest reported {expected} selected tests but listed {len(nodes)} node IDs")
    return nodes


def _escape(text: str) -> str:
    return text.replace("|", "\\|")


def render(shard: str, markers: str, outcomes: Outcomes | None, excluded: list[str] | ListingError | None) -> str:
    lines = [f"### Integration and E2E audit: {shard}", ""]
    if excluded is None:
        lines.append("The marker exclusion list is missing: the listing step did not finish.")
    elif isinstance(excluded, ListingError):
        lines.append(f"**The marker exclusion list could not be read:** {_escape(str(excluded))}. See `excluded.txt`.")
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
    excluded: list[str] | ListingError | None = None
    if args.excluded.is_file():
        try:
            excluded = read_excluded(args.excluded)
        except ListingError as error:
            excluded = error
    with args.summary.open("a", encoding="utf-8") as summary:
        summary.write(render(args.shard, args.markers, outcomes, excluded))
    if outcomes is not None and outcomes.skipped:
        # A workflow command makes skipped tests visible on the run page, not only in the summary.
        print(f"::warning title=Skipped tests in {args.shard}::{sum(outcomes.skipped.values())} tests were skipped")
    if isinstance(excluded, ListingError):
        print(f"::error title=Unreadable exclusion list in {args.shard}::{excluded}")
    return 0 if outcomes is not None and isinstance(excluded, list) else 1


if __name__ == "__main__":
    sys.exit(main())
