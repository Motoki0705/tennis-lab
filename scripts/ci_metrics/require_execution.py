"""Require exactly one call report per selected test, including under xdist."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import pytest

_skipped: set[str] = set()
_selected: Counter[str] = Counter()
_calls: Counter[str] = Counter()


def pytest_configure() -> None:
    _skipped.clear()
    _selected.clear()
    _calls.clear()


def pytest_collection_finish(session: pytest.Session) -> None:
    _selected.update(item.nodeid for item in session.items)


@pytest.hookimpl(optionalhook=True)  # type: ignore[untyped-decorator]
def pytest_xdist_node_collection_finished(ids: Sequence[str]) -> None:
    # Each worker collects the whole suite. xdist checks their agreement.
    # The controller does not collect any items itself.
    if not _selected:
        _selected.update(ids)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.skipped:
        _skipped.add(report.nodeid)
    if report.when == "call":
        _calls[report.nodeid] += 1


def pytest_collectreport(report: pytest.CollectReport) -> None:
    if report.skipped:
        _skipped.add(report.nodeid)


def pytest_sessionfinish(session: pytest.Session) -> None:
    if hasattr(session.config, "workerinput"):
        # Only the controller sees call reports from every worker.
        return
    if not _skipped and _selected and _selected == _calls:
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_sep("=", "Requested tests were not fully executed", red=True)
        for label, nodes in (
            ("SKIPPED", _skipped),
            ("MISSING CALL", _selected - _calls),
            ("EXTRA CALL", _calls - _selected),
        ):
            for nodeid in sorted(nodes)[:10]:
                reporter.write_line(f"{label}: {nodeid}", red=True)
            if len(nodes) > 10:
                reporter.write_line(f"{label}: {len(nodes)} affected node IDs in total")
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
