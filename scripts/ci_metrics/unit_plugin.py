"""Audit spin test --unit-ci on each collecting process, before any test runs."""

from __future__ import annotations

import tomllib
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

pytest_plugins = ("scripts.ci_metrics.unit_boundaries",)

_ROOTS = ("tests/unit", "src/tennis_web/tests")
_EXCLUDED = {"local_data", "cuda", "postgres", "system_deps", "integration", "e2e"}
_modules: set[str] = set()


def pytest_configure(config: pytest.Config) -> None:
    _modules.clear()
    # The last-failed plugin can return empty file reports before our
    # collection hook sees the items. Check pytest's parsed option here.
    if config.getoption("lf", default=False):
        raise pytest.UsageError("CPU Unit cannot use --lf/--last-failed")
    for option, flag in (
        ("collectonly", "--collect-only"),
        ("setupplan", "--setup-plan"),
        ("setuponly", "--setup-only"),
        ("showfixtures", "--fixtures"),
        ("show_fixtures_per_test", "--fixtures-per-test"),
        ("markers", "--markers"),
    ):
        if config.getoption(option, default=False):
            raise pytest.UsageError(f"CPU Unit cannot use {flag}")
    # The effective ini values already include -o and PYTEST_ADDOPTS. Read
    # the repository file separately before any collectors use those values.
    project = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if config.inipath != project or config.rootpath != project.parent:
        raise pytest.UsageError("CPU Unit requires the repository pyproject.toml and root")
    with project.open("rb") as stream:
        canonical = tomllib.load(stream)["tool"]["pytest"]["ini_options"]
    for name in ("python_files", "python_classes", "python_functions"):
        if config.getini(name) != canonical[name]:
            raise pytest.UsageError(
                f"CPU Unit requires {name} from pyproject.toml: {canonical[name]!r}"
            )


def pytest_collectreport(report: pytest.CollectReport) -> None:
    # Count modules even when all their items are environmental or they only
    # supply helpers. Collection errors and skips are independently fatal.
    if report.nodeid.endswith(".py"):
        _modules.add(report.nodeid)


@pytest.hookimpl(wrapper=True, tryfirst=True)  # type: ignore[untyped-decorator]
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> Generator[None, Any, Any]:
    """Compare the original items with the result of pytest's marker selection."""
    files = {
        path.relative_to(config.rootpath).as_posix()
        for root in _ROOTS
        for pattern in config.getini("python_files")
        for path in (config.rootpath / root).rglob(pattern)
        if path.is_file()
    }
    expected = {
        item.nodeid
        for item in items
        if item.nodeid.split("::", 1)[0] in files
        and not any(mark.name in _EXCLUDED for mark in item.iter_markers())
    }
    result = yield
    selected = {item.nodeid for item in items}
    problems = []
    for label, missing in (
        ("uncollected files", files - _modules),
        ("missing CPU units", expected - selected),
        ("unexpected tests", selected - expected),
    ):
        if missing:
            problems.append(f"{label} ({len(missing)}): {sorted(missing)[:10]}")
    if not selected:
        problems.append("no CPU units selected")
    if len(items) != len(selected):
        problems.append("duplicate node IDs")
    if problems:
        # Forward a regular collection failure to xdist's controller too.
        config.hook.pytest_collectreport(
            report=pytest.CollectReport(
                nodeid="CPU unit selection",
                outcome="failed",
                longrepr="\n".join(problems),
                result=[],
            )
        )
        items.clear()
    return result
