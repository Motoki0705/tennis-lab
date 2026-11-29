"""Schema 2 parent metrics: exclusive components, lock kinds and private names."""

from __future__ import annotations

import builtins
import fcntl
import importlib
import json
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
API = "https://api.github.com/"


@pytest.fixture
def metrics(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.syspath_prepend(str(OPS))
    module = importlib.import_module("parent.metrics")
    assert module._process is None
    yield module
    # Every test must leave the interpreter's hooks as it found them.
    assert module._process is None
    assert builtins.__import__ is module._original_import
    assert subprocess.Popen is module._original_popen


def busy(seconds: float) -> None:
    end = time.thread_time() + seconds
    while time.thread_time() < end:
        pass


def recorded(path: Path) -> dict[str, Any]:
    (line,) = path.read_text().splitlines()
    row: dict[str, Any] = json.loads(line)
    return row


@pytest.mark.parametrize(
    ("method", "url", "expected"),
    [
        (
            "GET",
            API + "repos/secret-owner/secret-repo/issues/123/comments?per_page=100",
            "GET repos/:repo/issues/:n/comments",
        ),
        (
            "PATCH",
            API + "repos/o/r/git/refs/heads/codex/private-branch",
            "PATCH repos/:repo/git/refs/heads/:x/:x",
        ),
        ("POST", API + "graphql", "POST graphql"),
        ("GET", "https://logs.example/job/9?sig=token", "GET download"),
    ],
)
def test_endpoint_template_keeps_only_the_api_shape(
    metrics: Any, method: str, url: str, expected: str
) -> None:
    assert metrics.endpoint_template(method, url, API) == expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["git", "-C", "/private/repo", "rev-parse", "HEAD"], "git rev-parse"),
        (["/usr/bin/git", "-c", "user.name=x", "made-up-alias"], "git :x"),
        ([sys.executable, "-m", "parent.worker_monitor", "/private"], None),
        (["/opt/tools/systemd-run", "--user", "--unit=private"], "systemd-run"),
        (["/private dir/has space"], "other"),
        ("git", "git"),
    ],
)
def test_program_name_never_keeps_paths_or_arguments(
    metrics: Any, argv: Any, expected: str | None
) -> None:
    name = metrics.program_name(argv)
    assert name == (expected or "python -m parent.worker_monitor")
    assert "private" not in name


def test_components_are_exclusive_and_cover_nested_cpu(
    metrics: Any, tmp_path: Path
) -> None:
    path = tmp_path / "metrics.jsonl"
    with metrics.command("status", path), metrics.timed("outer"):
        busy(0.02)
        with metrics.timed("inner"):
            busy(0.03)
    components = recorded(path)["components"]
    outer, inner = components["outer"], components["inner"]
    assert (outer["count"], inner["count"]) == (1, 1)
    # The outer section is charged only for its own 20 ms, not the inner 30 ms.
    assert 0.015 <= outer["cpu_seconds"] < 0.03
    assert inner["cpu_seconds"] >= 0.03
    assert outer["wall_seconds"] < inner["wall_seconds"] + 0.02


def test_lock_kinds_record_wait_hold_and_release_on_close(
    metrics: Any, tmp_path: Path
) -> None:
    path = tmp_path / "metrics.jsonl"
    with metrics.command("register", path):
        with (tmp_path / "registry.lock").open("a") as registry:
            metrics.flock(registry, fcntl.LOCK_EX, kind="registry")
            busy(0.01)
            metrics.flock(registry, fcntl.LOCK_UN)
        with (tmp_path / "operation.lock").open("a") as operation:
            metrics.flock(operation, fcntl.LOCK_SH, kind="operation")
            metrics.closed(operation)
        held = (tmp_path / "ownership.lock").open("a")
        metrics.flock(held, fcntl.LOCK_EX, kind="ownership")
    held.close()
    row = recorded(path)
    locks = row["locks"]
    assert set(locks) == {"registry:ex", "operation:sh", "ownership:ex"}
    assert locks["registry:ex"]["acquisitions"] == 1
    assert locks["registry:ex"]["hold_seconds"] >= 0.01
    assert locks["operation:sh"]["held_at_exit"] == 0
    assert locks["ownership:ex"]["held_at_exit"] == 1
    # The v1 total still counts exclusive waits only.
    assert row["lock_wait_seconds"] == pytest.approx(
        locks["registry:ex"]["wait_seconds"] + locks["ownership:ex"]["wait_seconds"]
    )


def test_checkout_lock_records_fold_into_lock_kinds(
    metrics: Any, tmp_path: Path
) -> None:
    checkout = importlib.import_module("lib.checkout_lock")
    path = tmp_path / "metrics.jsonl"
    with ExitStack() as still_held, metrics.command("status", path):
        with checkout._file_lock(tmp_path / "ops-code.lock"):
            busy(0.01)
        still_held.enter_context(
            checkout._file_lock(tmp_path / "registry.lock", exclusive=True)
        )
    locks = recorded(path)["locks"]
    assert set(locks) == {"ops-code:sh", "registry:ex"}
    assert locks["ops-code:sh"]["acquisitions"] == 1
    assert locks["ops-code:sh"]["hold_seconds"] >= 0.01
    assert (
        locks["ops-code:sh"]["held_at_exit"],
        locks["registry:ex"]["held_at_exit"],
    ) == (0, 1)
    # The direct command drops its records when it ends.
    assert checkout.lock_records() == [] and checkout._lock_records is None


def test_begin_keeps_the_entry_marks_in_order(
    metrics: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PARENT_METRICS_FILE", str(tmp_path / "metrics.jsonl"))
    monkeypatch.delenv(metrics.LAUNCH_ENV, raising=False)
    started = time.monotonic_ns(), time.thread_time()
    busy(0.01)
    guarded = time.monotonic_ns(), time.thread_time()
    try:
        metrics.begin(started, (("checkout_guard", *guarded),))
        with pytest.raises(ValueError, match="already started"):
            metrics.begin(started, ())
        phases = metrics._process.phases
    finally:
        metrics._disable()
    assert list(phases) == ["checkout_guard", "metrics_import"]
    assert phases["checkout_guard"]["cpu_seconds"] >= 0.01
    assert 0 <= phases["metrics_import"]["wall_seconds"] < 1


def test_direct_command_counts_children_imports_and_restores_hooks(
    metrics: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "metrics_import_probe.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "metrics_import_probe", raising=False)
    path = tmp_path / "metrics.jsonl"
    with metrics.command("delegate", path):
        assert subprocess.Popen is not metrics._original_popen
        subprocess.run(["git", "--version"], check=True, capture_output=True)
        exec("import metrics_import_probe")
    sys.modules.pop("metrics_import_probe")
    row = recorded(path)
    assert row["subprocesses"]["git"]["count"] == 1
    assert row["components"]["import"]["count"] == 1
    assert row["resources"]["peak_rss_kib"] > 0
    # Without an entry there is no launch timeline (T0-T2).
    assert row["entry"] is False
    assert row["launch_seconds"] is None and row["startup_cpu_seconds"] is None


def test_disabled_metrics_leave_no_hooks_or_rows(metrics: Any, tmp_path: Path) -> None:
    with metrics.command("status", None) as row, metrics.timed("registry.read"):
        assert metrics._process is None
    assert "components" not in row
    assert list(tmp_path.iterdir()) == []


def test_invalid_launch_time_fails_before_measuring(
    metrics: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PARENT_METRICS_FILE", str(tmp_path / "metrics.jsonl"))
    for value, message in (("soon", "nanoseconds"), (str(2**62), "later")):
        monkeypatch.setenv(metrics.LAUNCH_ENV, value)
        with pytest.raises(ValueError, match=message):
            metrics.begin((time.monotonic_ns(), time.thread_time()), ())


def test_section_overhead_is_small_against_a_registry_parse(
    metrics: Any, tmp_path: Path
) -> None:
    """A section costs microseconds; one registry record parse costs milliseconds."""
    sections = 20_000
    with metrics.command("status", tmp_path / "metrics.jsonl"):
        started = time.thread_time()
        for _ in range(sections):
            with metrics.timed("probe"):
                pass
        enabled = (time.thread_time() - started) / sections
    started = time.thread_time()
    for _ in range(sections):
        with metrics.timed("probe"):
            pass
    disabled = (time.thread_time() - started) / sections
    # Generous bounds for loaded CI hosts; typical values are ~2 us and ~0.1 us.
    assert enabled < 50e-6
    assert disabled < 5e-6
