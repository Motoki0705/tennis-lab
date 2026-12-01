"""Schema 2 parent metrics: exclusive components, lock kinds and private names."""

from __future__ import annotations

import fcntl
import importlib
import json
import resource
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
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
    assert not any(isinstance(f, module._ImportTimer) for f in sys.meta_path)
    assert subprocess.Popen is module._original_popen


class NoClock:
    """A ``time`` module stand-in for code that must not read any clock."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"read time.{name} while metrics are disabled")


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
            "PATCH repos/:repo/git/refs/{path}",
        ),
        # A known word deeper in a dynamic path is still part of that path.
        (
            "GET",
            API + "repos/o/r/contents/private/commits/merge?ref=main",
            "GET repos/:repo/contents/{path}",
        ),
        (
            "DELETE",
            API + "repos/o/r/issues/7/labels/private%20label",
            "DELETE repos/:repo/issues/:n/labels/{name}",
        ),
        ("GET", API + "repos/o/r/issues/private-name", "GET other"),
        ("GET", API + "repos/o/r/private/commits/merge", "GET other"),
        ("GET", API + "users/private-user", "GET users/{name}"),
        ("BREW", API + "repos/o/r/pulls/3/merge", "OTHER repos/:repo/pulls/:n/merge"),
        ("POST", API + "graphql", "POST graphql"),
        ("GET", "https://logs.example/job/9?sig=token", "GET download"),
    ],
)
def test_endpoint_template_maps_each_request_to_a_fixed_route(
    metrics: Any, method: str, url: str, expected: str
) -> None:
    template = metrics.endpoint_template(method, url, API)
    assert template == expected
    route = template.partition(" ")[2]
    assert route in {*metrics._GITHUB_ROUTES, "other", "download"}
    for private in ("secret", "private", "commits", "token", "main"):
        assert private not in template


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["git", "-C", "/private/repo", "rev-parse", "HEAD"], "git rev-parse"),
        (["/usr/bin/git", "-c", "user.name=x", "made-up-alias"], "git other"),
        (
            [sys.executable, "-m", "parent.worker_monitor", "/x"],
            "python -m parent.worker_monitor",
        ),
        ([sys.executable, "-m", "private_module", "--flag"], "python -m other"),
        (
            [sys.executable, "-X", "dev", "/x/y/merge_gate.py", "--state", "/s"],
            "python merge_gate.py",
        ),
        ([sys.executable, "/tmp/private-tool.py"], "python other"),
        # Children of a tl launch: the entry name from the running tree's table.
        (
            ["/private/runtime/bin/tl", "--generation", "000001-0123456789ab",
             "parent-worker-monitor", "/private/run"],
            "tl parent-worker-monitor",
        ),
        (["/x/bin/tl", "--dev", "/private/src", "merge-gate", "--x"], "tl merge-gate"),
        (["tl", "private-entry"], "tl other"),
        ([sys.executable, "-c", "print('private')"], "python -c"),
        (["/opt/tools/systemd-run", "--user", "--unit=private"], "systemd-run"),
        (["/tmp/bench-session-23456"], "other"),
        (["/private dir/has space"], "other"),
        ("git", "git"),
    ],
)
def test_program_name_maps_each_child_to_a_fixed_category(
    metrics: Any, argv: Any, expected: str
) -> None:
    name = metrics.program_name(argv)
    assert name == expected
    for private in ("private", "bench", "23456", "/"):
        assert private not in name


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("registry", "registry"),
        ("registry.lock", "registry"),
        # The checkout lock is gone; a file of that name is not a lock kind.
        ("ops-code.lock", "other"),
        ("ownership-0123abcd.lock", "ownership"),
        ("controller", "controller"),
        ("pr-lease", "pr-lease"),
        ("bench-session-23456.lock", "other"),
        ("registryx.lock", "other"),
        ("", "other"),
    ],
)
def test_lock_kind_keeps_only_known_lock_names(
    metrics: Any, name: str, expected: str
) -> None:
    assert metrics.lock_kind(name) == expected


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


def test_command_wall_breakdown_counts_nested_publication_work_once(
    metrics: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seconds = 0.0
    monkeypatch.setattr(
        metrics,
        "time",
        SimpleNamespace(
            time=lambda: seconds,
            monotonic=lambda: seconds,
            monotonic_ns=lambda: int(seconds * 1e9),
            perf_counter=lambda: seconds,
            thread_time=lambda: seconds,
        ),
    )
    path = tmp_path / "metrics.jsonl"
    with metrics.command("review-request", path):
        seconds += 1
        with metrics.timed("github.http"):
            seconds += 2
        with metrics.timed("publication.worker_logs"):
            seconds += 3
            with metrics.timed("subprocess.wait"):
                seconds += 4
            with metrics.timed("github.http"):
                seconds += 5
            with metrics.timed("lock.wait"):
                seconds += 6
        seconds += 7
        with metrics.timed("publication.decision_logs"), metrics.timed("registry.ipc"):
            seconds += 4
    row = recorded(path)
    assert row["elapsed_seconds"] == 32
    assert row["wall_breakdown_seconds"] == {
        "github": 2,
        "lock_wait": 6,
        "publication": 16,
        "local": 8,
    }
    assert row["components"]["github.http"]["wall_seconds"] == 7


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


def test_pr_lease_is_a_measured_lock_held_until_the_lease_ends(
    metrics: Any, tmp_path: Path
) -> None:
    leases = importlib.import_module("lib.ops_review.review_locks")
    path = tmp_path / "metrics.jsonl"
    with (
        metrics.command("merge-confirm", path),
        leases.pr_lease(tmp_path, "o/private-repo", 7),
    ):
        busy(0.01)
    text = path.read_text()
    lock = json.loads(text)["locks"]["pr-lease:ex"]
    assert (lock["acquisitions"], lock["held_at_exit"]) == (1, 0)
    assert lock["hold_seconds"] >= 0.01
    assert "private" not in text


def test_begin_keeps_the_entry_marks_in_order(
    metrics: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PARENT_METRICS_FILE", str(tmp_path / "metrics.jsonl"))
    monkeypatch.delenv(metrics.LAUNCH_ENV, raising=False)
    started = time.monotonic_ns(), time.thread_time()
    busy(0.01)
    validated = time.monotonic_ns(), time.thread_time()
    try:
        metrics.begin(started, (("runtime_validate", *validated),))
        with pytest.raises(ValueError, match="already started"):
            metrics.begin(started, ())
        phases = metrics._process.phases
    finally:
        metrics._disable()
    assert list(phases) == ["runtime_validate", "metrics_import"]
    assert phases["runtime_validate"]["cpu_seconds"] >= 0.01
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
        # An import of a loaded module reaches no finder and is not counted.
        exec("import metrics_import_probe")
    probe = sys.modules.pop("metrics_import_probe")
    row = recorded(path)
    assert row["subprocesses"]["git"]["count"] == 1
    assert row["components"]["import"]["count"] == 1
    # The loader the module keeps is the original one, not the timer's.
    assert probe.__spec__ is not None
    assert not isinstance(probe.__loader__, metrics._TimedLoader)
    assert not isinstance(probe.__spec__.loader, metrics._TimedLoader)
    assert row["resources"]["peak_rss_kib"] > 0
    # Without an entry there is no launch timeline (T0-T2).
    assert row["entry"] is False
    assert row["launch_seconds"] is None and row["startup_cpu_seconds"] is None


def test_disabled_metrics_leave_no_hooks_or_rows(metrics: Any, tmp_path: Path) -> None:
    with metrics.command("status", None) as row, metrics.timed("registry.read"):
        assert metrics._process is None
    assert "components" not in row
    assert list(tmp_path.iterdir()) == []


def test_disabled_reads_and_locks_read_no_clock(
    metrics: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    files = importlib.import_module("lib.state_files")
    assert files._read_observer is None
    state = tmp_path / "state.json"
    state.write_text('{"a": 1}')
    for module in (files, metrics):
        monkeypatch.setattr(module, "time", NoClock())
    assert files.read_state_text(state) == '{"a": 1}'
    assert files.read_observed_text(state) == '{"a": 1}'
    # Outside a command, as in a controller service.
    with (tmp_path / "controller.lock").open("a") as lock:
        metrics.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB, kind="controller")
        metrics.closed(lock)


def test_observed_text_reads_count_as_their_file_kind(
    metrics: Any, tmp_path: Path
) -> None:
    files = importlib.import_module("lib.state_files")
    progression = tmp_path / "progressions/run/state.json"
    progression.parent.mkdir(parents=True)
    progression.write_text("{}" + " " * 10)
    path = tmp_path / "metrics.jsonl"
    with metrics.command("merge-status", path):
        assert files.read_observed_text(progression) == "{}" + " " * 10
    assert recorded(path)["files"]["progression_state"] == {
        "count": 1,
        "bytes": 12,
        "seconds": pytest.approx(0.0, abs=1.0),
        "large_count": 0,
        "large_bytes": 0,
        "max_bytes": 12,
    }


def test_invalid_launch_time_fails_before_measuring(
    metrics: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PARENT_METRICS_FILE", str(tmp_path / "metrics.jsonl"))
    for value, message in (("soon", "nanoseconds"), (str(2**62), "later")):
        monkeypatch.setenv(metrics.LAUNCH_ENV, value)
        with pytest.raises(ValueError, match=message):
            metrics.begin((time.monotonic_ns(), time.thread_time()), ())


def test_launch_time_comes_from_the_launcher_or_the_process_start(
    metrics: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PARENT_METRICS_FILE", str(tmp_path / "metrics.jsonl"))
    started = time.monotonic_ns(), time.thread_time()
    # The launcher exports its CLOCK_MONOTONIC start in TL_RUNTIME_LAUNCH_NS.
    monkeypatch.setenv(metrics.LAUNCH_ENV, str(started[0] - 250_000_000))
    try:
        metrics.begin(started, ())
        launch = metrics._process.launch_seconds, metrics._process.launch_source
    finally:
        metrics._disable()
    assert launch == (pytest.approx(0.25), "tl_runtime")
    # Without it (a launch environment passed on without tl, as in the tests'
    # development launches), T0 is the kernel's process start time.
    monkeypatch.delenv(metrics.LAUNCH_ENV)
    try:
        metrics.begin((time.monotonic_ns(), time.thread_time()), ())
        seconds, source = (
            metrics._process.launch_seconds,
            metrics._process.launch_source,
        )
    finally:
        metrics._disable()
    assert source == "proc_stat" and 0 <= seconds < time.monotonic()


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


def _leaf(value: int) -> int:
    return value


# A leaf frame wider than one recursion step of _faults_at, so that some depth
# always leaves less room than the leaf needs before a chunk boundary.
_leaf.__code__ = _leaf.__code__.replace(co_stacksize=400)


def _faults_at(depth: int, calls: int) -> int:
    """This thread's minor faults while ``calls`` leaf calls run ``depth`` frames down."""
    if depth:
        return _faults_at(depth - 1, calls)
    before = resource.getrusage(resource.RUSAGE_THREAD).ru_minflt
    for value in range(calls):
        _leaf(value)
    return resource.getrusage(resource.RUSAGE_THREAD).ru_minflt - before


def test_own_stack_keeps_a_loop_at_a_chunk_boundary_from_faulting(
    metrics: Any,
) -> None:
    """CPython 3.11 maps a new 16 KiB frame chunk for each call across a boundary.

    Without the own stack, some depth puts every leaf call in a fresh chunk
    (at least one fault per call); above ``run_on_own_stack`` no depth does.
    """
    calls, depths = 100, range(300)
    plain = max(_faults_at(depth, calls) for depth in depths)
    own = metrics.run_on_own_stack(
        lambda: max(_faults_at(depth, calls) for depth in depths)
    )
    assert plain >= calls
    assert own < calls // 10


def test_own_stack_passes_arguments_results_and_errors(metrics: Any) -> None:
    assert metrics.run_on_own_stack(divmod, 7, 2) == (3, 1)
    with pytest.raises(ZeroDivisionError):
        metrics.run_on_own_stack(divmod, 1, 0)
