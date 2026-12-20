"""Unit contracts for detached local command execution and observation."""

from __future__ import annotations

import importlib
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.local_jobs import JOB, OPS, _write_meta
from tests.support.agents_ops.local_jobs import local_jobs as local_jobs


def test_new_jobs_reject_worktree_state_before_writing_private_files(
    tmp_path: Path, local_jobs: Any
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").write_text("gitdir: ../metadata")
    link = tmp_path / "link"
    link.symlink_to(repo)
    for folder in (repo, link):
        with pytest.raises(ValueError, match="outside Git worktrees"):
            local_jobs.start_job(
                name="sample", positional=["true"], root=folder / "jobs"
            )
    assert not (repo / "jobs").exists()


def test_jobs_root_matches_state_directory_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_jobs: Any
) -> None:
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg))
    monkeypatch.delenv("TL_LOCAL_JOBS_DIR", raising=False)
    assert (
        local_jobs.jobs_root() == xdg / "tennis-lab-agents/parent-sessions/local-jobs"
    )

    monkeypatch.setenv("TL_LOCAL_JOBS_DIR", "")
    assert (
        local_jobs.jobs_root() == xdg / "tennis-lab-agents/parent-sessions/local-jobs"
    )

    custom = tmp_path / "custom-jobs"
    monkeypatch.setenv("TL_LOCAL_JOBS_DIR", str(custom))
    assert local_jobs.jobs_root() == custom

    monkeypatch.setenv("TL_LOCAL_JOBS_DIR", "relative/path")
    with pytest.raises(ValueError, match="must be absolute"):
        local_jobs.jobs_root()


def test_resource_request_over_budget_records_failure_and_never_executes(
    tmp_path: Path, local_jobs: Any
) -> None:
    root = tmp_path / "jobs"
    job_dir = _write_meta(
        local_jobs, root, JOB, cwd=tmp_path, command=["touch", "unexpected"]
    )
    meta = local_jobs.read_meta(root, JOB)
    meta["cpu_slots"] = 11
    local_jobs.write_json_atomic(job_dir / "meta.json", meta)
    assert local_jobs.run_job(root, JOB) == 0
    assert not (tmp_path / "unexpected").exists()
    status = local_jobs.job_status(JOB, root=root)
    assert status["state"] == "failed"
    assert (
        "cpu_slots: 0 reserved + 11 requested > 10 limit"
        in status["resources"]["error"]
    )
    observed = local_jobs.job_status(JOB, root=root)
    assert observed is not None
    assert observed["state"] == "failed"
    assert "resource admission failed" in observed["log_excerpt"]


@pytest.mark.parametrize(
    ("command", "overrides", "expected"),
    [
        ([".venv/bin/python", "-m", "scripts.ci_metrics.prepush"], {}, (1, 3072)),
        (
            [
                "env",
                "PYTEST_ADDOPTS=-n 8",
                "python3",
                "-u",
                "-m",
                "scripts.ci_metrics.prepush",
                "--base",
                "main",
            ],
            {},
            (1, 3072),
        ),
        (
            ["python", "-m", "scripts.ci_metrics.prepush"],
            {"cpu_slots": 4, "memory_mib": 9216},
            (4, 9216),
        ),
        (["python", "-m", "scripts.ci_metrics.plan"], {}, (4, 9216)),
    ],
    ids=["prepush", "env-and-options", "explicit-estimate", "another-module"],
)
def test_local_job_reserves_for_the_serial_prepush_command(
    local_jobs: Any,
    tmp_path: Path,
    command: list[str],
    overrides: dict[str, int],
    expected: tuple[int, int],
) -> None:
    # The detached runner must accept records created before prepush was recognized.
    job_dir = _write_meta(local_jobs, tmp_path, JOB, cwd=tmp_path, command=command)
    meta = local_jobs.read_meta(job_dir.parent, JOB)
    planned, request, _ = local_jobs._plan_job({**meta, **overrides}, {}, tmp_path)
    assert planned == command
    assert (request.cpu_slots, request.memory_mib) == expected


@pytest.mark.parametrize(
    ("arguments", "override", "workers", "memory_mib"),
    [
        (["-qn8"], None, 8, 17408),
        (["-n", "auto"], "2", 2, 5120),
        (["--numprocesses=logical", "--maxprocesses", "3"], "6", 3, 7168),
    ],
)
def test_pytest_reservation_matches_real_xdist_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_jobs: Any,
    arguments: list[str],
    override: str | None,
    workers: int,
    memory_mib: int,
) -> None:
    from _pytest.config import get_config
    from xdist import plugin  # type: ignore[import-untyped]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_AUTO_NUM_WORKERS", raising=False)
    if override is not None:
        monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", override)
    common = ["--noconftest"]
    planner = importlib.import_module("lib.local_pytest")
    planned, request = planner.pytest_plan(
        [*common, *arguments],
        os.environ,
        local_jobs.Resources(10, 24576),
        cwd=tmp_path,
        wrapper=True,
    )
    for args in ([*common, *arguments], planned):
        config = get_config(args)
        config.pluginmanager.register(plugin, "xdist")
        config.parse(list(args))
        plugin.pytest_cmdline_main(config)
        assert len(config.option.tx) == workers
    assert planned[-2:] == ["-n", str(workers)]
    assert request.as_dict() == {"cpu_slots": workers, "memory_mib": memory_mib}


def test_pytest_rejects_worker_modes_without_a_local_count(
    tmp_path: Path, local_jobs: Any
) -> None:
    with pytest.raises(
        ValueError, match="local pytest requires -n instead of --tx or --px"
    ):
        local_jobs.job_pytest_plan(
            ["pytest", "--tx", "20*popen"],
            {},
            local_jobs.Resources(10, 24576),
            cwd=tmp_path,
        )


def test_detached_rejects_an_unresolved_wrapper_invocation(
    tmp_path: Path, local_jobs: Any
) -> None:
    with pytest.raises(ValueError, match="invoke the pytest wrapper directly"):
        local_jobs.job_pytest_plan(
            ["bash", "-x", ".agents/ops/pytest_locked.sh", "-n8"],
            {},
            local_jobs.Resources(10, 24576),
            cwd=tmp_path,
        )


def test_unit_cgroup_retains_a_reservation_after_the_last_fd_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_jobs: Any
) -> None:
    resources = importlib.import_module("lib.local_resources")
    cgroup_root = tmp_path / "cgroup"
    cgroup = cgroup_root / "tennis-lab-local-job-example.service"
    cgroup.mkdir(parents=True)
    monkeypatch.setattr(resources, "CGROUP_ROOT", cgroup_root)
    events = cgroup / "cgroup.events"
    events.write_text("populated 1\nfrozen 0\n")
    request = local_jobs.Resources(10, 24576)
    with resources.reserve(request, pytest.fail) as fd:
        assert resources.scope_command(
            ["true"], fd, cgroup, ops_directory=str(OPS)
        ) == ["true"]
    with local_jobs.open_state_directory(resources.pool_path()) as directory:
        assert resources._in_use(directory) == request
        events.write_text("populated 0\nfrozen 0\n")
        assert resources._in_use(directory) == local_jobs.Resources(0, 0)


def test_canonical_pool_is_independent_of_xdg_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_jobs: Any
) -> None:
    resources = importlib.import_module("lib.local_resources")
    monkeypatch.delenv("TL_LOCAL_RESOURCE_TEST_DIR")
    opened: list[Path] = []

    def open_directory(path: Path) -> Any:
        opened.append(path)
        return nullcontext()

    monkeypatch.setattr(resources, "open_state_directory", open_directory)
    runtime = Path(f"/run/user/{os.geteuid()}")
    for label in ("first", "second"):
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / label))
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / f"{label}-runtime"))
        assert resources.pool_path() == runtime / "tennis-lab-local-resources"
    assert opened == [runtime, runtime]
