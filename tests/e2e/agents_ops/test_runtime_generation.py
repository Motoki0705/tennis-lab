"""Run the ops entrypoints from a Git archive with the launcher environment."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
from contextlib import ExitStack, closing
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_agent_runtime import Harness
from tests.e2e.agents_ops.test_cleanup import Lab
from tests.e2e.agents_ops.test_parent_session import ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.native_registry import place_registry

ROOT = Path(__file__).resolve().parents[3]
TABLE = ".agents/ops/runtime/entries.json"
MANIFEST = ".agents/ops/runtime/generation.json"
GENERATION_FD_ENV = "TL_RUNTIME_GENERATION_FD"


def _git(root: Path, *args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        input=data,
        capture_output=True,
        check=True,
        timeout=15,
    ).stdout


@dataclass(frozen=True)
class Archive:
    root: Path
    source_sha: str

    @property
    def generation(self) -> str:
        return "000001-" + self.source_sha[:12]

    @property
    def entries(self) -> dict[str, dict[str, str]]:
        data: dict[str, dict[str, str]] = json.loads((self.root / TABLE).read_bytes())[
            "entries"
        ]
        return data

    def stage(self, work: Path) -> Archive:
        root = work / "runtime/generations" / self.generation
        shutil.copytree(self.root, root)
        return Archive(root, self.source_sha)

    def environment(
        self, work: Path, repo: Path, *, inherit: dict[str, str] | None = None
    ) -> dict[str, str]:
        env = {
            name: value
            for name, value in (os.environ if inherit is None else inherit).items()
            if not name.startswith(("TL_RUNTIME_", "TENNIS_LAB_CHECKOUT_"))
            and name not in {"TL_REPO_ROOT", "PYTHONHOME"}
        }
        env.update(
            PYTHONPATH=f"{self.root}/.agents/ops{os.pathsep}{self.root}",
            PYTHONDONTWRITEBYTECODE="1",
            TL_RUNTIME_GENERATION=self.generation,
            TL_RUNTIME_ROOT=str(self.root),
            TL_RUNTIME_SOURCE_SHA=self.source_sha,
            TL_REPO_ROOT=str(repo),
            TL_RUNTIME_HOME=str(self.root.parents[1]),
            TL_RUNTIME_LAUNCH_NS="42",
            TL_RUNTIME_CALLER_PYTHONPATH="./caller-only",
            XDG_STATE_HOME=str(work / "state"),
        )
        return env


@pytest.fixture(scope="module")
def archived(tmp_path_factory: pytest.TempPathFactory) -> Archive:
    """Archive the tracked source with a standalone Git index and object store."""
    directory = tmp_path_factory.mktemp("ops-archive")
    source = directory / "git"
    source.mkdir()
    paths = json.loads((ROOT / MANIFEST).read_bytes())["paths"]
    tracked = _git(ROOT, "ls-files", "-z", "--", *paths)
    _git(source, "init", "-q")
    _git(
        source,
        f"--work-tree={ROOT}",
        "add",
        "-f",
        "--pathspec-from-file=-",
        "--pathspec-file-nul",
        data=tracked,
    )
    tree = _git(source, "write-tree").decode().strip()
    sha = (
        _git(
            source,
            "-c",
            "user.name=archive fixture",
            "-c",
            "user.email=archive@example.invalid",
            "commit-tree",
            tree,
            "-m",
            "runtime fixture",
        )
        .decode()
        .strip()
    )
    payload = _git(source, "archive", sha, "--", *paths)
    root = directory / "runtime/generations" / ("000001-" + sha[:12])
    root.mkdir(parents=True)
    with tarfile.open(fileobj=BytesIO(payload)) as tar:
        tar.extractall(root, filter="data")
    place_registry(root)
    # The parts of the frozen manifest that Python reads (tl-runtime writes it).
    objects = _git(source, "rev-parse", *(f"{sha}:{path}" for path in paths))
    manifest = {
        "id": root.name,
        "source_sha": sha,
        "tree_ids": dict(zip(paths, objects.decode().split(), strict=True)),
    }
    (root / ".tl-generation.json").write_text(json.dumps(manifest))
    return Archive(root, sha)


def _run(
    module: str,
    *args: str,
    cwd: Path,
    env: dict[str, str],
    pass_fds: tuple[int, ...] = (),
    stdout: int = subprocess.PIPE,
    by_supervisor: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Start an entry as ``tl`` would, holding the generation's shared lock.

    ``tl-runtime`` starts its own steps, such as ``runtime.verify``, without the
    launcher: ``by_supervisor`` leaves out the descriptor as it does.
    """
    guard = None
    if (
        not by_supervisor
        and "TL_RUNTIME_GENERATION" in env
        and GENERATION_FD_ENV not in env
    ):
        guard = os.open(env["TL_RUNTIME_ROOT"], os.O_RDONLY | os.O_DIRECTORY)
        fcntl.flock(guard, fcntl.LOCK_SH)
        env = {**env, GENERATION_FD_ENV: str(guard)}
        pass_fds = (*pass_fds, guard)
    try:
        return subprocess.run(
            [sys.executable, "-P", "-m", module, *args],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
            pass_fds=pass_fds,
            timeout=35,
        )
    finally:
        if guard is not None:
            os.close(guard)


def _memory(repo: Path) -> Path:
    memory = repo / ".agents/memory"
    for name in ("decision", "environment", "gotcha", "workflow"):
        (memory / name).mkdir(parents=True)
    skill = repo / ".agents/skills/memory/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("# Memory\n\n## 形式\n")
    summary = memory / "SUMMARY.md"
    summary.write_text("original summary\n")
    return summary


def test_all_entry_sources_are_resolvable_by_launcher(
    archived: Archive, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    entries = importlib.import_module("runtime.entries")
    assert len(archived.entries) == 48
    for entry, row in archived.entries.items():
        source = entries.runnable_source(archived.root, row["module"])
        assert source.is_file(), (entry, source)
        assert source.is_relative_to(archived.root), (entry, source)
        if entry == "review-evaluation":
            assert source == archived.root / ".agents/ops/review/evaluation/__main__.py"


@pytest.mark.parametrize("has_guard", [True, False], ids=["inherited", "legacy"])
def test_generation_child_passes_guard_and_another_fd(
    tmp_path: Path, archived: Archive, has_guard: bool
) -> None:
    candidate = archived.stage(tmp_path)
    env = candidate.environment(tmp_path, tmp_path)
    launcher = Path(env["TL_RUNTIME_HOME"]) / "bin/tl"
    launcher.parent.mkdir()
    launcher.write_text(
        f"#!{sys.executable}\n"
        """import os, sys
from pathlib import Path

flag, generation, entry, ready = sys.argv[1:]
assert flag == '--generation' and entry == 'parent'
directory = Path(os.environ['TL_RUNTIME_HOME']) / 'generations' / generation
fd = os.environ.get('TL_RUNTIME_GENERATION_FD')
if fd is not None:
    assert os.path.samestat(os.fstat(int(fd)), directory.stat())
os.write(int(ready), f'{generation} {fd}'.encode())
"""
    )
    launcher.chmod(0o700)
    source = """
import sys
from runtime.context import child_command
ready = int(sys.argv[1])
launch = child_command('parent', str(ready))
with launch.popen(env={'TEST_ONLY': '1'}, pass_fds=(ready,), start_new_session=True) as child:
    raise SystemExit(child.wait(timeout=5))
"""
    dir_fd = os.open(candidate.root, os.O_RDONLY | os.O_DIRECTORY)
    read_fd, write_fd = os.pipe()
    try:
        try:
            if has_guard:
                fcntl.flock(dir_fd, fcntl.LOCK_SH)
                env[GENERATION_FD_ENV] = str(dir_fd)
            result = subprocess.run(
                [sys.executable, "-P", "-c", source, str(write_fd)],
                cwd=tmp_path,
                env=env,
                pass_fds=(write_fd, dir_fd) if has_guard else (write_fd,),
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        finally:
            os.close(write_fd)
            os.close(dir_fd)
        assert result.returncode == 0, result.stderr
        assert os.read(read_fd, 128).decode() == (
            f"{candidate.generation} {dir_fd if has_guard else None}"
        )
    finally:
        os.close(read_fd)


def test_detached_runtime_launches_remove_generation_fd(
    tmp_path: Path, archived: Archive
) -> None:
    candidate = archived.stage(tmp_path)
    _git(tmp_path, "init", "-q")
    env = candidate.environment(tmp_path, tmp_path)
    commands = tmp_path / "systemd.jsonl"
    systemd = tmp_path / "bin/systemd-run"
    systemd.parent.mkdir()
    systemd.write_text(
        f"#!{sys.executable}\n"
        f"""import json, os, sys
assert 'TL_RUNTIME_GENERATION_FD' not in os.environ
flags = sys.argv[1:sys.argv.index('--')]
unsets = next(flag.split('=', 2)[2].split() for flag in flags
             if flag.startswith('--property=UnsetEnvironment='))
assert 'TL_RUNTIME_GENERATION_FD' in unsets
assert not any(flag.startswith('--setenv=TL_RUNTIME_GENERATION_FD') for flag in flags)
with open({str(commands)!r}, 'a') as stream:
    stream.write(json.dumps(sys.argv[sys.argv.index('--') + 1:]) + '\\n')
"""
    )
    systemd.chmod(0o700)
    env["PATH"] = str(systemd.parent) + os.pathsep + env["PATH"]
    source = """
from pathlib import Path
from lib.ops_review.controller_service import launch
from parent.local_jobs import start_job
from parent.state import Store
from parent.worker_monitor import start

root = Path.cwd()
store = Store(root / 'registry')
launch(store.directory / 'progressions/run/state.json', root)
start(store, 'o/r', 1, 2, 'primary', 'a' * 32)
start_job(name='probe', positional=['true'], root=root / 'local-jobs')
"""
    fd = os.open(candidate.root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        env[GENERATION_FD_ENV] = str(fd)
        result = subprocess.run(
            [sys.executable, "-P", "-c", source],
            cwd=tmp_path,
            env=env,
            pass_fds=(fd,),
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    finally:
        os.close(fd)
    assert result.returncode == 0, result.stderr
    assert [json.loads(line)[:4] for line in commands.read_text().splitlines()] == [
        [
            str(Path(env["TL_RUNTIME_HOME"]) / "bin/tl"),
            "--generation",
            candidate.generation,
            entry,
        ]
        for entry in ("merge-gate", "parent-worker-monitor", "parent-local-jobs")
    ]


def test_all_entries_help_from_git_archive(tmp_path: Path, archived: Archive) -> None:
    archived = archived.stage(tmp_path)
    launcher_cwd = tmp_path / "caller"
    launcher_cwd.mkdir()
    # Python -P plus the launcher's PYTHONPATH must win over the invoking cwd.
    (launcher_cwd / "parent.py").write_text("raise RuntimeError('cwd leaked')")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    assert _git(repo, "rev-parse", "--show-toplevel").decode().strip() == str(repo)
    assert not (archived.root / ".git").exists()
    assert (
        subprocess.run(
            ["git", "-C", str(archived.root), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            check=False,
        ).returncode
        != 0
    )
    env = archived.environment(tmp_path, repo)
    for entry, row in archived.entries.items():
        result = _run(row["module"], "--help", cwd=launcher_cwd, env=env)
        assert result.returncode == 0, (entry, result.stderr)
        assert "usage:" in result.stdout.lower(), entry
    del env["TL_REPO_ROOT"]
    rejected = _run("parent", "--help", cwd=launcher_cwd, env=env)
    assert rejected.returncode == 78
    error = json.loads(rejected.stderr)
    assert error["code"] == "runtime_environment_invalid"
    assert "TL_REPO_ROOT" in error["detail"]
    assert not (tmp_path / "state").exists()
    assert not (archived.root / ".agents/memory").exists()


def test_archive_targets_configured_repo_not_the_caller(
    archived: Archive, parent_env: ParentEnv
) -> None:
    work = parent_env.root
    archived = archived.stage(work)
    target = parent_env.repo
    run_git(target, "remote", "add", "origin", "https://github.com/o/r.git")
    caller = work / "caller"
    caller.mkdir()
    run_git(caller, "init", "-q")
    run_git(caller, "remote", "add", "origin", "https://github.com/wrong/repo.git")
    input_summary = _memory(caller)
    output_summary = _memory(target)
    env = archived.environment(work, target, inherit=parent_env.env)
    env["GIT_DIR"] = str(caller / ".git")
    runtime_home = Path(env["TL_RUNTIME_HOME"])
    pending = {"reason": "dependency_mismatch", "source_sha": "f" * 40}
    (runtime_home / "status.json").write_text(json.dumps({"pending": pending}))
    status = _run("parent", "--parent", "1", "status", cwd=caller, env=env)
    assert status.returncode == 0, status.stderr
    result = json.loads(status.stdout)
    assert result["repo"] == "o/r"
    assert result["parent"] == 1
    assert parent_env.calls()
    assert result["runtime"] == {
        "mode": "generation",
        "generation": archived.generation,
        "source_sha": archived.source_sha,
        "pending": pending,
        # The session has no Skill state yet: it is told once to re-read.
        "skill_notice": result["runtime"]["skill_notice"],
    }
    assert result["runtime"]["skill_notice"]["since_generation"] is None
    store = _run("parent", "state-migrate", cwd=caller, env=env)
    assert store.returncode == 0, store.stderr
    assert json.loads(store.stdout)["version"] == 2
    sync = _run("shared_memory", "sync-index", cwd=caller, env=env)
    assert sync.returncode == 0, sync.stderr
    assert output_summary.read_text().startswith("# 共有memory SUMMARY")
    assert input_summary.read_text() == "original summary\n"
    assert not (archived.root / ".agents/memory").exists()


def test_skill_notice_reaches_a_session_once_through_the_parent_entry(
    archived: Archive, parent_env: ParentEnv
) -> None:
    work = parent_env.root
    first = archived.stage(work)
    run_git(parent_env.repo, "remote", "add", "origin", "https://github.com/o/r.git")
    skill = ".agents/skills/parent-session/SKILL.md"
    # The session works in an older checkout whose Skill text differs, and has
    # no Skill state: it began before this generation.
    old = work / "old-checkout"
    (old / skill).parent.mkdir(parents=True)
    (old / skill).write_text("# 旧い親セッション\n")

    def status(generation: Archive, **options: Any) -> subprocess.CompletedProcess[str]:
        env = generation.environment(work, parent_env.repo, inherit=parent_env.env)
        env["TL_RUNTIME_GENERATION"] = generation.root.name
        return _run("parent", "--parent", "1", "status", cwd=old, env=env, **options)

    def notice(result: subprocess.CompletedProcess[str]) -> Any:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)["runtime"]["skill_notice"]

    env = first.environment(work, parent_env.repo, inherit=parent_env.env)
    session = f"claude:{env['CLAUDE_CODE_SESSION_ID']}"
    directory = Path(env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    directory.mkdir(parents=True)
    (directory / "registry.json").write_text(
        json.dumps(
            {
                "version": 1,
                "parents": {
                    "o/r#1": {
                        "session": session,
                        "status": "active",
                        "generation": 1,
                        "tasks": {},
                        "reviews": [],
                    }
                },
            }
        )
    )
    (Path(env["TL_RUNTIME_HOME"]) / "status.json").write_text(
        json.dumps({"pending": {"detail": str(first.root)}})
    )
    for command in (
        ("summary", "--text", "世代の試験"),
        ("assignments",),
        ("--parent", "1", "summary", "--text", "親番号付きの要約"),
    ):
        response = _run("parent", *command, cwd=old, env=env)
        assert response.returncode == 0, response.stderr
        assert json.loads(response.stdout)["runtime"] == {
            "mode": "generation",
            "generation": first.generation,
            "source_sha": first.source_sha,
        }
        assert session not in response.stdout and str(work) not in response.stdout

    # A response that is never written out does not consume its notice.
    read, write = os.pipe()
    os.close(read)
    try:
        lost = status(first, stdout=write)
    finally:
        os.close(write)
    assert lost.returncode != 0 and "Broken pipe" in lost.stderr

    started = notice(status(first))
    assert started["generation"] == first.root.name
    assert started["since_generation"] is None
    assert started["changes"] == []
    reread = [Path(path) for path in started["reread"]]
    assert first.root / skill in reread
    # Absolute paths in the generation: the old checkout's copy is not read.
    for path in reread:
        assert path.is_absolute() and path.is_relative_to(first.root), path
        assert path.is_file()
    assert (first.root / skill).read_text() != (old / skill).read_text()
    assert notice(status(first)) is None

    # The next generation changes one section of the Skill.
    root = work / "runtime/generations" / ("000002-" + first.source_sha[:12])
    shutil.copytree(first.root, root)
    manifest_path = root / ".tl-generation.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(id=root.name)
    manifest["tree_ids"][".agents/skills"] = "0" * 40
    manifest_path.write_text(json.dumps(manifest))
    with (root / skill).open("a", encoding="utf-8") as file:
        file.write("## 通知の試験\n\n追加した節。\n")
    second = Archive(root, first.source_sha)
    changed = notice(status(second))
    assert changed["since_generation"] == first.root.name
    assert changed["changes"] == [
        {
            "path": skill,
            "change": "modified",
            "sections": ["親Issueを進める > 通知の試験"],
        }
    ]
    assert changed["reread"] == [str(root / skill)]
    assert notice(status(second)) is None


def test_generation_cleanup_apply_auto_uses_only_target_repository(
    tmp_path: Path, archived: Archive
) -> None:
    candidate = archived.stage(tmp_path)
    target, caller = Lab(tmp_path / "target"), Lab(tmp_path / "caller")
    branch = "feat/merged"
    target.pr(branch, target.branch(branch))
    caller_branch = "feat/caller"
    caller.pr(caller_branch, caller.branch(caller_branch))
    target.prs.extend(caller.prs)
    original_caller_tip = caller.tip(caller_branch)
    env = candidate.environment(tmp_path, target.repo, inherit=target.env)
    env.update(
        GIT_DIR=str(caller.repo / ".git"),
        GIT_WORK_TREE=str(caller.repo),
        GIT_INDEX_FILE=str(caller.repo / ".git/index"),
        GIT_COMMON_DIR=str(caller.repo / ".git"),
        GIT_OBJECT_DIRECTORY=str(caller.repo / ".git/objects"),
        GIT_ALTERNATE_OBJECT_DIRECTORIES=str(caller.repo / ".git/objects"),
        GIT_NAMESPACE="caller",
    )
    args = target.argv("apply-auto", "--no-disk")
    del args[1:3]  # Use the repo selected by the launch environment.
    result = _run("cleanup.cleanup", *args, cwd=caller.repo, env=env)
    assert result.returncode == 0, result.stderr
    assert not target.has_branch(branch)
    assert caller.tip(caller_branch) == original_caller_tip
    assert target.report()["repo"] == str(target.repo)


def test_generation_ops_install_runs_code_root_installer(
    tmp_path: Path, archived: Archive
) -> None:
    candidate = archived.stage(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    install = repo / ".agents/ops/install_units.sh"
    install.parent.mkdir(parents=True)
    install.write_text("echo 'target checkout installer ran' >&2\nexit 42\n")
    shutil.copytree(
        candidate.root / ".agents/ops/cleanup/systemd",
        repo / ".agents/ops/cleanup/systemd",
    )
    env = candidate.environment(tmp_path, repo)
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    result = _run("ops_control", "install", "cleanup", "--dry-run", cwd=repo, env=env)
    assert result.returncode == 0, result.stderr
    assert (
        str(repo / ".agents/ops/cleanup/systemd/tennis-lab-cleanup.timer")
        in result.stdout
    )
    assert not (tmp_path / "config").exists()


@pytest.mark.parametrize("caller_pythonpath", ["./caller-libs", None])
def test_generation_agent_detaches_the_launch_from_worker_worktree_tools(
    tmp_path: Path, archived: Archive, fake_d_drive: Path, caller_pythonpath: str | None
) -> None:
    candidate = archived.stage(tmp_path)
    harness = Harness(tmp_path)
    worker_ops = harness.work / ".agents/ops"
    shutil.copytree(candidate.root / ".agents/ops/runtime", worker_ops / "runtime")
    record = tmp_path / "worker-probe.json"
    executable = tmp_path / "bin/codex"
    original = executable.read_text()
    # Ops code the agent imports from its worktree sees no inherited launch:
    # it must be started through tl like any other caller.
    probe = (
        "import json\n"
        "import runtime.context as context\n"
        "try:\n"
        "    context.current()\n"
        "except context.RuntimeContextError as exc:\n"
        "    print(json.dumps([exc.code, context.__file__]))\n"
    )
    spy = f"""
    launched = subprocess.check_output(
        [{sys.executable!r}, "-P", "-c", {probe!r}],
        env={{**os.environ, "PYTHONPATH": ".agents/ops"}},
        text=True,
    )
    Path({str(record)!r}).write_text(json.dumps({{
        "runtime": sorted(k for k in os.environ if k.startswith("TL_RUNTIME_") or k == "TL_REPO_ROOT"),
        "pythonpath": os.environ.get("PYTHONPATH"),
        "checkout": json.loads(launched),
    }}))
"""
    executable.write_text(
        original.replace("def main() -> None:\n", "def main() -> None:\n" + spy, 1)
    )
    env = candidate.environment(tmp_path, harness.work, inherit=harness.env)
    if caller_pythonpath is None:
        del env["TL_RUNTIME_CALLER_PYTHONPATH"]
    else:
        env["TL_RUNTIME_CALLER_PYTHONPATH"] = caller_pythonpath
    fd = os.open(candidate.root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        env[GENERATION_FD_ENV] = str(fd)
        result = _run(
            "lib.agent_runtime",
            *harness.cmd()[2:],
            cwd=tmp_path,
            env=env,
            pass_fds=(fd,),
        )
    finally:
        os.close(fd)
    assert result.returncode == 0, result.stderr
    assert json.loads(record.read_text()) == {
        "runtime": [],
        "pythonpath": caller_pythonpath,
        "checkout": [
            "runtime_launcher_required",
            str(worker_ops / "runtime/context.py"),
        ],
    }


@pytest.mark.parametrize("dev", [False, True])
def test_launcher_rejects_runtime_imported_outside_selected_source(
    tmp_path: Path, archived: Archive, dev: bool
) -> None:
    candidate = archived.stage(tmp_path)
    env = candidate.environment(tmp_path, tmp_path)
    if dev:
        del env["TL_RUNTIME_GENERATION"]
        del env["TL_RUNTIME_SOURCE_SHA"]
    env["PYTHONPATH"] = str(ROOT / ".agents/ops")
    result = _run("parent", "--help", cwd=tmp_path, env=env)
    assert result.returncode == 78
    assert json.loads(result.stderr)["code"] == "runtime_environment_invalid"


def _write_dependency_lock(path: Path, *, mismatch: str | None) -> None:
    # Test the real metadata comparison even when the host's shared .venv is
    # behind the repository lock. The published uv.lock is exercised separately.
    names = (
        "fastapi",
        "jsonschema",
        "markdown-it-py",
        "packaging",
        "pillow",
        "pydantic",
        "pytest",
        "pytest-xdist",
        "pyyaml",
        "requests",
        "uvicorn",
        "pydantic-core",
    )
    rows = ["version = 1", 'requires-python = ">=3.11"']
    for name in names:
        pinned = "0.0.1" if name == mismatch else version(name)
        rows.extend(("", "[[package]]", f'name = "{name}"', f'version = "{pinned}"'))
        if name == "pydantic":
            rows.append(
                'dependencies = [{name = "pydantic-core", marker = "python_version >= \'3.11\'"}]'
            )
    path.write_text("\n".join(rows) + "\n")


def _state_files(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


BOARD_STORAGE = ".agents/ops/board/storage.py"
BOARD_PROTOCOL = ("--board-migration-protocol", "1")
VERIFY = ".agents/ops/runtime/verify.py"
BOARD_ACTIVATION = ".agents/ops/runtime/board_activation.py"
SESSION_SCHEMA = ".agents/ops/board/session_schema.py"
STATE_CONTRACT = ".agents/ops/runtime/state_contract.py"
BOARD_POST_ID = "00000000000000000000000000000001"


@dataclass
class BoardRuntime:
    publisher: Path
    repo: Path
    env: dict[str, str]
    database: Path

    def run(self, command: str, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(ROOT / ".native/bin" / command), *args],
            cwd=self.repo,
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
            timeout=35,
        )

    def runtime(self, *args: str) -> dict[str, Any]:
        result = self.run("tl-runtime", *args)
        assert result.returncode == 0, (result.stdout, result.stderr)
        value: dict[str, Any] = json.loads(result.stdout)
        return value

    def publish(self, storage_source: str) -> str:
        (self.publisher / BOARD_STORAGE).write_text(storage_source)
        _git(self.publisher, "add", "-u")
        return _publish_board_generation(self.publisher)

    def enable_session_migration(self, compatible_sha: str) -> None:
        table = self.publisher / TABLE
        settings = json.loads(table.read_bytes())
        settings["board_session_migration"] = True
        table.write_text(json.dumps(settings))
        gate = self.publisher / BOARD_ACTIVATION
        gate.write_text(
            re.sub(
                r"^COMPATIBLE_FROM = .*$",
                f'COMPATIBLE_FROM = "{compatible_sha}"',
                gate.read_text(),
                flags=re.MULTILINE,
            )
        )


def _publish_board_generation(publisher: Path) -> str:
    _git(
        publisher,
        "-c",
        "user.name=runtime fixture",
        "-c",
        "user.email=runtime@example.invalid",
        "commit",
        "-qm",
        "board generation",
    )
    _git(publisher, "push", "-q", "origin", "main")
    return _git(publisher, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def board_runtime(tmp_path: Path, archived: Archive) -> BoardRuntime:
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", "--initial-branch=main", str(origin))
    publisher = tmp_path / "publisher"
    shutil.copytree(archived.root, publisher)
    _git(publisher, "init", "-q", "--initial-branch=main")
    _git(publisher, "remote", "add", "origin", str(origin))
    # Keep the archive fixture's real verifier and parent CLI. Reuse its built
    # registry binary so repeated generation preparations need no Cargo build.
    paths = [".agents/ops", "src", "uv.lock"]
    workspace = ".agents/ops/native"
    (publisher / MANIFEST).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "paths": paths,
                "native": {"workspace": workspace, "binaries": ["tl-registry"]},
            }
        )
    )
    (publisher / TABLE).write_text(
        '{"schema_version":1,"board_migration_protocol":1,"entries":{"parent":{"module":"parent"}}}'
    )
    _write_dependency_lock(publisher / "uv.lock", mismatch=None)
    storage = publisher / BOARD_STORAGE
    # This synthetic v6 generation uses the guarded Store from this release.
    storage.write_text(
        storage.read_text()
        .replace("    _question_details_schema,\n", "")
        .replace(
            "    connection.execute(\n"
            '        "SELECT post_id, operation, options, while_waiting FROM question_details LIMIT 0"\n'
            "    )\n",
            "",
        )
    )
    _git(publisher, "add", "-f", "--", *paths)
    _publish_board_generation(publisher)
    repo = tmp_path / "checkout"
    _git(tmp_path, "clone", "-q", str(origin), str(repo))
    env = archived.environment(tmp_path, repo)
    home = tmp_path / "runtime"
    env.update(TL_RUNTIME_HOME=str(home))
    state = Path(env["XDG_STATE_HOME"]) / "tennis-lab-agents"
    database = state / "board/board.sqlite3"
    runtime = BoardRuntime(publisher, repo, env, database)
    initialized = runtime.run(
        "tl-runtime",
        "init",
        "--repo-root",
        str(repo),
        "--python",
        sys.executable,
        "--cargo",
        "/bin/false",
    )
    assert initialized.returncode == 0, initialized.stderr
    tree = _git(publisher, "rev-parse", f"HEAD:{workspace}").decode().strip()
    cache = home / "native-cache" / tree
    cache.mkdir(parents=True)
    shutil.copy2(archived.root / ".native/bin/tl-registry", cache)
    database.parent.mkdir(parents=True)
    registry = state / "parent-sessions/registry.json"
    registry.parent.mkdir()
    registry.write_text(
        json.dumps(
            {
                "version": 1,
                "parents": {
                    "o/r#1": {
                        "session": "codex:fixture",
                        "status": "active",
                        "generation": 1,
                        "tasks": {},
                        "reviews": [],
                    }
                },
            }
        )
    )
    return runtime


def _seed_v6_board(connection: sqlite3.Connection) -> None:
    storage = importlib.import_module("board.storage")
    assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    connection.execute("PRAGMA wal_autocheckpoint=0")
    connection.execute("PRAGMA foreign_keys=ON")
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        for migration in storage.MIGRATIONS[:6]:
            migration(connection)
        connection.execute("PRAGMA user_version=6")
        connection.execute(
            "INSERT INTO name_assignments (id, name, repo, parent, assigned_at) "
            "VALUES (1, 'Aaron', 'o/r', 1, '2026-11-01T00:00:00+00:00')"
        )
        connection.execute(
            "INSERT INTO posts (id, created_at, sender_assignment_id, sender_name, "
            "sender_repo, sender_parent, kind, broadcast, subject, body, thread_id) "
            "VALUES (?, '2026-11-01T00:00:01+00:00', 1, 'Aaron', 'o/r', 1, "
            "'question', 0, 'Fixture question', 'Keep this text', ?)",
            (BOARD_POST_ID, BOARD_POST_ID),
        )
        connection.execute(
            "INSERT INTO recipients (post_id, name) VALUES (?, 'human')",
            (BOARD_POST_ID,),
        )
        connection.execute(
            "INSERT INTO deliveries (post_id, idempotency_key, state) "
            "VALUES (?, ?, 'available')",
            (BOARD_POST_ID, "fixture-delivery"),
        )


def _board_bytes_and_signatures(
    database: Path,
) -> dict[str, tuple[bytes, tuple[int, ...]]]:
    snapshot: dict[str, tuple[bytes, tuple[int, ...]]] = {}
    for path in (database, database.with_name(database.name + "-wal")):
        if path.exists():
            info = path.stat()
            snapshot[path.name] = (
                path.read_bytes(),
                (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                ),
            )
    return snapshot


@pytest.fixture
def session_board_runtime(
    board_runtime: BoardRuntime, archived: Archive, tmp_path: Path
) -> tuple[BoardRuntime, str, str]:
    runtime = board_runtime
    old = runtime.runtime("update")["candidate_id"]
    compatible = runtime.publish((archived.root / BOARD_STORAGE).read_text())
    active = runtime.runtime("update")
    assert active["outcome"] == "activated", active
    runtime.enable_session_migration(compatible)
    # A transient unit can remain after its process drops the Launcher flock.
    systemctl = tmp_path / "systemctl"
    systemctl.write_text("""#!/bin/sh
set -eu
[ -n "${TEST_STALE_GENERATION:-}" ] || exit 0
case "$3" in
    list-units) echo 'tennis-lab-worker-wait-test.service loaded deactivating stop-post' ;;
    show) echo "ExecStopPost={ argv[]=tl --generation $TEST_STALE_GENERATION parent-worker-monitor ; }" ;;
    *) exit 1 ;;
esac
""")
    systemctl.chmod(0o755)
    runtime.env["PATH"] = f"{tmp_path}{os.pathsep}{runtime.env['PATH']}"
    return runtime, old, active["candidate_id"]


def _seed_v7_sessions(runtime: BoardRuntime) -> Path:
    registry = runtime.database.parent.parent / "parent-sessions/registry.json"
    value = json.loads(registry.read_bytes())
    owner = value["parents"]["o/r#1"]
    owner["display_summary"] = "Current summary"
    value["parents"].update(
        {
            "o/r#2": {
                **owner,
                "status": "handoff_pending",
                "session": "codex:pending",
                "display_summary": None,
            },
            "o/r#3": {**owner, "status": "released"},
            "o/r#4": {**owner, "status": "ended", "session": "agy:former"},
            "o/r#5": {**owner, "session": "dispatcher-reservation:placeholder"},
        }
    )
    registry.write_text(json.dumps(value))
    with closing(sqlite3.connect(runtime.database)) as connection:
        _seed_v6_board(connection)
        storage = importlib.import_module("board.storage")
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            storage.MIGRATIONS[6](connection)
            connection.execute("PRAGMA user_version=7")
            connection.executemany(
                "INSERT INTO name_assignments (id, name, repo, parent, assigned_at, retired_at) "
                "VALUES (?, ?, 'o/r', ?, '2026-11-01T00:00:00Z', ?)",
                [
                    (2, "Adam", 2, None),
                    (3, "Adrian", 3, None),
                    (4, "Albert", 4, "2026-11-02T00:00:00Z"),
                    (5, "Alex", 5, None),
                ],
            )
            connection.executemany(
                "INSERT INTO recipients (post_id, assignment_id, name, repo, parent) "
                "VALUES (?, ?, ?, 'o/r', ?)",
                [
                    (BOARD_POST_ID, assignment, name, assignment)
                    for assignment, name in [(2, "Adam"), (3, "Adrian"), (5, "Alex")]
                ],
            )
            connection.execute(
                "UPDATE recipients SET read_at='2026-11-03T00:00:00Z' WHERE assignment_id=3"
            )
            connection.execute(
                "INSERT INTO name_renames VALUES (1, 1, 'Abel', 'Aaron', '2026-11-01T00:00:00Z')"
            )
            connection.execute(
                "INSERT INTO reactions VALUES (?, 'parent', 3, 'eyes', '2026-11-01T00:00:01Z')",
                (BOARD_POST_ID,),
            )
    return registry


def _published_board_version(runtime: BoardRuntime) -> int:
    with closing(sqlite3.connect(runtime.database)) as connection:
        return int(connection.execute("PRAGMA user_version").fetchone()[0])


@pytest.mark.parametrize("blocking", ["active_generation", "flock", "stop_post"])
def test_v8_activation_waits_for_compatible_generations(
    session_board_runtime: tuple[BoardRuntime, str, str],
    archived: Archive,
    blocking: str,
) -> None:
    runtime, old, compatible = session_board_runtime
    registry = _seed_v7_sessions(runtime)
    if blocking == "active_generation":
        # Simulate an active generation that predates the required source history.
        runtime.enable_session_migration("f" * 40)
    if blocking == "stop_post":
        runtime.env["TEST_STALE_GENERATION"] = old
    sha = runtime.publish((archived.root / BOARD_STORAGE).read_text())
    home = Path(runtime.env["TL_RUNTIME_HOME"])
    with ExitStack() as stack:
        if blocking == "flock":
            fd = os.open(home / "generations" / old, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_SH)
        update = runtime.runtime("update")
        assert update["outcome"] == "held", update
        status = runtime.runtime("status")
        assert status["active"]["id"] == compatible
        assert status["last_update"]["pending"]["reason"] == "state_incompatible"
        detail = (
            "compatibility stages"
            if blocking == "active_generation"
            else "fixed-generation"
        )
        assert detail in status["last_update"]["pending"]["detail"]
        blocking_generation = compatible if blocking == "active_generation" else old
        assert blocking_generation in status["last_update"]["pending"]["detail"]
        assert str(home) not in status["last_update"]["pending"]["detail"]
        held = runtime.run(
            "tl", "--generation", update["candidate_id"], "parent", "--help"
        )
        assert held.returncode != 0 and "active_generation_invalid" in held.stderr
        assert _published_board_version(runtime) == 7
        assert not (registry.parent / "sessions").exists()
    if blocking == "active_generation":
        runtime.enable_session_migration(status["active"]["source_sha"])
        sha = runtime.publish((archived.root / BOARD_STORAGE).read_text())
    runtime.env.pop("TEST_STALE_GENERATION", None)
    activated = runtime.runtime("update", "--recheck")
    assert activated["outcome"] == "activated", activated
    assert activated["detected_sha"] == sha
    assert _published_board_version(runtime) == 8
    receipt = json.loads(
        runtime.run("tl", "parent", "board", "migration-check").stdout
    )["counts"]
    assert receipt["mismatches"] == 0 and receipt["parents"] == 5
    assert receipt["name_assignments"] == 5 and receipt["live_names"] == 2
    assert receipt["unread"] == 3 and receipt["pending_acceptance"] == 1
    assert (
        receipt["name_renames"]
        == receipt["reactions"]
        == receipt["missing_legacy"]
        == 1
    )
    with closing(sqlite3.connect(runtime.database)) as connection:
        assert connection.execute(
            "SELECT id FROM name_assignments WHERE retired_at IS NULL ORDER BY id"
        ).fetchall() == [(1,), (2,)]
        assert connection.execute(
            "SELECT retired_at, session_key FROM name_assignments WHERE id=4"
        ).fetchone() == ("2026-11-02T00:00:00Z", None)
        assert connection.execute(
            "SELECT session_key FROM name_assignments WHERE id IN (3, 5) ORDER BY id"
        ).fetchall() == [(None,), (None,)]
    sessions = [
        json.loads(path.read_bytes())
        for path in (registry.parent / "sessions").glob("*.json")
    ]
    assert {record["display_summary"] for record in sessions} == {
        "Current summary",
        None,
    }
    assert len(sessions) == 2
    assert runtime.runtime("update", "--recheck")["outcome"] == "unchanged"


def _post_command(
    runtime: BoardRuntime, tmp_path: Path
) -> tuple[list[str], dict[str, str]]:
    body = tmp_path / "message.txt"
    body.write_text("A message sent while the runtime is changing.\n")
    env = {**runtime.env, "CODEX_SESSION_ID": "fixture", "CODEX_THREAD_ID": "fixture"}
    for name in (
        "CLAUDE_CODE_SESSION_ID",
        "ANTIGRAVITY_CONVERSATION_ID",
    ):
        env.pop(name, None)
    return [
        str(ROOT / ".native/bin/tl"),
        "parent",
        "board",
        "post",
        "--to",
        "human",
        "--kind",
        "info",
        "--subject",
        "During activation",
        "--body-file",
        str(body),
    ], env


def test_v8_activation_creates_a_complete_board_when_missing(
    session_board_runtime: tuple[BoardRuntime, str, str], archived: Archive
) -> None:
    runtime, _, _ = session_board_runtime
    assert not runtime.database.exists()
    runtime.publish((archived.root / BOARD_STORAGE).read_text())
    update = runtime.runtime("update")
    assert update["outcome"] == "activated", update
    assert _published_board_version(runtime) == 8
    with closing(sqlite3.connect(runtime.database)) as connection:
        assert connection.execute(
            "SELECT count FROM session_migration WHERE item='missing_legacy'"
        ).fetchone() == (1,)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_v8_activation_rejects_changed_unread_pairs_with_same_count(
    session_board_runtime: tuple[BoardRuntime, str, str], archived: Archive
) -> None:
    runtime, _, compatible = session_board_runtime
    registry = _seed_v7_sessions(runtime)
    schema = runtime.publisher / SESSION_SCHEMA
    schema.write_text(
        schema.read_text().replace(
            "    _metadata(connection)\n",
            """    _metadata(connection)
    import os

    if connection.execute("PRAGMA database_list").fetchone()[2] == os.getenv("TEST_BOARD_LIVE_DB"):
        connection.execute("UPDATE recipients SET read_at=CASE assignment_id WHEN 2 THEN '2026-11-03T00:00:00Z' END WHERE assignment_id IN (2,3)")
""",
            1,
        )
    )
    runtime.env["TEST_BOARD_LIVE_DB"] = str(runtime.database)
    runtime.publish((archived.root / BOARD_STORAGE).read_text())
    assert runtime.runtime("update")["outcome"] == "held"
    status = runtime.runtime("status")
    assert status["active"]["id"] == compatible
    assert "unread assignment/post pairs" in status["last_update"]["pending"]["detail"]
    assert _published_board_version(runtime) == 7
    assert not (registry.parent / "sessions").exists()
    with closing(sqlite3.connect(runtime.database)) as connection:
        assert connection.execute(
            "SELECT assignment_id FROM recipients WHERE read_at IS NULL ORDER BY assignment_id"
        ).fetchall() == [(None,), (2,), (5,)]


@pytest.mark.parametrize("interrupt", ["before_commit", "after_commit"])
def test_v8_activation_recheck_preserves_posts_and_session_records(
    tmp_path: Path,
    session_board_runtime: tuple[BoardRuntime, str, str],
    archived: Archive,
    interrupt: str,
) -> None:
    runtime, _, compatible = session_board_runtime
    registry = _seed_v7_sessions(runtime)
    before_roles = registry.read_bytes()
    if interrupt == "before_commit":
        contract = runtime.publisher / STATE_CONTRACT
        contract.write_text(
            contract.read_text().replace(
                "        finalize()\n",
                """        finalize()
        if os.environ.get("TEST_STOP_BOARD_ACTIVATION") and board.directory == board_directory(os.environ):
            raise RuntimeError(str(board.path))
""",
                1,
            )
        )
    else:
        verifier = runtime.publisher / VERIFY
        verifier.write_text(
            verifier.read_text().replace(
                "                    counts = migrate_board(session_migration=True)\n",
                """                    counts = migrate_board(session_migration=True)
                    if os.environ.get("TEST_STOP_BOARD_ACTIVATION"):
                        root = context.code_root
                        root.rename(root.with_name(f".building-{root.name}"))
""",
                1,
            )
        )
    sha = runtime.publish((archived.root / BOARD_STORAGE).read_text())
    runtime.env["TEST_STOP_BOARD_ACTIVATION"] = "1"
    result = runtime.run("tl-runtime", "update")
    status = runtime.runtime("status")
    assert status["active"]["id"] == compatible
    if interrupt == "before_commit":
        assert result.returncode == 0 and json.loads(result.stdout)["outcome"] == "held"
        assert "RuntimeError" in status["last_update"]["pending"]["detail"]
        assert str(runtime.database) not in status["last_update"]["pending"]["detail"]
        assert status["activation"] is None
        assert _published_board_version(runtime) == 7
    else:
        assert result.returncode == 1, (result.stdout, result.stderr)
        assert status["activation"]["generation"].endswith(sha[:12])
        assert _published_board_version(runtime) == 8
        (tmp_path / "origin.git").rename(tmp_path / "offline-origin.git")
    before_sessions = _state_files(registry.parent / "sessions")
    assert len(before_sessions) == 2

    # The active compatibility generation can accept posts on either side of SQLite commit.
    command, env = _post_command(runtime, tmp_path)
    posted = subprocess.run(
        command,
        env=env,
        cwd=runtime.repo,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert posted.returncode == 0, posted.stderr
    post_id = json.loads(posted.stdout)["post"]["id"]
    del runtime.env["TEST_STOP_BOARD_ACTIVATION"]
    recovered = runtime.runtime("update", "--recheck")
    assert recovered["outcome"] == "activated", recovered
    final = runtime.runtime("status")
    assert final["active"]["source_sha"] == sha and final["activation"] is None
    assert _published_board_version(runtime) == 8
    assert _state_files(registry.parent / "sessions") == before_sessions
    assert registry.read_bytes() == before_roles
    with closing(sqlite3.connect(runtime.database)) as connection:
        assert [
            row[0] for row in connection.execute("SELECT id FROM posts ORDER BY id")
        ] == [BOARD_POST_ID, post_id]
        # A post accepted after the commit does not rewrite the migration receipt.
        assert connection.execute(
            "SELECT count FROM session_migration WHERE item='posts'"
        ).fetchone() == (2 if interrupt == "before_commit" else 1,)


def test_v8_activation_serializes_post_and_ownership_change(
    tmp_path: Path,
    session_board_runtime: tuple[BoardRuntime, str, str],
    archived: Archive,
) -> None:
    runtime, _, _ = session_board_runtime
    registry = _seed_v7_sessions(runtime)
    schema = runtime.publisher / SESSION_SCHEMA
    schema.write_text(
        schema.read_text().replace(
            "    _metadata(connection)\n",
            """    _metadata(connection)
    import os
    import socket

    if connection.execute("PRAGMA database_list").fetchone()[2] == os.getenv("TEST_BOARD_LIVE_DB"):
        with socket.socket(socket.AF_UNIX) as signal:
            signal.settimeout(15)
            signal.connect(os.environ["TEST_MIGRATION_SOCKET"])
            assert signal.recv(1) == b"C"
""",
            1,
        )
    )
    runtime.publish((archived.root / BOARD_STORAGE).read_text())
    endpoint = tmp_path / "commit.sock"
    runtime.env.update(
        TEST_MIGRATION_SOCKET=str(endpoint), TEST_BOARD_LIVE_DB=str(runtime.database)
    )
    launcher = str(ROOT / ".native/bin/tl-runtime")
    post_command, post_env = _post_command(runtime, tmp_path)
    planned = """
from parent.state import Store, state_directory, set_assignment_status

store = Store(state_directory())
with store.ownership(), store.locked():
    set_assignment_status(store.parents['o/r#2'], 'released')
    store.save()
"""
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(endpoint))
        server.listen()
        server.settimeout(35)
        with subprocess.Popen(
            [launcher, "update"],
            cwd=runtime.repo,
            env=runtime.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as upgrade:
            signal, _ = server.accept()
            with signal:
                for name in ("ownership.lock", "registry.lock"):
                    with (
                        (registry.parent / name).open("rb") as lock,
                        pytest.raises(BlockingIOError),
                    ):
                        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                with closing(
                    sqlite3.connect(runtime.database, timeout=0)
                ) as connection:
                    assert connection.execute("PRAGMA user_version").fetchone() == (7,)
                    with pytest.raises(sqlite3.OperationalError, match="locked"):
                        connection.execute("BEGIN IMMEDIATE")
                native = archived.environment(
                    tmp_path, runtime.repo, inherit=runtime.env
                )
                with (
                    subprocess.Popen(
                        post_command,
                        cwd=runtime.repo,
                        env=post_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    ) as post,
                    subprocess.Popen(
                        [sys.executable, "-P", "-c", planned],
                        env=native,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    ) as change,
                ):
                    signal.sendall(b"C")
                    post_out, post_err = post.communicate(timeout=15)
                    assert post.returncode == 0, post_err
                    _, change_err = change.communicate(timeout=15)
                    assert change.returncode == 0, change_err
            out, err = upgrade.communicate(timeout=15)
            assert upgrade.returncode == 0, (out, err)
    assert json.loads(out)["outcome"] == "activated"
    post_id = json.loads(post_out)["post"]["id"]
    assert json.loads(registry.read_bytes())["parents"]["o/r#2"]["status"] == "released"
    with closing(sqlite3.connect(runtime.database)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (8,)
        assert connection.execute(
            "SELECT sender_assignment_id FROM posts WHERE id=?", (post_id,)
        ).fetchone() == (1,)
        assert connection.execute(
            "SELECT count FROM session_migration WHERE item='posts'"
        ).fetchone() == (1,)


def test_runtime_update_migrates_board_before_switching(
    tmp_path: Path, board_runtime: BoardRuntime, archived: Archive
) -> None:
    runtime = board_runtime
    initial = runtime.runtime("update")
    assert initial["outcome"] == "activated", initial
    assert not runtime.database.exists()
    old_id = initial["candidate_id"]
    sha = runtime.publish((archived.root / BOARD_STORAGE).read_text())
    candidate = Archive(runtime.publisher, sha)
    verifier_env = candidate.environment(tmp_path, runtime.repo, inherit=runtime.env)

    with closing(sqlite3.connect(runtime.database)) as connection:
        _seed_v6_board(connection)
        # The main DB alone is unversioned. The verifier needs the live WAL
        # even to discover the starting schema, and must leave both files alone.
        before = _board_bytes_and_signatures(runtime.database)
        assert len(before) == 2
        with closing(
            sqlite3.connect(runtime.database.as_uri() + "?immutable=1", uri=True)
        ) as main:
            assert main.execute("PRAGMA user_version").fetchone() == (0,)

        legacy_verify = _run(
            "runtime.verify",
            "--json",
            cwd=tmp_path,
            env={**verifier_env, "TL_RUNTIME_BOARD_MIGRATION_SUPPORTED": "1"},
            by_supervisor=True,
        )
        assert legacy_verify.returncode == 3, (
            legacy_verify.stdout,
            legacy_verify.stderr,
        )
        assert "install a Stable Core" in json.loads(legacy_verify.stdout)["detail"]
        refused = _run(
            "runtime.verify",
            "--json",
            "--migrate-board",
            cwd=tmp_path,
            env={**verifier_env, "TL_RUNTIME_BOARD_MIGRATION_SUPPORTED": "1"},
            by_supervisor=True,
        )
        assert refused.returncode == 1
        assert (
            "requires the activation Supervisor" in json.loads(refused.stdout)["detail"]
        )

        verified = _run(
            "runtime.verify",
            "--json",
            *BOARD_PROTOCOL,
            cwd=tmp_path,
            env=verifier_env,
            by_supervisor=True,
        )
        assert verified.returncode == 0, (verified.stdout, verified.stderr)
        assert json.loads(verified.stdout)["checks"]["board_migration_required"] is True
        assert _board_bytes_and_signatures(runtime.database) == before
        assert connection.execute("PRAGMA user_version").fetchone() == (6,)

        assert runtime.runtime("update")["outcome"] == "activated"
        status = runtime.runtime("status")
        assert status["active"]["source_sha"] == sha
        assert status["active"]["verification"]["checks"]["board_migration"] == "passed"
        assert status["last_update"]["pending"] is None
        with closing(sqlite3.connect(runtime.database)) as migrated:
            assert migrated.execute("PRAGMA user_version").fetchone() == (7,)
            assert migrated.execute("SELECT body FROM posts").fetchall() == [
                ("Keep this text",)
            ]
            assert migrated.execute("SELECT name FROM recipients").fetchall() == [
                ("human",)
            ]
            assert migrated.execute(
                "SELECT idempotency_key FROM deliveries"
            ).fetchall() == [("fixture-delivery",)]
            assert migrated.execute(
                "SELECT count(*) FROM question_details"
            ).fetchone() == (0,)

        questions = runtime.run("tl", "parent", "board", "questions")
        assert questions.returncode == 0, questions.stderr
        assert [row["id"] for row in json.loads(questions.stdout)["questions"]] == [
            BOARD_POST_ID
        ]
        old = runtime.run("tl", "--generation", old_id, "parent", "board", "questions")
        assert old.returncode == 2 and "unknown board schema version" in old.stderr


@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        ("unknown", "unknown board schema version"),
        ("corrupt", "corrupt or inconsistent"),
        ("copy", "schema migration failed (RuntimeError)"),
        ("activation", "activation schema migration failed (RuntimeError)"),
    ],
)
def test_runtime_holds_unmigratable_board(
    board_runtime: BoardRuntime, archived: Archive, failure: str, diagnostic: str
) -> None:
    runtime = board_runtime
    initial = runtime.runtime("update")
    assert initial["outcome"] == "activated", initial
    old_id = initial["candidate_id"]
    source = (archived.root / BOARD_STORAGE).read_text()
    with ExitStack() as stack:
        if failure == "corrupt":
            runtime.database.write_bytes(b"not a SQLite database")
        elif failure == "unknown":
            with closing(sqlite3.connect(runtime.database)) as connection:
                connection.execute("PRAGMA user_version=999")
        else:
            connection = stack.enter_context(closing(sqlite3.connect(runtime.database)))
            _seed_v6_board(connection)
            runtime.env["TEST_BOARD_MIGRATION_FAILURE"] = failure
            source += """

def _interrupted_migration(connection):
    _question_details_schema(connection)
    path = Path(connection.execute("PRAGMA database_list").fetchone()[2])
    live = path.parent.name == "board"
    if live:
        assert (Path(os.environ["TL_RUNTIME_HOME"]) / "active").readlink().name != os.environ["TL_RUNTIME_GENERATION"]
    if os.environ.get("TEST_BOARD_MIGRATION_FAILURE") == ("activation" if live else "copy"):
        raise RuntimeError(f"migration interrupted in {path}")


MIGRATIONS = (*MIGRATIONS[:6], _interrupted_migration)
"""
        sha = runtime.publish(source)
        before = _board_bytes_and_signatures(runtime.database)
        held = runtime.runtime("update")
        status = runtime.runtime("status")
        assert held["outcome"] == held["candidate_state"] == "held"
        assert held["detected_sha"] == sha
        assert status["active"]["id"] == old_id
        pending = status["last_update"]["pending"]
        assert pending["reason"] == "state_incompatible"
        assert pending["detail"].startswith("board/board.sqlite3: ")
        assert diagnostic in pending["detail"]
        assert str(runtime.database.parent) not in pending["detail"]
        assert "tl-board-verify-" not in pending["detail"]
        if failure != "activation":
            assert _board_bytes_and_signatures(runtime.database) == before
        else:
            assert connection.execute("PRAGMA user_version").fetchone() == (6,)
            assert (
                connection.execute(
                    "SELECT name FROM sqlite_master WHERE name='question_details'"
                ).fetchall()
                == []
            )
            del runtime.env["TEST_BOARD_MIGRATION_FAILURE"]
            retry = runtime.runtime("update", "--recheck")
            assert retry["outcome"] == "activated"
            assert retry["candidate_id"] == held["candidate_id"]
            with closing(sqlite3.connect(runtime.database)) as migrated:
                assert migrated.execute("PRAGMA user_version").fetchone() == (7,)
                assert migrated.execute("SELECT body FROM posts").fetchall() == [
                    ("Keep this text",)
                ]


def test_activation_migrates_board_created_after_verification(
    board_runtime: BoardRuntime, archived: Archive
) -> None:
    runtime = board_runtime
    initial = runtime.runtime("update")
    assert initial["outcome"] == "activated", initial
    assert not runtime.database.exists()
    verifier = runtime.publisher / VERIFY
    verifier.write_text(
        verifier.read_text().replace(
            "                _self_test(context)\n",
            '''                _self_test(context)
                old_ops = context.runtime_home / "active/.agents/ops"
                subprocess.run(
                    [sys.executable, "-P", "-c", """
import os
from board.storage import Store, directory
with Store(directory(os.environ)).transaction() as connection:
    assert connection.execute("PRAGMA user_version").fetchone() == (6,)
"""], env={**os.environ, "PYTHONPATH": str(old_ops)}, check=True, capture_output=True,
                )
''',
            1,
        )
    )
    runtime.publish((archived.root / BOARD_STORAGE).read_text())

    update = runtime.runtime("update")
    assert update["outcome"] == "activated", update
    checks = runtime.runtime("status")["active"]["verification"]["checks"]
    assert checks["board_migration_required"] is False
    assert checks["board_migration"] == "passed"
    with closing(sqlite3.connect(runtime.database)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (7,)


@pytest.mark.parametrize("operation", ["initial_update", "update", "pin", "enable"])
def test_update_recheck_recovers_activation_after_board_commit(
    tmp_path: Path, board_runtime: BoardRuntime, archived: Archive, operation: str
) -> None:
    runtime = board_runtime
    if operation != "initial_update":
        first = runtime.runtime("update")
        assert first["outcome"] == "activated", first
    verifier = runtime.publisher / VERIFY
    verifier.write_text(
        verifier.read_text().replace(
            "                migrate_board()\n",
            """                migrate_board()
                interruption = os.environ.get("TEST_INTERRUPT_ACTIVATION")
                if interruption == "update":
                    root = context.code_root
                    root.rename(root.with_name(f".building-{root.name}"))
                elif interruption:
                    active = context.runtime_home / "active"
                    if active.is_symlink():
                        active.rename(active.with_name("previous-test-active"))
                    active.mkdir()
""",
            1,
        )
    )
    new_sha = runtime.publish((archived.root / BOARD_STORAGE).read_text())
    args: tuple[str, ...]
    if operation in {"initial_update", "update"}:
        args = ("update",)
    else:
        prepared = runtime.runtime("update")
        assert prepared["outcome"] == "activated", prepared
        new_id = prepared["candidate_id"]
        pinned = runtime.run("tl-runtime", "pin", first["candidate_id"])
        assert pinned.returncode == 0, pinned.stderr
        if operation == "pin":
            args = ("pin", new_id)
        else:
            disabled = runtime.run("tl-runtime", "disable")
            assert disabled.returncode == 0, disabled.stderr
            args = ("enable", "--generation", new_id)

    with closing(sqlite3.connect(runtime.database)) as connection:
        _seed_v6_board(connection)
    runtime.env["TEST_INTERRUPT_ACTIVATION"] = operation
    failed = runtime.run("tl-runtime", *args)
    assert failed.returncode == 1, (failed.stdout, failed.stderr)
    status = runtime.runtime("status")
    home = Path(runtime.env["TL_RUNTIME_HOME"])
    assert (home / "activated").is_file()
    assert status["activation"]["generation"].endswith(new_sha[:12])
    assert "activation pending; run tl-runtime update --recheck" in status["errors"]
    if operation == "update":
        assert status["active"]["id"] == first["candidate_id"]
        staged = (
            home / "generations" / (".building-" + status["activation"]["generation"])
        )
        assert staged.is_dir()
        assert runtime.runtime("gc")["removed"] == []
        assert staged.is_dir()
    else:
        assert (home / "active").is_dir()
        if operation == "pin":
            assert status["pin"] == new_id
    with closing(sqlite3.connect(runtime.database)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (7,)
        assert connection.execute(
            "SELECT count(*) FROM question_details"
        ).fetchone() == (0,)

    if operation != "update":
        (home / "active").rmdir()
        if operation == "pin":
            (home / "previous-test-active").rename(home / "active")
    del runtime.env["TEST_INTERRUPT_ACTIVATION"]
    (tmp_path / "origin.git").rename(tmp_path / "offline-origin.git")
    recovered = runtime.runtime("update", "--recheck")
    assert recovered["outcome"] == "activated", recovered
    assert recovered["candidate_id"] == status["activation"]["generation"]
    final = runtime.runtime("status")
    assert final["active"]["source_sha"] == new_sha
    assert final["activation"] is None and final["disabled"] is False
    assert final["pin"] == (new_id if operation == "pin" else None)
    questions = runtime.run("tl", "parent", "board", "questions")
    assert questions.returncode == 0, questions.stderr
    assert [row["id"] for row in json.loads(questions.stdout)["questions"]] == [
        BOARD_POST_ID
    ]


def _saved_review_progression(checkout: Path) -> dict[str, Any]:
    identifier = "parent-1-" + "a" * 32
    choice = {"model": "gpt-6.2-sol", "effort": "max"}
    fixed = {**choice, "service_tier": "priority"}
    pr = {
        "number": 12,
        "issues": [2],
        "dependencies": [],
        "worker": None,
        "head_sha": "1" * 40,
        "base_sha": "2" * 40,
        "merge_base_sha": "2" * 40,
        "branch": "feat/fix",
        "base_ref": "main",
    }
    request: dict[str, Any] = {
        "schema_version": 4,
        "repo": "o/r",
        "parent_issue": 1,
        "review_run_id": identifier,
        "prs": [pr],
        "instruction": "review",
        "reason": "fixture",
        "review_selection": {
            "kind": "run",
            "policy": {
                "version": 1,
                "mode": "fixed",
                "fixed": fixed,
                "allowed_pairs": [choice],
            },
            "selected": fixed,
            "specified_by": "settings",
            "reason": "fixture",
            "human": None,
            "handoff": None,
        },
        "authorization": {
            "generation": 1,
            "execution_basis_sha256": "3" * 64,
            "execution_basis_kind": "human_agreement",
        },
    }
    return {
        "schema_version": 1,
        "id": identifier,
        "request": request,
        "owner": "codex:fixture",
        "generation": 1,
        "status": "requested",
        "checkout": str(checkout),
        "options": {},
        "decisions": [],
        "events": [],
        "review": {"stage": "requested", "round": 1},
        "targets": {
            "12": {
                **pr,
                "stage": "gate_wait",
                "attempts": [],
                "next_poll": 0,
            }
        },
    }


def test_saved_target_stages_remain_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Freeze the v1 names independently of ACTIVE_STAGES and new_state.
    saved: list[dict[str, object]] = [
        {"stage": "gate_wait"},
        {"stage": "dependency_wait"},
        {"stage": "repair_pending", "attempts": [{"id": "saved-repair"}]},
        {"stage": "merge_pending", "merge_head": "a" * 40},
        {"stage": "post_merge_wait", "merge_commit": "b" * 40},
        {"stage": "completed", "merge_commit": "c" * 40},
        {"stage": "transferred", "transferred_to": "parent-1-" + "2" * 32},
        {"stage": "parent_wait", "resume_stage": "gate_wait"},
        {"stage": "ci_wait", "ci_head": None, "ci_since": None},
        {"stage": "parent_wait", "resume_stage": "ci_wait", "reason": "ci_timeout"},
    ]
    state = _saved_review_progression(tmp_path)
    pr = state["request"]["prs"][0]
    target = state["targets"]["12"]
    state["request"]["prs"] = []
    state["targets"] = {}
    for number, fields in enumerate(saved, start=12):
        state["request"]["prs"].append({**pr, "number": number})
        state["targets"][str(number)] = {**target, "number": number, **fields}

    path = tmp_path / "progressions" / state["id"] / "state.json"
    path.parent.mkdir(parents=True)
    content = json.dumps(state)
    path.write_text(content)
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    contract = importlib.import_module("runtime.state_contract")

    contract._progressions(tmp_path)
    assert path.read_text() == content

    state["targets"]["12"]["stage"] = "unknown_wait"
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="unknown progression target or stage"):
        contract._progressions(tmp_path)


@pytest.mark.parametrize(
    "archived", [True, False], ids=["before-routing", "with-responses"]
)
@pytest.mark.parametrize(
    "remaining", [False, True], ids=["all-transferred", "one-left"]
)
def test_transferred_blockers_are_readable_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archived: bool, remaining: bool
) -> None:
    state = _saved_review_progression(tmp_path)
    target = state["targets"]["12"]
    if remaining:
        state["request"]["prs"].append({**state["request"]["prs"][0], "number": 13})
        state["targets"]["13"] = {**target, "number": 13}
    target.update(stage="transferred", transferred_to="parent-1-" + "3" * 32)
    finding = {
        "prs": [12],
        "title": "Unresolved review finding",
        "detail": "Stored for audit",
    }
    state["status"] = "parent_wait" if remaining else "completed"
    if archived:
        state["review"].update(
            stage="parent_wait",
            result={
                "verdict": "major",
                "summary": "Review",
                "major": [finding],
            },
        )
    else:
        state["review"].update(
            stage="accepted",
            result={
                "summary": "Review",
                "blockers": [finding],
                "minors": [],
                "unchecked": [],
            },
        )
        target["blocker_resolution"] = {
            "round": 1,
            "head": target["head_sha"],
            "responses": {
                "B1": {"status": "objected", "reason": "Manual confirmation used"},
            },
        }
    path = tmp_path / "progressions" / state["id"] / "state.json"
    path.parent.mkdir(parents=True)
    content = json.dumps(state)
    path.write_text(content)
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    contract = importlib.import_module("runtime.state_contract")
    progression = importlib.import_module("lib.ops_review.progression")

    contract._progressions(tmp_path)
    restored = progression.read_controller_state(path)
    assert restored["targets"]["12"] == target
    assert not progression.blocker_resolution.active(restored)
    if remaining:
        assert restored["targets"]["13"]["stage"] == "gate_wait"
    else:
        assert restored["status"] == "completed"
    assert progression.blocker_resolution.table(restored)[0]["finding"]["id"] == "B1"
    assert path.read_text() == content


@pytest.mark.parametrize(
    ("saved_case", "diagnostic"),
    [
        ("gate_wait", None),
        ("ci_wait", None),
        ("resume_ci_wait", None),
        ("unknown_stage", "unknown progression target or stage"),
        ("unknown_resume_stage", "invalid progression target resume_stage"),
        ("repo", "repo"),
        ("review", "review"),
        ("result", "result"),
    ],
)
def test_verifier_and_merge_controller_share_progression_contract(
    tmp_path: Path, archived: Archive, saved_case: str, diagnostic: str | None
) -> None:
    candidate = archived.stage(tmp_path)
    _write_dependency_lock(candidate.root / "uv.lock", mismatch=None)
    (candidate.root / TABLE).write_text(
        '{"schema_version":1,"entries":{"parent":{"module":"parent"}}}'
    )
    env = candidate.environment(tmp_path, tmp_path)
    state = _saved_review_progression(tmp_path)
    identifier = state["id"]
    request = state["request"]
    pr = request["prs"][0]
    target = state["targets"]["12"]
    if saved_case == "ci_wait":
        target.update(stage="ci_wait", ci_head=None, ci_since=None)
    elif saved_case == "resume_ci_wait":
        state.update(status="parent_wait")
        target.update(
            stage="parent_wait",
            resume_stage="ci_wait",
            reason="ci_timeout",
            ci_head=pr["head_sha"],
            ci_since=1000,
            next_poll=1060,
        )
    elif saved_case == "unknown_stage":
        target.update(stage="unknown_wait")
    elif saved_case == "unknown_resume_stage":
        target.update(stage="parent_wait", resume_stage="unknown_wait")
    elif saved_case == "repo":
        del request["repo"]
    elif saved_case == "review":
        state["review"] = []
    elif saved_case == "result":
        state["review"] = {"stage": "accepted", "round": 1, "result": []}
    state_dir = Path(env["XDG_STATE_HOME"])
    path = (
        state_dir
        / "tennis-lab-agents/parent-sessions/progressions"
        / identifier
        / "state.json"
    )
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(state))
    before = _state_files(state_dir)
    verified = _run(
        "runtime.verify", "--json", cwd=tmp_path, env=env, by_supervisor=True
    )
    assert _state_files(state_dir) == before
    if diagnostic is None:
        assert verified.returncode == 0, (verified.stdout, verified.stderr)
        return
    assert verified.returncode == 3, (verified.stdout, verified.stderr)
    result = json.loads(verified.stdout)
    assert result["reason"] == "state_incompatible"
    assert diagnostic in result["detail"]
    controller = _run(
        archived.entries["merge-gate"]["module"],
        "--state",
        str(path),
        cwd=tmp_path,
        env=env,
    )
    assert controller.returncode == 2, controller.stderr
    assert diagnostic in controller.stderr
    assert path.read_bytes() == next(iter(before.values()))


@pytest.mark.parametrize(
    ("failure", "exit_code", "reason"),
    [
        (None, 0, "passed"),
        ("entry", 1, "verification_failed"),
        ("state", 3, "state_incompatible"),
        ("dependency", 4, "dependency_mismatch"),
        ("pillow", 4, "dependency_mismatch"),
        ("pytest", 4, "dependency_mismatch"),
    ],
)
def test_verifier_exit_contract(
    tmp_path: Path, archived: Archive, failure: str | None, exit_code: int, reason: str
) -> None:
    candidate = archived.stage(tmp_path)
    root = candidate.root
    mismatch = {
        "dependency": "pydantic-core",
        "pillow": "pillow",
        "pytest": "pytest",
    }.get(failure or "")
    _write_dependency_lock(root / "uv.lock", mismatch=mismatch)
    if failure == "entry":
        (root / TABLE).write_text(
            '{"schema_version":1,"entries":{"broken":{"module":"runtime.missing_entry"}}}'
        )
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    env = candidate.environment(tmp_path, repo)
    state = Path(env["XDG_STATE_HOME"])
    registry = state / "tennis-lab-agents/parent-sessions/registry.json"
    registry.parent.mkdir(parents=True, mode=0o700)
    parents = (
        {
            "o/r#1": {
                "session": "fixture",
                "status": "unknown",
                "generation": 1,
                "tasks": {},
                "reviews": [],
            }
        }
        if failure == "state"
        else {}
    )
    registry.write_text(json.dumps({"version": 1, "parents": parents}))
    before = _state_files(state)
    verified = _run(
        "runtime.verify",
        "--json",
        *BOARD_PROTOCOL,
        cwd=tmp_path,
        env=env,
        by_supervisor=True,
    )
    assert verified.returncode == exit_code, (verified.stdout, verified.stderr)
    result: dict[str, Any] = json.loads(verified.stdout)
    assert result["reason"] == reason
    assert _state_files(state) == before
    if failure is None:
        assert result["checks"]["entries"] == len(archived.entries)
        assert result["checks"]["self_test"] == "passed"
        assert result["checks"]["dependencies"] == 12
        assert result["elapsed_seconds"] < 120
    elif mismatch is not None:
        assert mismatch in result["detail"]
    elif failure == "state":
        assert "parent-sessions/registry.json" in result["detail"]
        assert "invalid parent-session record" in result["detail"]
    else:
        assert "runtime.missing_entry" in result["detail"]


@pytest.mark.parametrize("release", [True, False], ids=["released", "deadline"])
def test_verifier_registry_lock_contention(
    tmp_path: Path, archived: Archive, release: bool
) -> None:
    candidate = archived.stage(tmp_path)
    _write_dependency_lock(candidate.root / "uv.lock", mismatch=None)
    (candidate.root / TABLE).write_text(
        '{"schema_version":1,"entries":{"parent":{"module":"parent"}}}'
    )
    env = candidate.environment(tmp_path, tmp_path)
    state = Path(env["XDG_STATE_HOME"])
    registry = state / "tennis-lab-agents/parent-sessions/registry.json"
    registry.parent.mkdir(parents=True, mode=0o700)
    row = {
        "session": "codex:fixture",
        "status": "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    registry.write_text(json.dumps({"version": 1, "parents": {"o/r#7": row}}))
    # The writer runs in this process. Tell it when the child has made two real
    # shared flock attempts, so it releases only after a retry was necessary.
    script = """
import fcntl
import os
import sys

from runtime import state_contract, verify

notify = int(sys.argv[1])
if sys.argv[2] == "deadline":
    state_contract.REGISTRY_LOCK_WAIT_SECONDS = 0.15

original = fcntl.flock
attempts = 0

def observed(lock, operation):
    global attempts
    try:
        return original(lock, operation)
    except BlockingIOError:
        attempts += 1
        if attempts == 2:
            os.write(notify, b"R")
        raise

fcntl.flock = observed
sys.argv = ["runtime.verify", "--json"]
sys.exit(verify.main())
"""
    receiver, notifier = socket.socketpair()
    with receiver, notifier, registry.with_suffix(".lock").open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = _state_files(state)
        with subprocess.Popen(
            [
                sys.executable,
                "-P",
                "-c",
                script,
                str(notifier.fileno()),
                "released" if release else "deadline",
            ],
            cwd=tmp_path,
            env=env,
            pass_fds=(notifier.fileno(),),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as verifier:
            notifier.close()
            try:
                if release:
                    receiver.settimeout(10)
                    assert receiver.recv(1) == b"R"
                    fcntl.flock(lock, fcntl.LOCK_UN)
                out, err = verifier.communicate(timeout=15)
            finally:
                if verifier.poll() is None:
                    verifier.kill()
                    verifier.communicate(timeout=5)
        assert _state_files(state) == before
    result = json.loads(out)
    if release:
        assert verifier.returncode == 0, (out, err)
        assert result["status"] == "passed"
        assert "parent-sessions/registry.json" in result["checks"]["state"]
    else:
        assert verifier.returncode == 75, (out, err)
        assert result["status"] == "failed"
        assert result["reason"] == "registry_lock_busy"
        assert "registry.lock" in result["detail"]
