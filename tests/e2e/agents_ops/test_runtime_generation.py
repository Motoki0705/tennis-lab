"""Run the ops entrypoints from a Git archive with the launcher environment."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_cleanup import Lab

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
        timeout=120,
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
            timeout=120,
        )
    finally:
        if guard is not None:
            os.close(guard)


def test_all_entry_sources_are_resolvable_by_launcher(
    archived: Archive, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
    entries = importlib.import_module("runtime.entries")
    assert {"lead", "board-claude-hook"}.isdisjoint(archived.entries)
    assert not any(
        key.startswith(("parent", "dispatcher", "merge-gate", "worker-status"))
        for key in archived.entries
    )
    for entry, row in archived.entries.items():
        source = entries.runnable_source(archived.root, row["module"])
        assert source.is_file(), (entry, source)
        assert source.is_relative_to(archived.root), (entry, source)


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
assert flag == '--generation' and entry == 'git-sync'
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
launch = child_command('git-sync', str(ready))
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
                timeout=120,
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
    # start_job refuses job state inside a Git worktree, so the checkout and
    # the job storage are siblings, as with the real runtime home.
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    env = candidate.environment(tmp_path, repo)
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
import sys
from pathlib import Path
from lib.local_jobs import start_job

start_job(name='probe', positional=['true'], root=Path(sys.argv[1]))
"""
    fd = os.open(candidate.root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        env[GENERATION_FD_ENV] = str(fd)
        result = subprocess.run(
            [sys.executable, "-P", "-c", source, str(tmp_path / "local-jobs")],
            cwd=repo,
            env=env,
            pass_fds=(fd,),
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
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
        for entry in ("local-jobs",)
    ]


def test_all_entries_help_from_git_archive(tmp_path: Path, archived: Archive) -> None:
    archived = archived.stage(tmp_path)
    launcher_cwd = tmp_path / "caller"
    launcher_cwd.mkdir()
    # Python -P plus the launcher's PYTHONPATH must win over the invoking cwd.
    (launcher_cwd / "git_sync.py").write_text("raise RuntimeError('cwd leaked')")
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
    rejected = _run("git_sync", "--help", cwd=launcher_cwd, env=env)
    assert rejected.returncode == 78
    error = json.loads(rejected.stderr)
    assert error["code"] == "runtime_environment_invalid"
    assert "TL_REPO_ROOT" in error["detail"]
    assert not (tmp_path / "state").exists()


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
    result = _run("git_sync", "--help", cwd=tmp_path, env=env)
    assert result.returncode == 78
    assert json.loads(result.stderr)["code"] == "runtime_environment_invalid"


def _write_dependency_lock(path: Path, *, mismatch: str | None) -> None:
    # Test the real metadata comparison even when the host's shared .venv is
    # behind the repository lock. The published uv.lock is exercised separately.
    names = (
        "jsonschema",
        "markdown-it-py",
        "packaging",
        "pytest",
        "pytest-xdist",
        "pyyaml",
        "requests",
        "attrs",
    )
    rows = ["version = 1", 'requires-python = ">=3.11"']
    for name in names:
        pinned = "0.0.1" if name == mismatch else version(name)
        rows.extend(("", "[[package]]", f'name = "{name}"', f'version = "{pinned}"'))
        if name == "jsonschema":
            rows.append(
                'dependencies = [{name = "attrs", marker = "python_version >= \'3.11\'"}]'
            )
    path.write_text("\n".join(rows) + "\n")


def _state_files(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    ("failure", "exit_code", "reason"),
    [
        (None, 0, "passed"),
        ("entry", 1, "verification_failed"),
        ("dependency", 4, "dependency_mismatch"),
        ("pytest", 4, "dependency_mismatch"),
    ],
)
def test_verifier_exit_contract(
    tmp_path: Path, archived: Archive, failure: str | None, exit_code: int, reason: str
) -> None:
    candidate = archived.stage(tmp_path)
    root = candidate.root
    mismatch = {
        "dependency": "attrs",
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
    registry.write_bytes(b"opaque legacy ownership")
    board = state / "tennis-lab-agents/board/board.sqlite3"
    board.parent.mkdir()
    board.write_bytes(b"opaque legacy board")
    before = _state_files(state)
    verified = _run(
        "runtime.verify",
        "--json",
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
        assert result["checks"]["dependencies"] == 8
        assert result["elapsed_seconds"] < 120
    elif mismatch is not None:
        assert mismatch in result["detail"]
    else:
        assert "runtime.missing_entry" in result["detail"]
