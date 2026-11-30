"""Run the ops entrypoints from a Git archive with the launcher environment."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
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


@pytest.mark.parametrize(
    ("invalid_field", "diagnostic"),
    [(None, None), ("repo", "repo"), ("review", "review"), ("result", "result")],
)
def test_verifier_and_merge_controller_share_progression_contract(
    tmp_path: Path, archived: Archive, invalid_field: str | None, diagnostic: str | None
) -> None:
    candidate = archived.stage(tmp_path)
    _write_dependency_lock(candidate.root / "uv.lock", mismatch=None)
    (candidate.root / TABLE).write_text(
        '{"schema_version":1,"entries":{"parent":{"module":"parent"}}}'
    )
    env = candidate.environment(tmp_path, tmp_path)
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
    state: dict[str, Any] = {
        "schema_version": 1,
        "id": identifier,
        "request": request,
        "owner": "codex:fixture",
        "generation": 1,
        "status": "requested",
        "checkout": str(tmp_path),
        "options": {},
        "decisions": [],
        "events": [],
        "review": {"stage": "requested", "round": 1},
        "targets": {
            "12": {
                **pr,
                "stage": "ci_wait",
                "attempts": [],
                "next_poll": 0,
                "ci_since": None,
                "ci_head": None,
            }
        },
    }
    if invalid_field == "repo":
        del request["repo"]
    elif invalid_field == "review":
        state["review"] = []
    elif invalid_field == "result":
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
    ],
)
def test_verifier_exit_contract(
    tmp_path: Path, archived: Archive, failure: str | None, exit_code: int, reason: str
) -> None:
    candidate = archived.stage(tmp_path)
    root = candidate.root
    _write_dependency_lock(
        root / "uv.lock",
        mismatch="pydantic-core"
        if failure == "dependency"
        else "pillow"
        if failure == "pillow"
        else None,
    )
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
        "runtime.verify", "--json", cwd=tmp_path, env=env, by_supervisor=True
    )
    assert verified.returncode == exit_code, (verified.stdout, verified.stderr)
    result: dict[str, Any] = json.loads(verified.stdout)
    assert result["reason"] == reason
    assert _state_files(state) == before
    if failure is None:
        assert result["checks"]["entries"] == len(archived.entries)
        assert result["checks"]["self_test"] == "passed"
        assert result["checks"]["dependencies"] == 10
        assert result["elapsed_seconds"] < 120
    elif failure == "dependency":
        assert "pydantic-core" in result["detail"]
    elif failure == "pillow":
        assert "pillow" in result["detail"]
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
