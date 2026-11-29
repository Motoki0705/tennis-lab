"""Run the ops entrypoints from a Git archive with the launcher environment."""

from __future__ import annotations

import fcntl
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

from tests.e2e.agents_ops.test_parent_session import ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env

ROOT = Path(__file__).resolve().parents[3]
TABLE = ".agents/ops/runtime/entries.json"
MANIFEST = ".agents/ops/runtime/generation.json"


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
    return Archive(root, sha)


def _run(
    module: str, *args: str, cwd: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-P", "-m", module, *args],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=35,
    )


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
    assert not (repo / ".git/ops-code.lock").exists()
    assert not (tmp_path / "state").exists()
    assert not (archived.root / ".agents/memory").exists()


def test_archive_targets_configured_repo_and_bypasses_checkout_lock(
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
    lock = target / ".git/ops-code.lock"
    with lock.open("a") as checkout:
        fcntl.flock(checkout, fcntl.LOCK_EX)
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
        }
        store = _run("parent", "state-migrate", cwd=caller, env=env)
        assert store.returncode == 0, store.stderr
        assert json.loads(store.stdout)["version"] == 2
        sync = _run("shared_memory", "sync-index", cwd=caller, env=env)
        assert sync.returncode == 0, sync.stderr
    assert output_summary.read_text().startswith("# 共有memory SUMMARY")
    assert input_summary.read_text() == "original summary\n"
    assert not (archived.root / ".agents/memory").exists()
    assert not (caller / ".git/ops-code.lock").exists()


def _write_dependency_lock(path: Path, *, mismatch: bool) -> None:
    # Test the real metadata comparison even when the host's shared .venv is
    # behind the repository lock. The published uv.lock is exercised separately.
    names = (
        "fastapi",
        "jsonschema",
        "markdown-it-py",
        "packaging",
        "pydantic",
        "pyyaml",
        "requests",
        "uvicorn",
        "pydantic-core",
    )
    rows = ["version = 1", 'requires-python = ">=3.11"']
    for name in names:
        pinned = "0.0.1" if mismatch and name == "pydantic-core" else version(name)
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
    ("failure", "exit_code", "reason"),
    [
        (None, 0, "passed"),
        ("entry", 1, "verification_failed"),
        ("state", 3, "state_incompatible"),
        ("dependency", 4, "dependency_mismatch"),
    ],
)
def test_verifier_exit_contract(
    tmp_path: Path, archived: Archive, failure: str | None, exit_code: int, reason: str
) -> None:
    candidate = archived.stage(tmp_path)
    root = candidate.root
    _write_dependency_lock(root / "uv.lock", mismatch=failure == "dependency")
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
    verified = _run("runtime.verify", "--json", cwd=tmp_path, env=env)
    assert verified.returncode == exit_code, (verified.stdout, verified.stderr)
    result: dict[str, Any] = json.loads(verified.stdout)
    assert result["reason"] == reason
    assert _state_files(state) == before
    assert not (repo / ".git/ops-code.lock").exists()
    if failure is None:
        assert result["checks"]["entries"] == len(archived.entries)
        assert result["checks"]["self_test"] == "passed"
        assert result["checks"]["dependencies"] == 9
        assert result["elapsed_seconds"] < 120
    elif failure == "dependency":
        assert "pydantic-core" in result["detail"]
    elif failure == "state":
        assert "parent-sessions/registry.json" in result["detail"]
        assert "invalid parent-session record" in result["detail"]
    else:
        assert "runtime.missing_entry" in result["detail"]
