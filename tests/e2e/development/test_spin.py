"""Command-level tests for the repository's :mod:`spin` workflow."""

from __future__ import annotations

import os
import runpy
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Mapping
from pathlib import Path

import pytest
from click.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_spin(
    *args: str,
    environment: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "spin", *args],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=dict(environment) if environment is not None else None,
    )


def _executable(path: Path, contents: str) -> None:
    path.write_text(f"#!/bin/bash\nset -euo pipefail\n{contents}", encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def bootstrap_checkout(tmp_path: Path) -> Path:
    repo = tmp_path / "clone with spaces"
    (repo / ".spin").mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / ".spin/bootstrap.sh", repo / ".spin/bootstrap.sh")
    (repo / ".python-version").write_text("3.11\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True)
    tools = repo / "test-bin"
    tools.mkdir()
    _executable(tools / "uv", """
printf 'uv [%s] %s\\n' "$UV_PROJECT_ENVIRONMENT" "$*" >> calls
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
cat > "$UV_PROJECT_ENVIRONMENT/bin/python" <<'EOF'
#!/bin/bash
printf 'python [%s] %s\\n' "$0" "$*" >> calls
printf '%s\\n' "$4" > .venv/.tennis-lab-profile
EOF
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/python"
""")
    return repo


def _bootstrap(repo: Path, *args: str, path: str | None = None) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run([bash, ".spin/bootstrap.sh", *args], cwd=repo,
                          env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(repo / "wrong-venv"),
                               "PATH": path if path is not None else f"{repo / 'test-bin'}:{os.environ['PATH']}"},
                          text=True, capture_output=True, check=False)


@pytest.mark.parametrize(("profile", "groups"), [
    ("dev-cpu", "--no-group gpu --group cpu"),
    ("dev-gpu", "--no-group cpu --group gpu"),
    ("scene", "--no-group cpu --group gpu --extra rfdetr --extra tensorrt"),
])
def test_bootstrap_syncs_once_then_uses_venv_and_saved_profile(
    bootstrap_checkout: Path, profile: str, groups: str,
) -> None:
    repo = bootstrap_checkout
    assert not (repo / ".venv").exists()
    no_profile = _bootstrap(repo)
    assert no_profile.returncode == 1 and "--profile" in no_profile.stderr
    assert not (repo / "calls").exists()

    for n, args in enumerate((("--profile", profile, "--no-hooks"), ("--no-hooks",)), start=1):
        synced = _bootstrap(repo, *args)
        assert synced.returncode == 0, synced.stderr
        calls = (repo / "calls").read_text().splitlines()
        assert len(calls) == 2 * n
        assert calls[-2] == f"uv [{repo / '.venv'}] sync --locked --python 3.11 --no-default-groups --group dev {groups}"
        assert calls[-1].startswith(f"python [{repo / '.venv/bin/python'}] -B -m src.tennis_scene.scripts.setup_installation {profile} ")
        assert calls[-1].endswith(" --no-hooks")
    assert not (repo / "wrong-venv").exists()


def test_bootstrap_missing_uv_explains_installation(bootstrap_checkout: Path) -> None:
    result = _bootstrap(bootstrap_checkout, "--profile", "dev-cpu", path="/nonexistent")
    assert result.returncode == 127
    assert "uv not found" in result.stderr and "docs.astral.sh/uv/getting-started/installation/" in result.stderr
    assert not (bootstrap_checkout / ".venv").exists()


@pytest.mark.parametrize("names", [(".venv", "ckpt", "data", "outputs"), ("outputs",), ("outputs/spin-setup",), (".spin",)])
def test_bootstrap_refuses_shared_paths_before_syncing(
    bootstrap_checkout: Path, tmp_path: Path, names: tuple[str, ...],
) -> None:
    repo = bootstrap_checkout
    roots = {name: tmp_path / f"shared-{name.replace('/', '-')}" for name in names}
    for name, target in roots.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.rename(target)
        else:
            target.mkdir()
        (target / "untouched").write_text("sentinel", encoding="utf-8")
        path.symlink_to(target, target_is_directory=True)
    before = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    result = _bootstrap(repo, "--profile", "scene")
    assert result.returncode == 1 and "--allow-shared" in result.stderr
    assert not (repo / "calls").exists()
    assert list((repo / "outputs/spin-setup").glob("run.*")) == []
    assert {path.relative_to(tmp_path) for path in tmp_path.rglob("*")} == before
    for name, target in roots.items():
        assert f"{repo / name} -> {target}" in result.stderr
        assert (target / "untouched").read_text() == "sentinel"


@pytest.fixture
def doctor_checkout(tmp_path: Path) -> dict[str, str]:
    repo = tmp_path
    (repo / ".spin").mkdir()
    shutil.copyfile(REPO_ROOT / ".spin/cmds.py", repo / ".spin/cmds.py")
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "doctor-fixture"\nversion = "1.0.0"\nrequires-python = ">=3.11"\n'
        '[tool.spin.commands]\nChecks = [".spin/cmds.py:doctor"]\n'
    )
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    (repo / ".python-version").write_text(version)
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/pyvenv.cfg").write_text("include-system-site-packages = false\n")
    marker = repo / ".venv/.tennis-lab-profile"
    marker.write_text("dev-cpu\n")
    python = repo / ".venv/bin/python"
    python.symlink_to(Path(sys.executable).resolve())
    tools = repo / "bin"
    tools.mkdir()
    for command in ("git", "nvidia-smi"):
        _executable(tools / command, "touch unexpectedly-called-tool\nexit 89\n")
    uv = shutil.which("uv")
    assert uv is not None
    (tools / "uv").symlink_to(uv)
    torch = repo / "torch.py"
    torch.write_text("__version__ = '2.14.1+cpu'\nclass version:\n    cuda = None\n")
    environment = {**os.environ, "PATH": f"{tools}:/usr/bin", "PYTHONHOME": "",
                   "PYTHONPATH": os.pathsep.join((str(repo), str(REPO_ROOT), sysconfig.get_path("purelib")))}
    subprocess.run([uv, "lock", "--offline", "--no-cache", "--no-python-downloads", "--python", str(python)],
                   cwd=repo, env=environment, capture_output=True, check=True, text=True)
    return environment


def _doctor_without_writes(repo: Path, environment: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    before = {p.relative_to(repo): (p.stat().st_mtime_ns, p.stat().st_size) for p in repo.rglob("*")}
    result = subprocess.run([str(repo / ".venv/bin/python"), "-B", "-m", "spin", "doctor", *args], cwd=repo,
                            env=environment, capture_output=True, check=False, text=True)
    after = {p.relative_to(repo): (p.stat().st_mtime_ns, p.stat().st_size) for p in repo.rglob("*")}
    assert after == before
    return result


def test_doctor_checks_real_cli_profile_and_preserves_checkout(tmp_path: Path, doctor_checkout: dict[str, str]) -> None:
    repo = tmp_path
    success = _doctor_without_writes(repo, doctor_checkout)
    assert success.returncode == 0, success.stdout + success.stderr
    assert "Torch backend: dev-cpu: 2.14.1+cpu" in success.stdout
    for command in ("nht-reconstruct", "nht-render"):
        assert f"WARN  {command}" in success.stdout
    assert "spin setup-nht" in success.stdout
    assert _doctor_without_writes(repo, doctor_checkout, "--strict").returncode == 1
    (repo / "torch.py").write_text("__version__ = '2.14.1+cu130'\nclass version:\n    cuda = '13.0'\n")
    mismatch = _doctor_without_writes(repo, doctor_checkout, "--profile", "dev-cpu")
    assert mismatch.returncode == 1
    assert "dev-cpu requires a different backend" in mismatch.stdout
    (repo / ".venv/.tennis-lab-profile").unlink()
    unrecorded = _doctor_without_writes(repo, doctor_checkout)
    assert unrecorded.returncode == 1 and "no saved profile" in unrecorded.stdout


def test_doctor_rejects_stale_uv_lock_without_writes(tmp_path: Path, doctor_checkout: dict[str, str]) -> None:
    project = tmp_path / "pyproject.toml"
    project.write_text(project.read_text().replace('version = "1.0.0"', 'version = "2.0.0"'))
    lock = tmp_path / "uv.lock"
    original = lock.read_bytes()

    result = _doctor_without_writes(tmp_path, doctor_checkout, "--profile", "dev-cpu")

    assert result.returncode == 1 and "ERROR  Lockfile: uv lock --check exited 1" in result.stdout
    assert "needs to be updated" in result.stdout
    assert lock.read_bytes() == original


@pytest.mark.parametrize(("available", "count"), [(False, 1), (True, 0)])
def test_gpu_doctor_rejects_when_torch_cannot_see_devices(
    tmp_path: Path, doctor_checkout: dict[str, str], available: bool, count: int,
) -> None:
    (tmp_path / ".venv/.tennis-lab-profile").write_text("dev-gpu\n")
    _executable(tmp_path / "bin/nvidia-smi", """cat <<'EOF'
<nvidia_smi_log><driver_version>610.88</driver_version><cuda_version>13.4</cuda_version><gpu/></nvidia_smi_log>
EOF
""")
    (tmp_path / "torch.py").write_text(f"""__version__ = '2.14.1+cu130'
class version:
    cuda = '13.0'
class cuda:
    is_available = staticmethod(lambda: {available!r})
    device_count = staticmethod(lambda: {count})
""")
    doctor_checkout.pop("CUDA_VISIBLE_DEVICES", None)

    no_device = _doctor_without_writes(tmp_path, doctor_checkout, "--profile", "dev-gpu")
    assert no_device.returncode == 1
    assert "OK  NVIDIA driver" in no_device.stdout
    assert f"Torch CUDA devices: torch.cuda.is_available()={available}, device_count()={count}" in no_device.stdout
    hidden = _doctor_without_writes(tmp_path, {**doctor_checkout, "CUDA_VISIBLE_DEVICES": ""}, "--profile", "dev-gpu")
    assert hidden.returncode == 1 and "CUDA_VISIBLE_DEVICES is empty" in hidden.stdout


def test_help_lists_project_workflows() -> None:
    result = _run_spin("--help")

    assert result.returncode == 0, result.stderr
    for command in (
        "doctor",
        "lint",
        "ops",
        "setup",
        "setup-nht",
        "test",
        "typecheck",
    ):
        assert command in result.stdout


def _write_fake_command(path: Path, *, log_path: Path) -> None:
    path.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$0 $*\" >> {log_path}\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _write_fake_uv(
    path: Path,
    *,
    log_path: Path,
    tool_bin: Path,
    tool_directory: Path,
) -> None:
    path.write_text(
        "#!/bin/sh\n"
        'if [ "$*" = "tool dir --bin" ]; then\n'
        f"  printf '%s\\n' {tool_bin}\n"
        "  exit 0\n"
        "fi\n"
        'if [ "$*" = "tool dir" ]; then\n'
        f"  printf '%s\\n' {tool_directory}\n"
        "  exit 0\n"
        "fi\n"
        f"printf '%s\\n' \"$0 $*\" >> {log_path}\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


@pytest.mark.parametrize("render_only", [False, True])
def test_setup_nht_builds_requested_isolated_runtimes(
    tmp_path: Path,
    render_only: bool,
) -> None:
    bin_directory = tmp_path / "bin"
    bin_directory.mkdir()
    log_path = tmp_path / "commands.log"
    tool_directory = tmp_path / "tools"
    for command in ("git", "nht-reconstruct", "nht-render"):
        _write_fake_command(bin_directory / command, log_path=log_path)
    _write_fake_uv(
        bin_directory / "uv",
        log_path=log_path,
        tool_bin=bin_directory,
        tool_directory=tool_directory,
    )
    environment = {
        **os.environ,
        "PATH": f"{bin_directory}{os.pathsep}{os.environ.get('PATH', '')}",
    }

    arguments = ("setup-nht", "--render-only") if render_only else ("setup-nht",)
    result = _run_spin(*arguments, environment=environment)

    assert result.returncode == 0, result.stdout + result.stderr
    commands = log_path.read_text(encoding="utf-8")
    assert (
        "git submodule update --init --recursive --checkout third_party/nht" in commands
    )
    assert "uv tool install --force --python 3.11 --editable" in commands
    assert "--python 3.11" in commands
    gsplat_build = (
        f"uv pip install --python {tool_directory}/nht/bin/python "
        "--no-build-isolation --no-cache --reinstall-package gsplat "
        "--torch-backend cu130 torch==2.9.1 --editable third_party/nht/gsplat"
    )
    assert gsplat_build in commands
    assert "--with-editable third_party/nht/gsplat" not in commands
    assert "--with torch==2.9.1 --with torchvision==0.24.1" in commands
    assert "third_party/nht[aov]" in commands
    assert "setuptools<81" in commands
    assert "setuptools<81 wheel ninja rich" in commands
    assert "tinycudann @ git+https://github.com/NVlabs/tiny-cuda-nn/" in commands
    native_probe = (
        "from gsplat import csrc; "
        "from gsplat.nht.deferred_shader import DeferredShaderModule"
    )
    assert native_probe in commands
    assert commands.index("--with torch==") < commands.index(gsplat_build)
    assert commands.index(gsplat_build) < commands.index(native_probe)
    assert "NHT public CLI is ready" in result.stdout
    if render_only:
        assert ".trainer-venv" not in commands
        assert "examples/requirements.txt" not in commands
        assert "nht_adapter.py probe" not in commands
        assert "trainer setup was not requested" in result.stdout
    else:
        assert "uv venv --clear --python 3.11 third_party/nht/.trainer-venv" in commands
        assert "torch==2.9.1 torchvision==0.24.1" in commands
        assert "third_party/nht/gsplat/examples/requirements.txt" in commands
        assert "third_party/nht/nht_pipeline/nht_adapter.py probe" in commands
        assert "NHT trainer runtime is ready" in result.stdout


def test_render_only_setup_rejects_sfm_backend_before_installation() -> None:
    result = _run_spin("setup-nht", "--render-only", "--with-sfm-learned")
    assert result.returncode != 0
    assert "cannot be combined" in result.stderr
    assert "$ git" not in result.stdout


def test_lint_can_check_an_explicit_path() -> None:
    result = _run_spin("lint", ".spin/cmds.py")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "All checks passed" in result.stdout


@pytest.mark.parametrize(
    ("arguments", "checks_imports"),
    [([], True), ([".spin/cmds.py"], False), (["--changed", "--base", "HEAD"], False)],
)
def test_only_full_lint_also_checks_repository_imports(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], checks_imports: bool
) -> None:
    lint = runpy.run_path(str(REPO_ROOT / ".spin/cmds.py"))["lint"]
    monkeypatch.setitem(
        lint.callback.__globals__, "_changed_python_files", lambda base: ("src/a.py",)
    )
    commands: list[list[str]] = []

    def capture(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append([str(part) for part in command])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", capture)

    result = CliRunner().invoke(lint, arguments)

    assert result.exit_code == 0, result.exception
    assert commands[0][1:4] == ["-m", "ruff", "check"]
    assert commands[1:] == (
        [[sys.executable, "-m", "scripts.check_imports"]] if checks_imports else []
    )


def test_typecheck_can_check_an_explicit_path() -> None:
    result = _run_spin("typecheck", ".spin/cmds.py")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Success: no issues found" in result.stdout


@pytest.fixture
def typed_checkout(tmp_path: Path) -> Path:
    """A small project checked with this repository's command and mypy settings."""
    (tmp_path / ".spin").mkdir()
    shutil.copyfile(REPO_ROOT / ".spin/cmds.py", tmp_path / ".spin/cmds.py")
    shutil.copyfile(REPO_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    files = {
        "src/court.py": (
            "class Court:\n"
            "    width: float = 8.23\n\n"
            "def scaled(court: Court, factor: float) -> float:\n"
            "    return court.width * factor\n"
        ),
        "src/caller.py": (
            "from src.court import Court, scaled\n\n"
            "def area(court: Court) -> float:\n"
            "    return scaled(court, factor=2.0) * court.width\n"
        ),
        # A value of another type is not a mismatch between modules.
        "src/reused.py": "def label() -> str:\n    value = 1\n    value = str(value)\n    return value\n",
        "src/tennis_scene/visualization/blender/shots/scene.py": "bpy.ops.wm.quit_blender()\n",
        # The commit hook does not report an untyped test, but its calls are still checked.
        "tests/test_court.py": (
            "from src.court import Court, scaled\n\n"
            "def test_scaled():\n"
            "    assert scaled(Court(), factor=1.0) == Court().width\n"
        ),
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def _cross_module_typecheck(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "spin", "typecheck", "--cross-module"],
        cwd=repo, check=False, capture_output=True, text=True,
    )


@pytest.mark.parametrize(
    ("renamed", "code"),
    [
        (("factor: float", "ratio: float"), "call-arg"),
        (("width: float", "widths: float"), "attr-defined"),
        (("def scaled(court: Court, factor: float)", "def scaled(court: Court)"), "call-arg"),
    ],
    ids=["argument", "attribute", "removed-argument"],
)
def test_cross_module_typecheck_finds_callers_left_behind_by_a_rename(
    typed_checkout: Path, renamed: tuple[str, str], code: str
) -> None:
    before = _cross_module_typecheck(typed_checkout)
    assert before.returncode == 0, before.stdout + before.stderr

    source = typed_checkout / "src/court.py"
    text = source.read_text(encoding="utf-8")
    assert renamed[0] in text
    source.write_text(text.replace(*renamed), encoding="utf-8")
    after = _cross_module_typecheck(typed_checkout)

    assert after.returncode == 1, after.stdout + after.stderr
    for caller in ("src/caller.py:4", "tests/test_court.py:4"):
        assert any(
            line.startswith(caller) and line.endswith(f"[{code}]")
            for line in after.stdout.splitlines()
        ), after.stdout


@pytest.mark.parametrize("other", ["--all", ".spin/cmds.py"])
def test_cross_module_typecheck_has_a_fixed_target(other: str) -> None:
    result = _run_spin("typecheck", "--cross-module", other)

    assert result.returncode == 2
    assert "cannot be used together" in result.stderr


def test_changed_mode_rejects_an_unknown_git_base() -> None:
    result = _run_spin(
        "lint",
        "--changed",
        "--base",
        "refs/heads/definitely-not-a-real-branch",
    )

    assert result.returncode != 0
    assert "was not found" in result.stderr


def test_test_command_forwards_pytest_arguments() -> None:
    result = _run_spin(
        "test",
        "--all",
        "--serial",
        "tests/unit/utils/geometry/test_angles.py",
        "-q",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "passed" in result.stdout
