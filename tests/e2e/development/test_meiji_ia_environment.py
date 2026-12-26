"""Exercise the remote bootstrap entry with real Git and staged stand-ins for CUDA tools."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tomllib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / ".agents/skills/tennis-meiji-ia/scripts/remote"
BOOTSTRAP = SCRIPTS / "bootstrap.sh"
JOB_ENV = SCRIPTS / "env.sh"


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True, check=True, timeout=120
    )
    return result.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _executable(target: Path, body: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("#!/bin/bash\nset -euo pipefail\n" + body, encoding="utf-8")
    target.chmod(0o755)


@pytest.fixture
def origin(tmp_path: Path) -> tuple[Path, str, str]:
    submodule = tmp_path / "submodule"
    submodule.mkdir()
    _git(submodule, "init", "--quiet")
    (submodule / "source.py").touch()
    pin = _commit(submodule, "pinned source")
    repo = tmp_path / "origin"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    for name in ("third_party/DINO", "third_party/dinov3"):
        _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "--quiet",
             submodule.as_uri(), name)
    env_script = repo / JOB_ENV.relative_to(SCRIPTS.parents[4])
    env_script.parent.mkdir(parents=True)
    # Keep the real exports, with an executable in place of RHEL's GCC Toolset.
    env_script.write_text(JOB_ENV.read_text(encoding="utf-8") + '\nexport CC=/bin/true CXX=/bin/true\n',
                          encoding="utf-8")
    env_script.with_name("build-constraints.txt").write_bytes(
        (SCRIPTS / "build-constraints.txt").read_bytes()
    )
    env_script.with_name("environment_inputs.py").write_bytes(
        (SCRIPTS / "environment_inputs.py").read_bytes()
    )
    env_script.with_name("bootstrap.sh").write_text(
        BOOTSTRAP.read_text(encoding="utf-8").replace(
            'source "$remote_scripts/env.sh" --bootstrap', 'echo pinned-builder\nsource "$remote_scripts/env.sh" --bootstrap',
        ),
        encoding="utf-8",
    )
    (repo / ".python-version").write_text("3.11\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".venv/\noutputs/\n", encoding="utf-8")
    commit = _commit(repo, "environment inputs")
    (repo / "different.txt").touch()
    _commit(repo, "new head")
    return repo, commit, pin


def _stage_tools(root: Path) -> None:
    _executable(root / "opt/bin/uv", r"""
if [[ "$1" == --version ]]; then
    printf 'uv 0.13.10 (stub)\n'
    exit
fi
mkdir -p "$UV_CACHE_DIR" "$UV_PROJECT_ENVIRONMENT/bin"
printf '%s\n' "$*" >> "$UV_CACHE_DIR/commands"
if [[ "$3" == venv ]]; then
    printf 'version_info = 3.11.15\n' > "$UV_PROJECT_ENVIRONMENT/pyvenv.cfg"
    cat > "$UV_PROJECT_ENVIRONMENT/bin/python" <<'PYTHON'
#!/bin/bash
set -euo pipefail
if [[ "$1" == -m && "$2" == scripts.ci_metrics.system_deps ]]; then
    exit 0
fi
cat >/dev/null
build="$PWD/outputs/dino_extension/test-build"
mkdir -p "$build/lib"
printf 'test binary for %s\n' MultiScaleDeformableAttention > "$build/lib/MultiScaleDeformableAttention.so"
printf '%s\n' "$build" > "$TENNIS_MEIJI_IA_ROOT/cache/extension-path"
PYTHON
    chmod +x "$UV_PROJECT_ENVIRONMENT/bin/python"
fi
""")
    _executable(root / "opt/bin/ninja", "printf '1.13.2\\n'\n")
    for name in ("ffmpeg", "rclone"):
        _executable(root / "opt/system/bin" / name, "exit 0\n")
    cuda = root / "opt/cuda/usr/local/cuda-13.2"
    _executable(cuda / "bin/nvcc", "exit 0\n")
    (cuda / "compat").mkdir()
    for library in ("libcuda.so.1", "libnvidia-nvvm.so.4", "libnvidia-ptxjitcompiler.so.1"):
        (cuda / "compat" / library).write_text(f"test library {library}\n")


def _bootstrap(root: Path, commit: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-s", "--", commit],
        input=BOOTSTRAP.read_text(encoding="utf-8"),
        env={**os.environ, **env, "TENNIS_MEIJI_IA_ROOT": str(root)},
        capture_output=True, text=True, check=False, timeout=120,
    )


def test_bootstrap_reuses_checkout_at_requested_commit(
    tmp_path: Path, origin: tuple[Path, str, str]
) -> None:
    root = tmp_path / "work"
    _stage_tools(root)
    repo, commit, submodule_commit = origin
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep"
    sentinel.write_text("keep", encoding="utf-8")
    options = {
        "GIT_ALLOW_PROTOCOL": "file",
        "TENNIS_MEIJI_IA_REPO_URL": repo.as_uri(),
        "UV_CACHE_DIR": str(outside),
        "UV_PROJECT_ENVIRONMENT": str(outside),
    }
    for _ in range(2):
        result = _bootstrap(root, commit, **options)
        assert result.returncode == 0, result.stderr
        assert "environment ready" in result.stdout
        assert "pinned-builder" in result.stdout
    checkout = root / "checkout"
    assert _git(checkout, "rev-parse", "HEAD") == commit
    assert not (checkout / "different.txt").exists()
    assert (checkout / ".venv").resolve() == root / "venv"
    for name in ("DINO", "dinov3"):
        assert _git(checkout / "third_party" / name, "rev-parse", "HEAD") == submodule_commit
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert list(outside.iterdir()) == [sentinel]
    commands = (root / "cache/uv/commands").read_text(encoding="utf-8").splitlines()
    exports = [command for command in commands if " export " in command]
    assert len(exports) == 2
    assert all("--locked" in command and "--group gpu" in command for command in exports)
    # The people models of the standard scene pipeline need both extras.
    assert all("--extra rfdetr --extra tensorrt" in command for command in exports)
    # uv compares the lock's resolver settings with the command line under --no-config.
    lock = tomllib.loads((SCRIPTS.parents[4] / "uv.lock").read_text(encoding="utf-8"))
    settings = {f"--{key.removesuffix('-mode')} {value}" for key, value in lock["options"].items()}
    assert settings
    assert all(setting in command for setting in settings for command in exports)
    builds = [command for command in commands if " pip " in command]
    assert len(builds) == 4
    pins_path = checkout / SCRIPTS.relative_to(SCRIPTS.parents[4]) / "build-constraints.txt"
    assert all(
        f"--build-constraints {pins_path}" in command and "--require-build-hashes" in command
        for command in builds
    )
    assert all("--require-hashes" in command for command in builds if " pip sync " in command)
    assert all("--no-cache" in command for command in builds if " pip install " in command)
    assert (root / "cache/job-artifacts.sha256").is_file()
    assert (root / "cache/environment-commit").read_text() == commit + "\n"
    inputs = (root / "cache/environment-inputs").read_text().splitlines()
    for path in (BOOTSTRAP.relative_to(SCRIPTS.parents[4]), "third_party/DINO"):
        assert _git(checkout, "ls-tree", commit, "--", str(path)) in inputs

    result = _bootstrap(root, _git(repo, "rev-parse", "HEAD"), **options)
    assert result.returncode != 0
    assert "different commit" in result.stderr
    assert _git(checkout, "rev-parse", "HEAD") == commit
    assert (root / "cache/uv/commands").read_text(encoding="utf-8").splitlines() == commands

    (checkout / ".python-version").write_text("3.99\n", encoding="utf-8")
    dirty = _bootstrap(root, commit, **options)
    assert dirty.returncode != 0
    assert "checkout has local changes" in dirty.stderr
    assert (checkout / ".python-version").read_text(encoding="utf-8") == "3.99\n"
    assert (root / "cache/uv/commands").read_text(encoding="utf-8").splitlines() == commands


@pytest.mark.parametrize("relative_path", ["cache", "opt/python"])
def test_bootstrap_rejects_redirected_writable_path(tmp_path: Path, relative_path: str) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    outside.mkdir()
    target = root / relative_path
    target.parent.mkdir(parents=True)
    target.symlink_to(outside, target_is_directory=True)
    result = _bootstrap(root, "a" * 40)
    assert result.returncode != 0
    assert f"managed path is a symlink: {relative_path}" in result.stderr
    assert not (root / "checkout").exists()
    assert not list(outside.iterdir())


@pytest.fixture
def job_artifacts(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    root = tmp_path / "root"
    _stage_tools(root)
    _executable(root / "venv/bin/python", "exit 0\n")
    (root / "venv/pyvenv.cfg").write_text("version_info = 3.11.15\n")
    _executable(root / "opt/bin/rclone", "exit 44\n")
    alternate = tmp_path / "alternate"
    _executable(alternate / "rclone", "exit 42\n")
    env = {
        **os.environ,
        "TENNIS_MEIJI_IA_ROOT": str(root),
        "CUDA_VISIBLE_DEVICES": "3",
        "LD_LIBRARY_PATH": "/lsf/driver",
        "PYTHONPATH": "/different/checkout",
        "PATH": os.pathsep.join((str(alternate), os.environ["PATH"])),
    }
    lib = root / "checkout/outputs/dino_extension/test-build/lib"
    lib.mkdir(parents=True)
    (lib / "MultiScaleDeformableAttention.so").write_bytes(b"test binary for MultiScaleDeformableAttention.so\n")
    marker = root / "cache/extension-path"
    marker.parent.mkdir()
    marker.write_text(f"{lib.parent}\n", encoding="utf-8")
    return root, lib, env


def _record_job(root: Path, env: dict[str, str]) -> Path:
    recorded = subprocess.run(
        ["bash", "-c", 'source "$1" --record', "record", str(JOB_ENV)],
        env=env, capture_output=True, text=True, check=True, timeout=120,
    )
    manifest = root / "cache/job-artifacts.sha256"
    manifest.write_text(recorded.stdout, encoding="utf-8")
    return manifest


def test_job_environment_requires_build_and_preserves_lsf_visibility(
    job_artifacts: tuple[Path, Path, dict[str, str]],
) -> None:
    root, lib, env = job_artifacts
    script = (
        'set -eu\nsource "$1" --job\nsource "$1" --job\n'
        'printf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$LD_LIBRARY_PATH" "$PYTHONPATH" '
        '"$TENNIS_LAB_DINO_EXTENSION" "$UV_PROJECT_ENVIRONMENT" "$TMPDIR" '
        '"$(command -v rclone)" "$(command -v ffmpeg)"\n'
    )
    args = ["bash", "-c", script, "job", str(JOB_ENV)]
    missing = subprocess.run(args, env=env, capture_output=True, text=True, check=False, timeout=120)
    assert missing.returncode != 0
    assert "job-artifacts.sha256 is unavailable" in missing.stderr
    manifest = _record_job(root, env)
    dino = lib / "MultiScaleDeformableAttention.so"
    assert f"{hashlib.sha256(dino.read_bytes()).hexdigest()}  {dino.relative_to(root)}" in (
        manifest.read_text(encoding="utf-8").splitlines()
    )
    present = subprocess.run(args, env=env, capture_output=True, text=True, check=True, timeout=120)
    assert present.stdout.splitlines() == [
        "3", f"{root}/opt/cuda/usr/local/cuda-13.2/compat:/lsf/driver", str(lib),
        str(lib / "MultiScaleDeformableAttention.so"), str(root / "venv"), str(root / "cache/tmp"),
        str(root / "opt/system/bin/rclone"), str(root / "opt/system/bin/ffmpeg"),
    ]


@pytest.mark.parametrize("damage", ["missing_rclone", "changed_extension"])
def test_job_rejects_missing_or_modified_artifacts(
    job_artifacts: tuple[Path, Path, dict[str, str]], damage: str,
) -> None:
    root, lib, env = job_artifacts
    _record_job(root, env)
    if damage == "missing_rclone":
        (root / "opt/system/bin/rclone").unlink()
        expected = "executable opt/system/bin/rclone is unavailable"
    else:
        extension = lib / "MultiScaleDeformableAttention.so"
        extension.write_bytes(extension.read_bytes() + b"\xff")
        expected = "environment checksum mismatch"
    result = subprocess.run(
        ["bash", "-c", 'source "$1" --job || exit $?; echo job-started', "job", str(JOB_ENV)],
        env=env, capture_output=True, text=True, check=False, timeout=120,
    )
    assert result.returncode != 0
    assert expected in result.stderr
    assert "job-started" not in result.stdout
