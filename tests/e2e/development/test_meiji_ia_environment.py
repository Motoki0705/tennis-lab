"""Exercise the remote bootstrap entry with real Git and staged stand-ins for CUDA tools."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / ".agents/skills/tennis-meiji-ia/scripts/remote"
BOOTSTRAP = SCRIPTS / "bootstrap.sh"
JOB_ENV = SCRIPTS / "env.sh"


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True, check=True, timeout=15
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
    (repo / ".python-version").write_text("3.11\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".venv/\noutputs/\n", encoding="utf-8")
    commit = _commit(repo, "environment inputs")
    (repo / "different.txt").touch()
    _commit(repo, "new head")
    return repo, commit, pin


def _stage_tools(root: Path) -> None:
    _executable(root / "opt/bin/uv", r"""
if [[ "$1" == --version ]]; then
    printf 'uv 0.11.3 (stub)\n'
    exit
fi
mkdir -p "$UV_CACHE_DIR" "$UV_PROJECT_ENVIRONMENT/bin"
printf '%s\n' "$*" >> "$UV_CACHE_DIR/commands"
if [[ "$3" == sync ]]; then
    cat > "$UV_PROJECT_ENVIRONMENT/bin/python" <<'PYTHON'
#!/bin/bash
set -euo pipefail
cat >/dev/null
build="$PWD/outputs/dino_extension/test-build"
mkdir -p "$build/lib"
touch "$build/lib/"{MultiScaleDeformableAttention,tennis_lab_compressed_time_local_cuda}.so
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
    (cuda / "compat/libcuda.so.1").touch()


def _bootstrap(root: Path, commit: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-s", "--", commit],
        input=BOOTSTRAP.read_text(encoding="utf-8"),
        env={**os.environ, **env, "TENNIS_MEIJI_IA_ROOT": str(root)},
        capture_output=True, text=True, check=False, timeout=15,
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
    checkout = root / "checkout"
    assert _git(checkout, "rev-parse", "HEAD") == commit
    assert not (checkout / "different.txt").exists()
    assert (checkout / ".venv").resolve() == root / "venv"
    for name in ("DINO", "dinov3"):
        assert _git(checkout / "third_party" / name, "rev-parse", "HEAD") == submodule_commit
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert list(outside.iterdir()) == [sentinel]
    commands = (root / "cache/uv/commands").read_text(encoding="utf-8").splitlines()
    syncs = [command for command in commands if " sync " in command]
    assert len(syncs) == 2
    assert all("--locked" in command and "--group gpu" in command for command in syncs)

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


def test_job_environment_requires_build_and_preserves_lsf_visibility(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _stage_tools(root)
    _executable(root / "venv/bin/python", "exit 0\n")
    script = (
        'set -eu\nsource "$1" --job\nsource "$1" --job\n'
        'printf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$LD_LIBRARY_PATH" "$PYTHONPATH" '
        '"$TENNIS_LAB_DINO_EXTENSION" "$UV_PROJECT_ENVIRONMENT" "$TMPDIR"\n'
    )
    env = {
        **os.environ,
        "TENNIS_MEIJI_IA_ROOT": str(root),
        "CUDA_VISIBLE_DEVICES": "3",
        "LD_LIBRARY_PATH": "/lsf/driver",
        "PYTHONPATH": "/different/checkout",
    }
    args = ["bash", "-c", script, "job", str(JOB_ENV)]
    missing = subprocess.run(args, env=env, capture_output=True, text=True, check=False, timeout=15)
    assert missing.returncode != 0
    assert "environment incomplete" in missing.stderr
    lib = root / "checkout/outputs/dino_extension/test-build/lib"
    lib.mkdir(parents=True)
    for name in ("MultiScaleDeformableAttention.so", "tennis_lab_compressed_time_local_cuda.so"):
        (lib / name).touch()
    marker = root / "cache/extension-path"
    marker.parent.mkdir()
    marker.write_text(f"{lib.parent}\n", encoding="utf-8")
    present = subprocess.run(args, env=env, capture_output=True, text=True, check=True, timeout=15)
    assert present.stdout.splitlines() == [
        "3", f"{root}/opt/cuda/usr/local/cuda-13.2/compat:/lsf/driver", str(lib),
        str(lib / "MultiScaleDeformableAttention.so"), str(root / "venv"), str(root / "cache/tmp"),
    ]
