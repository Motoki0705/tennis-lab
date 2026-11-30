"""Keep the Python source, Git repository and runtime state independent."""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

GENERATION_ENV = "TL_RUNTIME_GENERATION"
GENERATION_FD_ENV = "TL_RUNTIME_GENERATION_FD"
ROOT_ENV = "TL_RUNTIME_ROOT"
REPO_ENV = "TL_REPO_ROOT"
SHA_ENV = "TL_RUNTIME_SOURCE_SHA"
HOME_ENV = "TL_RUNTIME_HOME"
CALLER_PYTHONPATH_ENV = "TL_RUNTIME_CALLER_PYTHONPATH"
LAUNCH_PID_ENV = "TL_RUNTIME_LAUNCH_PID"
GENERATION_ID = re.compile(r"[0-9]{6}-[0-9a-f]{12}")
SOURCE_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")

# The launcher supplies both roots; a launch without it is refused.
_SOURCE_FILE = Path(__file__).with_name("__init__.py").resolve()


class RuntimeContextError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class RuntimeContext:
    mode: Literal["generation", "dev"]
    code_root: Path
    repo_root: Path
    runtime_home: Path
    generation: str | None = None
    source_sha: str | None = None


@dataclass(frozen=True)
class ChildCommand:
    """A command whose direct launches carry their runtime environment and FDs."""

    argv: list[str]

    def subprocess_options(
        self,
        *,
        env: Mapping[str, str] | None = None,
        pass_fds: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        context = current()
        parent_env = os.environ if env is None else env
        uses_launcher = self.argv[0] == str(context.runtime_home / "bin/tl")
        if uses_launcher or GENERATION_FD_ENV in parent_env:
            child_env = detached_environment(parent_env)
            if uses_launcher:
                child_env[HOME_ENV] = str(context.runtime_home)
                if context.generation and self.argv[1:3] == [
                    "--generation",
                    context.generation,
                ]:
                    fd = _generation_fd(context.code_root)
                    if fd is not None:
                        child_env[GENERATION_FD_ENV] = str(fd)
                        if fd not in pass_fds:
                            pass_fds += (fd,)
            env = child_env
        return {"env": env, "pass_fds": pass_fds}

    def run(
        self,
        *,
        env: Mapping[str, str] | None = None,
        pass_fds: tuple[int, ...] = (),
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[Any]:
        return subprocess.run(
            self.argv, **self.subprocess_options(env=env, pass_fds=pass_fds), **kwargs
        )

    def popen(
        self,
        *,
        env: Mapping[str, str] | None = None,
        pass_fds: tuple[int, ...] = (),
        **kwargs: Any,
    ) -> subprocess.Popen[Any]:
        return subprocess.Popen(
            self.argv, **self.subprocess_options(env=env, pass_fds=pass_fds), **kwargs
        )


def _generation_fd(root: Path) -> int | None:
    raw = os.environ.get(GENERATION_FD_ENV)
    if raw is None:
        # The explicitly selected generation will be locked by the child launcher.
        return None
    try:
        if re.fullmatch(r"[0-9]+", raw) is None or (fd := int(raw)) < 3:
            raise ValueError("expected a non-stdio file descriptor")
        info = os.fstat(fd)
        if not stat.S_ISDIR(info.st_mode) or not os.path.samestat(info, root.stat()):
            raise ValueError("descriptor refers to another directory")
    except (OSError, ValueError, OverflowError) as exc:
        raise RuntimeContextError(
            "runtime_environment_invalid", f"{GENERATION_FD_ENV}: {exc}"
        ) from exc
    return fd


def detached_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Drop the process-local generation descriptor across a launch boundary."""
    return {
        key: value
        for key, value in (os.environ if env is None else env).items()
        if key != GENERATION_FD_ENV
    }


def _absolute(value: str | None, name: str) -> Path:
    if not value or not Path(value).is_absolute():
        raise RuntimeContextError(
            "runtime_environment_invalid", f"{name} must be absolute"
        )
    return Path(value)


def _launcher_key(name: str) -> bool:
    return name.startswith("TL_RUNTIME_") or name == REPO_ENV


def launcher_active(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return any(_launcher_key(name) for name in env)


def current(env: Mapping[str, str] | None = None) -> RuntimeContext:
    env = os.environ if env is None else env
    if not launcher_active(env):
        raise RuntimeContextError(
            "runtime_launcher_required",
            "start with tl <entry>, or tl --dev <source_root> <entry> for development",
        )
    code = _absolute(env.get(ROOT_ENV), ROOT_ENV)
    repo = _absolute(env.get(REPO_ENV), REPO_ENV)
    home = _absolute(env.get(HOME_ENV), HOME_ENV)
    generation = env.get(GENERATION_ENV)
    sha = env.get(SHA_ENV)
    if (generation is None) != (sha is None):
        raise RuntimeContextError(
            "runtime_environment_invalid",
            f"{GENERATION_ENV} and {SHA_ENV} must be set together",
        )
    if not _SOURCE_FILE.is_relative_to(code.resolve()):
        raise RuntimeContextError(
            "runtime_environment_invalid", f"runtime package is outside {ROOT_ENV}"
        )
    if generation is None and sha is None:
        return RuntimeContext("dev", code, repo, home)
    if not (generation and GENERATION_ID.fullmatch(generation)):
        raise RuntimeContextError(
            "runtime_environment_invalid", f"invalid {GENERATION_ENV}"
        )
    if not (sha and SOURCE_SHA.fullmatch(sha)):
        raise RuntimeContextError("runtime_environment_invalid", f"invalid {SHA_ENV}")
    return RuntimeContext("generation", code, repo, home, generation, sha)


def require_own_launch(context: RuntimeContext) -> None:
    """Refuse an environment that a launcher prepared for another process.

    ``tl`` execs the entry in place, so the process it prepared keeps the PID
    it records. A child that inherited the variables has another PID, and the
    generation descriptor that ``tl`` holds for a generation launch is either
    missing there or no longer the selected directory.
    """
    pid = os.environ.get(LAUNCH_PID_ENV)
    if pid is not None and pid != str(os.getpid()):
        raise RuntimeContextError(
            "runtime_environment_inherited",
            f"{LAUNCH_PID_ENV} names another process; start with tl <entry>",
        )
    if context.generation is not None and _generation_fd(context.code_root) is None:
        raise RuntimeContextError(
            "runtime_environment_invalid",
            f"{GENERATION_FD_ENV} is missing; start with tl <entry>",
        )


def caller_pythonpath(env: Mapping[str, str] | None = None) -> str | None:
    """The ``PYTHONPATH`` of the process that ran ``tl``, if it had its own."""
    env = os.environ if env is None else env
    pythonpath = env.get(CALLER_PYTHONPATH_ENV)
    # A nested Launcher may have recorded its parent's generated import path.
    # Such a path is not the caller's and cannot be passed on.
    root = _absolute(env.get(ROOT_ENV), ROOT_ENV)
    generated = os.pathsep.join(map(str, (root / ".agents/ops", root)))
    if pythonpath is None or pythonpath in {env.get("PYTHONPATH"), generated}:
        return None
    return pythonpath


def caller_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Keep the launch, but give a nested ``tl`` the caller's import path."""
    result = dict(os.environ if env is None else env)
    pythonpath = caller_pythonpath(result)
    if pythonpath is None:
        result.pop("PYTHONPATH", None)
    else:
        result["PYTHONPATH"] = pythonpath
    return result


def checkout_environment(env: Mapping[str, str]) -> dict[str, str]:
    """Restore the caller's import environment for non-runtime commands."""
    if not launcher_active(env):
        return dict(env)
    result = {key: value for key, value in env.items() if not _launcher_key(key)}
    pythonpath = caller_pythonpath(env)
    if pythonpath is None:
        result.pop("PYTHONPATH", None)
    else:
        result["PYTHONPATH"] = pythonpath
    return result


def code_root() -> Path:
    return current().code_root


def ops_root() -> Path:
    return code_root() / ".agents/ops"


def repo_root() -> Path:
    return current().repo_root


def native_binary(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise RuntimeContextError("native_name_invalid", name)
    directory = code_root().resolve() / ".native/bin"
    binary = directory / name
    if (
        not binary.is_file()
        or not binary.resolve().is_relative_to(directory)
        or not os.access(binary, os.X_OK)
    ):
        raise RuntimeContextError("native_binary_unavailable", str(binary))
    return binary


def child_command(entry: str, *args: str) -> ChildCommand:
    """Assemble an ops command pinned to the code that launched the caller."""
    from .entries import read

    context = current()
    entries = read(context.code_root)
    if entry not in entries:
        raise RuntimeContextError("runtime_entry_missing", entry)
    launcher = str(context.runtime_home / "bin/tl")
    if context.generation is not None:
        return ChildCommand(
            [launcher, "--generation", context.generation, entry, *args]
        )
    return ChildCommand([launcher, "--dev", str(context.code_root), entry, *args])


def runner_command(runner: Path, *args: str, bash: bool = False) -> ChildCommand:
    """Use the selected generation for the repository's common agent runner."""
    context = current()
    relative = Path(".agents/ops/lib/agent_exec.sh")
    if runner.resolve() in {
        (context.repo_root / relative).resolve(),
        (context.code_root / relative).resolve(),
    }:
        return child_command("agent-runtime", *args)
    prefix = ["bash"] if bash else []
    return ChildCommand([*prefix, str(runner), *args])


def active_changed() -> bool:
    """Read the active symlink once at an idle boundary of a resident service."""
    context = current()
    if context.generation is None:
        return False
    try:
        target = os.readlink(context.runtime_home / "active")
    except OSError as exc:
        raise RuntimeContextError("active_generation_unavailable", str(exc)) from exc
    prefix = "generations/"
    if (
        not target.startswith(prefix)
        or GENERATION_ID.fullmatch(target[len(prefix) :]) is None
    ):
        raise RuntimeContextError("active_generation_invalid", target)
    return target != prefix + context.generation


def response() -> dict[str, Any]:
    context = current()
    if context.generation is None:
        return {"mode": context.mode}
    path = context.runtime_home / "status.json"
    try:
        status = json.loads(path.read_bytes())
    except FileNotFoundError:
        pending = None  # The first update has yet to record a result.
    except (OSError, ValueError) as exc:
        raise RuntimeContextError("runtime_status_invalid", str(path)) from exc
    else:
        if not isinstance(status, dict):
            raise RuntimeContextError("runtime_status_invalid", str(path))
        pending = status.get("pending")
    return {
        "mode": context.mode,
        "generation": context.generation,
        "source_sha": context.source_sha,
        "pending": pending,
    }
