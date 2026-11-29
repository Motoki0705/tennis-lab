"""Keep the Python source, Git repository and runtime state independent."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

GENERATION_ENV = "TL_RUNTIME_GENERATION"
ROOT_ENV = "TL_RUNTIME_ROOT"
REPO_ENV = "TL_REPO_ROOT"
SHA_ENV = "TL_RUNTIME_SOURCE_SHA"
HOME_ENV = "TL_RUNTIME_HOME"
CALLER_PYTHONPATH_ENV = "TL_RUNTIME_CALLER_PYTHONPATH"
GENERATION_ID = re.compile(r"[0-9]{6}-[0-9a-f]{12}")
SOURCE_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")

# The launcher supplies both roots. This is the only source-relative fallback,
# for direct checkout execution during the migration.
_CHECKOUT_ROOT = Path(__file__).resolve().parents[3]
_SOURCE_FILE = Path(__file__).with_name("__init__.py").resolve()


class RuntimeContextError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class RuntimeContext:
    mode: Literal["generation", "dev", "checkout"]
    code_root: Path
    repo_root: Path
    runtime_home: Path
    generation: str | None = None
    source_sha: str | None = None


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
        home = Path.home() / ".local/state/tennis-lab-agents/runtime"
        return RuntimeContext("checkout", _CHECKOUT_ROOT, _CHECKOUT_ROOT, home)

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


def checkout_environment(env: Mapping[str, str]) -> dict[str, str]:
    """Restore the caller's import environment for non-runtime commands."""
    if not launcher_active(env):
        return dict(env)
    result = {key: value for key, value in env.items() if not _launcher_key(key)}
    pythonpath = env.get(CALLER_PYTHONPATH_ENV)
    # A nested Launcher may have recorded its parent's generated import path.
    # Such a path cannot be passed to a worker executing its own checkout.
    root = _absolute(env.get(ROOT_ENV), ROOT_ENV)
    generated = os.pathsep.join(map(str, (root / ".agents/ops", root)))
    if pythonpath is None or pythonpath in {env.get("PYTHONPATH"), generated}:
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


def git_cwd() -> Path:
    """Default for Git operations that used the invoking checkout before tl."""
    context = current()
    return Path.cwd() if context.mode == "checkout" else context.repo_root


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


def child_command(
    entry: str, *args: str, checkout: Sequence[str] | None = None
) -> list[str]:
    """Assemble an ops command pinned to the current code when launched by tl."""
    from .entries import read

    context = current()
    if context.mode == "checkout" and checkout is not None:
        return [*checkout, *args]
    entries = read(context.code_root)
    if entry not in entries:
        raise RuntimeContextError("runtime_entry_missing", entry)
    if context.mode == "checkout":
        return [sys.executable, "-m", entries[entry], *args]
    launcher = str(context.runtime_home / "bin/tl")
    if context.generation is not None:
        return [launcher, "--generation", context.generation, entry, *args]
    return [launcher, "--dev", str(context.code_root), entry, *args]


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
