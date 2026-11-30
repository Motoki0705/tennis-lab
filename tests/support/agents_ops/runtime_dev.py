"""Run ops code under test as an explicit development launch of this checkout.

Production entries refuse to start without the ``tl`` launcher environment.
Tests use the development launch instead: the pytest process carries the
variables ``tl --dev <checkout>`` would set, and a fake ``bin/tl`` in a
temporary ``TL_RUNTIME_HOME`` serves the ``tl --dev`` children that
``runtime.context.child_command()`` assembles.

Before the launcher, a direct ``python -m <ops module>`` used its working
directory as the repository. Tests still start ops commands that way with a
throwaway repository as ``cwd``. :func:`prepare` therefore binds
``TL_REPO_ROOT`` to that ``cwd`` while the inherited development environment is
unchanged. Production launches take the repository from the runtime config.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
SUPPORT = ROOT / "tests/support"
# Present only in a test environment that must reach the entry without a launch.
UNMANAGED = "AGENTS_TEST_NO_DEV_LAUNCH"
# Directories the fake launcher adds to the launched entry's path, for a test
# that instruments the entry process (e.g. with a ``sitecustomize``). They follow
# the caller's test support entries: the HTTP bootstrap's ``sitecustomize`` runs
# first and then chains the next one, as it does for a direct launch.
INJECTED = "AGENTS_TEST_LAUNCH_PYTHONPATH"

FAKE_TL = '''#!{python}
"""Test double for ``tl --dev <source_root> <entry>`` (see runtime_dev.py)."""
import json, os, sys, time
from pathlib import Path

SUPPORT = Path({support!r})


def fail(code, detail):
    print(json.dumps({{"error": "tl_launch_failed", "code": code, "detail": detail}}),
          file=sys.stderr)
    sys.exit(78)


args = sys.argv[1:]
if len(args) < 3 or args[0] != "--dev":
    fail("entry_missing", "the test launcher serves only --dev launches")
root = Path(args[1]).resolve()
try:
    table = json.loads((root / ".agents/ops/runtime/entries.json").read_bytes())
    module = table["entries"][args[2]]["module"]
except (OSError, ValueError, KeyError, TypeError) as exc:
    fail("entry_missing", f"{{args[2]}}: {{exc}}")
home = Path(__file__).resolve().parents[1]
if (home / "config.json").exists():
    # As the real launcher: the configured repository, whatever the caller sets.
    repo = json.loads((home / "config.json").read_bytes())["repo_root"]
else:
    # The shared test home has no config; each test pins its repository.
    repo = os.environ.get("TL_REPO_ROOT", "")
if not os.path.isabs(repo):
    fail("config_missing", "TL_REPO_ROOT must name the repository under test")
caller = os.environ.get("PYTHONPATH")
# Like the installed launcher, drop the caller's path, except test support code
# and the directories a test injects explicitly (see INJECTED).
kept = [
    item for item in (caller or "").split(os.pathsep)
    if item and Path(item).resolve().is_relative_to(SUPPORT)
] + [
    item for item in os.environ.get({injected!r}, "").split(os.pathsep) if item
]
env = {{
    key: value for key, value in os.environ.items()
    if not key.startswith("TL_RUNTIME_") and key != "PYTHONHOME"
}}
env.update(
    PYTHONPATH=os.pathsep.join([*kept, str(root / ".agents/ops"), str(root)]),
    TL_RUNTIME_ROOT=str(root),
    TL_REPO_ROOT=repo,
    TL_RUNTIME_HOME=str(home),
    TL_RUNTIME_LAUNCH_NS=str(time.monotonic_ns()),
    # execve keeps this PID, as the installed launcher's does.
    TL_RUNTIME_LAUNCH_PID=str(os.getpid()),
)
if caller is not None:
    env["TL_RUNTIME_CALLER_PYTHONPATH"] = caller
os.execve(sys.executable, [sys.executable, "-P", "-m", module, *args[3:]], env)
'''


def _launcher_key(name: str) -> bool:
    return name.startswith("TL_RUNTIME_") or name == "TL_REPO_ROOT"


def create_home(directory: Path, repo: Path | None = None) -> Path:
    """Create a runtime home whose ``bin/tl`` serves development launches.

    With ``repo`` the home has a ``config.json`` naming it, and its launcher
    ignores the caller's ``TL_REPO_ROOT`` as the installed one does.
    """
    launcher = directory / "bin/tl"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        FAKE_TL.format(python=sys.executable, support=str(SUPPORT), injected=INJECTED),
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    if repo is not None:
        config = {"schema_version": 1, "repo_root": str(repo.resolve())}
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def configured_home(
    monkeypatch: pytest.MonkeyPatch, directory: Path, repo: Path
) -> Path:
    """Use a runtime home configured for ``repo``, for minimal-environment launches."""
    home = create_home(directory, repo)
    monkeypatch.setenv("TL_RUNTIME_HOME", str(home))
    return home


def dev_environment(home: Path, repo: Path, source: Path = ROOT) -> dict[str, str]:
    """The variables ``tl --dev <source>`` sets for a configured ``repo``."""
    return {
        "TL_RUNTIME_ROOT": str(source),
        "TL_REPO_ROOT": str(repo),
        "TL_RUNTIME_HOME": str(home),
    }


def dev_source(source: Path, repo: Path | None = None) -> dict[str, str]:
    """The environment of ``tl --dev <source>`` for a fixture's copied ops tree."""
    home = Path(os.environ["TL_RUNTIME_HOME"])
    return dev_environment(home, source if repo is None else repo, source)


def prepare(env: Mapping[str, str], cwd: Any, home: Path) -> dict[str, str]:
    """Give a test-started process the development launch of this checkout."""
    result = dict(env)
    if result.pop(UNMANAGED, None) is not None:
        return result
    repo = str(Path(cwd if cwd is not None else os.getcwd()).resolve())
    if not any(_launcher_key(name) for name in result):
        result.update(dev_environment(home, Path(repo)))
    elif result.get("TL_RUNTIME_ROOT") == str(ROOT) and result.get(
        "TL_REPO_ROOT"
    ) == str(ROOT):
        result["TL_REPO_ROOT"] = repo
    return result


_HOME: list[Path] = []


def activate() -> Path:
    """Set the in-process development launch of this pytest process, once.

    Ops modules resolve their code root while they are imported, and test
    modules import them during collection. The agents_ops ``conftest.py`` files
    therefore call this at import time, before any fixture runs.
    """
    if _HOME:
        return _HOME[0]
    directory = Path(tempfile.mkdtemp(prefix="tl-dev-"))
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    home = create_home(directory / "runtime")
    for name in tuple(os.environ):
        if _launcher_key(name):
            del os.environ[name]
    os.environ.update(dev_environment(home, ROOT))
    _HOME.append(home)
    return home


def install_popen(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    """Route every process the test starts through :func:`prepare`."""
    original = subprocess.Popen.__init__

    def launch(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["env"] = prepare(
            os.environ if kwargs.get("env") is None else kwargs["env"],
            kwargs.get("cwd"),
            home,
        )
        original(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", launch)


@pytest.fixture(scope="session", autouse=True)
def runtime_dev_home() -> Path:
    """Import into an ops ``conftest.py`` together with ``runtime_dev_launch``."""
    return activate()


@pytest.fixture(autouse=True)
def runtime_dev_launch(monkeypatch: pytest.MonkeyPatch, runtime_dev_home: Path) -> Path:
    install_popen(monkeypatch, runtime_dev_home)
    return runtime_dev_home


def use_repository(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """Run in-process ops code as a launch configured for the fixture ``repo``.

    The launcher takes the repository from its config, never from the working
    directory, so a test that works in a throwaway repository sets both.
    """
    monkeypatch.chdir(repo)
    monkeypatch.setenv("TL_REPO_ROOT", str(Path(repo).resolve()))


def dev_command(entry: str, *args: str, source: Path = ROOT) -> list[str]:
    """``tl --dev <source> <entry>`` through this worker's fake launcher."""
    home = Path(os.environ["TL_RUNTIME_HOME"])
    return [str(home / "bin/tl"), "--dev", str(source), entry, *args]


def path_launcher(
    directory: Path, source: Path = ROOT, home: Path | None = None
) -> Path:
    """A ``tl`` for PATH that serves ``tl <entry>`` as ``tl --dev <source>``.

    It stands in for the installed launcher, which runs the active generation.
    ``home`` is the runtime home whose fake launcher serves it (by default the
    shared one); a home made with a repository needs no ``TL_REPO_ROOT``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    launcher = directory / "tl"
    home = Path(os.environ["TL_RUNTIME_HOME"]) if home is None else home
    launcher.write_text(
        f'#!/bin/sh\nexec "{home / "bin/tl"}" --dev "{source}" "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return launcher


def unmanaged_launch(
    module: str, *args: str, env: Mapping[str, str], source: Path = ROOT
) -> tuple[list[str], dict[str, str]]:
    """A direct ``python -P -m <module>`` with no launcher environment at all."""
    clean = {name: value for name, value in env.items() if not _launcher_key(name)}
    clean["PYTHONPATH"] = os.pathsep.join(map(str, (source / ".agents/ops", source)))
    clean[UNMANAGED] = "1"
    return [sys.executable, "-P", "-m", module, *args], clean
