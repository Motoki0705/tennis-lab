"""Run release.sh against a real Git repository, HTTP server and processes.

Only the package installer and the user manager are replaced: `uv` writes a tiny
environment and `systemctl` starts the server the way the unit does.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.utils.paths import PROJECT_ROOT

pytestmark = pytest.mark.e2e

SCRIPT = "src/tennis_web/deployment/release.sh"
API = "src/tennis_web/backend/app.py"
UNIT = "src/tennis_web/deployment/systemd/tennis-web-production-api.service"
MODULES = ("src/tennis_scene/analytics/__main__.py", "src/tennis_web/backend/admin/__main__.py", API)
FAKE_UV = """#!/bin/bash
echo "$PWD $*" >>"$HOME/uv.log"
[ -z "$PYTHONPATH$UV_PROJECT_ENVIRONMENT$VIRTUAL_ENV" ] || exit 9
[ ! -e "$HOME/uv-fails" ] || exit 7
case " $* " in *" --check "*) exit 0 ;; esac
mkdir -p .venv/bin .venv/lib
ln -s "$BASE_PYTHON" .venv/bin/python
cp uv.lock .venv/lib/library.so
"""
FAKE_SYSTEMCTL = """#!/bin/bash
echo "$*" >>"$HOME/systemctl.log"
case "$*" in
  "--user daemon-reload") touch "$HOME/reloaded" ;;
  "--user restart tennis-web-production-api.service")
    rm "$HOME/reloaded" || exit 5
    [ ! -e "$HOME/restart-fails" ] || exit 6
    if [ -s "$HOME/pid" ]; then
      kill "$(cat "$HOME/pid")"
      tail --pid="$(cat "$HOME/pid")" -f /dev/null
    fi
    cd "$HOME/.config/tennis-web-production/current"
    setsid env -u PYTHONPATH .venv/bin/python "$HOME/server.py" "$PORT" 9>&- >>"$HOME/server.log" 2>&1 &
    echo $! >"$HOME/pid"
    ;;
  "--user show tennis-web-production-api.service --property=MainPID --value") cat "$HOME/pid" ;;
  *) exit 5 ;;
esac
"""
SERVER = """
import mmap, runpy, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

app = runpy.run_path("src/tennis_web/backend/app.py")
maps = []
for library in app["LIBRARIES"]:
    with Path(library).expanduser().open("rb") as stream:
        maps.append(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))
served = f"{app['NAME']} {maps[0][:].decode().strip()}" if maps else app["NAME"]
codes = iter(app["HEALTH"])

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        code = next(codes, app["HEALTH"][-1]) if self.path == "/healthz" else app["MATCHES"]
        self.send_response(code)
        self.send_header("Content-Length", str(len(served)))
        self.end_headers()
        self.wfile.write(served.encode())

    def log_message(self, *args):
        pass

HTTPServer.allow_reuse_address = True
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


class Production:
    def __init__(self, directory: Path) -> None:
        self.home = directory / "home"
        self.root = self.home / ".config/tennis-web-production"
        self.root.mkdir(parents=True)
        self.repo = directory / "repo"
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = listener.getsockname()[1]
        (self.root / "api.env").write_text(f"TENNIS_WEB_API_PORT={self.port}\n")
        (self.home / "server.py").write_text(SERVER)
        tools = directory / "tools"
        tools.mkdir()
        for name, text in {"uv": FAKE_UV, "systemctl": FAKE_SYSTEMCTL}.items():
            (tools / name).write_text(text)
            (tools / name).chmod(0o755)
        self.env = {
            "HOME": str(self.home),
            "PATH": f"{tools}:/usr/bin:/bin",
            "PORT": str(self.port),
            "BASE_PYTHON": str(Path(sys.executable).resolve()),
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.test",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.test",
            # A worktree shell exports these; neither may reach the release.
            "VIRTUAL_ENV": "/elsewhere/.venv",
            "PYTHONPATH": "/elsewhere/deps",
        }
        for path in MODULES:
            (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / path).write_text("")
        script = self.repo / SCRIPT
        script.parent.mkdir(parents=True)
        script.write_text((PROJECT_ROOT / SCRIPT).read_text())
        (self.repo / UNIT).parent.mkdir()
        self.unit = self.home / ".config/systemd/user" / Path(UNIT).name
        # The first switch replaces a unit that an operator linked by hand.
        self.unit.parent.mkdir(parents=True)
        (self.home / "legacy.service").write_text("# legacy\n")
        self.unit.symlink_to(self.home / "legacy.service")
        (self.repo / "pyproject.toml").write_text("")
        (self.repo / ".python-version").write_text("3.11\n")
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.repo, env=self.env, check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(
        self,
        name: str,
        *,
        health: tuple[int, ...] = (200,),
        matches: int = 401,
        libraries: tuple[str, ...] = (".venv/lib/library.so",),
    ) -> str:
        (self.repo / "uv.lock").write_text(f"lock-{name}\n")
        (self.repo / UNIT).write_text(f"# unit-{name}\n")
        (self.repo / API).write_text(
            f"NAME = {name!r}\nHEALTH = {health}\nMATCHES = {matches}\nLIBRARIES = {libraries}\n"
        )
        self.git("add", "-A")
        self.git("commit", "-qm", name)
        return self.git("rev-parse", "HEAD")

    def run(self, *args: str, code: int = 0) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            ["bash", str(self.repo / SCRIPT), *args],
            env=self.env, capture_output=True, text=True, timeout=60, check=False,
        )
        assert result.returncode == code, result.stderr
        return result

    def deploy(self, commit: str) -> None:
        assert self.run("build", commit).stdout == f"{commit}\n"
        self.run("activate", commit)

    def served(self) -> str:
        """Name, environment and unit of the running release."""
        response = subprocess.run(
            ["curl", "-s", f"http://127.0.0.1:{self.port}/version"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout
        return f"{response} {self.unit.read_text().removeprefix('# ').strip()}"

    def links(self) -> tuple[str, ...]:
        return tuple(
            os.readlink(link).removeprefix("releases/") if (link := self.root / name).is_symlink() else ""
            for name in ("current", "previous")
        )

    def stop(self) -> None:
        pid = self.home / "pid"
        if pid.exists():
            os.kill(int(pid.read_text()), signal.SIGTERM)


@pytest.fixture
def production(tmp_path: Path) -> Iterator[Production]:
    host = Production(tmp_path)
    yield host
    host.stop()


def test_update_and_rollback_switch_source_environment_and_unit_together(
    production: Production,
) -> None:
    first, second = production.commit("one"), production.commit("two", health=(503, 200))
    production.deploy(first)
    assert production.served() == "one lock-one unit-one"
    assert production.links() == (first, "")

    # Building the next release leaves the running one alone.
    production.run("build", second)
    assert (production.served(), production.links()) == ("one lock-one unit-one", (first, ""))
    production.run("activate", second)
    assert (production.served(), production.links()) == ("two lock-two unit-two", (second, first))

    production.run("rollback")
    assert (production.served(), production.links()) == ("one lock-one unit-one", (first, first))
    production.run("check")
    assert (production.home / "legacy.service").read_text() == "# legacy\n"

    syncs = (production.home / "uv.log").read_text().splitlines()
    locked = "sync --locked --no-default-groups --only-group web --only-group cpu"
    release = production.root / "releases" / first
    assert syncs[:2] == [f"{release} {locked} --compile-bytecode", f"{release} {locked} --check"]


def test_failed_or_interrupted_build_is_never_offered_as_a_release(
    production: Production,
) -> None:
    commit = production.commit("one")
    (production.home / "uv-fails").touch()
    production.run("build", commit, code=7)
    release = production.root / "releases" / commit
    assert not release.exists()

    (production.home / "uv-fails").unlink()
    (production.repo / API).write_text("import a_package_missing_from_the_group\n")
    production.git("commit", "-qam", "missing dependency")
    broken = production.git("rev-parse", "HEAD")
    assert "a_package_missing_from_the_group" in production.run("build", broken, code=1).stderr
    assert not (production.root / "releases" / broken).exists()

    release.mkdir()
    assert "interrupted build" in production.run("build", commit, code=1).stderr
    assert "not a completed release" in production.run("activate", commit, code=1).stderr
    assert production.links() == ("", "")
    assert f"incomplete {commit}" in production.run("status").stdout


@pytest.mark.parametrize("path", [API, ".venv/lib/library.so"], ids=["source", "environment"])
def test_changed_release_is_refused_before_the_running_api_is_touched(
    production: Production, path: str
) -> None:
    first, second = production.commit("one"), production.commit("two")
    production.deploy(first)
    production.run("build", second)
    with (production.root / "releases" / second / path).open("a") as stream:
        stream.write("# edited\n")
    assert "was changed after it was built" in production.run("activate", second, code=1).stderr
    assert (production.served(), production.links()) == ("one lock-one unit-one", (first, ""))


def test_missing_port_is_refused_before_switching(production: Production) -> None:
    commit = production.commit("one")
    production.run("build", commit)
    (production.root / "api.env").write_text("TENNIS_WEB_API_SECRET=x\n")
    assert "TENNIS_WEB_API_PORT" in production.run("activate", commit, code=1).stderr
    assert production.links() == ("", "")
    assert not (production.home / "systemctl.log").exists()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"health": (404,)}, "/healthz returned 404"),
        ({"matches": 200}, "/v0/matches without a token returned 200"),
        ({"libraries": (".venv/lib/library.so", "~/shared/library.so")}, "shared/library.so"),
        ({"libraries": ()}, "no library of the release is loaded"),
    ],
    ids=["unhealthy", "open", "shared-library", "no-library"],
)
def test_check_failure_is_reported_and_rollback_restores_service(
    production: Production, changes: dict[str, tuple[object, ...]], message: str
) -> None:
    shared = production.home / "shared/library.so"
    shared.parent.mkdir()
    shared.write_text("shared\n")
    good = production.commit("good")
    bad = production.commit("bad", **changes)  # type: ignore[arg-type]
    production.deploy(good)
    production.run("build", bad)
    failure = production.run("activate", bad, code=1).stderr
    assert message in failure
    assert f"to return to {good}: bash {production.repo / SCRIPT} rollback" in failure
    assert production.links() == (bad, good)
    production.run("rollback")
    assert (production.served(), production.links()) == ("good lock-good unit-good", (good, good))


def test_interrupted_rollback_reaches_the_same_release_when_run_again(
    production: Production,
) -> None:
    first, second = production.commit("one"), production.commit("two")
    production.deploy(first)
    production.deploy(second)
    # Activating the running release again must not make it its own predecessor.
    production.run("activate", second)
    assert production.links() == (second, first)

    (production.home / "restart-fails").touch()
    production.run("rollback", code=6)
    (production.home / "restart-fails").unlink()
    for _ in range(2):
        production.run("rollback")
        assert production.served() == "one lock-one unit-one"
    production.run("activate", second)
    assert production.links() == (second, first)


def test_release_that_failed_its_check_never_replaces_the_good_previous_one(
    production: Production,
) -> None:
    good, bad = production.commit("good"), production.commit("bad", health=(404,))
    fixed = production.commit("fixed")
    production.deploy(good)
    production.run("build", bad)
    production.run("activate", bad, code=1)
    production.deploy(fixed)
    assert production.links() == (fixed, good)
    assert production.run("prune").stdout == f"deleted {bad}\n"
    production.run("rollback")
    assert production.served() == "good lock-good unit-good"


def test_switch_interrupted_between_the_links_loses_no_release(production: Production) -> None:
    oldest, active, new = (production.commit(name) for name in ("oldest", "active", "new"))
    production.deploy(oldest)
    production.deploy(active)
    production.run("build", new)
    blocker = production.root / ".current.new"
    blocker.mkdir()  # `current` cannot be replaced.
    production.run("activate", new, code=1)
    shutil.rmtree(blocker)
    assert production.links() == (active, active)
    assert "are the same" in production.run("prune", code=1).stderr
    assert {path.name for path in (production.root / "releases").iterdir()} == {oldest, active, new}
    production.run("rollback")
    assert production.served() == "active lock-active unit-active"


def test_release_without_its_base_python_is_refused_before_switching(
    production: Production,
) -> None:
    first, second = production.commit("one"), production.commit("two")
    production.deploy(first)
    production.deploy(second)
    python = production.root / "releases" / first / ".venv/bin/python"
    python.unlink()
    python.symlink_to("/nonexistent/python")
    assert "cannot be started" in production.run("rollback", code=1).stderr
    assert (production.served(), production.links()) == ("two lock-two unit-two", (second, first))


def test_only_one_command_changes_the_releases_at_a_time(production: Production) -> None:
    commit = production.commit("one")
    with (production.root / ".release.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for command in (("build", commit), ("activate", commit), ("rollback",), ("prune",)):
            assert "another release command" in production.run(*command, code=1).stderr


def test_rollback_is_possible_as_soon_as_a_waiting_switch_is_killed(
    production: Production,
) -> None:
    good, stuck = production.commit("good"), production.commit("stuck", health=(503,))
    production.deploy(good)
    production.run("build", stuck)
    command = ["bash", str(production.repo / SCRIPT), "activate", stuck]
    with subprocess.Popen(
        command, env=production.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ) as activation:
        deadline = time.monotonic() + 20
        while subprocess.run(
            ["curl", "-sf", f"http://127.0.0.1:{production.port}/healthz"],
            capture_output=True, check=False,
        ).returncode != 22 or production.links()[0] != stuck:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        activation.kill()  # Leaves the child that waits for /healthz.
    production.run("rollback")
    assert production.served() == "good lock-good unit-good"


def test_link_outside_the_releases_is_refused_before_anything_is_deleted(
    production: Production,
) -> None:
    first, second = production.commit("one"), production.commit("two")
    production.deploy(first)
    production.deploy(second)
    current = production.root / "current"
    current.unlink()
    current.symlink_to(production.root / "releases" / second)
    for command in ("check", "status", "prune"):
        assert "does not point to releases/<sha>" in production.run(command, code=1).stderr
    assert {path.name for path in (production.root / "releases").iterdir()} == {first, second}


def test_check_rejects_a_process_that_predates_the_switch_or_has_pythonpath(
    production: Production,
) -> None:
    first, second = production.commit("one"), production.commit("two")
    production.deploy(first)
    production.run("build", second)
    (production.root / "current").unlink()
    (production.root / "current").symlink_to(f"releases/{second}")
    assert "does not run from" in production.run("check", code=1).stderr

    production.stop()
    current = production.root / "current"
    with (production.home / "server.log").open("a") as log:
        server = subprocess.Popen(
            [current / ".venv/bin/python", production.home / "server.py", str(production.port)],
            cwd=current, env={**production.env, "PYTHONPATH": "/elsewhere"}, stdout=log, stderr=log,
        )
    (production.home / "pid").write_text(str(server.pid))
    assert "has PYTHONPATH set" in production.run("check", code=1).stderr


def test_prune_keeps_the_active_and_previous_releases(production: Production) -> None:
    commits = [production.commit(name) for name in ("one", "two", "three")]
    for commit in commits:
        production.deploy(commit)
    assert production.run("prune").stdout == f"deleted {commits[0]}\n"
    kept = {path.name for path in (production.root / "releases").iterdir()}
    assert kept == set(commits[1:])
    production.run("rollback")
    assert production.served() == "two lock-two unit-two"
