"""A Colab account, its VM, GitHub, and Drive on this machine, for the Colab skill.

Small programs replace ``colab``, ``ssh`` and ``nvidia-smi``, and a local web server
replaces Google Drive. The skill itself, Git, and the worker on the "VM" are the real
ones. The project on the VM has no code for Drive, so the worker has to bring it.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.support.google_drive import SECRETS, FakeDrive

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / ".agents/skills/tennis-colab/scripts"
FAKE_COLAB = """
import json, os, signal, subprocess, sys, time
from pathlib import Path
server = Path(os.environ["FAKE_COLAB_SERVER"])
before = server.read_text()
state = json.loads(before)
words = sys.argv[1:]
if words[:2] == ["--auth", "oauth2"]:
    words = words[2:]
registry = Path(os.devnull)
if words[0] == "--config":
    registry, words = Path(words[1]), words[2:]
listed = registry.read_text() if registry.is_file() else "{}"
known = json.loads(listed)
command, vms = words[0], state["vms"]
def option(*names):
    return next(words[words.index(name) + 1] for name in names if name in words)
def replace(path, value, earlier):
    # Other programs read this file at the same time, so never leave it half written.
    if json.dumps(value) != earlier and path != Path(os.devnull):
        part = path.with_name(f"{path.name}.{os.getpid()}")
        part.write_text(json.dumps(value))
        os.replace(part, path)
def keep():
    replace(server, state, before)
def finish(message="", code=0):
    keep()
    replace(registry, known, listed)
    print(message, file=sys.stderr if code else sys.stdout)
    raise SystemExit(code)
assert os.environ["PYTHON_KEYRING_BACKEND"].endswith("PlaintextKeyring")
assert int(os.environ["REQUEST_TIMEOUT"]) > 40, "too short for the kernel of a new VM"
if command == "version":
    finish("Version: " + state["version"])
if command == "usage":
    finish(f"Current balance: 100.00 compute units\\nActive assignments: {len(vms)}")
if command == "new":
    if state["refuse"]:
        message, state["refusals"] = state["refuse"], state["refusals"] - 1
        state["refuse"] = message if state["refusals"] else ""
        finish(message, 1)
    name, gpu = option("-s"), option("--gpu")
    state["created"] += 1
    endpoint = f"gpu-{gpu.lower()}-{state['created']}"
    vms[endpoint] = gpu
    if state["cut"]:
        keep()
        os.kill(os.getppid(), signal.SIGTERM)
        time.sleep(30)
    known[name] = {"endpoint": endpoint, "token": "PRIVATE"}
    finish("[colab] Session READY.")
if command == "sessions":
    known = {name: entry for name, entry in known.items() if entry["endpoint"] in vms}
    for entry in known.values():
        entry["token"] = "PRIVATE"
    names = {entry["endpoint"]: name for name, entry in known.items()}
    lines = [f"[{names.get(vm, '?')}] {vm} | Hardware: {gpu} | Shape: s | Variant: GPU" for vm, gpu in vms.items()]
    finish("\\n".join(lines) or "[colab] No active sessions found on server.")
name = option("-s", "--session")
if command == "stop" and name in vms:
    del vms[name]
    finish("stopped")
assert name in known, "the official CLI would allocate a VM here"
endpoint = known[name]["endpoint"]
if command == "stop":
    del vms[endpoint], known[name]
    finish("stopped")
if command == "ssh":
    assert known[name]["token"], "no access to this VM yet"
    if state["held"]:
        state["held"] -= 1
        finish("[colab] Already-active SSH session (HTTP 429): retry with `--force`", 1)
    if state["ssh"] != "ok":
        finish("[colab] " + state["ssh"], 1)
    finish()
if command == "exec":
    if state["kernel"] == "lost":
        print("RuntimeError: Connection was lost.", file=sys.stderr, flush=True)
    if state["kernel"] in {"busy", "lost"}:
        time.sleep(60)
    if state["kernel"] != "ok":
        finish(state["kernel"], 1)
    raise SystemExit(subprocess.run([sys.executable, option("--file")]).returncode)
raise SystemExit("unexpected command: " + command)
"""
FAKE_SSH = """
import json, os, subprocess, sys
from pathlib import Path
server = Path(os.environ["FAKE_COLAB_SERVER"])
state = json.loads(server.read_text())
def change(**values):
    part = server.with_name(f"server.{os.getpid()}")
    part.write_text(json.dumps({**state, **values}))
    os.replace(part, server)
def option(name):
    return next(w.split("=", 1)[1] for w in sys.argv if w.startswith(name + "="))
managing = "-O" in sys.argv
socket = Path(sys.argv[sys.argv.index("-S") + 1] if managing else option("ControlPath"))
connected = state["shares"] and socket.exists()
if managing:
    if "exit" in sys.argv and state["stale"]:
        change(stale=False)
    raise SystemExit(0 if state["stale"] or connected else 1)
if state["stale"]:
    raise SystemExit(255)
if not connected:
    proxy = subprocess.run(option("ProxyCommand"), shell=True, capture_output=True)
    assert not proxy.stderr, "OpenSSH would hide this message"
    if proxy.returncode:
        print("Connection closed by UNKNOWN port 65535", file=sys.stderr)
        raise SystemExit(255)
if state["shares"] and not connected:
    socket.touch()
    change(opened_under=server.with_name("sshd_config").read_text())
os.chdir(os.environ["FAKE_VM"])
code = subprocess.run(sys.argv[-1], shell=True).returncode
if state["ends"] and sys.argv[-1].endswith(" rpc"):
    change(vms={})
    raise SystemExit(255)
raise SystemExit(code)
"""
FAKE_PKILL = """
import os, sys
from pathlib import Path
assert sys.argv[1:] == ["-HUP", "-o", "-x", "sshd"], sys.argv
with Path(os.environ["FAKE_COLAB_SERVER"]).with_name("reloads").open("a") as log:
    log.write("reload\\n")
"""
# Colab ends the VM of a GPU session on which rclone transfers something.
FAKE_RCLONE = """
import os
from pathlib import Path
Path(os.environ["RCLONE_WAS_RUN"]).touch()
raise SystemExit("rclone must not run")
"""


class ColabWorld:
    """The skill's command line together with everything it talks to."""

    def __init__(self, folder: Path, cli: ModuleType, drive: FakeDrive) -> None:
        self.cli, self.drive = cli, drive
        self.state_dir = folder / "state"
        self.server = folder / "server.json"
        self.ssh_server = folder / "sshd_config"
        self.ssh_reloads = folder / "reloads"
        self.vm = folder / "content"
        self.checkout = self.vm / "tennis-lab"
        self.project = folder / "project"
        self.bin = folder / "bin"
        self.account(
            version="0.8.1",
            vms={},
            created=0,
            refuse="",
            refusals=0,
            cut=False,
            ssh="ok",
            held=0,  # so many connections are refused, because Colab counts a dead one
            shares=False,  # commands keep one connection open, as OpenSSH does
            stale=False,
            ends=False,
            kernel="ok",
        )

    def account(self, **changes: Any) -> dict[str, Any]:
        """Change how Colab behaves, and return its state."""
        state = json.loads(self.server.read_text()) if self.server.exists() else {}
        state.update(changes)
        if changes:
            part = self.server.with_suffix(".part")
            part.write_text(json.dumps(state))
            part.replace(self.server)
        return state

    @property
    def vms(self) -> dict[str, str]:
        vms: dict[str, str] = self.account()["vms"]
        return vms

    def git(self, folder: Path, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(folder), *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()

    def commit(self, name: str, text: str, *, push: bool = True) -> str:
        (self.project / name).write_text(text)
        self.git(self.project, "add", "-A")
        self.git(self.project, "commit", "-qm", name)
        if push:
            self.git(self.project, "push", "-q", "github", "HEAD:main")
        return self.git(self.project, "rev-parse", "HEAD")

    def text(self, *words: str, expected: int = 0) -> str:
        """Run one command, and return its standard output."""
        if words[0] in {"start", "setup"}:
            words = (*words, "--repo", str(self.project))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = self.cli.main(["--state-dir", str(self.state_dir), *words])
        assert code == expected, output.getvalue()
        assert not any(
            word in output.getvalue() for word in ("PRIVATE", *SECRETS.values())
        )
        return output.getvalue()

    def __call__(self, *words: str, expected: int = 0) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(self.text(*words, expected=expected))
        assert payload["ok"] is (expected == 0)
        return payload

    def record(self, session: str, job: str) -> dict[str, Any]:
        """Read the final state that a job left on Drive."""
        files = self.drive.files(f"operations/colab/{session}/{job}")
        state: dict[str, Any] = json.loads(files["status.json"])
        return state


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module("colab_core"), importlib.import_module(
        "colab_remote"
    )


@pytest.fixture
def world(
    tmp_path_factory: pytest.TempPathFactory,
    modules: tuple[ModuleType, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[ColabWorld]:
    # Short, because the skill puts an SSH socket below the state folder.
    folder = tmp_path_factory.mktemp("w")
    cli = importlib.import_module("colab")
    for module in (modules[0], sys.modules["colab_session"]):
        monkeypatch.setattr(module, "VM_ROOT", str(folder / "content"))
    drive = FakeDrive()
    world = ColabWorld(folder, cli, drive)
    monkeypatch.setattr(modules[0], "SSH_SERVER", str(world.ssh_server))
    world.ssh_server.write_text("Port 2222\n")
    for path in (world.vm, world.bin, world.project):
        path.mkdir(parents=True)
    programs = {
        "colab": FAKE_COLAB,
        "ssh": FAKE_SSH,
        "pkill": FAKE_PKILL,
        "rclone": FAKE_RCLONE,
        "nvidia-smi": "print('NVIDIA L4, 23034 MiB')",
        "uv": "raise SystemExit('not used')",
    }
    for name, source in programs.items():
        program = world.bin / name
        program.write_text(f"#!{sys.executable} -IS\n{source}")
        program.chmod(0o755)
    rclone_was_run = folder / "rclone-was-run"
    # The project's origin is GitHub, which this Git configuration keeps local.
    github = folder / "github.git"
    settings = folder / "gitconfig"
    settings.write_text(
        "[user]\nname = Test\nemail = test@example.invalid\n"
        "[init]\ndefaultBranch = main\n[advice]\ndetachedHead = false\n"
        "[uploadpack]\nallowFilter = true\nallowAnySHA1InWant = true\n"
        f'[url "{github}"]\ninsteadOf = https://github.com/test/project.git\n'
    )
    for name, value in {
        "PATH": f"{world.bin}{os.pathsep}{os.environ['PATH']}",
        "FAKE_COLAB_SERVER": str(world.server),
        "FAKE_VM": str(world.vm),
        "RCLONE_WAS_RUN": str(rclone_was_run),
        "GIT_CONFIG_GLOBAL": str(settings),
        "GIT_CONFIG_NOSYSTEM": "1",
        "TENNIS_LAB_COLAB_BIN": str(world.bin / "colab"),
        "TENNIS_LAB_DRIVE_REMOTE": "gdrive:tennis_lab",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        time, "sleep", lambda seconds, real=time.sleep: real(min(seconds, 0.1))
    )
    subprocess.run(["git", "init", "-q", "--bare", str(github)], check=True, timeout=30)
    world.git(world.project, "init", "-q")
    world.git(
        world.project, "remote", "add", "origin", "git@github.com:test/project.git"
    )
    world.git(world.project, "remote", "add", "github", str(github))
    (world.project / ".gitignore").write_text("outputs/\n__pycache__/\n")
    world.commit("model.py", "first")
    handlers = {
        number: signal.getsignal(number)
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    }
    try:
        with drive.serve() as origin:
            login = drive.login(folder, origin)
            login.write_text(login.read_text() + "[other]\ntype = s3\n")
            monkeypatch.setenv("RCLONE_CONFIG", str(login))
            yield world
        assert not rclone_was_run.exists()
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)
        for state in world.state_dir.glob("*/state.json"):
            for job in json.loads(state.read_text()).get("jobs", {}).values():
                with contextlib.suppress(ProcessLookupError, ChildProcessError):
                    os.killpg(job["transport_pid"], signal.SIGKILL)
                    os.waitpid(job["transport_pid"], 0)
