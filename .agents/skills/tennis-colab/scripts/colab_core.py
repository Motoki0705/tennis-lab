"""Shared helpers, and the local side of one owned Colab session.

Nothing here allocates a runtime. The official SSH proxy creates a missing session
on its own, so every new connection first proves that this session still exists.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# Version 1.0 will move to Colab's public API, and need a new sign-in and a Google
# Cloud quota project: github.com/googlecolab/google-colab-cli/issues/289
CLI_VERSION = "0.8.1"
COLAB_BIN = (
    Path.home() / ".local/share/tennis-lab/colab-tools" / CLI_VERSION / "bin/colab"
)
STATE_ROOT = Path.home() / ".local/state/tennis-lab/colab"
VM_ROOT = "/content"  # Where Colab keeps the user's files on the VM.
SSH_SERVER = "/etc/ssh/sshd_config"
# End a connection whose other side has been silent for 30 to 40 s.
SSH_SILENCE = "ClientAliveInterval 10\nClientAliveCountMax 3\n"
# After that, Colab still counts the connection for about 30 s.
HELD_SECONDS = 90
KEYRING_PACKAGE = "keyrings.alt==5.0.2"
CLI_ENVIRONMENT = {
    # Without an OS keyring, as on WSL, the official CLI forgets every sign-in. Its
    # login therefore goes to a private file, whichever keyrings the machine offers.
    "PYTHON_KEYRING_BACKEND": "keyrings.alt.file.PlaintextKeyring",
    # A new VM takes up to 40 s to accept its first kernel connection. The CLI gives
    # up after 10 s, and does not even end then.
    "REQUEST_TIMEOUT": "90",
    # Repeat a refused allocation once: only then does the CLI look whether Colab had
    # allocated the VM after all. Our own loop does the waiting.
    "COLAB_CLI_ASSIGN_RETRIES": "1",
}
# The kernel prints nothing until a job ends, so this bounds the whole job. It is
# also the longest a Colab runtime lives.
KERNEL_TIMEOUT_SECONDS = 86400
NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}\Z")
SMALL_FILE_LIMIT = 16 * 1024 * 1024
ENDED = frozenset({"stopped", "lost"})
_HOST = "root@colab-runtime"


class ColabError(RuntimeError):
    """A failed operation; ``next_step`` tells the user how to continue."""

    exit_code = 1

    def __init__(self, message: str, next_step: str = "") -> None:
        super().__init__(message)
        self.next_step = next_step


class TryLater(ColabError):
    """Nothing is wrong with the command; the same one can succeed later."""

    exit_code = 4


class Unreachable(ColabError):
    """No answer from the VM; the requested command may or may not have run."""


class SessionLost(ColabError):
    """Colab no longer runs the VM of this session."""


def now() -> str:
    return datetime.now(UTC).isoformat()


def note(message: str) -> None:
    """Tell the user what a slow command is doing; results go to stdout."""
    print(f"# {message}", file=sys.stderr, flush=True)


def validate_name(value: str) -> str:
    if not NAME.fullmatch(value):
        raise ColabError(
            "Use a 1–48 character lower-case session/job name: letters, digits, _ or -"
        )
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".state-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ColabError(f"Expected a JSON object: {path}")
    return value


def github_url(value: str) -> str:
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "github.com"
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.port
    ):
        raise ColabError("Repository URL must be a credential-free GitHub HTTPS URL")
    if not re.fullmatch(r"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", parsed.path):
        raise ColabError("Invalid GitHub repository path")
    if any(part in {".", ".."} for part in parsed.path.split("/")):
        raise ColabError("Invalid GitHub repository components")
    return value


def readable(output: bytes, limit: int = 4000) -> str:
    """Decode the end of a program's output without the access tokens in it."""
    return re.sub(
        r"(?i)([\w-]*token|authorization|client_secret)(['\"]?\s*[=:]\s*['\"]?)"
        r"(?:bearer\s+)?[^\s'\"&,}]+",
        r"\1\2REDACTED",
        output.decode(errors="replace").strip(),
    )[-limit:]


def checked(
    argv: Sequence[str],
    *,
    timeout: int = 180,
    data: bytes | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    try:
        result = subprocess.run(
            argv,
            input=data,
            capture_output=True,
            check=False,
            timeout=timeout,
            env={**os.environ, **env} if env else None,
        )
    except subprocess.TimeoutExpired as error:
        raise ColabError(
            f"{Path(argv[0]).name} gave no result in {timeout}s"
        ) from error
    if result.returncode:
        raise ColabError(
            f"{Path(argv[0]).name} failed ({result.returncode}): "
            f"{readable(result.stderr or result.stdout)}"
        )
    return result


def official_cli(
    binary: Path, *arguments: str, registry: Path | None = None, timeout: int = 180
) -> str:
    """Run the official CLI; it is the only writer of its session registry."""
    if not binary.is_file():
        raise ColabError(
            f"The Colab CLI is not installed: {binary}", "Run: colab.py install"
        )
    config = [] if registry is None else ["--config", str(registry)]
    argv = [str(binary), "--auth", "oauth2", *config, *arguments]
    try:
        result = checked(argv, timeout=timeout, data=b"", env=CLI_ENVIRONMENT)
    except ColabError as error:
        if "To authorize colab-cli" in str(error):
            raise ColabError(
                "Colab needs a sign-in in the browser",
                "Ask the user to run this in a terminal: colab.py login",
            ) from None
        raise
    return result.stdout.decode()


def running_vms(listing: str) -> dict[str, str]:
    """Map the endpoint of every VM on the account to its hardware."""
    found = dict(re.findall(r"^\[.*?\] (\S+) \| Hardware: (\S+)", listing, re.M))
    if not found and "No active sessions found on server" not in listing:
        raise ColabError(f"Unexpected session list from the Colab CLI: {listing[:200]}")
    return found


class Session:
    """Local state of one named session, and the only way to reach its VM."""

    def __init__(
        self, name: str, *, state_root: Path = STATE_ROOT, colab_bin: Path = COLAB_BIN
    ) -> None:
        self.name = validate_name(name)
        self.state_root = state_root.expanduser().resolve()
        self.directory = self.state_root / name
        self.state_file = self.directory / "state.json"
        self.registry = self.directory / "cli-sessions.json"
        self.identity = self.directory / "identity"
        self.colab_bin = colab_bin.expanduser().resolve()
        self.proxy_log = self.directory / "ssh-proxy.log"
        self.remote_root = f"{VM_ROOT}/.tennis-colab/{name}"
        self.remote_helper = self.remote_root + "/remote.py"
        self.socket = self.state_root / (
            "ssh-" + hashlib.sha256(name.encode()).hexdigest()[:12]
        )
        # OpenSSH appends 17 characters while it creates the socket (limit: 107).
        if len(str(self.socket).encode()) > 90:
            raise ColabError("State root is too long for an SSH control socket")

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """Allow one command at a time to change this session."""
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.chmod(0o700)
        with (self.directory / "lock").open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                note(f"waiting for another command on session {self.name}")
                fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def state(self) -> dict[str, Any]:
        if not self.state_file.exists():
            known = sorted(
                path.parent.name
                for path in self.state_root.glob("*/state.json")
                if read_json(path).get("phase") not in ENDED
            )
            raise ColabError(
                f"Unknown session: {self.name}. "
                f"Current sessions: {', '.join(known) or 'none'}"
            )
        state = read_json(self.state_file)
        if state.get("schema_version") != 1 or state.get("session") != self.name:
            raise ColabError("Unrecognized session metadata")
        return state

    def save(self, **fields: Any) -> dict[str, Any]:
        state = (
            self.state()
            if self.state_file.exists()
            else {"schema_version": 1, "session": self.name}
        )
        state.update(fields, updated_at=now())
        atomic_json(self.state_file, state)
        return state

    def cli(self, *arguments: str, timeout: int = 180) -> str:
        output = official_cli(
            self.colab_bin, *arguments, registry=self.registry, timeout=timeout
        )
        if self.registry.exists():
            self.registry.chmod(0o600)
        return output

    def endpoint(self) -> str | None:
        """Read which VM is registered here; its access tokens stay in this process."""
        names = read_json(self.registry) if self.registry.is_file() else {}
        entry = names.get(self.name)
        return entry.get("endpoint") if isinstance(entry, dict) else None

    def require_registered(self) -> str:
        """The official commands create absent names; never call them then."""
        phase = self.state()["phase"]
        if phase in ENDED:
            raise SessionLost(
                f"Session {self.name} has ended",
                f"Its records and logs are on Drive in operations/colab/{self.name}. "
                "For new work, start a session with a new name",
            )
        if phase == "not_allocated":
            raise ColabError(
                f"Session {self.name} has no VM yet", f"Run: colab.py start {self.name}"
            )
        endpoint = self.endpoint()
        if not endpoint:
            raise ColabError(
                f"No VM is registered for {self.name}; refusing an implicit allocation"
            )
        return endpoint

    def alive(self) -> bool:
        """Ask Colab for this VM and renew its access; False when it is gone."""
        endpoint = self.require_registered()
        try:
            listing = self.cli("sessions", timeout=90)
        except ColabError as error:
            if error.next_step:
                raise
            raise Unreachable(f"Colab did not answer: {error}") from error
        if endpoint in running_vms(listing):
            return True
        self.save(phase="lost", lost_at=now())
        return False

    def ssh_argv(self, remote_argv: Sequence[str]) -> list[str]:
        self.require_registered()
        proxy = shlex.join(
            [
                *(str(self.colab_bin), "--auth", "oauth2"),
                *("--config", str(self.registry), "ssh", "--proxy-mode"),
                *("-s", self.name, "--identity", str(self.identity)),
            ]
        )
        # OpenSSH hides the errors of a proxy behind a shared connection.
        proxy += f" 2>{shlex.quote(str(self.proxy_log))}"
        options = {
            "BatchMode": "yes",
            "IdentitiesOnly": "yes",
            "StrictHostKeyChecking": "accept-new",
            "UserKnownHostsFile": self.directory / "known_hosts",
            "HostKeyAlias": f"tennis-colab-{self.name}",
            "ConnectTimeout": 45,
            "ServerAliveInterval": 30,
            "ServerAliveCountMax": 3,
            # Colab limits the number of SSH sessions, so all commands share one.
            "ControlMaster": "auto",
            "ControlPersist": 300,
            "ControlPath": self.socket,
            "ProxyCommand": proxy,
        }
        return [
            *("ssh", "-F", "/dev/null", "-T", "-i", str(self.identity)),
            *(part for key in options for part in ("-o", f"{key}={options[key]}")),
            _HOST,
            shlex.join(remote_argv),
        ]

    def _control(self, command: str) -> bool:
        """Talk to the shared connection; False when nothing answers there."""
        if not self.socket.exists():
            return False
        argv = ["ssh", "-F", "/dev/null", "-S", str(self.socket), "-O", command, _HOST]
        try:
            result = subprocess.run(argv, capture_output=True, check=False, timeout=15)
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0

    def close_transport(self) -> None:
        self._control("exit")
        self.socket.unlink(missing_ok=True)

    def _ssh(
        self, remote_argv: Sequence[str], data: bytes, timeout: int
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            result = subprocess.run(
                self.ssh_argv(remote_argv),
                input=data,
                capture_output=True,
                check=False,
                timeout=timeout,
                env={**os.environ, **CLI_ENVIRONMENT},
            )
        except subprocess.TimeoutExpired as error:
            self.close_transport()
            raise Unreachable(f"No answer from the VM in {timeout}s") from error
        if result.returncode == 255:
            self.close_transport()
            reason = self.proxy_log.read_bytes() if self.proxy_log.is_file() else b""
            raise Unreachable(
                f"SSH connection failed: {readable(reason) or readable(result.stderr)}"
            )
        return result

    def connect(self) -> None:
        """Make sure that the shared connection works; never allocates a VM."""
        if self._control("check"):
            # The process may outlive its connection, for example after a sleep.
            with contextlib.suppress(Unreachable):
                self._ssh(["true"], b"", 20)
                return
        self.close_transport()
        self.require_vm()
        deadline, waiting = time.monotonic() + HELD_SECONDS, False
        while True:
            try:
                self._ssh(["true"], b"", 90)
                return
            except Unreachable as error:
                if "HTTP 429" not in str(error):
                    raise
                if time.monotonic() > deadline:
                    raise Unreachable(
                        "Colab allows one SSH connection to a VM, and another is open: "
                        "`colab ssh` in a terminal, or colab.py on another computer "
                        "until 5 minutes after its last command",
                        "Close it and try again. To give up the VM: "
                        f"colab.py stop {self.name} --discard",
                    ) from error
            if not waiting:
                note("Colab still counts the last connection; waiting up to a minute")
            waiting = True
            time.sleep(5)

    def shed_dead_connections(self) -> None:
        """Let the VM end a connection whose other side has vanished.

        By default it never does, and Colab allows no other connection meanwhile. The
        official way out, `colab ssh --force`, has to wait for the running job.
        """
        code = (
            "import pathlib, subprocess\n"
            f"path, wanted = pathlib.Path({SSH_SERVER!r}), {SSH_SILENCE!r}\n"
            "settings = path.read_text()\n"
            "if not settings.startswith(wanted):\n"
            "    path.write_text(wanted + settings)\n"
            "    subprocess.run(['pkill', '-HUP', '-o', '-x', 'sshd'], check=True)\n"
            "    print('changed')\n"
        )
        result = self.ssh(["python3", "-c", code])
        if result.returncode:
            raise ColabError(
                f"Could not set up the VM's SSH server: {readable(result.stderr)}"
            )
        if result.stdout:
            self.close_transport()  # It was opened under the old settings.

    def require_vm(self) -> None:
        """Name the real reason when Colab has ended the VM."""
        if not self.alive():
            raise SessionLost(
                f"Colab has ended the VM of session {self.name}",
                f"Saved results are on Drive in operations/colab/{self.name}. Continue "
                "from a saved checkpoint in a session with a new name. If Colab soon "
                "ends that VM as well, tell the user before allocating another",
            )

    def ssh(
        self, remote_argv: Sequence[str], *, data: bytes = b"", timeout: int = 180
    ) -> subprocess.CompletedProcess[bytes]:
        """Run one command on the VM over the shared connection."""
        self.connect()
        try:
            return self._ssh(remote_argv, data, timeout)
        except Unreachable:
            self.require_vm()
            raise

    def rpc(self, action: str, *, timeout: int = 180, **fields: Any) -> dict[str, Any]:
        """Send one request to the managed helper on the VM."""
        result = self.ssh(
            ["python3", self.remote_helper, "rpc"],
            data=json.dumps({"action": action, **fields}).encode(),
            timeout=timeout,
        )
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise ColabError(
                f"The VM has no working helper: {readable(result.stderr)}",
                f"Run: colab.py setup {self.name}",
            ) from error
        if not isinstance(response, dict) or response.pop("ok", None) is not True:
            message = response.get("error") if isinstance(response, dict) else None
            raise ColabError(str(message or response))
        return response

    def kernel_argv(self, source: Path) -> list[str]:
        """Execute real work in the existing Notebook kernel, without allocation."""
        self.require_registered()
        return [
            *(str(self.colab_bin), "--auth", "oauth2", "--config", str(self.registry)),
            *("exec", "--session", self.name, "--timeout", str(KERNEL_TIMEOUT_SECONDS)),
            *("--file", str(source)),
        ]

    def send(self, content: bytes, remote: str, *, mode: int = 0o600) -> dict[str, Any]:
        """Write one small private file on the VM and verify it there."""
        if len(content) > SMALL_FILE_LIMIT:
            raise ColabError("Use the Drive skill for files larger than 16 MiB")
        # stdin carries file bytes, so credentials never enter command history.
        code = (
            "import sys, pathlib, hashlib, json, os; "
            f"p=pathlib.Path({remote!r}); p.parent.mkdir(parents=True,exist_ok=True); "
            "data=sys.stdin.buffer.read(); tmp=p.with_name(p.name+'.uploading'); "
            f"tmp.touch(0o600); tmp.write_bytes(data); tmp.chmod({mode}); os.replace(tmp,p); "
            "print(json.dumps({'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}))"
        )
        result = self.ssh(["python3", "-c", code], data=content)
        if result.returncode:
            raise ColabError(f"Could not write {remote}: {readable(result.stderr)}")
        written: dict[str, Any] = json.loads(result.stdout)
        if written.get("sha256") != hashlib.sha256(content).hexdigest():
            raise ColabError("Uploaded file checksum differs")
        return {"path": remote, **written}

    def download(self, remote: str, local: Path) -> dict[str, Any]:
        if local.exists():
            raise ColabError(f"Download destination exists: {local}")
        response = self.rpc("read_file", path=remote, max_bytes=SMALL_FILE_LIMIT)
        content = base64.b64decode(response["data"], validate=True)
        if hashlib.sha256(content).hexdigest() != response["sha256"]:
            raise ColabError("Downloaded file checksum differs")
        local.parent.mkdir(parents=True, exist_ok=True)
        with local.open("xb") as stream:
            stream.write(content)
        return {"path": str(local), "bytes": len(content), "sha256": response["sha256"]}
