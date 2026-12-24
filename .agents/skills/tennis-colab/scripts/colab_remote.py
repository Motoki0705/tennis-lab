"""Remote worker and JSON RPC deployed into one owned Colab session.

``colab.py setup`` sends this file to the VM as ``remote.py``, next to
``colab_core.py``. Only the standard library is available to it there.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from colab_core import (
    ColabError,
    atomic_json,
    checked,
    github_url,
    now,
    read_json,
    validate_name,
)

ROOT = Path(__file__).resolve().parent
TOOLS = Path("/usr/local/bin")
TERMINAL = {"completed", "failed", "cancelled", "abandoned", "save_failed"}
# One save copies everything new since the last one, so allow for large outputs.
SAVE_TIMEOUT_SECONDS = 3600
STOP_SECONDS = 30  # A command may finish writing before it is killed.
RECORD_LIMIT = 16 * 1024 * 1024  # Changed code travels in one JSON answer.
_TERMINAL_CODES = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class JobBusy(ColabError):
    """A worker or a persistence operation still owns the job."""


@contextmanager
def job_lock(directory: Path) -> Iterator[None]:
    with (directory / "worker.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise JobBusy("The worker or save operation is still active") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def owner_alive(state: dict[str, Any]) -> bool:
    prefix = "save" if state.get("save_pid") else "worker"
    pid, token = state.get(f"{prefix}_pid"), state.get(f"{prefix}_token")
    return bool(pid and token and process_token(pid) == token)


def config() -> dict[str, Any]:
    return read_json(ROOT / "session.json")


def relative(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or any(part in {".", ".."} for part in value.split("/"))
        or ":" in value
        or "\\" in value
    ):
        raise ColabError("Expected a normalized, non-empty relative path")
    return path.as_posix()


def job_dir(job_id: str) -> Path:
    return ROOT / "jobs" / validate_name(job_id)


def epoch(timestamp: str) -> float:
    return datetime.fromisoformat(timestamp).timestamp()


def process_token(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if fields[0] == "Z" else fields[19]


def group_alive(pgid: int) -> bool:
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if fields[0] != "Z" and int(fields[2]) == pgid:
            return True
    return False


def stop_command(process: subprocess.Popen[bytes]) -> None:
    """End a command with everything it has started, so that nothing writes any more."""
    for sig, seconds in ((signal.SIGTERM, STOP_SECONDS), (signal.SIGKILL, 10)):
        if group_alive(process.pid):
            os.killpg(process.pid, sig)
        deadline = time.monotonic() + seconds
        while group_alive(process.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
    process.wait()


def in_checkout(path: str) -> Path:
    """Read a path on the VM; a relative one starts at the repository checkout."""
    return (Path(config()["repo_root"]) / path).resolve()


def safe_file(path: str) -> Path:
    resolved = in_checkout(path)
    if resolved == ROOT / "secrets" or ROOT / "secrets" in resolved.parents:
        raise ColabError("Managed credentials cannot be downloaded or published")
    if not resolved.is_file():
        raise ColabError(f"Not a regular file: {path}")
    return resolved


def tail(path: Path, lines: int, *, max_bytes: int = 256 * 1024) -> list[str]:
    """Return the last lines as a terminal shows them: a progress bar only once."""
    if not lines or not path.exists():
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - max_bytes))
        text = _TERMINAL_CODES.sub("", stream.read(max_bytes).decode(errors="replace"))
    shown = [line.rstrip("\r").rsplit("\r", 1)[-1] for line in text.split("\n")]
    return (shown[:-1] if shown[-1] == "" else shown)[-lines:]


def _persist_path(cfg: dict[str, Any], path: str) -> Path:
    fragment = relative(path)
    if any(
        part in {".git", ".venv", ".secrets"} for part in PurePosixPath(fragment).parts
    ):
        raise ColabError("Repository internals and credentials are not artifacts")
    repo = Path(cfg["repo_root"]).resolve()
    result = (repo / fragment).resolve()
    if repo not in result.parents:
        raise ColabError("Artifact path escapes the remote repository")
    return result


def _create_checkout(cfg: dict[str, Any], repo: Path) -> None:
    """Publish only a complete checkout, so that a failed setup can be repeated."""
    with tempfile.TemporaryDirectory(
        prefix=".tennis-colab-checkout-", dir=repo.parent
    ) as temporary:
        staging = Path(temporary) / "repo"
        git = ["git", "-C", str(staging)]
        checked(
            [
                *("git", "clone", "--filter=blob:none", "--no-checkout"),
                *(cfg["repo_url"], str(staging)),
            ],
            timeout=600,
        )
        checked([*git, "fetch", "origin", cfg["commit"]], timeout=600)
        checked([*git, "checkout", "--detach", cfg["commit"]], timeout=600)
        if repo.exists() or repo.is_symlink():
            raise ColabError("The checkout appeared during setup; inspect it first")
        staging.rename(repo)


def _move_checkout(cfg: dict[str, Any], repo: Path) -> None:
    """Move an existing checkout to another pushed commit; never discard edits."""
    git, name, commit = ["git", "-C", str(repo)], cfg["session"], cfg["commit"]
    if checked([*git, "status", "--porcelain", "--untracked-files=no"]).stdout:
        raise ColabError(
            "Files in the VM checkout are edited. Recover them with: colab.py diff "
            f"{name} NEW_FOLDER; then discard them with: colab.py exec {name} -- "
            "git reset --hard"
        )
    checked([*git, "fetch", "origin", commit], timeout=600)
    checked([*git, "checkout", "--detach", commit], timeout=600)


def _install_rclone(pin: dict[str, str]) -> None:
    """Install the release that CI uses; the one in apt is too old for drive.py."""
    wanted = f"rclone {pin['version']}"
    if shutil.which("rclone") is not None:
        installed = checked(["rclone", "version"]).stdout.decode()
        if installed.splitlines()[0] == wanted:
            return
    with tempfile.TemporaryDirectory(dir=TOOLS) as temporary:
        archive, binary = Path(temporary) / "rclone.zip", Path(temporary) / "rclone"
        checked(
            ["curl", "-fsSL", "--retry", "3", "-o", str(archive), pin["url"]],
            timeout=300,
        )
        if hashlib.sha256(archive.read_bytes()).hexdigest() != pin["sha256"]:
            raise ColabError("The downloaded rclone differs from its pinned SHA-256")
        with zipfile.ZipFile(archive) as bundle:
            binary.write_bytes(bundle.read(pin["member"]))
        binary.chmod(0o755)
        binary.replace(TOOLS / "rclone")


def bootstrap(request: dict[str, Any]) -> dict[str, Any]:
    """Prepare the VM. An existing checkout stays as it is unless asked to move."""
    cfg = config()
    repo = Path(cfg["repo_root"])
    github_url(cfg["repo_url"])
    if not re.fullmatch(r"[0-9a-f]{40}", cfg["commit"]):
        raise ColabError("An exact Git commit is required")
    gpu = (
        checked(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            timeout=60,
        )
        .stdout.decode()
        .strip()
    )
    if cfg["gpu"].casefold() not in gpu.casefold():
        raise ColabError(
            f"Requested {cfg['gpu']}, observed {gpu}; no accelerator fallback"
        )
    if not repo.exists():
        _create_checkout(cfg, repo)
    elif request.get("move_checkout"):
        blocked = obstacles(cfg["session"], jobs())
        if blocked:
            raise ColabError(f"A job may still use the checkout. {blocked}")
        _move_checkout(cfg, repo)
    git = ["git", "-C", str(repo)]
    commit = checked([*git, "rev-parse", "HEAD"]).stdout.decode().strip()
    edited = checked([*git, "status", "--porcelain"]).stdout.decode().splitlines()
    _install_rclone(cfg["rclone"])
    if shutil.which("uv") is None:
        checked([sys.executable, "-m", "pip", "install", "uv==0.11.3"], timeout=600)
    secret = Path(cfg["rclone_config"])
    if not secret.is_file() or secret.stat().st_mode & 0o077:
        raise ColabError("Remote rclone credentials must be a private regular file")
    about = ["about", cfg["drive_remote"] + ":", "--json"]
    quota = checked(["rclone", "--config", str(secret), *about], timeout=180).stdout
    return {
        "gpu": gpu,
        "commit": commit,
        "edited_files": len(edited),
        "python": sys.version.split()[0],
        "disk_free_bytes": shutil.disk_usage(repo).free,
        "drive_free_bytes": json.loads(quota).get("free"),
    }


def jobs() -> list[dict[str, Any]]:
    """Read every job, oldest first. A vanished worker leaves an unknown result."""
    result = []
    for state_path in (ROOT / "jobs").glob("*/status.json"):
        state = read_json(state_path)
        if state["status"] in {
            "starting",
            "running",
            "finalizing",
        } and not owner_alive(state):
            state = {
                **state,
                "status": "unknown",
                "reason": "worker exited without a durable completion receipt",
            }
        result.append(state)
    return sorted(result, key=lambda state: state["created_at"])


def find_job(job_id: str | None) -> dict[str, Any]:
    """Return the named job, or the latest one."""
    known = jobs()
    chosen = [item for item in known if job_id in {None, item["job_id"]}]
    if not chosen:
        names = ", ".join(item["job_id"] for item in known[-10:])
        raise ColabError(f"Unknown job: {job_id}. Jobs here: {names or 'none'}")
    return chosen[-1]


def obstacles(session: str, items: Iterable[dict[str, Any]]) -> str:
    """Say what unfinished or unsaved jobs need before anything else may happen."""
    found = []
    for item in items:
        name, status = item["job_id"], item["status"]
        if status == "unknown":
            found.append(f"{name} lost its worker: colab.py recover {session} {name}")
        elif status not in TERMINAL:
            found.append(
                f"{name} is {status}: wait for it, or colab.py cancel {session} {name}"
            )
        elif not item.get("drive_saved_at"):
            found.append(f"{name} is not on Drive: colab.py save {session} {name}")
    return "; ".join(found)


def describe(state: dict[str, Any], *, output_lines: int) -> dict[str, Any]:
    """Summarize one job for people; the raw records are in its Drive folder."""
    directory = job_dir(state["job_id"])
    request = read_json(directory / "request.json")
    begun = state.get("started_at") or state["created_at"]
    ended = state.get("ended_at") or state.get("finished_at")
    seconds = (
        datetime.fromisoformat(ended or now()) - datetime.fromisoformat(begun)
    ).total_seconds()
    command = shlex.join(request["argv"])
    output = tail(directory / "stdout.log", output_lines)
    names = ("job_id", "status", "returncode", "created_at", "last_saved_at")
    more = ("drive_saved_at", "reason", "failure_stage", "error")
    return {
        **{name: state[name] for name in names if name in state},
        "elapsed": str(timedelta(seconds=int(seconds))),
        **{name: state[name] for name in more if name in state},
        "command": command if len(command) <= 200 else command[:200] + "…",
        "drive_record": f"operations/colab/{config()['session']}/{state['job_id']}",
        **({"last_output": [line[:300] for line in output]} if output else {}),
    }


def prepare(request: dict[str, Any]) -> dict[str, Any]:
    cfg = config()
    blocked = obstacles(cfg["session"], jobs())
    if blocked:
        raise ColabError(f"An earlier job comes first. {blocked}")
    directory = job_dir(request["job_id"])
    if directory.exists():
        raise ColabError("Job ID already exists; never resubmit it blindly")
    argv = request["argv"]
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(item, str) for item in argv)
    ):
        raise ColabError("Command must be a non-empty argument array")
    cwd = in_checkout(request.get("cwd") or ".")
    if not cwd.is_dir():
        raise ColabError(f"Working directory is absent: {cwd}")
    persist = request.get("persist", [])
    runner_outputs = request.get("runner_outputs", [])
    if not isinstance(persist, list) or not isinstance(runner_outputs, list):
        raise ColabError("Output declarations must be arrays of relative directories")
    outputs = [*persist, *runner_outputs]
    if not all(isinstance(item, str) for item in outputs):
        raise ColabError("Output directories must be strings")
    for index, item in enumerate(outputs):
        _persist_path(cfg, item)
        for other in outputs[:index]:
            if (
                item == other
                or PurePosixPath(item) in PurePosixPath(other).parents
                or PurePosixPath(other) in PurePosixPath(item).parents
            ):
                raise ColabError(
                    "Output directories overlap; choose exactly one persistence owner"
                )
    source_changes = diff({"include_untracked": True})
    directory.mkdir(parents=True)
    created = now()
    payload = {
        "schema_version": 1,
        "job_id": request["job_id"],
        "argv": argv,
        "cwd": str(cwd),
        "persist": persist,
        "runner_outputs": runner_outputs,
        "execution_backend": "notebook_kernel",
        "created_at": created,
        "source_commit": checked(["git", "-C", cfg["repo_root"], "rev-parse", "HEAD"])
        .stdout.decode()
        .strip(),
        "helpers": cfg.get("helpers", {}),
    }
    atomic_json(directory / "request.json", payload)
    atomic_json(directory / "source_changes.json", source_changes)
    state = {
        "schema_version": 1,
        "job_id": request["job_id"],
        "status": "pending",
        "created_at": created,
        "updated_at": created,
        "returncode": None,
    }
    atomic_json(directory / "status.json", state)
    return state


def _store(cfg: dict[str, Any], local: Path, remote_fragment: str) -> Any:
    # Reuse the same persistence contract as training; no model-library imports.
    sys.path.insert(0, cfg["repo_root"])
    from src.utils.artifact_store import RcloneArtifactStore

    return RcloneArtifactStore(
        local,
        remote=cfg["drive_remote"],
        remote_root=cfg["drive_root"] + "/" + remote_fragment,
        config_path=Path(cfg["rclone_config"]),
        timeout_seconds=SAVE_TIMEOUT_SECONDS,
    )


def snapshot_log(source: Path, destination: Path) -> None:
    temporary = destination.with_suffix(".partial")
    with temporary.open("wb") as output:
        if source.exists():
            with source.open("rb") as stream:
                remaining = source.stat().st_size
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    output.write(chunk)
                    remaining -= len(chunk)
    os.replace(temporary, destination)


def sync_job(
    cfg: dict[str, Any],
    directory: Path,
    *,
    final: bool = False,
    completion: str | None = None,
) -> dict[str, Any]:
    request = read_json(directory / "request.json")
    # The runner owns live checkpoint writes. Salvage its files only after exit.
    fragments = list(request["persist"])
    if completion is not None:
        fragments.extend(request.get("runner_outputs", []))
    for fragment in fragments:
        path = _persist_path(cfg, fragment)
        if not path.exists():
            if final:
                raise ColabError(
                    f"Declared artifact directory was not produced: {fragment}"
                )
            continue
        if not path.is_dir():
            raise ColabError("Declare an artifact directory, not a single file")
        if any(item.is_symlink() for item in path.rglob("*")):
            raise ColabError(f"Artifact directory contains a symbolic link: {fragment}")
        _store(cfg, path, fragment).sync_tree()
    published = directory / "published"
    published.mkdir(exist_ok=True)
    shutil.copyfile(directory / "request.json", published / "request.json")
    shutil.copyfile(
        directory / "source_changes.json", published / "source_changes.json"
    )
    snapshot_log(directory / "stdout.log", published / "stdout.log")
    store = _store(
        cfg, published, f"operations/colab/{cfg['session']}/{directory.name}"
    )
    store.sync_tree()
    # Status is published last, only after the preceding artifacts succeeded.
    published_state = read_json(directory / "status.json")
    if completion is not None:
        published_state.update(
            status=completion, drive_saved_at=now(), finished_at=now()
        )
    atomic_json(published / "status.json", published_state)
    store.publish_file(published / "status.json")
    return published_state


def run_job(job_id: str) -> int:
    with job_lock(job_dir(job_id)):
        return _run_job(job_id)


def launch_command(request_path: Path) -> int:
    """Do not execute user code until the parent has durably recorded our identity."""
    if sys.stdin.buffer.read(1) != b"1":
        return 125
    with open(os.devnull, "rb") as stream:
        os.dup2(stream.fileno(), 0)
    argv = read_json(request_path)["argv"]
    try:
        os.execvpe(argv[0], argv, os.environ)
    except OSError as error:
        print(f"Cannot start {argv[0]}: {error.strerror}", file=sys.stderr)
        return 127  # What a shell returns for a command that it cannot find.


def _run_job(job_id: str) -> int:
    cfg = config()
    directory = job_dir(job_id)
    request = read_json(directory / "request.json")
    state = read_json(directory / "status.json")
    if state["status"] != "pending":
        raise ColabError("Only a pending job can be started")
    state.update(
        status="starting",
        worker_pid=os.getpid(),
        worker_token=process_token(os.getpid()),
        updated_at=now(),
    )
    atomic_json(directory / "status.json", state)
    stop = threading.Event()
    cancelled = threading.Event()
    sync_errors: list[str] = []
    sync_lock = threading.Lock()

    def interrupted(signum: int, frame: Any) -> None:
        cancelled.set()

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)

    def persist_periodically() -> None:
        while not stop.wait(cfg.get("sync_interval_seconds", 60)):
            try:
                with sync_lock:
                    sync_job(cfg, directory)
                state["last_saved_at"] = now()
            except Exception as error:
                sync_errors.append(str(error))
                cancelled.set()
                return

    process: subprocess.Popen[bytes] | None = None
    publisher: threading.Thread | None = None
    phase = "initial_save"
    try:
        sync_job(cfg, directory)  # Confirm Drive writes before starting the command.
        if cancelled.is_set() or (directory / "cancel").exists():
            state.update(
                status="finalizing",
                returncode=130,
                completion_target="cancelled",
                updated_at=now(),
            )
            atomic_json(directory / "status.json", state)
            saved = sync_job(cfg, directory, completion="cancelled")
            atomic_json(directory / "status.json", saved)
            return 130
        phase = "execute"
        with (directory / "stdout.log").open("ab", buffering=0) as output:
            environment = {
                **os.environ,
                "RCLONE_CONFIG": cfg["rclone_config"],
                "PYTHONUNBUFFERED": "1",
            }
            # The kernel asks for plots inside the notebook, with a package that the
            # locked environment lacks. A job draws into files, like anywhere else.
            environment.pop("MPLBACKEND", None)
            if request.get("runner_outputs"):
                environment["TENNIS_COLAB_ARTIFACT_ROOTS"] = json.dumps(
                    [
                        f"{cfg['drive_remote']}:{cfg['drive_root']}/{fragment}"
                        for fragment in request["runner_outputs"]
                    ]
                )
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "launch",
                    str(directory / "request.json"),
                ],
                cwd=request["cwd"],
                env=environment,
                stdin=subprocess.PIPE,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            state.update(
                status="running",
                pid=process.pid,
                process_token=process_token(process.pid),
                started_at=now(),
                last_saved_at=now(),
            )
            atomic_json(directory / "status.json", state)
            assert process.stdin is not None
            process.stdin.write(b"1")
            process.stdin.close()
            publisher = threading.Thread(target=persist_periodically, daemon=True)
            publisher.start()
            while process.poll() is None:
                if cancelled.is_set() or (directory / "cancel").exists():
                    cancelled.set()
                    stop_command(process)
                    break
                state["updated_at"] = now()
                atomic_json(directory / "status.json", state)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=2)
            returncode = process.wait()
        state.update(returncode=returncode, ended_at=now())
        stop.set()
        phase = "periodic_save"
        if publisher:
            publisher.join()
        if sync_errors:
            phase = "periodic_save"
            raise ColabError(sync_errors[0])
        phase = "final_save"
        with sync_lock:
            completion = (
                "cancelled"
                if cancelled.is_set()
                else "completed"
                if returncode == 0
                else "failed"
            )
            state.update(
                status="finalizing",
                returncode=returncode,
                completion_target=completion,
                updated_at=now(),
            )
            atomic_json(directory / "status.json", state)
            saved = sync_job(
                cfg, directory, final=returncode == 0, completion=completion
            )
            atomic_json(directory / "status.json", saved)
        return returncode if 0 <= returncode <= 125 else 1
    except Exception as error:
        if process and process.poll() is None:
            stop_command(process)
        state.update(
            status="save_failed" if phase.endswith("save") else "failed",
            error=str(error),
            failure_stage=phase,
            updated_at=now(),
        )
        atomic_json(directory / "status.json", state)
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        return 1
    finally:
        stop.set()
        if publisher:
            publisher.join()


def save_completion(
    directory: Path, state: dict[str, Any], completion: str
) -> dict[str, Any]:
    """Caller holds job_lock; persist an explicit outcome before releasing the job."""
    state.pop("drive_saved_at", None)
    state.pop("finished_at", None)
    state.update(
        status="finalizing",
        completion_target=completion,
        updated_at=now(),
        save_pid=os.getpid(),
        save_token=process_token(os.getpid()),
    )
    atomic_json(directory / "status.json", state)
    try:
        saved = sync_job(
            config(), directory, final=completion == "completed", completion=completion
        )
        atomic_json(directory / "status.json", saved)
        return saved
    except Exception as error:
        state.update(status="save_failed", error=str(error))
        atomic_json(directory / "status.json", state)
        raise


def recover_job(job_id: str) -> dict[str, Any]:
    """Explicitly abandon an orphan, without inventing an execution exit code."""
    directory = job_dir(job_id)
    with job_lock(directory):
        state = read_json(directory / "status.json")
        if state["status"] in TERMINAL and state.get("drive_saved_at"):
            return state
        if owner_alive(state):
            raise ColabError(
                "The recorded worker/save process is alive; cancel or wait"
            )
        if state.get("worker_pid") and not state.get("worker_token"):
            raise ColabError("Missing worker identity; cannot prove it exited")
        if state.get("save_pid") and not state.get("save_token"):
            raise ColabError("Missing save identity; cannot prove it exited")
        if state["status"] in {"starting", "running"} and not state.get("worker_pid"):
            raise ColabError("Missing worker identity; inspect the job before recovery")
        (
            directory / "cancel"
        ).touch()  # Also prevents a delayed dispatch from executing.
        pid, token = state.get("pid"), state.get("process_token")
        if pid:
            if not token:
                raise ColabError("Missing command identity; refusing to signal a PID")
            current = process_token(pid)
            if current is None and group_alive(pid):
                raise ColabError(
                    "Command leader is absent but its process group remains; inspect it before recovery"
                )
            if current is not None:
                if current != token or os.getpgid(pid) != pid:
                    raise ColabError(
                        "Command identity changed; refusing to signal a PID"
                    )
                # Recovery is explicit: the supervisor is gone, so terminate its entire
                # verified command group before copying any potentially live outputs.
                os.killpg(pid, signal.SIGKILL)
                deadline = time.monotonic() + 10
                while group_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if group_alive(pid):
                    raise ColabError(
                        "Orphan command did not exit; artifacts remain unsaved"
                    )
        # Without an identity the command never ran: it waits until one is recorded.
        completion = state.get("completion_target", "abandoned")
        if state["status"] == "pending":
            completion = "cancelled"
        state["recovery"] = {
            "at": now(),
            "previous_status": state["status"],
            "reason": "Worker/save owner is absent; recorded command stopped before persistence",
            "command_pid": pid,
            "command_token": token,
        }
        return save_completion(directory, state, completion)


def diff(request: dict[str, Any]) -> dict[str, Any]:
    repo = Path(config()["repo_root"])
    patch = checked(["git", "-C", str(repo), "diff", "--binary", "HEAD"]).stdout
    if len(patch) > RECORD_LIMIT:
        raise ColabError("Diff is larger than 16 MiB; inspect the changed files first")
    files: dict[str, str] = {}
    excluded = []
    storage_excluded = []
    exclusion_reasons: dict[str, str] = {}
    if request.get("include_untracked"):
        names = checked(
            ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "-z"]
        ).stdout
        sizes: dict[str, int] = {}
        for raw in names.split(b"\0"):
            if not raw:
                continue
            name = raw.decode()
            path = repo / relative(name)
            if PurePosixPath(name).parts[0] in {
                "data",
                "ckpt",
                "outputs",
                ".cache",
                ".venv",
            }:
                excluded.append(name)
                storage_excluded.append(name)
                exclusion_reasons[name] = "project storage; managed through Drive"
                continue
            if path.is_symlink() or _credential_path(name):
                excluded.append(name)
                exclusion_reasons[name] = "symbolic link or credential path"
                continue
            sizes[name] = path.stat().st_size
        total = 0
        # Code is small, so the smallest files come first and data is only named.
        for name in sorted(sizes, key=lambda name: (sizes[name], name)):
            total += sizes[name]
            if total > RECORD_LIMIT:
                excluded.append(name)
                exclusion_reasons[name] = "too large for the record of the code"
            else:
                files[name] = base64.b64encode((repo / name).read_bytes()).decode()
    return {
        "commit": checked(["git", "-C", str(repo), "rev-parse", "HEAD"])
        .stdout.decode()
        .strip(),
        "patch": base64.b64encode(patch).decode(),
        "untracked": files,
        "excluded": excluded,
        "storage_excluded": storage_excluded,
        "exclusion_reasons": exclusion_reasons,
    }


def unsaved_outputs() -> dict[str, Any]:
    """Find what jobs have written below outputs/ and no save has covered.

    A file from Drive keeps the earlier time that it has there, so it is no result.
    """
    repo, known = Path(config()["repo_root"]), jobs()
    saves = []
    for job in known:
        if job.get("drive_saved_at"):
            request = read_json(job_dir(job["job_id"]) / "request.json")
            for name in (*request["persist"], *request["runner_outputs"]):
                saves.append((repo / name, epoch(job["drive_saved_at"])))
    found: dict[Path, int] = {}
    for path in (repo / "outputs").rglob("*") if known else ():
        if path.is_file() and not path.is_symlink():
            entry = path.stat()
            saved = [at for folder, at in saves if folder in path.parents]
            if entry.st_mtime > max([epoch(known[0]["created_at"]), *saved]):
                found[path] = entry.st_size
    parents = {path.parent for path in found}
    outermost = [path for path in parents if parents.isdisjoint(path.parents)]
    return {
        "folders": sorted(str(path.relative_to(repo)) for path in outermost),
        "files": len(found),
        "bytes": sum(found.values()),
    }


def _credential_path(name: str) -> bool:
    """Exclude credential filenames without dropping code such as tokenizer.py."""
    for part in PurePosixPath(name.lower()).parts:
        if part == ".env" or part.startswith(".env."):
            return True
        if part in {
            ".secrets",
            ".ssh",
            "secrets",
            "credentials",
            "id_rsa",
            "id_ed25519",
        }:
            return True
        if part.endswith((".pem", ".key", ".p12", ".pfx")):
            return True
        if not part.endswith((".py", ".sh", ".md")) and re.search(
            r"(^|[_.-])(credentials?|secrets?|tokens?)([_.-]|$)", part
        ):
            return True
    return False


def rpc(request: dict[str, Any]) -> dict[str, Any]:
    action = request["action"]
    if action == "bootstrap":
        return bootstrap(request)
    if action == "prepare":
        return prepare(request)
    if action == "status":
        cfg = config()
        # The output of one job says how far it is; earlier ones are in their logs.
        listed = [find_job(request.get("job_id"))] if request.get("one") else jobs()
        lines = int(request.get("lines", 5))
        return {
            "session": cfg["session"],
            "repo_root": cfg["repo_root"],
            "jobs": [
                describe(item, output_lines=lines if item is listed[-1] else 0)
                for item in listed
            ],
        }
    if action == "logs":
        job = find_job(request.get("job_id"))["job_id"]
        shown = tail(job_dir(job) / "stdout.log", int(request.get("lines", 80)))
        return {"job_id": job, "text": "\n".join(shown)}
    if action in {"cancel", "recover", "save"}:
        request["job_id"] = find_job(request.get("job_id"))["job_id"]
    if action == "cancel":
        directory = job_dir(request["job_id"])
        state = read_json(directory / "status.json")
        requested = state["status"] not in TERMINAL
        if requested:
            (directory / "cancel").touch()
        if state["status"] == "pending":
            try:
                with job_lock(directory):
                    state = read_json(directory / "status.json")
                    if state["status"] == "pending":
                        state["returncode"] = 130
                        save_completion(directory, state, "cancelled")
            except JobBusy:
                # A worker claimed the pending request and will read the marker.
                pass
        elif requested and not owner_alive(state):
            raise ColabError(
                "Worker is absent; use recover to stop the orphan and save its artifacts"
            )
        return {"job_id": request["job_id"], "requested": requested}
    if action == "recover":
        return recover_job(request["job_id"])
    if action == "save":
        directory = job_dir(request["job_id"])
        with job_lock(directory):
            state = read_json(directory / "status.json")
            if state["status"] not in TERMINAL:
                raise ColabError(
                    "Cancel and wait for the worker, or recover an unknown job before save"
                )
            completion = state.get("completion_target", state["status"])
            if completion == "save_failed":
                completion = "completed" if state.get("returncode") == 0 else "failed"
            return save_completion(directory, state, completion)
    if action == "read_file":
        path = safe_file(request["path"])
        if path.stat().st_size > request["max_bytes"]:
            raise ColabError("File exceeds the small-file limit; use Drive transfer")
        content = path.read_bytes()
        return {
            "data": base64.b64encode(content).decode(),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    if action == "diff":
        return diff(request)
    if action == "unsaved":
        return unsaved_outputs()
    raise ColabError(f"Unknown remote action: {action}")


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        return run_job(sys.argv[2])
    if len(sys.argv) == 3 and sys.argv[1] == "launch":
        return launch_command(Path(sys.argv[2]))
    try:
        response = rpc(json.load(sys.stdin))
        print(json.dumps({"ok": True, **response}, ensure_ascii=False))
        return 0
    except Exception as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
