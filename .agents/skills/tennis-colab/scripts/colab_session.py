"""Allocate, prepare and release the VM of a session."""

from __future__ import annotations

import argparse
import base64
import configparser
import functools
import io
import json
import os
import posixpath
import re
import shlex
import subprocess
import tempfile
import time
import uuid
import zipfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from colab_core import (
    CLI_ENVIRONMENT,
    CLI_VERSION,
    ENDED,
    KEYRING_PACKAGE,
    VM_ROOT,
    ColabError,
    Session,
    SessionLost,
    TryLater,
    Unreachable,
    atomic_json,
    checked,
    github_url,
    note,
    now,
    official_cli,
    running_vms,
)
from colab_remote import obstacles, relative
from drive_core import DriveBackend, DriveError

REPO = Path(__file__).resolve().parents[4]
PAUSE_SECONDS = 300  # Between two requests for a GPU that is not free.
NOT_NOW = re.compile(r"HTTP 50[234] while allocating|Allocation request .* timed out")
HELPERS = {"colab_core.py": "colab_core.py", "colab_remote.py": "remote.py"}
LIBRARY = (  # what the worker needs to save on Google Drive
    "src/__init__.py",
    "src/utils/__init__.py",
    "src/utils/artifact_store/*.py",
    "src/utils/google_drive/*.py",
)
Result = dict[str, Any]
Handler = Callable[[argparse.Namespace, Session], Result]


def exclusive(handler: Handler) -> Handler:
    """Hold the session's lock, because this command changes the session."""

    @functools.wraps(handler)
    def locked(args: argparse.Namespace, session: Session) -> Result:
        with session.lock():
            return handler(args, session)

    return locked


def _source(repo: Path, ref: str) -> tuple[str, str]:
    """Resolve one exact commit and prove that a VM can fetch it."""

    def git(*arguments: str) -> str:
        return checked(["git", "-C", str(repo), *arguments]).stdout.decode().strip()

    url = git("remote", "get-url", "origin")
    for prefix in ("git@github.com:", "ssh://git@github.com/"):
        if url.startswith(prefix):
            url = "https://github.com/" + url.removeprefix(prefix)
    github_url(url)
    commit = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ColabError("Could not resolve an exact Git commit")
    edited = git("status", "--porcelain", "--untracked-files=no").splitlines()
    if edited:
        note(
            f"{len(edited)} edited files in {repo.resolve()} are not committed; the VM will not have them"
        )
    with tempfile.TemporaryDirectory() as folder:
        # Ask without the credentials of this machine, because the VM has none.
        remote = ["git", "-C", folder, "-c", "credential.helper="]
        checked([*remote, "init", "-q", "--bare"])
        try:
            checked(
                [*remote, "fetch", "-q", "--depth=1", "--filter=tree:0", url, commit],
                timeout=120,
                env={"GIT_TERMINAL_PROMPT": "0"},
            )
        except ColabError as error:
            raise ColabError(
                f"GitHub does not offer commit {commit[:12]} of {url}: {error}",
                "Push the commit, then run the same command again",
            ) from error
    return url, commit


def _drive_access(args: argparse.Namespace) -> tuple[dict[str, str], bytes]:
    """Find the project folder on Drive, and the one login that a VM needs."""
    backend = DriveBackend(
        remote_root=args.remote_root, config_path=Path(args.rclone_config)
    )
    root = backend.locate(".").entry
    remote, folder = backend.remote_root.split(":", 1)
    every, one = (configparser.ConfigParser(interpolation=None) for _ in range(2))
    every.read(backend.config_path, encoding="utf-8")
    one[remote] = every[remote]
    text = io.StringIO()
    one.write(text)
    binding = {"drive_remote": remote, "drive_root": folder, "drive_root_id": root.id}
    return binding, text.getvalue().encode()


def _library() -> bytes:
    """Pack the project's own code that the worker imports; same code, same bytes."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        for pattern in LIBRARY:
            for path in sorted(REPO.glob(pattern)):
                name = path.relative_to(REPO).as_posix()
                archive.writestr(zipfile.ZipInfo(name), path.read_bytes())
    return packed.getvalue()


def _check_cli(binary: Path) -> None:
    version = official_cli(binary, "version").strip()
    if CLI_VERSION not in version.split():
        raise ColabError(
            f"This skill needs Colab CLI {CLI_VERSION}, but found: {version}",
            "Run: colab.py install",
        )


def _account(binary: Path, *arguments: str) -> str:
    """Ask the official CLI about the whole account, without any session of ours."""
    with tempfile.TemporaryDirectory() as folder:
        return official_cli(binary, *arguments, registry=Path(folder) / "sessions.json")


def _all_vms(binary: Path) -> dict[str, str]:
    return running_vms(_account(binary, "sessions"))


def _sessions(args: argparse.Namespace) -> list[Session]:
    return [
        Session(path.parent.name, state_root=args.state_dir, colab_bin=args.colab_bin)
        for path in sorted(args.state_dir.glob("*/state.json"))
    ]


def _strangers(args: argparse.Namespace) -> dict[str, str]:
    """Find the VMs of the account that no session here has registered."""
    known = {session.endpoint() for session in _sessions(args)}
    return {vm: gpu for vm, gpu in _all_vms(args.colab_bin).items() if vm not in known}


def _unknown_vms(args: argparse.Namespace) -> Result:
    """Show the VMs that no session here has registered, and how to release them."""
    return _report_unknown(_strangers(args))


def _report_unknown(vms: dict[str, str]) -> Result:
    if not vms:
        return {}
    advice = (
        "They may belong to a notebook in the browser or to another computer. Ask the "
        f"user, then use one with: colab.py start NAME --vm {min(vms)}; or release it "
        f"with: colab.py stop {min(vms)} --discard"
    )
    return {"vms_without_a_session_here": vms, "next_step": advice}


def install(args: argparse.Namespace) -> Result:
    """Install the official CLI in the version that this skill is tested with."""
    folder = args.colab_bin.parents[1]
    checked(
        [
            *("uv", "tool", "install", "--python", "3.12"),
            *(f"google-colab-cli=={CLI_VERSION}", "--with", KEYRING_PACKAGE),
        ],
        timeout=600,
        env={"UV_TOOL_DIR": str(folder), "UV_TOOL_BIN_DIR": str(folder / "bin")},
    )
    _check_cli(args.colab_bin)
    return {"installed": CLI_VERSION, "path": str(args.colab_bin)}


def login(args: argparse.Namespace) -> int:
    """Let the user sign in to Colab; needs a terminal."""
    _check_cli(args.colab_bin)
    command = [str(args.colab_bin), "--auth", "oauth2", "usage"]
    environment = {**os.environ, **CLI_ENVIRONMENT}
    return subprocess.run(command, check=False, env=environment).returncode


def doctor(args: argparse.Namespace) -> Result:
    """Check the CLI, both logins, the compute units, and every session."""
    _check_cli(args.colab_bin)
    # Read the local records first: a VM that starts meanwhile is then only extra.
    current = [
        (session, state, session.endpoint())
        for session in _sessions(args)
        if (state := session.state())["phase"] not in {*ENDED, "not_allocated"}
    ]
    with ThreadPoolExecutor() as pool:
        checks: dict[str, Future[Any]] = {
            "account": pool.submit(official_cli, args.colab_bin, "usage"),
            "drive": pool.submit(_drive_access, args),
            "sessions": pool.submit(_all_vms, args.colab_bin),
        }
    result: Result = {"cli": CLI_VERSION}
    problems: dict[str, str] = {}
    # One service that does not answer must not hide a VM that is billed.
    for name, check in checks.items():
        error = check.exception()
        if isinstance(error, (ColabError, DriveError)):
            problems[str(error)] = getattr(error, "next_step", "")
        elif name == "account":
            result[name] = check.result().strip().splitlines()
        elif name == "drive":
            identifier = check.result()[0]["drive_root_id"]
            result[name] = f"{args.remote_root} (ID {identifier})"
        else:
            result.update(_match(current, check.result()))
    if problems:
        steps = filter(None, [*problems.values(), result.get("next_step")])
        result.update(exit_code=1, error="; ".join(problems))
        result["next_step"] = "; ".join(steps)
    return result


def _match(
    current: list[tuple[Session, dict[str, Any], str | None]], vms: dict[str, str]
) -> Result:
    """Compare the sessions here with the VMs that Colab runs."""
    shown, lost = [], []
    for session, state, endpoint in current:
        hardware = vms.pop(endpoint, None) if endpoint else None
        if hardware is None and state["phase"] != "allocating":
            session.save(phase="lost", lost_at=now())
            lost.append(session.name)
            continue
        row = {"session": session.name, "phase": state["phase"], "gpu": hardware}
        shown.append({**row, "created_at": state["created_at"]})
    result: Result = {"sessions": shown}
    if lost:
        result["ended_by_colab"] = lost
    return {**result, **_report_unknown(vms)}


def _provision(
    session: Session, credential: bytes, commit: str, *, move_checkout: bool = False
) -> Result:
    """Send the helper and the Drive login, then let the VM prepare itself."""
    state = session.state()
    scripts = Path(__file__).resolve().parent
    files = {to: (scripts / source).read_bytes() for source, to in HELPERS.items()}
    files["library.zip"] = _library()
    secret = f"{session.remote_root}/secrets/rclone.conf"
    names = ("session", "gpu", "repo_url", "repo_root")
    drive = ("drive_remote", "drive_root", "drive_root_id")
    note("preparing the VM: connection, checkout, Drive")
    try:
        session.shed_dead_connections()
        helpers = {
            name: session.send(content, f"{session.remote_root}/{name}")["sha256"]
            for name, content in files.items()
        }
        session.send(credential, secret)
        config = {
            **{name: state[name] for name in (*names, *drive)},
            "commit": commit,
            "rclone_config": secret,
            "sync_interval_seconds": 60,
            "helpers": helpers,
        }
        session.send(json.dumps(config).encode(), f"{session.remote_root}/session.json")
        observed = session.rpc("bootstrap", timeout=1800, move_checkout=move_checkout)
    except BaseException as error:
        if session.state()["phase"] == "ready":
            raise  # The session stays usable, and stop must still look at its results.
        if isinstance(error, SessionLost):
            raise
        session.save(phase="setup_failed", error=str(error) or "interrupted")
        if not isinstance(error, Exception):
            raise
        raise ColabError(
            f"The setup of the VM failed: {error}",
            f"The GPU is still allocated and billed. Continue with: colab.py setup "
            f"{session.name}; or release it with: colab.py stop {session.name}",
        ) from error
    session.save(phase="ready", commit=commit, observed=observed, error=None)
    return {
        "session": session.name,
        "status": "ready",
        "repo_root": state["repo_root"],
        **observed,
    }


def _allocate(args: argparse.Namespace, session: Session, before: set[str]) -> None:
    """Take one GPU, and wait for a free one as long as the user allows."""
    deadline = time.monotonic() + args.wait
    while True:
        session.save(phase="allocating")
        note(f"allocating one {args.gpu}")
        try:
            session.cli("new", "-s", session.name, "--gpu", args.gpu, timeout=900)
            return
        except ColabError as error:
            if session.endpoint() is not None:
                note(f"continuing with the allocated VM after a warning: {error}")
                return
            # An allocation can still succeed shortly after Colab answered with an error.
            time.sleep(10)
            taken = {vm: g for vm, g in _strangers(args).items() if vm not in before}
            session.save(phase="not_allocated", error=str(error))
            if taken:
                raise ColabError(
                    f"The request failed, but may have allocated: {taken}. {error}",
                    _report_unknown(taken)["next_step"],
                ) from error
            if not NOT_NOW.search(str(error)):
                raise ColabError(
                    f"Colab allocated no {args.gpu}: {error}",
                    "Check with `colab.py doctor`, then run start again",
                ) from error
            if time.monotonic() + PAUSE_SECONDS > deadline:
                raise TryLater(
                    f"Colab gives no {args.gpu} at the moment. Nothing is allocated or "
                    "billed",
                    "Repeat the same command later, or let it wait with --wait SECONDS. "
                    f"If the user can connect a notebook in the browser to an {args.gpu}, "
                    f"take it over with: colab.py start {session.name} --vm VM; doctor "
                    "shows its name. An account or plan that is new gets no GPU before "
                    "the user has opened https://colab.research.google.com/ and accepted "
                    "the terms. Ask the user before using another GPU",
                ) from error
        note(f"no {args.gpu} at the moment; trying again in {PAUSE_SECONDS} s")
        time.sleep(PAUSE_SECONDS)


def _take_over(session: Session, vm: str) -> None:
    """Register a running VM; the official CLI then adds its address and access."""
    entry = {"name": session.name, "endpoint": vm, "url": "", "token": ""}
    atomic_json(session.registry, {session.name: entry})


def _interrupted(session: Session) -> bool:
    """Whether start ended before it knew what Colab had answered."""
    return session.state()["phase"] == "allocating" and session.endpoint() is None


@exclusive
def start(args: argparse.Namespace, session: Session) -> Result:
    """Allocate one GPU VM, or take over a running one, and prepare it for commands."""
    if session.state_file.exists():
        phase = session.state()["phase"]
        if _interrupted(session):
            if not args.vm and (unknown := _unknown_vms(args)):
                raise ColabError(
                    "An earlier start was interrupted, and may have allocated one of "
                    f"these VMs: {unknown['vms_without_a_session_here']}",
                    unknown["next_step"],
                )
        elif phase != "not_allocated":
            raise ColabError(
                f"Session {session.name} already exists ({phase})",
                "Choose a new name"
                if phase in ENDED
                else "Continue with setup, exec or stop, or choose a new name",
            )
    note("checking the Colab CLI, GitHub and Drive")
    _check_cli(session.colab_bin)
    strangers = _strangers(args)
    if args.vm and strangers.get(args.vm) != args.gpu:
        raise ColabError(
            f"There is no {args.gpu} VM {args.vm} to take over. VMs without a session "
            f"here: {strangers or 'none'}",
            "Name one of them, and add --gpu if the user wants its other GPU",
        )
    url, commit = _source(Path(args.repo), args.ref)
    binding, credential = _drive_access(args)
    plan = {
        "session": session.name,
        "gpu": args.gpu,
        "repo_url": url,
        "commit": commit,
        "repo_root": f"{VM_ROOT}/tennis-lab",
        **binding,
    }
    if args.dry_run:
        usage = official_cli(session.colab_bin, "usage").strip().splitlines()
        return {"status": "can start", **plan, "account": usage}
    public = session.identity.with_suffix(".pub")
    for leftover in (session.registry, session.identity, public):
        leftover.unlink(missing_ok=True)
    comment = f"tennis-colab:{session.name}"
    checked(
        [
            *("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", comment),
            *("-f", str(session.identity)),
        ]
    )
    session.save(phase="allocating", created_at=now(), jobs={}, **plan)
    if args.vm:
        _take_over(session, args.vm)
    else:
        _allocate(args, session, set(strangers))
    session.save(phase="allocated", created_at=now(), error=None)
    # A VM that is taken over can have a checkout of another commit already.
    ready = _provision(session, credential, commit, move_checkout=True)
    advice = f"The {args.gpu} is billed until: colab.py stop {session.name}"
    return {**ready, "next_step": advice}


@exclusive
def setup(args: argparse.Namespace, session: Session) -> Result:
    """Prepare an allocated VM again, or move its checkout to a pushed commit."""
    session.require_registered()
    state = session.state()
    args.remote_root = f"{state['drive_remote']}:{state['drive_root']}"
    commit = state["commit"]
    if args.ref:
        url, commit = _source(Path(args.repo), args.ref)
        if url != state["repo_url"]:
            raise ColabError(f"The VM has another repository: {state['repo_url']}")
    _, credential = _drive_access(args)
    return _provision(session, credential, commit, move_checkout=bool(args.ref))


def _recover_diff(session: Session, output: Path) -> Result:
    """Save the source changes of the VM in a new local folder, if there are any."""
    changes = session.rpc("diff", include_untracked=True)
    patch = base64.b64decode(changes["patch"], validate=True)
    lost = sorted(set(changes["excluded"]) - set(changes["storage_excluded"]))
    result: Result = {
        "commit": changes["commit"],
        "changed_files": patch.count(b"\ndiff --git ")
        + patch.startswith(b"diff --git "),
        "new_files": len(changes["untracked"]),
        "not_recovered": lost,
    }
    if not patch and not changes["untracked"]:
        return {**result, "output": None}
    output.mkdir(parents=True, exist_ok=False)
    (output / "changes.patch").write_bytes(patch)
    for name, encoded in changes["untracked"].items():
        path = output / "untracked" / relative(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(encoded, validate=True))
    receipt = {
        **{name: value for name, value in changes.items() if name != "patch"},
        "untracked": list(changes["untracked"]),
    }
    atomic_json(output / "receipt.json", receipt)
    return {**result, "output": str(output)}


def _recover_everything(session: Session) -> Result:
    """Refuse to release a VM while something would be lost with it."""
    blocked = obstacles(session.name, session.rpc("status")["jobs"])
    if blocked:
        raise ColabError(f"The VM still has unsaved work. {blocked}")
    give_up = f"colab.py stop {session.name} --discard"
    results = session.rpc("unsaved")
    if folders := results["folders"]:
        if len(folders) > 5:
            folders = [posixpath.commonpath(folders)]
        options = " ".join(f"--persist {shlex.quote(name)}" for name in folders)
        raise ColabError(
            f"Jobs have written {results['files']} files ({results['bytes'] / 1e6:.1f} "
            f"MB) that are not on Drive: {', '.join(folders)}",
            f"Save them with: colab.py exec {session.name} {options} --wait -- true; "
            f"then stop again. If nobody needs them: {give_up}",
        )
    folder = session.directory / "recovered" / uuid.uuid4().hex[:12]
    recovered = _recover_diff(session, folder)
    if lost := recovered["not_recovered"]:
        more = f" and {len(lost) - 10} more" if len(lost) > 10 else ""
        raise ColabError(
            f"These new files would be lost: {', '.join(lost[:10])}{more}",
            "Fetch what is needed: colab.py download, or for large files drive.py "
            f"upload in a job. Then release the VM with: {give_up}",
        )
    return recovered


def stop(args: argparse.Namespace, session: Session) -> Result:
    """Save what is only on the VM, then release it."""
    if session.state_file.exists() or not args.discard:
        session.state()  # Report an unknown name before anything is created.
        return _release(args, session)
    vm = session.name
    if vm not in _unknown_vms(args).get("vms_without_a_session_here", {}):
        raise ColabError(f"No session and no VM without a session is named {vm}")
    _account(args.colab_bin, "stop", "-s", vm)
    _confirm_release(args.colab_bin, vm)
    return {"vm": vm, "status": "released"}


def _confirm_release(binary: Path, vm: str) -> None:
    for _ in range(10):
        if vm not in _all_vms(binary):
            return
        time.sleep(3)
    raise ColabError(
        "Colab still lists the VM after the release", "Run the same stop again"
    )


@exclusive
def _release(args: argparse.Namespace, session: Session) -> Result:
    state = session.state()
    result: Result = {"session": session.name, "status": "released"}
    if _interrupted(session):
        session.save(phase="not_allocated")
        detail = "Its start was interrupted before a VM was registered"
        return {**result, "detail": detail, **_unknown_vms(args)}
    if state["phase"] in {"stopped", "not_allocated"}:
        return {**result, "detail": "This session has no VM"}
    if state["phase"] == "lost" or (session.endpoint() and not session.alive()):
        return {**result, "detail": "Colab had already ended this VM"}
    endpoint = session.require_registered()
    if not args.discard and (state["phase"] == "ready" or state.get("jobs")):
        try:
            result["source_changes"] = _recover_everything(session)
        except Unreachable as error:
            raise ColabError(
                f"The VM cannot be checked before its release: {error}",
                f"Try again. To give up what is only on the VM: "
                f"colab.py stop {session.name} --discard",
            ) from error
    session.close_transport()
    session.cli("stop", "-s", session.name)
    _confirm_release(session.colab_bin, endpoint)
    session.save(
        phase="stopped", stopped_at=now(), recovered=result.get("source_changes")
    )
    return result


def require_ready(session: Session) -> dict[str, Any]:
    state = session.state()
    if state["phase"] not in {"ready", *ENDED}:
        raise ColabError(
            f"The setup of session {session.name} is not finished ({state['phase']})",
            f"Run: colab.py setup {session.name}",
        )
    session.require_registered()
    return state


def diff(args: argparse.Namespace, session: Session) -> Result:
    """Save the source changes made on the VM in a new local folder."""
    require_ready(session)
    return _recover_diff(session, args.folder)
