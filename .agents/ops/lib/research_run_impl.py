"""Run a single read-only research task and record its evidence."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_events import (
    Events,
    EvidenceError,
    parse_json,
)
from agent_output import OutputSchema
from agent_settings import (
    DEFAULT_CONFIG,
    PROFILES,
    RESEARCH_KNOWLEDGE_PROFILE,
    command,
    resolve,
)
from opsproc import (
    _live_group_members,
    _terminate_group,
    enable_child_subreaper,
    process_identity,
    terminate_descendants,
)
from runtime.context import checkout_environment

from lib.d_capacity import REFUSED, CapacityError, require_capacity  # noqa: E402
from lib.git_environment import git_environment

VERSION = 1
EXCLUDED_ENV = {
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_PARENT_SESSION_ID",
    "CLAUDE_CODE_AGENT_ID",
    "CLAUDECODE",
    "CODEX_SESSION_ID",
    "CODEX_THREAD_ID",
    "CODEX_ROLLOUT_TRACE_ROOT",
    "CODEX_PLUGIN_METRICS_OUTPUT",
    "CODEX_TUI_SESSION_LOG_PATH",
    "DECISION_LOG_CAPTURE",
    "DECISION_LOG_RETRIEVAL",
}


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_json(path: Path) -> dict[str, Any]:
    value = parse_json(path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or type(value.get("schema_version")) is not int
        or value["schema_version"] != VERSION
    ):
        raise ValueError("invalid or unsupported runner record")
    return value


def public_summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        k: result[k]
        for k in (
            "schema_version",
            "run_id",
            "result",
            "turn_end_reason",
            "exit_code",
            "task_success",
        )
    }


def branch_at(cwd: Path) -> str | None:
    env = git_environment()
    proc = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode or proc.stdout.strip() != "true":
        return None
    proc = subprocess.run(
        ["git", "symbolic-ref", "--quiet", "--short", "HEAD"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        raise ValueError("failed to read worktree branch")
    return proc.stdout.strip() if proc.returncode == 0 else "(detached)"


# Include temporary names used by write_json, even on interrupted runs.
RUN_FILES = (
    "session.lock",
    "prompt.md",
    "events.jsonl",
    "event-receipts.jsonl",
    "stderr.log",
    "final.md",
    "result.json",
    "result.tmp",
    "invocation.json",
    "invocation.tmp",
)


def git_marker(directory: Path) -> bool:
    # An empty .git directory does not define a checkout. Continue looking for
    # an enclosing worktree, while still checking gitfiles and symlinks.
    marker = directory / ".git"
    if marker.is_symlink():
        return True
    return any(marker.iterdir()) if marker.is_dir() else marker.exists()


def private_runtime_home(cwd: Path, agent: str) -> tuple[str, Path]:
    """The CLI picks transcript names, so ignoring a single path is insufficient."""
    variable, default, directories = {
        "codex": (
            "CODEX_HOME",
            ".codex",
            (
                "config.toml",
                "auth.json",
                "sessions",
                "archived_sessions",
                "shell_snapshots",
                "memories",
                "history.jsonl",
                "session_index.jsonl",
                "log",
            ),
        ),
        "claude": ("CLAUDE_CONFIG_DIR", ".claude", ("projects",)),
    }[agent]
    configured = os.environ.get(variable, str(Path.home() / default))
    if not configured.strip():
        raise ValueError(f"{variable} must not be empty")
    try:
        home = (cwd / configured).resolve()
        if any(git_marker(root) for root in (home, *home.parents)):
            raise ValueError(f"Keep {variable} outside Git checkouts")
        # Inspect only private CLI destinations, not unrelated checkouts
        # such as skills or worktrees under CODEX_HOME.
        pending = [home / name for name in directories]
        seen: set[Path] = set()
        while pending:
            path = pending.pop()
            target = path.resolve()
            if target in seen:
                continue
            seen.add(target)
            if (
                home.is_relative_to(target)
                or git_marker(target)
                or (path != target and any(git_marker(root) for root in target.parents))
            ):
                raise ValueError(
                    f"Keep {variable} conversation directories outside Git"
                )
            if target.is_dir():
                with os.scandir(target) as entries:
                    pending.extend(
                        Path(entry.path)
                        for entry in entries
                        if entry.is_symlink() or entry.is_dir(follow_symlinks=False)
                    )
    except RuntimeError as exc:
        raise ValueError(f"cannot resolve {variable} conversation directories") from exc
    return variable, home


def private_sqlite_home(cwd: Path, home: Path) -> Path:
    """Check the database directory and redirects of versioned DBs and sidecars."""
    configured = os.environ.get("CODEX_SQLITE_HOME", "").strip()
    try:
        directory = (cwd / configured).resolve() if configured else home
        # Check both layouts, including databases left under CODEX_HOME
        # when CODEX_SQLITE_HOME points elsewhere.
        for base in {
            home,
            directory,
            (home / "sqlite").resolve(),
            (directory / "sqlite").resolve(),
        }:
            if any(git_marker(root) for root in (base, *base.parents)):
                raise ValueError("Keep CODEX_SQLITE_HOME outside Git checkouts")
            if not base.is_dir():
                continue
            for path in base.iterdir():
                if ".sqlite" in path.name and path.is_symlink():
                    target = path.resolve()
                    if any(git_marker(root) for root in (target, *target.parents)):
                        raise ValueError(
                            "Keep CODEX_SQLITE_HOME database links outside Git"
                        )
    except RuntimeError as exc:
        raise ValueError("cannot resolve CODEX_SQLITE_HOME") from exc
    return directory


def require_private_output(path: Path, *, files: tuple[str, ...] = ()) -> None:
    """Check every destination before creating the run directory or writing any data."""
    # --out replaces the last path component, including an existing symlink.
    target = path.parent.resolve() / path.name
    for root in target.parents:
        if not git_marker(root):
            continue
        name = str(target.relative_to(root)) + ("/" if files else "")
        # A pattern such as run/* matches run/ but !run/final.md exposes the
        # answer. The exit status indicates only that at least one path matched.
        paths = [name, *(name + leaf for leaf in files)]
        expected = b"".join(os.fsencode(item) + b"\0" for item in paths)
        env = git_environment()
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "--stdin", "-z"],
            input=expected,
            cwd=root,
            env=env,
            capture_output=True,
            check=False,
        )
        # Ignoring a directory does not untrack an existing or deleted index entry.
        tracked = subprocess.run(
            ["git", "--literal-pathspecs", "ls-files", "--", name],
            cwd=root,
            env=env,
            capture_output=True,
            check=False,
        )
        if (
            ignored.returncode
            or ignored.stdout != expected
            or tracked.returncode
            or tracked.stdout
        ):
            raise ValueError(
                "Keep research logs and answers outside Git or in an ignored, untracked path"
            )
        return


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "action", nargs="?", choices=("run", "stop", "status"), default="run"
    )
    result.add_argument("--cwd", type=Path)
    result.add_argument(
        "--read-dir",
        type=Path,
        action="append",
        default=[],
        help="additional input directory (repeatable; relative to caller cwd)",
    )
    result.add_argument("--prompt-file", help="UTF-8 prompt path, or - for stdin")
    result.add_argument("--out", type=Path)
    result.add_argument(
        "--json-schema", type=Path, help="JSON Schema file for the final response"
    )
    result.add_argument("--profile", choices=tuple(PROFILES))
    result.add_argument("--run-dir", type=Path)
    result.add_argument("--cleanup-confirmation", type=Path)
    result.add_argument("--log-dir", type=Path)
    result.add_argument("--timeout", type=float)
    return result


def capture(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    run_dir: Path,
    result: dict[str, Any],
    save: Any,
    events: Events,
    timeout: float | None,
    signals: ExitStack,
) -> tuple[int, str | None]:
    stop_signal = [0]

    def stop(signum: int, frame: Any) -> None:
        stop_signal[0] = signum

    for sig in (signal.SIGTERM, signal.SIGINT):
        previous = signal.signal(sig, stop)
        signals.callback(signal.signal, sig, previous)
    proc = None
    try:
        with (
            (run_dir / "prompt.md").open("rb") as prompt,
            (run_dir / "events.jsonl").open("wb") as raw,
            (run_dir / "event-receipts.jsonl").open("w", encoding="utf-8") as receipts,
            (run_dir / "stderr.log").open("wb") as stderr,
        ):
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdin=prompt,
                stdout=subprocess.PIPE,
                stderr=stderr,
                start_new_session=True,
            )
            result["agent_spawned"] = True
            result["process"] = process_identity(proc.pid)
            save()
            assert proc.stdout is not None
            pending = b""
            event_offset = 0

            def receive(line: bytes, end: int) -> None:
                """Keep timing separate from the exact CLI stdout bytes."""
                nonlocal event_offset
                if line.strip():
                    receipt = {
                        "schema_version": VERSION,
                        "event_start": event_offset,
                        "event_end": end,
                        "sha256": hashlib.sha256(line).hexdigest(),
                        "received_at": datetime.now(UTC).isoformat(),
                    }
                    receipts.write(json.dumps(receipt, sort_keys=True) + "\n")
                    receipts.flush()
                    previous = events.session
                    events.feed(line)
                    if previous != events.session:
                        save()
                event_offset = end

            started = time.monotonic()
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    if stop_signal[0]:
                        return 128 + stop_signal[0], "stopped"
                    if timeout is not None and time.monotonic() - started >= timeout:
                        return 124, "timeout"
                    ready = selector.select(0.1)
                    if ready:
                        chunk = os.read(proc.stdout.fileno(), 65536)
                        if not chunk:
                            break
                        raw.write(chunk)
                        raw.flush()
                        pending += chunk
                        while b"\n" in pending:
                            line, pending = pending.split(b"\n", 1)
                            receive(line, event_offset + len(line) + 1)
                    elif proc.poll() is not None:
                        break
                if pending.strip():
                    receive(pending, event_offset + len(pending))
            # EOF alone is not process completion: a CLI may close stdout early.
            while proc.poll() is None:
                if int(stop_signal[0]):
                    return 128 + stop_signal[0], "stopped"
                if timeout is not None and time.monotonic() - started >= timeout:
                    return 124, "timeout"
                time.sleep(0.05)
            return proc.returncode, None
    finally:
        if proc is not None:
            result["terminated_pids"] = _terminate_group(proc, proc.pid, 1.0)
            result["cli_exit_code"] = proc.returncode
            result["cli_exit_signal"] = (
                -proc.returncode if proc.returncode < 0 else None
            )
            result["terminated_pids"].extend(terminate_descendants(1.0))
            result["cleanup_complete"] = True
            if proc.stdout is not None:
                proc.stdout.close()
        else:
            result["cleanup_complete"] = True


def run(args: argparse.Namespace) -> dict[str, Any]:
    # Repeated stop requests must stay handled until the terminal cleanup
    # evidence is durable, including finalization after capture has returned.
    with ExitStack() as signals:
        return _run(args, signals)


def _run(args: argparse.Namespace, signals: ExitStack) -> dict[str, Any]:
    if args.cleanup_confirmation is not None:
        raise ValueError("--cleanup-confirmation requires stop")
    if args.cwd is None or args.prompt_file is None or args.profile is None:
        raise ValueError("--profile, --cwd and --prompt-file are required")
    if args.run_dir is None and args.out is None:
        raise ValueError("--run-dir or --out is required")
    if args.timeout is not None and (
        not math.isfinite(args.timeout) or args.timeout <= 0
    ):
        raise ValueError("--timeout must be finite and positive")
    cwd = args.cwd.resolve(strict=True)
    if not cwd.is_dir():
        raise ValueError("--cwd is not a directory")
    try:
        read_dirs = sorted({str(path.resolve(strict=True)) for path in args.read_dir})
    except (OSError, RuntimeError) as exc:
        raise ValueError("--read-dir must name an existing directory") from exc
    if any(not Path(path).is_dir() for path in read_dirs):
        raise ValueError("--read-dir must name an existing directory")
    settings = resolve(args.profile)
    agent = settings["agent"]
    output_schema = (
        OutputSchema(args.json_schema, agent=agent)
        if args.json_schema is not None
        else None
    )
    prompt = (
        sys.stdin.buffer.read()
        if args.prompt_file == "-"
        else Path(args.prompt_file).read_bytes()
    )
    prompt.decode("utf-8")
    home_variable, home = private_runtime_home(cwd, agent)
    if agent == "codex":
        settings["sqlite_home"] = str(private_sqlite_home(cwd, home))
        settings["log_dir"] = str(home / "log")
    branch = branch_at(cwd)
    if args.profile == RESEARCH_KNOWLEDGE_PROFILE and (branch is not None or read_dirs):
        raise ValueError(
            "research_knowledge requires a non-Git input directory and no --read-dir"
        )
    contract = {
        "task_id": hashlib.sha256(prompt).hexdigest(),
        "cwd": str(cwd),
        "read_dirs": read_dirs,
        "branch": branch,
        "detached_head": None,
        "mode": "read-only",
        "settings": settings,
        "runtime_home": str(home),
    }
    if output_schema is not None:
        contract["json_schema_sha256"] = output_schema.sha256
    if branch == "(detached)":
        head = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=cwd,
            env=git_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode:
            raise ValueError("failed to read detached worktree HEAD")
        contract["detached_head"] = head.stdout.strip()
    run_id = str(uuid.uuid4())
    log_dir = (
        args.log_dir
        or Path(os.environ.get("XDG_STATE_HOME", str(Path.home() / ".local/state")))
        / "tennis-lab-agents/logs"
    )
    run_dir = (args.run_dir or log_dir / run_id).resolve()
    out = args.out.absolute() if args.out else run_dir / "final.md"
    files = RUN_FILES + (("output-schema.json",) if output_schema is not None else ())
    require_private_output(run_dir, files=files)
    if args.out:
        require_private_output(out)
    if args.prompt_file != "-" and out.resolve() == Path(args.prompt_file).resolve():
        raise ValueError("prompt and output paths must differ")
    if out.resolve() == DEFAULT_CONFIG.resolve():
        raise ValueError("config and output paths must differ")
    if args.json_schema is not None and out.resolve() == args.json_schema.resolve():
        raise ValueError("schema and output paths must differ")
    if out.parent.resolve() == run_dir and out.name != "final.md":
        raise ValueError("output inside --run-dir must be named final.md")
    final = run_dir / "final.md"
    run_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    with (run_dir / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        events = Events(agent, settings["selected"], None, output_schema)
        result: dict[str, Any] = {
            "schema_version": VERSION,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "contract": contract,
            "prompt_sha256": hashlib.sha256(prompt).hexdigest(),
            "final_path": str(final),
            "output_path": str(out),
            "result": "running",
            "turn_end_reason": None,
            "exit_code": None,
            "task_success": None,
            "cli_exit_code": None,
            "cli_exit_signal": None,
            "runner": process_identity(os.getpid()),
            "process": None,
            "agent_spawned": False,
            "terminated_pids": [],
            "cleanup_complete": False,
            "started_at": time.time(),
            "finished_at": None,
            "error": None,
        }

        def save() -> None:
            result["runtime"] = events.snapshot()
            write_json(run_dir / "result.json", result)

        (run_dir / "prompt.md").write_bytes(prompt)
        schema_path = (
            run_dir / "output-schema.json" if output_schema is not None else None
        )
        if schema_path is not None:
            assert output_schema is not None
            schema_path.write_bytes(output_schema.raw)
        env = {
            k: v
            for k, v in checkout_environment(os.environ).items()
            if k not in EXCLUDED_ENV
        }
        removed_environment_keys = sorted(os.environ.keys() - env.keys())
        env[home_variable] = str(home)
        if agent == "codex":
            env["CODEX_SQLITE_HOME"] = settings["sqlite_home"]
        env.update(
            AGENT_RUNTIME_RUN_DIR=str(run_dir),
            AGENT_RUNTIME_TASK_ID=contract["task_id"],
        )
        status: int = 1
        reason: str | None = "invalid_output"
        try:
            require_capacity()
            save()
            enable_child_subreaper()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.unlink(missing_ok=True)
            cmd = command(
                settings,
                cwd,
                final,
                read_dirs,
                schema_path,
            )
            if args.profile == RESEARCH_KNOWLEDGE_PROFILE:
                # Older CLIs can silently ignore an unknown --settings key.
                try:
                    version = subprocess.run(
                        [cmd[0], "--version"],
                        cwd=cwd,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=True,
                        timeout=10,
                    )
                except subprocess.SubprocessError as exc:
                    raise ValueError(
                        "cannot verify Claude Code version for research_knowledge"
                    ) from exc
                match = re.fullmatch(
                    r"(\d+)\.(\d+)\.(\d+) \(Claude Code\)", version.stdout.strip()
                )
                if match is None or tuple(map(int, match.groups())) < (2, 1, 333):
                    raise ValueError(
                        "research_knowledge requires Claude Code 2.1.333 or later"
                    )
            write_json(
                run_dir / "invocation.json",
                {
                    "schema_version": VERSION,
                    "contract": contract,
                    "argv": cmd,
                    "removed_environment_keys": removed_environment_keys,
                },
            )
            status, reason = capture(
                cmd, cwd, env, run_dir, result, save, events, args.timeout, signals
            )
            if reason is None and status < 0:
                reason = "cli_signal"
                result["error"] = f"CLI terminated by signal {-status}"
            if reason is None:
                reason = "cli_error" if status else "invalid_output"
                if events.invalid_structured_output:
                    reason = "invalid_output"
                elif events.failed:
                    raw_errors = json.dumps(events.errors).lower()
                    reason = (
                        "usage_limit"
                        if any(
                            s in raw_errors
                            for s in (
                                "quota",
                                "usage limit",
                                "rate_limit",
                                "rate limit",
                            )
                        )
                        else "runtime_error"
                    )
                if status == 0 and not events.failed:
                    events.validate(final)
                    reason = "metadata_error"
                    events.evidence(home, cwd, None)
                    if result["terminated_pids"]:
                        reason, status = "descendants_reaped", 1
                    else:
                        if out != final:
                            out.write_bytes(final.read_bytes())
                        reason = "completed"
                if reason != "completed" and status == 0:
                    status = 1
                if reason == "cli_error":
                    with (run_dir / "stderr.log").open("rb") as stderr:
                        stderr_head = (
                            stderr.read(1024).decode("utf-8", errors="replace").strip()
                        )
                    result["error"] = (
                        f"CLI exited with status {status}; stderr: {stderr_head or '(empty)'}"
                    )
        except CapacityError as exc:
            status, reason = REFUSED, "capacity_blocked"
            result["cleanup_complete"] = True
            result["error"] = str(exc)
        except FileNotFoundError:
            status, reason = 127, "startup_failed"
            result["error"] = "required executable or runtime file is missing"
        except EvidenceError as exc:
            status, reason = 1, "metadata_error"
            result["error"] = str(exc)
        except (ValueError, OSError, RuntimeError) as exc:
            status = 1
            result["error"] = str(exc)
        if result["process"] is not None and not result["cleanup_complete"]:
            status, reason = 1, "cleanup_failed"
        # Keep whatever runtime evidence exists even on interruption/CLI failure.
        if reason not in {"completed", "capacity_blocked"} and events.session:
            try:
                events.evidence(home, cwd, None)
            except (ValueError, OSError) as exc:
                result["evidence_error"] = str(exc)
        result.update(
            result="completed" if reason == "completed" else "failed",
            turn_end_reason=reason,
            exit_code=status if status >= 0 else 128 - status,
            finished_at=time.time(),
        )
        save()
        print(
            f"research_run: agent={agent} mode=read-only"
            + (f" profile={args.profile}" if args.profile else "")
            + f" model={settings['selected']['model']} effort={settings['selected']['effort']} reason={reason}",
            file=sys.stderr,
        )
        if result["error"]:
            message = (
                result["error"]
                if reason == "capacity_blocked"
                else "empty final message"
                if "empty final message" in result["error"]
                else "inspect local result.json and stderr.log for details"
            )
            print("research_run: " + message, file=sys.stderr)
        return result


def live(identity: dict[str, Any] | None) -> bool:
    return identity is not None and process_identity(identity["pid"]) == identity


def validate_cleanup_confirmation(
    confirmation: dict[str, Any], result: dict[str, Any]
) -> None:
    if (
        type(confirmation.get("schema_version")) is not int
        or confirmation["schema_version"] != VERSION
        or set(confirmation)
        != {
            "schema_version",
            "run_id",
            "runner",
            "process",
            "cleanup_complete",
            "evidence",
        }
        or any(
            confirmation[key] != result[key] for key in ("run_id", "runner", "process")
        )
        or confirmation["cleanup_complete"] is not True
        or not isinstance(confirmation["evidence"], str)
        or not confirmation["evidence"].strip()
    ):
        raise ValueError("supervisor cleanup confirmation does not match this run")


def stop_lost_runner(path: Path, confirmation_path: Path | None) -> dict[str, Any]:
    with (path.parent / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = read_json(path)
        if live(result["runner"]):
            raise ValueError("runner is still alive; use ordinary stop")
        if result["result"] != "running" and not result.get("runner_lost"):
            raise ValueError("cleanup confirmation requires a lost runner")
        confirmation = (
            read_json(confirmation_path)
            if confirmation_path is not None
            else result.get("cleanup_confirmation")
        )
        if confirmation is not None:
            validate_cleanup_confirmation(confirmation, result)
        identity = result["process"]
        if (
            confirmation is not None
            and identity is not None
            and (live(identity) or _live_group_members(identity["pid"]))
        ):
            raise ValueError(
                "supervisor cleanup confirmation conflicts with live agent processes"
            )
        if identity is not None:
            if live(identity):
                result["terminated_pids"] = sorted(
                    set(
                        result["terminated_pids"]
                        + _terminate_group(None, identity["pid"], 1.0)
                    )
                )
            elif process_identity(identity["pid"]) is not None or _live_group_members(
                identity["pid"]
            ):
                raise ValueError(
                    "orphaned process identity cannot be verified; supervisor reconciliation required"
                )
        # Losing the subreaper also loses proof about tools in other sessions.
        # An empty CLI group alone does not prove cleanup.
        result.update(
            result="failed",
            runner_lost=True,
            turn_end_reason="cleanup_failed",
            exit_code=1,
            finished_at=result["finished_at"] or time.time(),
            error="runner was lost; descendant cleanup requires supervisor confirmation",
            cleanup_complete=confirmation is not None,
        )
        if confirmation is not None:
            result["cleanup_confirmation"] = confirmation
            result.update(
                turn_end_reason="stopped",
                exit_code=143,
                error="runner was lost; supervisor confirmed descendant cleanup",
            )
        write_json(path, result)
        return result


def inspect_or_stop(args: argparse.Namespace) -> dict[str, Any]:
    if args.run_dir is None:
        raise ValueError("status/stop requires --run-dir")
    if args.action != "stop" and args.cleanup_confirmation is not None:
        raise ValueError("--cleanup-confirmation requires stop")
    path = args.run_dir.resolve() / "result.json"
    result = read_json(path)
    if result["contract"]["settings"]["profile"] not in PROFILES:
        raise ValueError("expected a research run")
    if args.action == "stop" and result["result"] == "running":
        if live(result["runner"]):
            if args.cleanup_confirmation is not None:
                raise ValueError("cleanup confirmation requires a lost runner")
            os.kill(result["runner"]["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                result = read_json(path)
                if result["result"] != "running":
                    break
                time.sleep(0.1)
            else:
                raise ValueError(
                    "runner did not acknowledge stop; inspect local processes"
                )
        else:
            result = stop_lost_runner(path, args.cleanup_confirmation)
    elif args.action == "stop" and result.get("runner_lost"):
        result = stop_lost_runner(path, args.cleanup_confirmation)
    elif args.cleanup_confirmation is not None:
        raise ValueError("cleanup confirmation requires a lost runner")
    summary = public_summary(result)
    summary.update(
        runner_alive=live(result["runner"]),
        agent_alive=live(result["process"]),
        agent_group_alive=bool(
            result["process"] and _live_group_members(result["process"]["pid"])
        ),
    )
    return summary


def main() -> int:
    os.umask(0o077)
    args = parser().parse_args()
    try:
        if args.action in {"status", "stop"}:
            print(json.dumps(inspect_or_stop(args), sort_keys=True))
            return 0
        result = run(args)
        print(json.dumps(public_summary(result), sort_keys=True))
        return int(result["exit_code"])
    except OSError:
        print(
            "research_run: runner input/state unavailable; inspect local paths and permissions",
            file=sys.stderr,
        )
        return 2
    except (ValueError, KeyError) as exc:
        print(f"research_run: {exc}", file=sys.stderr)
        return 2
