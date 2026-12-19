"""Launch a manually operated agy TUI with a terminal-bound label lifecycle."""

from __future__ import annotations

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FrameType
from typing import Any

from lib.agy_session import (
    AGY_LAUNCH_ENV,
    AgyExcluded,
    AgyVerificationError,
    interactive_options,
)
from lib.opsproc import process_identity
from lib.state_files import write_json_atomic
from runtime.context import checkout_environment

from .client import Herdr
from .coordination import locked, owner_token, pane_record, read_record, state_root
from .service import TOKEN_KEYS, clear_inbox

HOOK_ENTRY_ENV = "TENNIS_LAB_AGY_HOOK_ENTRY"
HERE = Path(__file__).resolve().parent


def clear_after_exit(
    env: Mapping[str, str], terminal: str, process: dict[str, Any]
) -> None:
    """Fence cleanup by the original terminal and exited process generation."""
    client = Herdr(env)
    pane = client.pane()
    if pane["terminal_id"] != terminal:
        return
    scope = owner_token(client.socket_path())
    path = pane_record(state_root(env) / "herdr-labels", scope, terminal)
    with locked(path.with_suffix(".lock")):
        record = read_record(path)
        if (
            record is None
            or record.get("processes")
            != [{"pid": process["pid"], "start": process["start_ticks"]}]
            or record.get("state") != "active"
        ):
            return

        def check() -> None:
            if (
                process_identity(process["pid"]) == process
                or read_record(path) != record
            ):
                raise ValueError("cannot clear a live or replaced agy display")

        check()
        pane = client.pane()
        if pane["terminal_id"] != terminal:
            return
        if pane.get("tokens", {}).get("tl_engine") == "agy":
            pane = clear_inbox(client, pane, check)
            client.publish(
                pane,
                agent=pane.get("agent"),
                display=None,
                tokens=dict.fromkeys(TOKEN_KEYS, ""),
                validate=check,
            )
        write_json_atomic(path, {**record, "state": "ended"})


def _display_settings(
    options: Sequence[tuple[str, str | None]], entry: Path
) -> dict[str, Any]:
    existing = next(
        (value for name, value in reversed(options) if name == "settings"), None
    )
    settings = (
        json.loads(
            existing
            if existing.lstrip().startswith("{")
            else Path(existing).read_text()
        )
        if existing
        else {}
    )
    if not isinstance(settings, dict):
        raise ValueError("agy launch settings must be a JSON object")
    settings["statusLine"] = {
        "type": "command",
        "command": shlex.join([str(entry), "--hook=status-line"]),
        "stack_with_default": True,
    }
    return settings


def launch(args: Sequence[str], env: dict[str, str]) -> int:
    options = tuple(interactive_options(args))
    terminal = Herdr(env).pane()["terminal_id"] if env.get("HERDR_ENV") == "1" else None
    entry = HERE / "agy-lead.sh"
    env[AGY_LAUNCH_ENV] = "1"
    env[HOOK_ENTRY_ENV] = str(entry)
    agent: subprocess.Popen[bytes] | None = None

    def forward(number: int, _frame: FrameType | None) -> None:
        # The foreground process group already receives terminal SIGINT.
        if agent is not None and number != signal.SIGINT:
            agent.send_signal(number)

    with TemporaryDirectory(prefix="agy-lead-") as temp:
        workspace = Path(temp) / "board-hook"
        (workspace / ".agents").mkdir(parents=True)
        shutil.copyfile(HERE / "agy_board_hooks.json", workspace / ".agents/hooks.json")
        command = [
            "agy",
            *(
                f"--{name}" if value is None else f"--{name}={value}"
                for name, value in options
                if terminal is None or name != "settings"
            ),
            "--add-dir",
            str(workspace),
        ]
        if terminal is not None:
            config = Path(temp) / "settings.json"
            config.write_text(
                json.dumps(_display_settings(options, entry)), encoding="utf-8"
            )
            command.extend(["--settings", str(config)])
        handlers = {
            number: signal.signal(number, forward)
            for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        }
        try:
            # agy and the commands it starts are not this launch: drop the
            # launcher's variables and import path (see checkout_environment).
            agent = subprocess.Popen(command, env=checkout_environment(env))
            process = process_identity(agent.pid) if terminal is not None else None
            result = agent.wait()
        finally:
            for number, handler in handlers.items():
                signal.signal(number, handler)
        if terminal is not None and process is not None:
            clear_after_exit(env, terminal, process)
    return result if result >= 0 else 128 - result


def main() -> int:
    if sys.argv[1:] in (["-h"], ["--help"]):
        argparse.ArgumentParser(
            description=__doc__, usage="%(prog)s [agy arguments]"
        ).print_help()
        return 0
    try:
        return launch(sys.argv[1:], dict(os.environ))
    except (AgyExcluded, AgyVerificationError) as exc:
        print(f"agy lead launcher: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError):
        print(
            "agy lead launcher: could not start the TUI or verify display cleanup",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    from runtime.entry import require

    require()
    raise SystemExit(main())
