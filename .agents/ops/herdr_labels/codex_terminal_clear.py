"""Receive clear and resume events from the patched Codex TUI."""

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
import subprocess
import sys
from datetime import UTC, datetime
from uuid import UUID

from board.lifecycle import deliver_held
from lib.state_files import write_json_atomic
from runtime.context import child_command

from herdr_labels.coordination import state_root
from herdr_labels.service import display_error, sync


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deliver-held", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    env = dict(os.environ)
    try:
        if args.deliver_held:
            deliveries = deliver_held(env)
            if any(row["delivery_state"] == "delivery_failed" for row in deliveries):
                raise ValueError("some held board notices could not be delivered")
            return 0
        payload = json.load(sys.stdin)
        if (
            not isinstance(payload, dict)
            or type(payload.get("version")) is not int
            or payload["version"] != 1
            or payload.get("event") not in ("clear", "resume")
        ):
            raise ValueError("expected a version 1 terminal clear or resume event")
        sid = payload.get("session_id")
        if not isinstance(sid, str) or str(UUID(sid)) != sid:
            raise ValueError(
                "terminal lifecycle requires the attached root thread UUID"
            )
        clear = payload["event"] == "clear"
        previous = payload.get("previous_session_id")
        if previous is not None and (
            not clear
            or not isinstance(previous, str)
            or str(UUID(previous)) != previous
            or previous == sid
        ):
            raise ValueError(
                "terminal clear requires a distinct prior root thread UUID"
            )
        if env.get("HERDR_ENV") != "1":
            print(json.dumps({"status": "not_configured", "reason": "outside Herdr"}))
            return 0
        # The attached root thread ID comes from the app server's response.
        # Inherited IDs may still describe the preceding conversation.
        env["CODEX_SESSION_ID"] = env["CODEX_THREAD_ID"] = sid
        result = sync(
            env,
            clear=clear,
            session_start=True,
            bind_native=True,
            previous_codex_thread=previous,
        )
        if result.get("receiver", {}).get("status") == "bound":
            # The TUI can kill the callback's entire process group after ten
            # seconds. Dispatch revalidates ownership and the current route for
            # each held row in a separate session, beyond that deadline.
            child_command("herdr-codex-terminal-clear", "--deliver-held").popen(
                env=env,
                cwd="/",
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            result["receiver"]["held_delivery"] = "scheduled"
        result.pop("pane", None)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        message = display_error(exc)
        print(f"herdr-label terminal clear: {message}", file=sys.stderr)
        try:
            write_json_atomic(
                state_root(env) / "herdr-labels/terminal-clear-error.json",
                {
                    "time": datetime.now(UTC).isoformat(),
                    "error": message,
                },
            )
        except (ValueError, OSError) as log_error:
            print(
                f"could not record terminal lifecycle error: {display_error(log_error)}",
                file=sys.stderr,
            )
        return 1


if __name__ == "__main__":
    from runtime.entry import require

    require()
    raise SystemExit(main())
