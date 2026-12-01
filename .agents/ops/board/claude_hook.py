"""Root-only Claude receiver lifecycle and unread context hooks."""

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
import sys

from lib.identity import session_identity

from board import display, receivers
from board.errors import BoardError
from board.lifecycle import deliver_held


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        payload = json.load(sys.stdin)
        event = payload.get("hook_event_name")
        if event not in {"SessionStart", "SessionEnd", "UserPromptSubmit"}:
            raise BoardError("unsupported board hook event")
        sid = payload.get("session_id")
        if not isinstance(sid, str) or not sid or payload.get("agent_id"):
            raise BoardError("board hook requires a root session")
        env = dict(os.environ)
        if env.get("CODEX_SESSION_ID") or env.get("CODEX_THREAD_ID"):
            raise BoardError("board hook cannot run in a Codex child")
        env["CLAUDE_CODE_SESSION_ID"] = sid
        session_identity(env)
        native = receivers.hook_process(env)
        if event == "SessionEnd":
            receivers.end_claude(env, native)
            return 0
        if event == "SessionStart":
            source = payload.get("source", "startup")
            if source in {"startup", "resume", "clear"}:
                if receivers.capture_claude(env, source, native):
                    deliver_held(env)
                if source == "clear":
                    return 0
            elif source != "compact":
                raise BoardError("unsupported board session source")
        context = display.context(env)
        if context:
            print(
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "hookEventName": event,
                            "additionalContext": context,
                        }
                    },
                    ensure_ascii=False,
                )
            )
        return 0
    except Exception:
        # All environment values and exception messages are private. In
        # particular JSON/OS errors can contain credentials or socket locations.
        print(
            "board hook: root receiver or board state unavailable/inconsistent",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    from runtime.entry import require

    require()
    raise SystemExit(main())
