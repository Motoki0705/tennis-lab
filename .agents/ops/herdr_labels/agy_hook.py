"""Antigravity's manual-parent status line and PreInvocation entry points."""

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
from typing import Any

from board.display import agy_context
from board.errors import BoardError
from lib.agy_session import (
    AGY_LAUNCH_ENV,
    CONVERSATION_ENV,
    AgyExcluded,
    AgyTui,
    AgyVerificationError,
    caller_tui,
)

from herdr_labels.client import HerdrError
from herdr_labels.coordination import UnconfirmedDisplayDestination
from herdr_labels.service import agy_session_changed


def _event(
    env: dict[str, str], payload: dict[str, Any], mode: str
) -> tuple[AgyTui, str] | None:
    if env.get(AGY_LAUNCH_ENV) != "1":
        return None
    if mode == "pre-invocation":
        if payload.get("hookEventName") != "PreInvocation":
            return None
        invocation = payload.get("invocationNum")
        if type(invocation) is not int or invocation < 0:
            raise AgyVerificationError("invalid agy hook invocation number")
        if invocation != 0:
            return None
        conversation = payload.get("conversationId")
        if not conversation or conversation != env.get(CONVERSATION_ENV):
            raise AgyVerificationError(
                "agy hook conversation differs from its environment"
            )
    elif mode == "status-line":
        if env.get("HERDR_ENV") != "1":
            return None
        conversation = payload.get("conversation_id")
        if conversation != payload.get("session_id"):
            return None
    else:
        raise ValueError("unexpected agy hook")
    if not isinstance(conversation, str) or not conversation:
        return None
    try:
        tui = caller_tui()
    except AgyExcluded:
        return None
    locked = tui.conversation()
    if locked is None:
        raise AgyVerificationError(
            "agy foreground TUI is missing its conversation lock"
        )
    if locked != conversation:
        return None  # Stale event or an in-process child conversation.
    return tui, conversation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pre-invocation", "status-line"))
    mode = parser.parse_args().mode
    env = dict(os.environ)
    reply: dict[str, Any] = {}
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("expected an agy hook object")
        event = _event(env, payload, mode)
        if event is not None:
            tui, conversation = event
            if mode == "status-line":
                agy_session_changed(env, tui, conversation)
            else:
                context = agy_context(env, tui, conversation)
                if context:
                    reply = {
                        "injectSteps": [{"systemMessage": {"systemMessage": context}}]
                    }
    except UnconfirmedDisplayDestination:
        problem = "parent display destination is unconfirmed"
        if mode == "status-line":
            # Show the pending state and keep future status-line updates enabled.
            print(f"agy parent: {problem}. Run parent register.")
            return 0
    except AgyVerificationError as exc:
        problem = str(exc)  # TUI verification uses fixed diagnostics.
    except HerdrError:
        problem = "Herdr connection, command or response could not be verified"
    except BoardError:
        problem = "board state could not be verified"
    except (OSError, subprocess.SubprocessError):
        problem = "local I/O or subprocess failed"
    except (ValueError, TypeError, KeyError):
        problem = "invalid hook input or lifecycle state"
    else:
        if mode == "pre-invocation":
            print(json.dumps(reply, ensure_ascii=False))
        return 0
    print(f"agy parent hook: {problem}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    from runtime.entry import require

    require()
    raise SystemExit(main())
