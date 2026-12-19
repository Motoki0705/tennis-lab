"""A retry notification is recoverable only before a complete, verified final."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def events_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / ".agents/ops")
    )
    return importlib.import_module("lib.agent_events")


NOTICE: dict[str, Any] = {
    "type": "error",
    "message": "Reconnecting... 2/5 (workspace routing discovery timed out)",
}
START: list[dict[str, Any]] = [
    {"type": "thread.started", "thread_id": "probe-session"},
    {"type": "turn.started"},
]
FINAL: dict[str, Any] = {
    "type": "item.completed",
    "item": {"type": "agent_message", "text": "Completed report"},
}
DONE: dict[str, Any] = {
    "type": "turn.completed",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


@pytest.mark.parametrize(
    "case",
    [
        "recovered",
        "unfinished",
        "fatal",
        "turn_failed",
        "late_error",
        "after_message",
        "before_start",
        "unknown_reason",
        "bad_counter",
    ],
)
def test_reconnection_requires_ordered_completion(
    events_module: Any, case: str
) -> None:
    notice = dict(NOTICE)
    if case == "unknown_reason":
        notice["message"] = "Reconnecting... 2/5 (unknown failure)"
    if case == "bad_counter":
        notice["message"] = (
            "Reconnecting... 6/5 (workspace routing discovery timed out)"
        )
    errors: list[dict[str, Any]] = (
        [{"type": "turn.failed", "error": {"message": "fatal"}}]
        if case == "turn_failed"
        else (
            [{"type": "error", "message": "authentication failed"}]
            if case == "fatal"
            else [notice]
        )
    )
    sequence: list[dict[str, Any]] = START + errors + [FINAL, DONE]
    if case == "unfinished":
        sequence = START + errors
    elif case == "late_error":
        sequence = START + [FINAL, DONE] + errors
    elif case == "after_message":
        sequence = START + [FINAL] + errors + [DONE]
    elif case == "before_start":
        sequence = errors + START + [FINAL, DONE]
    events = events_module.Events("codex", {"model": "fixture", "effort": "max"}, None)
    for event in sequence:
        events.feed(json.dumps(event).encode())
    assert events.failed is (case != "recovered")
    assert events.errors == errors  # Original diagnostics never disappear.
