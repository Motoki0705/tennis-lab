"""Compare the complete publication checks with the former linear search."""

from __future__ import annotations

import importlib
import random
import re
import unicodedata
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest


def strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, entry in value.items():
            yield from strings(key)
            yield from strings(entry)
    elif isinstance(value, (list, tuple)):
        for entry in value:
            yield from strings(entry)


def test_guard_matches_linear_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / ".agents/ops")
    )
    board = importlib.import_module("board.safety")
    worker = importlib.import_module("worker_status.safety")
    randomizer = random.Random(3734)
    # Exercise overlapping trie paths, Unicode, a one-character secret and a
    # separately decoded board session. Environment-only values affect text().
    literals = {"helen", "hers", "shells", "ell", "Σ", "共通子", ""} | {
        f"shared-{n:03d}-suffix" for n in range(60)
    }
    sessions = {"board-session", "private-session", "Ω"} | {
        f"conversation-{n:03d}" for n in range(50)
    }
    text_env = {"private-session", "environment-only-value"}
    parents = {
        str(i): {"session": f"codex:{value}"} for i, value in enumerate(sessions)
    }
    env = {"CODEX_SESSION_ID": "private-session", "OTHER": "environment-only-value"}
    guard = worker.Guard(parents, env)
    guard.remember(*literals)
    credential = re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9_-]{20,})\b"
        r"|\b(?:token|password|secret|api[_-]?key)\s*[:=]",
        re.IGNORECASE,
    )

    def legacy_public(value: Any) -> bool:
        for item in strings(value):
            if any(secret in item for secret in sessions) or board.SESSION_TOKEN.search(
                item
            ):
                return False
            literal = board._path_view(item)
            try:
                normalized = unicodedata.normalize("NFKC", board.decoded_text(literal))
            except ValueError:
                return False
            if board.SESSION_TOKEN.search(normalized) or any(
                secret in normalized for secret in sessions
            ):
                return False
            if any(
                board.ABSOLUTE_PATH.search(view) or view.strip().strip("\"'`") == "/"
                for view in (literal, normalized)
            ):
                return False
            if any(
                unicodedata.category(char).startswith("C") and char not in "\n\t"
                for char in item
            ):
                return False
        return True

    def legacy_check(value: Any) -> bool:
        return legacy_public(value) and not any(
            credential.search(item)
            or any(secret and secret in item for secret in literals | sessions)
            for item in strings(value)
        )

    def legacy_text(value: str, limit: int, first_line: bool) -> dict[str, Any]:
        shown = value.split("\n", 1)[0] if first_line else value
        prefix = board.truncate(shown, limit)
        if any(value_in_env in value for value_in_env in text_env) or not (
            legacy_check(value) and legacy_check(prefix)
        ):
            return {"status": "hidden", "text": None, "truncated": False}
        return {
            "status": "visible",
            "text": prefix,
            "truncated": len(prefix) < len(shown),
        }

    def compare(value: str, limit: int = 300, first_line: bool = False) -> None:
        for item in (value, {"安全": ["", (None, {value: "行"})]}, [{"行": [value]}]):
            if legacy_public(item):
                board.public(item, parents, env)
            else:
                with pytest.raises(board.BoardError):
                    board.public(item, parents, env)
            if legacy_check(item):
                guard.check(item)
            else:
                with pytest.raises(worker.StatusError, match="^unsafe_public_field$"):
                    guard.check(item)
        assert guard.text(value, limit=limit, first_line=first_line) == legacy_text(
            value, limit, first_line
        )

    for value in (
        "",
        "hers at the start",
        "at the end: shells",
        "shelhelen",
        "her shell",
        "Quiet Σ",
        "Ω is private",
        "共通子の要約",
        "Shared-007-suffix",
        "shared-006-suffix",
        "％62oard-session",
        "conversatio%6e-011",
        "private-session",
        "SESSION_ID=3",
        "ｓｅｓｓｉｏｎ＿ｉｄ＝３",
        "look github_pat_abc",
        "Password = x",
        "read\nprivate-session",
        "environment-only-value",
        "Use `start`/`stop`.",
        " / 文書",
        "escaped %252525252f",
        "https://example.test",
        "相対/文書",
        "encoded %2Fhome/x",
        "allowed\n\t",
        "control\r",
        "Unicode\u200bformat",
    ):
        compare(value, limit=2, first_line=True)
    assert guard.text(None) == {
        "status": "unavailable",
        "text": None,
        "truncated": False,
    }

    for n in range(80):
        # Search immediately after adding a literal and across index rebuilds.
        added = f"new-owner-{n:02d}"
        literals.add(added)
        guard.remember(added, added, "")
        alphabet = "abhersol 共通子Σ．\n\t:/_"
        sample = "".join(randomizer.choices(alphabet, k=randomizer.randrange(60)))
        compare(sample + added, randomizer.randrange(70))
        compare(sample, randomizer.randrange(60), first_line=bool(n % 2))
