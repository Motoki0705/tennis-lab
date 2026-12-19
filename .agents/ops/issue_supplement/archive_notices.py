"""Verify archived notification content and references without issuing notifications."""

from __future__ import annotations

import re
from html import escape
from typing import Any

from lib.json_values import digest, nonempty, number, object_value

_BOARD = re.compile(r"board:[0-9a-f]{32}")
_DETAILS = {
    "question": ("question", "resume_condition"),
    "agreement": ("change", "impact", "answers"),
    "impact": (
        "result",
        "decision",
        "affected",
        "next_action",
        "achievements",
        "remaining",
    ),
    "completion": ("achievements", "remaining", "artifacts"),
}
_LABELS = {
    "question": "判断してほしいこと",
    "resume_condition": "再開条件",
    "change": "決まったこと・変更",
    "impact": "影響",
    "result": "結果",
    "decision": "親の判断",
    "affected": "影響する作業",
    "next_action": "次の一手",
    "achievements": "達成内容",
    "remaining": "未達・残件",
    "artifacts": "成果物",
}


def _text(value: Any) -> str:
    text = nonempty(value, "notification text")
    if len(text) > 60_000:
        raise ValueError("notification text too long")
    return text


def _strings(value: Any, *, empty: bool = False) -> None:
    if not isinstance(value, list) or (not empty and not value):
        raise ValueError("invalid notification list")
    for item in value:
        _text(item)
    if len(set(value)) != len(value):
        raise ValueError("duplicate notification entry")


def _expected_text(spec: dict[str, Any]) -> str:
    """Only the original escaping, field order and line breaks bind the visible text."""
    if (
        set(spec)
        != {
            "schema_version",
            "key",
            "kind",
            "summary",
            "evidence",
            "resolves",
            "details",
        }
        or number(spec["schema_version"]) != 1
    ):
        raise ValueError("unknown notification schema")
    kind, key = spec["kind"], _text(spec["key"])
    if (
        kind not in _DETAILS
        or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", key)
        or (kind == "completion") != (key == "completion")
        or (kind == "question" and spec["resolves"])
    ):
        raise ValueError("invalid notification kind or key")
    _text(spec["summary"])
    _strings(spec["evidence"])
    _strings(spec["resolves"], empty=True)
    details = object_value(spec["details"])
    if set(details) != set(_DETAILS[kind]):
        raise ValueError("invalid notification details")
    parts = [escape(spec["summary"], quote=False)]
    for name in _DETAILS[kind]:
        value = details[name]
        if name == "answers":
            if not isinstance(value, list) or not value:
                raise ValueError("missing notification answers")
            for answer in value:
                if set(object_value(answer)) != {"source", "quote"}:
                    raise ValueError("invalid notification answer")
                _text(answer["source"])
                _text(answer["quote"])
                parts.append(
                    f"回答の原文（{escape(answer['source'], quote=False)}）:\n"
                    + "\n".join(
                        "> " + escape(line, quote=False)
                        for line in answer["quote"].splitlines()
                    )
                )
            continue
        if name in {"affected", "achievements", "remaining", "artifacts"}:
            _strings(
                value,
                empty=name == "remaining"
                or (name == "achievements" and kind == "impact"),
            )
            if name == "artifacts" and any(not v.startswith("https://") for v in value):
                raise ValueError("invalid notification artifact URL")
            value = " / ".join(value) or "なし"
        else:
            _text(value)
        parts.append(f"{_LABELS[name]}: " + escape(value, quote=False))
    refs = [ref for ref in spec["resolves"] if _BOARD.fullmatch(ref)]
    if refs:
        parts.append(
            "回答済みの掲示板の質問\n" + "\n".join(f"- `{ref}`" for ref in refs)
        )
    parts.append("証拠:\n" + "\n".join(f"- {v}" for v in spec["evidence"]))
    return _text("\n\n".join(parts))


def validate_notice(data: dict[str, Any], body: str, first: str) -> None:
    common = {"parent", "event", "key", "notification_sha256"}
    if data["event"] == "notification_record":
        spec = object_value(data["notification"])
        if (
            set(data) != common | {"notification"}
            or data["key"] != spec["key"]
            or data["notification_sha256"] != digest(spec)
            or body != first + "\n\n" + _expected_text(spec)
        ):
            raise ValueError("invalid archived notification")
    else:
        nonempty(data["record_url"], "notification record URL")
        if (
            set(data) != common | {"record_url", "body_sha256"}
            or not re.fullmatch(r"[0-9a-f]{64}", data["notification_sha256"])
            or not body.startswith(first + "\n\n")
            or data["body_sha256"] != digest(body[len(first) + 2 :])
        ):
            raise ValueError("invalid notification display")


def validate_links(records: dict[str, tuple[int, dict[str, Any]]]) -> None:
    """References use the actual issue number and global GitHub comment order."""
    saved = {
        url: data
        for url, (_, data) in records.items()
        if data.get("event") == "notification_record"
    }
    earlier: set[str] = set()
    questions: set[str] = set()
    for url, (_, data) in sorted(records.items(), key=lambda item: item[1][0]):
        if data.get("event") == "notification_record":
            spec = data["notification"]
            if not earlier.issuperset(spec["evidence"]):
                raise ValueError("missing or later notification evidence")
            if any(
                key not in questions and not _BOARD.fullmatch(key)
                for key in spec["resolves"]
            ):
                raise ValueError("notification resolves an unknown question")
            if spec["kind"] == "question":
                questions.add(data["key"])
        if (
            data.get("completion_ref")
            and saved.get(data["completion_ref"], {}).get("key") != "completion"
        ):
            raise ValueError("missing completion record")
        if data.get("event") == "notification":
            ref = data["record_url"]
            linked = saved.get(ref)
            if (
                linked is None
                or linked["key"] != data["key"]
                or linked["notification_sha256"] != data["notification_sha256"]
                or digest(
                    _expected_text(linked["notification"])
                    + f"\n\n[判断・通知の保存記録]({ref})"
                )
                != data["body_sha256"]
            ):
                raise ValueError("notification differs from its archived record")
        earlier.add(url)
