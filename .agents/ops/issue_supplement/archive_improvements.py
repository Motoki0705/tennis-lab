"""Check the content and append order of previously published improvement records."""

from __future__ import annotations

import json
import re
from typing import Any

from issues.supplement_state import _utc_timestamp
from lib.json_values import digest, nonempty, number, object_value

PREFIX = "<!-- parent-improvement:v1 "
_SPEC_TEXT = {
    "purpose",
    "observation",
    "evidence",
    "scope",
    "out_of_scope",
    "behavior",
    "stop_conditions",
    "judgment",
    "unknowns",
    "expected_effect",
}


def _fields(value: Any, *keys: str) -> dict[str, Any]:
    obj = object_value(value)
    if set(obj) != set(keys):
        raise ValueError("invalid improvement fields")
    return obj


def _key(value: Any) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", value):
        raise ValueError("invalid improvement key")


def _sha(value: Any) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("invalid improvement digest")


def _requirements(value: Any, *, extracted: bool = False) -> None:
    if not object_value(value):
        raise ValueError("missing improvement requirements")
    for heading, text in value.items():
        nonempty(heading, "heading")
        nonempty(text, "content")
    if (
        extracted
        and not {
            "目的・背景",
            "全体のスコープ",
            "全体方針・合意事項",
            "全体の完了条件",
            "依存関係・進め方",
        }
        <= value.keys()
    ):
        raise ValueError("missing approval sections")


def _candidate(data: dict[str, Any]) -> list[str]:
    _fields(data, "source_issue", "spec", "legacy")
    number(data["source_issue"])
    spec = _fields(
        data["spec"], *_SPEC_TEXT, "schema_version", "acceptance", "unmet_acceptance"
    )
    if type(data["legacy"]) is not bool or number(spec["schema_version"]) != 1:
        raise ValueError("invalid improvement specification")
    for name in _SPEC_TEXT:
        nonempty(spec[name], name)
    for name in ("acceptance", "unmet_acceptance"):
        items = spec[name]
        if (
            not isinstance(items, list)
            or len(set(items)) != len(items)
            or (name == "acceptance" and not items)
        ):
            raise ValueError("invalid acceptance criteria")
        for item in items:
            if name == "acceptance":
                nonempty(item, name)
            else:
                _key(item)
    return [
        f"発見元: #{data['source_issue']}",
        *[f"{k}: {spec[k]}" for k in sorted(_SPEC_TEXT)],
        "受入条件:\n" + "\n".join(f"- {v}" for v in spec["acceptance"]),
        "残る必須条件: " + (", ".join(spec["unmet_acceptance"]) or "なし。"),
        "人間の実行判断: 未判断。この記録は実行承認ではありません。",
    ]


def _details(kind: str, data: dict[str, Any]) -> list[str]:
    if kind == "candidate":
        return _candidate(data)
    issue = number(data["issue"])
    if kind == "published":
        _fields(data, "issue", "mode", "draft_sha256")
        if data["mode"] not in ("created", "reference"):
            raise ValueError("unknown publication mode")
        _sha(data["draft_sha256"])
        return [
            f"後継・集約先: #{issue} ({data['mode']})",
            "起票・参照は実行開始ではありません。",
        ]
    if kind == "proposed":
        _fields(data, "issue", "generation", "created_at")
        number(data["generation"])
        _utc_timestamp(data["created_at"], "proposal created_at")
    elif kind == "extracted":
        _fields(data, "issue", "proposal", "decision_ids", "requirements")
        number(data["proposal"])
        if not object_value(data["decision_ids"]):
            raise ValueError("missing decision IDs")
        for key, sha in data["decision_ids"].items():
            _key(key)
            _sha(sha)
        _requirements(data["requirements"], extracted=True)
    elif kind == "decision":
        target = ("target",) if data.get("target") == "candidate" else ()
        _fields(
            data,
            "request_key",
            "request_sha256",
            "action",
            "issue",
            "human_confirmation",
            "reason",
            "requirements",
            "previous_decision",
            *target,
        )
        _key(data["request_key"])
        _sha(data["request_sha256"])
        if data["action"] not in {"approve", "hold", "decline", "revoke"}:
            raise ValueError("invalid improvement decision")
        if data["previous_decision"] is not None:
            _sha(data["previous_decision"])
        answer = _fields(data["human_confirmation"], "quote", "source")
        nonempty(answer["quote"], "quote")
        nonempty(answer["source"], "source")
        nonempty(data["reason"], "reason")
        _requirements(data["requirements"])
        return [
            f"人間の判断: {data['action']} / 対象 #{issue}",
            f"理由: {data['reason']}",
            "人間の元発言:\n"
            + "\n".join("> " + s for s in answer["quote"].splitlines()),
            f"出典: {answer['source']}",
            "実行状態は既存の担当・worker・成果記録を確認します。",
        ]
    else:
        raise ValueError("unknown improvement event")
    return [f"{kind}: #{issue}"]


def validate_improvement(row: dict[str, Any], body: str, issue: int) -> None:
    _fields(
        row,
        "schema_version",
        "parent",
        "key",
        "event",
        "revision",
        "previous",
        "data",
        "id",
    )
    if (
        number(row["schema_version"]) != 1
        or number(row["parent"]) != issue
        or digest({k: v for k, v in row.items() if k != "id"}) != row["id"]
    ):
        raise ValueError("invalid improvement record or digest")
    _key(row["key"])
    number(row["revision"])
    if row["previous"] is not None:
        _sha(row["previous"])
    encoded = (
        json.dumps(row, ensure_ascii=True, sort_keys=True)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )
    title = f"改善候補 I-{issue}-{row['key']} / 版 {row['revision']}"
    lines = [title, *_details(row["event"], object_value(row["data"]))]
    if body != PREFIX + encoded + " -->\n\n" + "\n\n".join(lines):
        raise ValueError("changed improvement comment")


def validate_chains(rows: list[tuple[int, dict[str, Any]]]) -> None:
    """Check predecessors and pinned decisions in comment order; accept exact retries."""
    seen: set[str] = set()
    chains: dict[str, dict[str, Any]] = {}
    for _, row in sorted(rows, key=lambda pair: pair[0]):
        if row["id"] in seen:
            continue
        seen.add(row["id"])
        key, kind, data = row["key"], row["event"], row["data"]
        chain = chains.setdefault(
            key, {"last": None, "revision": 0, "decisions": {}, "requests": set()}
        )
        if row["previous"] != chain["last"]:
            raise ValueError("broken improvement chain")
        chain["last"] = row["id"]
        if kind == "candidate":
            if (
                row["revision"] != chain["revision"] + 1
                or chain.setdefault("source", data["source_issue"])
                != data["source_issue"]
            ):
                raise ValueError("candidate revision or source changed")
            chain["revision"] = row["revision"]
        elif row["revision"] != chain["revision"]:
            raise ValueError("missing candidate revision")
        elif kind in {"published", "proposed"}:
            if kind in chain or (kind == "proposed" and "published" in chain):
                raise ValueError("duplicate improvement target")
            chain[kind] = data["issue"]
        elif kind == "decision":
            target = "proposed" if data.get("target") == "candidate" else "published"
            if (
                chain.get(target) != data["issue"]
                or data["previous_decision"] != chain.get("decision")
                or data["request_key"] in chain["requests"]
            ):
                raise ValueError("inconsistent improvement decision")
            chain["requests"].add(data["request_key"])
            chain["decisions"][row["id"]] = data
            chain["decision"] = row["id"]
        elif kind == "extracted":
            pinned = chain["decisions"].get(data["decision_ids"].get(key))
            if (
                "extracted" in chain
                or chain.get("proposed") != data["proposal"]
                or not pinned
                or pinned["action"] != "approve"
                or pinned.get("target") != "candidate"
                or pinned["issue"] != data["proposal"]
            ):
                raise ValueError("missing or inconsistent pinned approval")
            chain["extracted"] = row["id"]
