"""Read-only guard against editing Issues with recorded execution decisions."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from lib.json_values import digest, nonempty, number, object_value

from .archive_improvements import PREFIX as IMPROVEMENT_PREFIX
from .archive_improvements import validate_improvement
from .archive_notices import validate_notice

PREFIX = "<!-- issue-start-judgement:v1 "
SESSION_PREFIX = "<!-- parent-session:v1 "
REQUIREMENTS = {"purpose", "scope", "behavior", "acceptance"}
DETAIL_KEYS = {
    "disposition",
    "rationale",
    "facts",
    "missing_information",
    "resume_condition",
    "next_action",
    "sources",
    "target_parent",
}


def read_json(text: str) -> Any:
    from lib.state_files import unique_object

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON value: {value}")

    return json.loads(
        text, object_pairs_hook=unique_object, parse_constant=reject_constant
    )


def _validate_comments(value: Any, *, ignored: bool = False) -> None:
    if not isinstance(value, list):
        raise ValueError("missing comment records")
    text = "reason" if ignored else "login"
    ids = []
    for item in value:
        if set(object_value(item)) != {"id", text, "sha256"}:
            raise ValueError("invalid comment record")
        ids.append(number(item["id"]))
        nonempty(item[text], text)
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("invalid comment digest")
    if len(set(ids)) != len(ids) or (not ignored and ids != sorted(ids)):
        raise ValueError("duplicate or unordered comment records")


def _validate_basis(event: dict[str, Any], repo: str, issue: int) -> None:
    required = {
        "parent",
        "event",
        "basis",
        "basis_sha256",
        "generation",
        "revision",
        "inputs",
        "ignored_comments",
    }
    if not required <= event.keys() or event.keys() - required - {
        "body",
        "improvement_approval",
        "acceptance_snapshot",
    }:
        raise ValueError("malformed execution record")
    number(event["generation"])
    number(event["revision"])
    basis = object_value(event["basis"])
    inputs = object_value(event["inputs"])
    if (
        set(basis)
        != REQUIREMENTS
        | {
            "schema_version",
            "kind",
            "rationale",
            "sources",
            "input_sha256",
            "policy_version",
        }
        or number(basis["schema_version"]) != 1
        or basis["kind"] != "autonomous_decision"
        or basis["policy_version"] != "autonomous-start/v1"
        or event["basis_sha256"] != digest(basis)
    ):
        raise ValueError("invalid execution basis or digest")
    for key in REQUIREMENTS | {"rationale"}:
        nonempty(basis[key], key)
    sources = basis["sources"]
    if (
        not isinstance(sources, list)
        or not sources
        or len(set(sources)) != len(sources)
    ):
        raise ValueError("missing or duplicate execution sources")
    for source in sources:
        nonempty(source, "source")
    if (
        set(inputs)
        != {"schema_version", "repo", "parent_issue", "issue", "comments", "context"}
        or number(inputs["schema_version"]) != 1
        or inputs["repo"] != repo.casefold()
        or number(inputs["parent_issue"]) != issue
        or basis["input_sha256"] != digest(inputs)
    ):
        raise ValueError("invalid execution inputs or digest")
    object_value(inputs["issue"])
    object_value(inputs["context"])
    _validate_comments(inputs["comments"])
    _validate_comments(event["ignored_comments"], ignored=True)


def session_record(body: str, repo: str, issue: int) -> dict[str, Any]:
    """Validate the archived v1 marker before deciding whether it blocks edits."""
    first, _, rest = body.partition("\n")
    first = first.rstrip("\r")
    if not first.startswith(SESSION_PREFIX) or not first.endswith(" -->"):
        raise ValueError("unknown session marker")
    event = object_value(read_json(first[len(SESSION_PREFIX) : -4]))
    if number(event["parent"]) != issue:
        raise ValueError("mismatched issue")
    kind = nonempty(event["event"], "event")
    if kind != event["event"]:
        raise ValueError("invalid event name")
    if "comment_inputs" in event or kind == "agreement_comments":
        _validate_comments(event["comment_inputs"])
    if kind in {"agreed", "proposal_agreed"}:
        agreement = object_value(event["agreement"])
        if set(agreement) != REQUIREMENTS | {"human_confirmation"}:
            raise ValueError("incomplete agreement")
        for key, value in agreement.items():
            nonempty(value, key)
        if event["agreement_sha256"] != digest(agreement):
            raise ValueError("invalid agreement digest")
        if "requirements_sha256" in event and not re.fullmatch(
            r"[0-9a-f]{64}", event["requirements_sha256"]
        ):
            raise ValueError("invalid requirements digest")
    elif kind == "execution_basis":
        _validate_basis(event, repo, issue)
    elif kind == "agreement_comments":
        if set(event) != {
            "parent",
            "event",
            "agreement_sha256",
            "revision",
            "classification_revision",
            "comment_inputs",
            "ignored_comments",
        } or not re.fullmatch(r"[0-9a-f]{64}", event["agreement_sha256"]):
            raise ValueError("invalid agreement comment classification")
        number(event["revision"])
        number(event["classification_revision"])
        _validate_comments(event["ignored_comments"], ignored=True)
    elif kind == "basis_revoked":
        number(event["generation"])
        number(event["revision"])
        nonempty(event["reason"], "revocation reason")
    elif kind in {"notification", "notification_record"}:
        validate_notice(event, body, first)
    elif kind == "note":
        number(event["generation"])
        text = nonempty(rest, "note")
        if (
            set(event) != {"parent", "event", "generation", "body_sha256"}
            or not body.startswith(first + "\n\n")
            or len(text) > 60_000
            or re.search(r"<!--|-->|parent-(?:session|review):", text, re.IGNORECASE)
            or event["body_sha256"] != digest(text)
        ):
            raise ValueError("invalid note or digest")
    return event


def record_key(data: dict[str, Any]) -> str:
    """Use archived logical identities, preserving pre-revision records as-is."""
    if "detail_sha256" in data and "event" not in data:
        return digest(["judgement", data.get("revision", data["detail_sha256"])])
    kind = data["event"]
    fields = {
        "checking": ("revision",),
        "agreed": ("revision",),
        "execution_basis": ("revision",),
        "basis_revoked": ("revision",),
        "proposal_agreed": ("revision", "source"),
        "proposal_pending": ("source",),
        "proposal_received": ("source",),
        "agreement_comments": (
            "agreement_sha256",
            "revision",
            "classification_revision",
        ),
        "assigned": ("generation",),
        "note": ("generation", "body_sha256"),
        "child_stopped": ("child", "operation"),
        "child_resumed": ("child", "operation"),
    }.get(kind, ())
    if kind in {"notification", "notification_record"}:
        fields = (
            ("key", "notification_sha256")
            if data.get("key") == "completion"
            else ("key",)
        )
    identity = (
        {k: data[k] for k in fields}
        if fields and all(k in data for k in fields)
        else data
    )
    return digest(["session", kind, identity])


def other_record(body: str, issue: int) -> dict[str, Any] | None:
    """Only validated historical comments can serve as notification evidence."""
    line = body.partition("\n")[0].rstrip("\r")
    review = line.startswith("<!-- parent-review:")
    if not review and not line.startswith("<!-- parent-improvement:"):
        return None
    prefix = "<!-- parent-review:v1 " if review else IMPROVEMENT_PREFIX
    if not line.startswith(prefix) or not line.endswith(" -->"):
        raise ValueError("invalid evidence marker")
    data = object_value(read_json(line[len(prefix) : -4]))
    parent = data.get("parent_issue", data.get("parent"))
    if review:
        if number(data["schema_version"]) not in (1, 2) or data["kind"] not in {
            "result",
            "resolution",
            "pending",
            "adoption",
            "evidence",
            "broad_review",
        }:
            raise ValueError("invalid review marker")
        if parent is None and isinstance(data.get("request"), dict):
            parent = data["request"].get("parent_issue")
        if (
            not (parent is None and data["kind"] == "pending")
            and number(parent) != issue
        ):
            raise ValueError("marker belongs to a different issue")
    else:
        validate_improvement(data, body, issue)
    return data


def comment_body(
    repo: str, issue: int, detail: Mapping[str, Any], *, revision: int | None = None
) -> str:
    payload = {
        "schema_version": 1,
        "repo": repo.casefold(),
        "issue": issue,
        "detail": dict(detail),
        "detail_sha256": digest(detail),
    }
    if revision is not None:
        payload["revision"] = number(revision)
    first = (
        PREFIX
        + json.dumps(payload, ensure_ascii=True, sort_keys=True)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        + " -->"
    )
    target = detail["target_parent"]
    return (
        first
        + "\n\n## 自律着手の判定\n\n"
        + "\n\n".join(
            [
                f"判定: {detail['disposition']}",
                f"管理先: #{target}" if target is not None else "管理先: 対象外",
                f"理由: {detail['rationale']}",
                "確認事実:\n" + "\n".join(f"- {s}" for s in detail["facts"]),
                "不足情報: " + (" / ".join(detail["missing_information"]) or "なし"),
                f"再開条件: {detail['resume_condition']}",
                f"次の対応: {detail['next_action']}",
                "出典:\n" + "\n".join(f"- {s}" for s in detail["sources"]),
                "この記録は着手可否の判断です。人間の要件合意は記録しません。",
            ]
        )
    )


def judgement_record(
    comment: Mapping[str, Any], login: str, repo: str, issue: int
) -> dict[str, Any]:
    item = comment_snapshot(comment)
    if item["login"] != login or not item["body"].startswith(PREFIX):
        raise ValueError("invalid judgement")
    first = item["body"].splitlines()[0]
    if not first.endswith(" -->"):
        raise ValueError("malformed judgement comment marker")
    data = object_value(read_json(first[len(PREFIX) : -4]))
    if (
        set(data)
        not in (
            {"schema_version", "repo", "issue", "detail", "detail_sha256"},
            {"schema_version", "repo", "issue", "detail", "detail_sha256", "revision"},
        )
        or type(data["schema_version"]) is not int
        or data["schema_version"] != 1
        or data["repo"] != repo.casefold()
        or number(data["issue"]) != issue
        or set(object_value(data["detail"])) != DETAIL_KEYS
        or data["detail_sha256"] != digest(data["detail"])
        or comment_body(repo, issue, data["detail"], revision=data.get("revision"))
        != item["body"]
    ):
        raise ValueError(
            "changed or malformed judgement comment; inspect it explicitly"
        )
    return data


def comment_snapshot(comment: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": number(comment.get("id")),
        "login": nonempty(
            object_value(comment.get("user")).get("login"), "comment login"
        ),
        "body": comment.get("body") or "",
    }
