"""Validate review findings and decode the results of archived rounds."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from parent.policy import nonempty, object_value
from parent.state import unique_object

PREFIX = "<!-- parent-review:v1 "
RESULT_FIELDS = {"summary", "blockers", "minors", "unchecked"}
FINDING_FIELDS = {"prs", "title", "detail"}
BLOCKER_EVIDENCE = {"trigger", "failure"}
LEGACY_BLOCKER_SCHEMA_DIGEST = (
    "86e605f0117c07edaa92da32bc45fa7dae42057f72ed2acf584d748c332cc3a1"
)
RESULT_METADATA = {"reviewed_heads", "runtime", "publication_errors"}
MINOR_LIMIT = 3


def load_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=unique_object)


def _pr_numbers(value: Any) -> list[int]:
    if not isinstance(value, list) or any(type(n) is not int or n < 1 for n in value):
        raise ValueError("finding requires positive integer PR numbers")
    return value


def _validate_finding(
    finding: dict[str, Any], numbers: set[int] | None, required_fields: set[str]
) -> None:
    related_field = {"related_prs"} if numbers is None else set()
    if set(finding) - related_field != required_fields:
        raise ValueError(f"finding requires {', '.join(sorted(required_fields))}")
    for field in sorted(required_fields - {"prs"}):
        nonempty(finding[field], f"finding {field}")
    prs = _pr_numbers(finding["prs"])
    covered = prs if numbers is None else [n for n in prs if n in numbers]
    if not covered or len(set(covered)) != len(covered):
        raise ValueError("finding must identify unique reviewed PRs")
    if numbers is None:
        related = _pr_numbers(finding.get("related_prs", []))
        if len(set(related)) != len(related) or set(related).intersection(prs):
            raise ValueError("finding has invalid related PRs")
    else:
        finding["prs"] = covered
        related = list(dict.fromkeys(n for n in prs if n not in numbers))
        if related:
            finding["related_prs"] = related


def _validate_result(
    result: dict[str, Any], numbers: set[int] | None, *, require_blocker_evidence: bool
) -> dict[str, Any]:
    # A saved result already has normalized PR references and can carry runtime
    # evidence. The reviewer's wire format cannot supply either of those fields.
    metadata = RESULT_METADATA if numbers is None else set()
    if set(result) - metadata != RESULT_FIELDS:
        raise ValueError("review requires summary, blockers, minors and unchecked")
    nonempty(result["summary"], "review summary")
    for key in ("blockers", "minors", "unchecked"):
        if not isinstance(result[key], list):
            raise ValueError(f"review {key} must be a list")
    if len(result["minors"]) > MINOR_LIMIT:
        raise ValueError(f"review can include at most {MINOR_LIMIT} minor findings")
    for entry in result["unchecked"]:
        nonempty(entry, "unchecked item")
    for entry in result["blockers"]:
        finding = object_value(entry)
        required_fields = FINDING_FIELDS
        if require_blocker_evidence or BLOCKER_EVIDENCE.intersection(finding):
            required_fields = required_fields | BLOCKER_EVIDENCE
        _validate_finding(finding, numbers, required_fields)
    for entry in result["minors"]:
        _validate_finding(object_value(entry), numbers, FINDING_FIELDS)
    if "reviewed_heads" in result:
        object_value(result["reviewed_heads"])
    return result


def parse_output(
    text: str, numbers: Sequence[int], *, schema_digest: str | None = None
) -> dict[str, Any]:
    return _validate_result(
        object_value(load_json(text)),
        set(numbers),
        require_blocker_evidence=schema_digest != LEGACY_BLOCKER_SCHEMA_DIGEST,
    )


def _archived_result(result: dict[str, Any]) -> dict[str, Any]:
    verdict, findings = result.get("verdict"), result.get("major")
    if (
        verdict not in ("approve", "major")
        or not isinstance(findings, list)
        or (verdict == "major") != bool(findings)
        or RESULT_FIELDS.difference({"summary"}).intersection(result)
    ):
        raise ValueError("invalid archived review verdict or findings")
    return {
        **{
            key: value
            for key, value in result.items()
            if key not in {"verdict", "major"}
        },
        "blockers": findings,
        "minors": [],
        "unchecked": [],
    }


def saved_result(result: dict[str, Any]) -> dict[str, Any]:
    """Keep every historical merge hold when reading results from disk."""
    if "verdict" in result or "major" in result:
        result = _archived_result(result)
    return _validate_result(result, None, require_blocker_evidence=False)


def parse_archived_output(text: str, numbers: Sequence[int]) -> dict[str, Any]:
    """Decode a final whose completed runner was pinned to the archived schema."""
    return _validate_result(
        _archived_result(object_value(load_json(text))),
        set(numbers),
        require_blocker_evidence=False,
    )


def marker(record: Mapping[str, Any]) -> str:
    data = json.dumps(dict(record), ensure_ascii=True, sort_keys=True)
    return PREFIX + data.replace("<", r"\u003c").replace(">", r"\u003e") + " -->"


def records(
    comments: Sequence[Mapping[str, Any]], trusted_login: str
) -> list[dict[str, Any]]:
    """Read old records for history without replaying their merge decisions."""
    result = []
    for comment in comments:
        if object_value(comment.get("user")).get("login") != trusted_login:
            continue
        line = (comment.get("body") or "").split("\n", 1)[0].rstrip("\r")
        if line.startswith("<!-- parent-review:v") and not line.startswith(PREFIX):
            raise ValueError("unknown parent-review marker version")
        if not line.startswith(PREFIX):
            continue
        if not line.endswith(" -->"):
            raise ValueError("malformed parent-review marker")
        row = object_value(load_json(line[len(PREFIX) : -4]))
        if (
            type(row.get("schema_version")) is not int
            or row["schema_version"] not in {1, 2}
            or row.get("kind")
            not in {
                "result",
                "pr",
                "resolution",
                "pending",
                "adoption",
                "evidence",
                "broad_review",
            }
        ):
            raise ValueError("unknown parent-review history record")
        result.append(row)
    return result
