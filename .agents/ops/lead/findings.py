"""Validate the reviewer response for a single integrated PR."""

from __future__ import annotations

import json
from typing import Any

from lib.json_values import nonempty, object_value
from lib.state_files import unique_object


def parse_output(text: str, pr: int) -> dict[str, Any]:
    result = object_value(json.loads(text, object_pairs_hook=unique_object))
    if set(result) != {"summary", "blockers", "minors", "unchecked"}:
        raise ValueError("review requires summary, blockers, minors and unchecked")
    nonempty(result["summary"], "review summary")
    for key in ("blockers", "minors", "unchecked"):
        if not isinstance(result[key], list):
            raise ValueError(f"review {key} must be a list")
    if len(result["minors"]) > 3:
        raise ValueError("review can include at most 3 minor findings")
    for entry in result["unchecked"]:
        nonempty(entry, "unchecked item")
    for kind in ("blockers", "minors"):
        fields = {"title", "detail"}
        if kind == "blockers":
            fields.update(("trigger", "failure"))
        for item in result[kind]:
            if set(object_value(item)) != fields | {"prs"}:
                raise ValueError("invalid finding fields")
            for field in fields:
                nonempty(item[field], f"finding {field}")
            prs = item["prs"]
            if (
                not isinstance(prs, list)
                or any(type(n) is not int or n < 1 for n in prs)
                or prs.count(pr) != 1
            ):
                raise ValueError("finding must identify the reviewed PR exactly once")
            item["prs"] = [pr]
            related = list(dict.fromkeys(n for n in prs if n != pr))
            if related:
                item["related_prs"] = related
    return result


def neutralize_markers(text: str) -> str:
    """Prevent untrusted agent output and paths from forming HTML comments."""
    return text.replace("<!--", "&lt;!--").replace("-->", "--&gt;")
