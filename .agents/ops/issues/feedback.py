"""Fixed feedback periods and the projection of their GitHub comments."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html import escape
from typing import Any

from .evidence import FEEDBACK_LABEL, FEEDBACK_PREFIX

JST = timezone(timedelta(hours=9))
EPOCH = datetime(2026, 12, 4, tzinfo=JST)
DURATION = timedelta(days=3)
AREAS = (
    "skill",
    "parent-cli",
    "board",
    "dispatcher",
    "workers",
    "review",
    "memory",
    "other",
)
EVENT_MARKER = "<!-- parent-feedback-event:"
EVENT_PREFIX = EVENT_MARKER + "v1 "
ISSUE_BODY_MAX_BYTES = 48_000


@dataclass(frozen=True, order=True)
class Period:
    start: datetime

    @property
    def end(self) -> datetime:
        return self.start + DURATION

    def fields(self) -> dict[str, str]:
        return {
            "period_start": self.start.isoformat(),
            "period_end": self.end.isoformat(),
        }


def period_at(now: datetime) -> Period:
    if now.utcoffset() is None:
        raise ValueError("feedback time must include a UTC offset")
    if now < EPOCH:
        raise ValueError("feedback periods start at 2026-12-04T00:00:00+09:00")
    return Period(EPOCH + ((now - EPOCH) // DURATION) * DURATION)


def marker(prefix: str, data: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(data), ensure_ascii=False, separators=(",", ":"))
    # Observations may quote HTML comments. Keep their delimiters inside JSON.
    return prefix + payload.replace("<", "\\u003c").replace(">", "\\u003e") + " -->"


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in feedback marker")
    return result


def _parse_marker(line: str, prefix: str) -> dict[str, Any]:
    if not line.startswith(prefix) or not line.endswith(" -->"):
        raise ValueError("invalid feedback marker")
    data = json.loads(line[len(prefix) : -4], object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError("feedback marker must contain a JSON object")
    return data


def parse_period(body: str) -> Period:
    data = _parse_marker(body.partition("\n")[0], FEEDBACK_PREFIX)
    start = data.get("period_start")
    if not isinstance(start, str):
        raise ValueError("feedback marker requires period_start")
    period = period_at(datetime.fromisoformat(start))
    if data != period.fields():
        raise ValueError("feedback marker must describe a fixed three-day JST period")
    return period


def _positive(value: Any, field: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value.strip()


def _spec_fields(
    value: Any, required: Set[str], optional: Set[str] = frozenset()
) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or not required <= value.keys() <= required | optional
    ):
        raise ValueError(
            f"Feedback spec requires {sorted(required)}. Optional fields are {sorted(optional)}."
        )
    return value


def _evidence(value: Any) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError("evidence must be a nonempty list of public references")
    return [_text(reference, "evidence reference") for reference in value]


def item_spec(value: Any) -> dict[str, Any]:
    spec = _spec_fields(
        value, {"summary", "area", "observation", "evidence", "impact"}, {"proposal"}
    )
    summary = _text(spec["summary"], "summary")
    if len(summary.splitlines()) != 1:
        raise ValueError("summary must be one line")
    area = spec["area"]
    if area not in AREAS:
        raise ValueError(f"area must be one of {', '.join(AREAS)}")
    return {
        "summary": summary,
        "area": area,
        "observation": _text(spec["observation"], "observation"),
        "evidence": _evidence(spec["evidence"]),
        "impact": _text(spec["impact"], "impact"),
        **(
            {"proposal": _text(spec["proposal"], "proposal")}
            if "proposal" in spec
            else {}
        ),
    }


def empathy_spec(value: Any) -> dict[str, Any]:
    spec = _spec_fields(value, {"evidence", "note"})
    return {
        "evidence": _evidence(spec["evidence"]),
        "note": _text(spec["note"], "note"),
    }


def render_event(
    kind: str, parent: int, data: dict[str, Any], *, nonce: str | None = None
) -> str:
    fields = {"kind": kind, "parent": parent, **data}
    if nonce is not None:
        fields["nonce"] = nonce
    header = marker(EVENT_PREFIX, fields)
    if kind == "take":
        items = ", ".join(str(item) for item in data["items"])
        return f"{header}\n\n親 #{parent} が項目 {items} に取り組みます。"
    spec = data["spec"]
    evidence = "\n".join(f"- {ref}" for ref in spec["evidence"])
    if kind == "empathize":
        return f"{header}\n\n親 #{parent} が項目 {data['item']} に共感しました。\n\n{spec['note']}\n\n根拠\n\n{evidence}"
    proposal = f"\n\n改善案\n\n{spec['proposal']}" if "proposal" in spec else ""
    return (
        f"{header}\n\n**{spec['summary']}** — 領域 `{spec['area']}`、観測した親 #{parent}\n\n"
        f"{spec['observation']}\n\n影響\n\n{spec['impact']}\n\n根拠\n\n{evidence}{proposal}"
    )


def _event(line: str) -> tuple[str, int, dict[str, Any]]:
    data = _parse_marker(line, EVENT_PREFIX)
    if "nonce" in data:
        nonce = data.pop("nonce")
        if not isinstance(nonce, str) or not re.fullmatch(r"[0-9a-f]{32}", nonce):
            raise ValueError("invalid feedback comment nonce")
    kind = data.pop("kind", None)
    parent = _positive(data.pop("parent", None), "parent")
    if kind == "item" and data.keys() == {"spec"}:
        return kind, parent, {"spec": item_spec(data["spec"])}
    if kind == "empathize" and data.keys() == {"item", "spec"}:
        return (
            kind,
            parent,
            {
                "item": _positive(data["item"], "item"),
                "spec": empathy_spec(data["spec"]),
            },
        )
    if (
        kind == "take"
        and data.keys() == {"items"}
        and isinstance(data["items"], list)
        and data["items"]
    ):
        items = sorted({_positive(item, "item") for item in data["items"]})
        return kind, parent, {"items": items}
    raise ValueError("invalid feedback event fields")


@dataclass(frozen=True)
class Projection:
    items: dict[int, dict[str, Any]]
    problems: list[dict[str, Any]]

    def ranked(self) -> list[dict[str, Any]]:
        return sorted(
            self.items.values(), key=lambda item: (-item["empathy_count"], item["id"])
        )

    def snapshot(self, repo: str, period: Period) -> str:
        # The comparison before adding covers the observations and their evidence.
        items = [
            {key: value for key, value in item.items() if key != "taken_by"}
            for _, item in sorted(self.items.items())
        ]
        data = json.dumps(
            [repo.casefold(), period.fields(), items],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(data.encode()).hexdigest()


def project(
    comments: Iterable[Mapping[str, Any]], *, issue_url: str, publisher: str
) -> Projection:
    """Count a parent's first valid empathy once, retaining its evidence."""
    items: dict[int, dict[str, Any]] = {}
    problems: list[dict[str, Any]] = []
    events: list[tuple[int, str, int, dict[str, Any]]] = []
    for comment in comments:
        body = comment.get("body")
        line = body.partition("\n")[0] if isinstance(body, str) else ""
        if not line.startswith(EVENT_MARKER):
            continue
        cid = comment.get("id")
        try:
            cid = _positive(cid, "comment ID")
            user = comment.get("user")
            login = user.get("login") if isinstance(user, dict) else None
            if not isinstance(login, str) or login.casefold() != publisher.casefold():
                raise ValueError(
                    "feedback comment publisher differs from issue publisher"
                )
            kind, parent, data = _event(line)
        except ValueError as exc:
            problems.append({"comment_id": cid, "reason": str(exc)})
            continue
        events.append((cid, kind, parent, data))
    events.sort(key=lambda row: row[0])
    observations: dict[int, dict[int, dict[str, Any]]] = {}
    destinations: dict[int, set[int]] = {}
    for cid, kind, parent, data in events:
        if kind == "item":
            items[cid] = {
                "id": cid,
                "url": f"{issue_url}#issuecomment-{cid}",
                "parent": parent,
                **data["spec"],
            }
            observations[cid] = {}
            destinations[cid] = set()
    for cid, kind, parent, data in events:
        if kind == "empathize":
            target = data["item"]
            if target not in items:
                problems.append({"comment_id": cid, "reason": f"unknown item {target}"})
            elif items[target]["parent"] == parent:
                problems.append(
                    {"comment_id": cid, "reason": f"self-empathy for item {target}"}
                )
            else:
                observations[target].setdefault(
                    parent,
                    {
                        "parent": parent,
                        "url": f"{issue_url}#issuecomment-{cid}",
                        **data["spec"],
                    },
                )
        elif kind == "take":
            for target in data["items"]:
                if target not in items:
                    problems.append(
                        {"comment_id": cid, "reason": f"unknown item {target}"}
                    )
                else:
                    destinations[target].add(parent)
    for cid, item in items.items():
        empathies = observations[cid]
        item.update(
            empathy_count=len(empathies),
            empathies=[empathies[parent] for parent in sorted(empathies)],
            observed_parents=sorted({item["parent"], *empathies}),
            taken_by=sorted(destinations[cid]),
        )
    problems.sort(key=lambda problem: (str(problem["comment_id"]), problem["reason"]))
    return Projection(items, problems)


def render_issue(repo: str, period: Period, items: Sequence[dict[str, Any]]) -> str:
    root = f"https://github.com/{repo}/blob/main/.agents/skills"
    header = (
        marker(FEEDBACK_PREFIX, period.fields())
        + "\n\n親が運用中に観測した改善点と根拠を集約します。"
        f"追記は [CLIの手順]({root}/parent-session/references/feedback.md) に従って行ってください。"
        f"項目に取り組む手順は [parent-feedbackスキル]({root}/parent-feedback/SKILL.md) を参照してください。"
        "\n\n## 項目一覧（コメントから自動更新）\n\n"
        "| 項目ID | 要約 | 領域 | 共感数 | 観測した親 | 取り組み先 |\n"
        "| --- | --- | --- | ---: | --- | --- |\n"
    )
    notice = "\n残り{}件の項目は `tl parent feedback list --issue <集約Issue番号>` で確認できます。\n"
    remaining = ISSUE_BODY_MAX_BYTES - len(
        (header + notice.format(len(items))).encode("utf-8")
    )
    rows = []
    for item in items:
        summary = escape(item["summary"], quote=False).replace("|", "&#124;")
        parents = ", ".join(f"#{parent}" for parent in item["observed_parents"])
        targets = ", ".join(f"#{parent}" for parent in item["taken_by"]) or "—"
        row = (
            f"| [{item['id']}]({item['url']}) | {summary} | {item['area']} | "
            f"{item['empathy_count']} | {parents} | {targets} |\n"
        )
        remaining -= len(row.encode("utf-8"))
        if remaining < 0:
            break
        rows.append(row)
    omitted = len(items) - len(rows)
    return header + "".join(rows) + (notice.format(omitted) if omitted else "")


def issue_draft(repo: str, period: Period) -> dict[str, Any]:
    last_day = (period.end - timedelta(days=1)).date()
    return {
        "title": f"[親運用フィードバック] {period.start.date()}〜{last_day}",
        "body": render_issue(repo, period, []),
        "labels": [FEEDBACK_LABEL],
    }
