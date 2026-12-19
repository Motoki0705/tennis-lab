"""Markdown and read-only validation of existing Issue bodies."""

from __future__ import annotations

import re
from urllib.parse import quote, unquote

PARENT_LABEL = "issue:parent"
CHILD_LABEL = "issue:child"
STANDALONE_LABEL = "issue:standalone"
PROPOSAL_LABEL = "issue:proposal"
TASKS_HEADING = "子タスクのチェックリスト"
WORK_STATUS_HEADING = "作業状況・停止事項"
NO_CHILDREN = "未分割（子issue未作成）"
PARENT_REQUIRED = (
    "目的・背景",
    "全体のスコープ",
    "全体方針・合意事項",
    "全体の完了条件",
    "進捗概要",
    "依存関係・進め方",
)
CHILD_REQUIRED = (
    "このタスクの目的",
    "具体的な変更内容・対象範囲",
    "対象外",
    "依存関係",
    WORK_STATUS_HEADING,
    "Acceptance checklist",
)
ACCEPTANCE_FIELDS = ("文脈", "下流への影響", "検証方法・証拠")


def _line(value: str, field: str) -> str:
    if (
        not value
        or value != value.strip()
        or len(value.splitlines()) != 1
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(f"{field}: expected a nonempty, trimmed single line")
    return value


def _identifier(value: str) -> str:
    _line(value, "identifier")
    if any(c in value for c in "[]#") or value.isdecimal():
        raise ValueError(
            "identifier must be meaningful text without [], # or only digits"
        )
    return value


def title_identifier(title: str) -> str:
    """Read the issue's own display name, including previously nested titles."""
    _line(title, "title")
    child = re.fullmatch(r"\[([^\[\]#]+) #([1-9][0-9]*)\] (.+)", title)
    if child:
        _identifier(child[1])
        title = child[3]
    match = re.fullmatch(r"\[([^\[\]#]+)\] (.+)", title)
    if not match or match[2].startswith("["):
        raise ValueError("expected an issue identifier and summary")
    _line(match[2], "summary")
    return _identifier(match[1])


def scan_markdown(
    body: str, *, prefixes: tuple[str, ...] = ()
) -> tuple[list[str], list[tuple[int, str]]]:
    """Keep source line numbers for reserved markers outside examples and comments."""
    lines: list[str] = []
    markers: list[tuple[int, str]] = []
    fence: str | None = None
    comment = False
    for index, line in enumerate(body.splitlines()):
        if fence is not None:
            if re.fullmatch(
                rf" {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}\s*", line
            ):
                fence = None
            continue
        opening = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if not comment and opening:
            fence = opening[1]
            continue
        if not comment and line.removeprefix("\ufeff").lstrip().startswith(prefixes):
            markers.append((index, line))
        remaining = line
        visible = ""
        while remaining:
            if comment:
                _, separator, remaining = remaining.partition("-->")
                if not separator:
                    break
                comment = False
            else:
                before, separator, remaining = remaining.partition("<!--")
                visible += before
                if separator:
                    comment = True
        lines.append(visible)
    if fence is not None:
        raise ValueError("unclosed code fence")
    if comment:
        raise ValueError("unclosed HTML comment")
    return lines, markers


def visible_lines(body: str) -> list[str]:
    """Ignore comments and fenced examples, rejecting unclosed blocks."""
    return scan_markdown(body)[0]


def parse_sections(body: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in visible_lines(body):
        heading = re.fullmatch(r"## (\S.*?)\s*", line)
        if heading:
            name = heading[1]
            if name in sections:
                raise ValueError(f"duplicate section: {name}")
            current = sections[name] = []
        elif current is not None:
            current.append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


def parent_reference(body: str) -> int | None:
    lines = visible_lines(body)
    references = [
        (i, line) for i, line in enumerate(lines) if line.startswith("親issue:")
    ]
    if not references:
        return None
    if len(references) != 1:
        raise ValueError("body must have exactly one parent reference")
    index, line = references[0]
    match = re.fullmatch(r"親issue: #([1-9][0-9]*)", line)
    if not match or any(previous.strip() for previous in lines[:index]):
        raise ValueError(
            "parent reference must be '親issue: #番号' before the sections"
        )
    return int(match[1])


def _child_checklist_error(
    line: str, reason: str = "invalid child checklist row"
) -> ValueError:
    return ValueError(
        f"{reason}: {line!r}; 修正: 子issue未作成なら先頭行を「{NO_CHILDREN}」"
        "にしてください（句点「。」・同じ行の説明・続く分割候補の段落は可、チェック行は不可）。"
        "作成済みなら未分割表記と説明文を外し、実番号とタスク名を使って各行を「- [ ] #123 タスク名」"
        "（完了時は「- [x] #123 タスク名」）の形式に直してください。"
    )


def _validate_legacy_checklist(text: str) -> None:
    lines = [line for line in visible_lines(text) if line.strip()]
    if lines and lines[0].strip().startswith(NO_CHILDREN):
        for index, line in enumerate(lines):
            row = (
                line.strip().removeprefix(NO_CHILDREN).removeprefix("。")
                if index == 0
                else line
            )
            # Reject even malformed task-list rows rather than treating them as notes.
            if re.match(
                r"\s*(?:[-*+]|\d+[.)])\s*\[(?:[ xX]\](?!\()|[^\]]?\]\s*#)", row
            ):
                raise _child_checklist_error(
                    line, "cannot mix unsplit marker and child checklist rows"
                )
        return
    seen: set[int] = set()
    for line in lines:
        match = re.fullmatch(r"- \[([ xX])\] #([1-9][0-9]*) (\S.*)", line)
        if not match:
            raise _child_checklist_error(line)
        checked, number, title = match.groups()
        cancelled = title.endswith("（取消）")
        if cancelled and checked != " ":
            raise _child_checklist_error(line, "cancelled child must remain unchecked")
        try:
            task = _line(title.removesuffix("（取消）"), "child task title")
        except ValueError as exc:
            raise _child_checklist_error(line, str(exc)) from exc
        if task.endswith("（取消）"):
            raise _child_checklist_error(line)
        if int(number) in seen:
            raise _child_checklist_error(line, "duplicate child in checklist")
        seen.add(int(number))
    if not seen:
        raise _child_checklist_error("", "empty child checklist")


def _has_content(text: str) -> bool:
    content = text.strip().strip("- ").strip()
    return (
        bool(content)
        and content not in {"TODO", "TBD", "未記入"}
        and not re.fullmatch(r"<[^>]+>", content)
    )


def validate_acceptance(text: str) -> None:
    """Each criterion has contiguous, indented context, impact and evidence."""
    lines = visible_lines(text)
    count = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.strip():
            continue
        match = re.fullmatch(r"- \[[ xX]\] (.+)", line)
        if not match or not _has_content(match[1]):
            raise ValueError(f"invalid Acceptance checklist row: {line}")
        count += 1
        fields: dict[str, str] = {}
        while index < len(lines) and lines[index].startswith("  "):
            detail = re.fullmatch(r"  ([^:]+): (.+)", lines[index])
            if not detail or detail[1] not in ACCEPTANCE_FIELDS or detail[1] in fields:
                raise ValueError(f"invalid acceptance detail: {lines[index]}")
            fields[detail[1]] = detail[2]
            index += 1
        if any(not _has_content(fields.get(key, "")) for key in ACCEPTANCE_FIELDS):
            raise ValueError(
                f"criterion requires contiguous indented details: {ACCEPTANCE_FIELDS}"
            )
    if not count:
        raise ValueError("Acceptance checklist must contain at least one criterion")


def protected_improvement(body: str, *, is_child: bool) -> bool:
    """Validate first-line provenance and identify externally approved issues."""
    prefixes = (
        "<!-- ops-report-proposal:",
        "<!-- parent-improvement-source:",
        "<!-- parent-improvement-extraction:",
        "<!-- parent-improvement-proposal:",
    )
    if not any(prefix in body for prefix in prefixes):
        return False
    _, markers = scan_markdown(body, prefixes=prefixes)
    if not markers:
        return False
    if len(markers) != 1 or markers[0][0] != 0:
        raise ValueError(
            "improvement or report marker must occur once on the first line"
        )
    line = markers[0][1]
    if line.startswith("<!-- ops-report-proposal:"):
        report = re.fullmatch(
            r"<!-- ops-report-proposal: [A-Za-z0-9][A-Za-z0-9_.:-]* report=#[1-9][0-9]* option=([^ ]*) -->",
            line,
        )
        if not report:
            raise ValueError("invalid report proposal marker")
        option = unquote(report[1], errors="strict")
        if option:
            _line(option, "selected option")
        if quote(option, safe="") != report[1]:
            raise ValueError("noncanonical report proposal option")
        return False
    if re.fullmatch(
        r"<!-- parent-improvement-source:v1 parent=[1-9][0-9]* key=[a-z0-9][a-z0-9-]{0,63} -->",
        line,
    ):
        if is_child:
            raise ValueError(
                "an improvement proposal must remain an independent parent"
            )
        return True
    if re.fullmatch(
        r"<!-- parent-improvement-proposal:v1 parent=[1-9][0-9]* generation=[1-9][0-9]* -->",
        line,
    ):
        return True
    extraction = re.fullmatch(
        r"<!-- parent-improvement-extraction:v1 parent=([1-9][0-9]*) proposal=[1-9][0-9]* candidates=(.+) -->",
        line,
    )
    if not extraction:
        raise ValueError("invalid improvement marker")
    candidates = extraction[2].split(",")
    if candidates != sorted(set(candidates)) or any(
        not re.fullmatch(rf"I-{extraction[1]}-[a-z0-9][a-z0-9-]{{0,63}}", candidate)
        for candidate in candidates
    ):
        raise ValueError("invalid improvement extraction candidates")
    return True


def validate_body(body: str, *, is_child: bool) -> tuple[str, ...]:
    errors: list[str] = []
    try:
        protected_improvement(body, is_child=is_child)
        reference = parent_reference(body)
        if (reference is not None) != is_child:
            errors.append("parent reference must be present only for a child")
        sections = parse_sections(body)
    except ValueError as exc:
        return (*errors, str(exc))
    required = (
        *PARENT_REQUIRED,
        *(CHILD_REQUIRED if is_child else ()),
    )
    for name in required:
        if name not in sections or not _has_content(sections[name]):
            errors.append(f"missing or empty section: {name}")
    if TASKS_HEADING in sections:
        try:
            _validate_legacy_checklist(sections[TASKS_HEADING])
        except ValueError as exc:
            errors.append(str(exc))
    if is_child and "Acceptance checklist" in sections:
        try:
            validate_acceptance(sections["Acceptance checklist"])
        except ValueError as exc:
            errors.append(str(exc))
    return tuple(errors)
