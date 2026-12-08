"""Populate editable inputs from the same sources used by the write operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from issues.format import (
    ACCEPTANCE_FIELDS,
    CHILD_REQUIRED,
    WORK_STATUS_HEADING,
    raw_section,
)

if TYPE_CHECKING:
    from .session import ParentSession

AGREEMENT_HEADINGS = {
    "purpose": "目的・背景",
    "scope": "全体のスコープ",
    "behavior": "全体方針・合意事項",
    "acceptance": "全体の完了条件",
}
AGREEMENT_FIELDS = set(AGREEMENT_HEADINGS) | {"human_confirmation"}


def agreement(session: ParentSession) -> dict[str, Any]:
    from .board_sources import pending_answers
    from .supplement import require_final

    session.owner()
    issue = require_final(session.gh, session.parent)
    history = session.gh.record_history(session.parent, session.login)
    history.require_valid()
    answers, board_status = pending_answers(session, history)
    source = answers[0] if len(answers) == 1 else None
    body = issue.get("body") or ""
    return {
        "input": {
            **{
                key: raw_section(body, heading).strip()
                for key, heading in AGREEMENT_HEADINGS.items()
            },
            "human_confirmation": f"{source['quote']}\n出典 {source['source']}"
            if source
            else "",
        },
        "facts": {"issue": session.parent, "board_status": board_status},
        "fill": {
            "purpose": "Issueの目的を、今回の人間との合意に合わせる。",
            "scope": "合意した変更範囲と対象外を確認する。",
            "behavior": "合意した期待動作を確認する。",
            "acceptance": "合意した受入条件を確認する。",
            "human_confirmation": "合意を確認した人間の元発言と出典を記入する。掲示板の場合は末尾の「出典 board:POST_ID」を使う。",
        },
    }


def child(session: ParentSession) -> dict[str, Any]:
    session.agreed()
    parent, children = session.child_creation_context()
    sections = dict.fromkeys(CHILD_REQUIRED, "")
    sections.update(
        {
            "依存関係": "なし。",
            WORK_STATUS_HEADING: "未着手。",
            "Acceptance checklist": "\n".join(
                [
                    "- [ ] <受入条件>",
                    *(f"  {field}: <記入>" for field in ACCEPTANCE_FIELDS),
                ]
            ),
        }
    )
    return {
        "input": {
            "key": "",
            "spec": {
                "role": "child",
                "summary": "",
                "parent": {"identifier": parent.identifier, "number": parent.number},
                "labels": [],
                "sections": sections,
            },
            "dependencies": [],
        },
        "facts": {
            "eligible_dependencies": [
                {"number": n, "title": item.title, "state": item.state}
                for n, item in sorted(children.items())
            ],
        },
        "fill": {
            "key": "子を識別する英小文字・数字・ハイフンのキー。同じ作成の再送は同じ入力を使う。",
            "spec.summary": "子Issueの成果を一行で記す。",
            "spec.sections": "目的、対象範囲、対象外を記入し、受入条件と各行の文脈・影響・検証を具体化する。",
            "dependencies": "必要な先行子を eligible_dependencies から選ぶ。空配列なら依存なし。",
        },
    }
