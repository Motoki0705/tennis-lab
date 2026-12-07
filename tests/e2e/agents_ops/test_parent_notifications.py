"""Explicit parent decisions, durable evidence, and one completion notification."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.e2e.agents_ops.test_board import run_board
from tests.e2e.agents_ops.test_board_web import write_headers
from tests.e2e.agents_ops.test_parent_session import (
    ParentEnv,
    evidence_number,
    legacy_ended,
)
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env


def notification(
    p: ParentEnv, kind: str = "impact", key: str = "training-wait", *, parent: str = "1"
) -> dict:
    note = p.root / "reason.md"
    note.write_text(
        "Implementation and integration complete; human demonstration unverified."
        if kind == "completion"
        else "Evaluation changed; the full training run must wait."
    )
    source = json.loads(p.cli("note", "--body-file", str(note), parent=parent).stdout)[
        "url"
    ]
    details = {
        "impact": {
            "result": "Evaluation changed",
            "decision": "Wait",
            "affected": ["full training"],
            "next_action": "Check the evaluation",
            "achievements": [],
            "remaining": ["Full training after evaluation repair"],
        },
        "completion": {
            "achievements": ["Nine child implementations and integration"],
            "remaining": [
                "Human demonstration unverified",
                "Camera comparison unpublished",
            ],
            "artifacts": ["https://github.com/o/r/pull/100"],
        },
        "question": {
            "question": "May the full training run resume?",
            "resume_condition": "Human approval",
        },
        "agreement": {
            "change": "CI policy changed",
            "impact": "Every push runs CI",
            "answers": [
                {"source": "conversation:2026-11-12", "quote": "Run CI on every push"}
            ],
        },
    }[kind]
    return {
        "schema_version": 1,
        "key": key,
        "kind": kind,
        "summary": "A parent decision",
        "evidence": [source],
        "resolves": [],
        "details": details,
    }


def notify(p: ParentEnv, spec: dict, **kwargs):
    path = p.root / "notification.json"
    path.write_text(json.dumps(spec))
    return p.cli("notify", "--spec", str(path), **kwargs)


def agreement_spec(p: ParentEnv, confirmation: str) -> str:
    path = p.spec(
        {
            "purpose": "CIの実行を確認する",
            "scope": "PRのpush",
            "behavior": "すべてのpushでCIを実行する",
            "acceptance": "CIの起動を確認できる",
            "human_confirmation": confirmation,
        }
    )
    assert isinstance(path, str)
    return path


@pytest.mark.parametrize("published", [False, True])
def test_legacy_question_notice_is_read_only_and_can_be_resolved(
    parent_env: ParentEnv,
    published: bool,
) -> None:
    p = parent_env
    p.cli("register")
    assert not p.state()["comments"].get("1")
    question = notification(p, "question", "resume-training")
    question["details"]["question"] = (
        "May [CLI] parent-review:v1 <!-- literal --> resume?"
    )
    assert "tl parent board question" in notify(p, question, ok=False).stderr
    assert not p.state()["comments"]["1"]
    policy = importlib.import_module("parent.policy")
    render = importlib.import_module("parent.notifications").render
    state = p.state()
    evidence = str(evidence_number(state))
    record = {
        "parent": 1,
        "event": "notification_record",
        "key": question["key"],
        "notification_sha256": policy.digest(question),
        "notification": question,
    }
    state["comments"][evidence].append(
        {
            "id": state["next"],
            "user": {"login": "operator"},
            "body": policy.marker(record) + "\n\n" + render(question),
        }
    )
    record_url = (
        f"https://github.com/o/r/issues/{evidence}#issuecomment-{state['next']}"
    )
    state["next"] += 1
    if published:
        notice_text = render(question) + f"\n\n[判断・通知の保存記録]({record_url})"
        notice = {
            "parent": 1,
            "event": "notification",
            "key": question["key"],
            "notification_sha256": policy.digest(question),
            "record_url": record_url,
            "body_sha256": policy.digest(notice_text),
        }
        state["comments"]["1"].append(
            {
                "id": state["next"],
                "user": {"login": "operator"},
                "body": policy.marker(notice) + "\n\n" + notice_text,
            }
        )
        notice_url = f"https://github.com/o/r/issues/1#issuecomment-{state['next']}"
        state["next"] += 1
    p.save(state)
    if published:
        first = json.loads(notify(p, question).stdout)
        assert first["url"] == notice_url and first["record_url"] == record_url
    else:
        assert "tl parent board question" in notify(p, question, ok=False).stderr
    assert p.state() == state
    notices = json.loads(p.cli("status").stdout)["notifications"]
    assert notices[0]["state"] == ("published" if published else "archived")
    changed = notification(p, "agreement", "ci-policy")
    original = "Run CI on every push; parent-session:v1 <!-- original literal -->"
    changed["details"]["answers"][0]["quote"] = original
    changed["resolves"] = [question["key"]]
    result = json.loads(notify(p, changed).stdout)
    body = p.state()["issues"]["1"]["body"]
    assert "旧通知の判断待ち" not in body
    assert result["url"] in body
    assert "Run CI on every push" in p.state()["comments"]["1"][-1]["body"]
    assert (
        "parent-session:v1 &lt;!-- original literal --&gt;"
        in p.state()["comments"]["1"][-1]["body"]
    )
    records = [
        json.loads(c["body"].splitlines()[0][len("<!-- parent-session:v1 ") : -4])
        for c in p.comments()
        if c["body"].startswith("<!-- parent-session:v1 ")
    ]
    saved = next(
        r
        for r in records
        if r.get("event") == "notification_record" and r["key"] == "ci-policy"
    )
    assert saved["notification"]["details"]["answers"][0]["quote"] == original
    notify(p, changed)
    assert len(p.state()["comments"]["1"]) == 1 + published


def test_resolves_links_a_saved_board_answer_to_the_agreement(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    p.cli("register")
    asked = run_board(
        p.env,
        "question",
        "--subject",
        "条件の変更",
        "--operation",
        "CI条件を決める",
        "--options",
        "全pushで実行（推奨）",
        "--while-waiting",
        "既存テストを実行する",
    )
    assert asked.returncode == 0, asked.stderr
    question = json.loads(asked.stdout)["post"]
    change = notification(p, "agreement", "ci-policy")
    change["resolves"] = [f"board:{question['id']}"]
    assert "answered board question" in notify(p, change, ok=False).stderr
    assert not p.state()["comments"]["1"]

    monkeypatch.syspath_prepend(p.env["PYTHONPATH"])
    messages = importlib.import_module("board.messages")
    route = importlib.import_module("board.delivery").FakeNotifier()
    quote = "  すべてのpushでCIを実行してください。\n\n確認しました。\n"
    answer = messages.reply(
        p.env,
        post_id=question["id"],
        human=True,
        body=quote,
        notifiers={"claude": route},
    )["post"]
    assert answer["resolves"] == question["id"]
    assert answer["recipients"][0]["delivery_state"] == "notified"
    source = f"board:{answer['id']}"
    confirmation = f"{quote}\n出典 {source}"
    p.cli(
        "agree",
        "--spec",
        agreement_spec(p, confirmation),
    )
    events = importlib.import_module("parent.policy").events(
        p.comments(), "operator", 1
    )
    agreement = next(event for event in events if event["event"] == "agreed")
    assert agreement["agreement"]["human_confirmation"] == confirmation
    change["details"]["answers"] = [{"source": source, "quote": quote}]
    result = json.loads(notify(p, change).stdout)
    published = p.state()["comments"]["1"][-1]["body"]
    assert all(
        part in published for part in (source, "確認しました。", change["resolves"][0])
    )
    saved_spec = next(
        event["notification"]
        for event in importlib.import_module("parent.policy").events(
            p.comments(), "operator", 1
        )
        if event.get("key") == "ci-policy" and event["event"] == "notification_record"
    )
    assert saved_spec["details"]["answers"][0]["quote"] == quote
    assert json.loads(notify(p, change).stdout)["url"] == result["url"]
    assert json.loads(run_board(p.env, "questions").stdout) == {"questions": []}


@pytest.mark.parametrize(
    "command,fault",
    [
        ("agree", "sender"),
        ("notify", "sender"),
        ("agree", "quote"),
        ("notify", "quote"),
        ("notify", "question"),
    ],
)
def test_parent_rejects_wrong_board_confirmation(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch, command: str, fault: str
) -> None:
    p = parent_env
    p.cli("register")
    monkeypatch.syspath_prepend(p.env["PYTHONPATH"])
    messages = importlib.import_module("board.messages")
    spec = (
        notification(p, "agreement", "board-confirmation")
        if command == "notify"
        else None
    )
    fields = {
        "options": "Aを推奨",
        "operation": "切替を決める",
        "while_waiting": "既存のテストを続ける",
    }
    question = messages.ask_human(p.env, subject="切替1", **fields)["post"]
    quote = "Aで進めることに同意します。"
    if fault == "sender":
        answer = messages.resolve_human(
            p.env, post_id=question["id"], source="会話 2026-12-01", answer=quote
        )["post"]
        quote = answer["body"]
    else:
        answer = messages.reply(p.env, post_id=question["id"], human=True, body=quote)[
            "post"
        ]
        if fault == "quote":
            quote += "追加の指示。"
        if fault == "question":
            question = messages.ask_human(p.env, subject="切替2", **fields)["post"]
            messages.reply(p.env, post_id=question["id"], human=True, body=quote)
    source = f"board:{answer['id']}"
    before = p.comments()
    if spec is None:
        result = p.cli(
            "agree", "--spec", agreement_spec(p, f"{quote}\n出典 {source}"), ok=None
        )
    else:
        spec["details"]["answers"] = [{"source": source, "quote": quote}]
        spec["resolves"] = [f"board:{question['id']}"]
        result = notify(p, spec, ok=None)
    assert result.returncode == 2, "unverified board source was accepted"
    assert {"sender": "human", "quote": "quote", "question": "question"}[
        fault
    ] in result.stderr
    assert p.comments() == before


def test_v8_board_sources_follow_session_assignment_and_question_subject(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    p.cli("register")
    p.cli("register", parent="2", extra={"CLAUDE_CODE_SESSION_ID": "former-owner"})
    monkeypatch.syspath_prepend(p.env["PYTHONPATH"])
    access = importlib.import_module("board.access")
    storage = importlib.import_module("board.storage")
    directory = storage.directory(p.env)
    state = importlib.import_module("parent.state")
    registry = state.Store(directory.parent / "parent-sessions")
    other_source = "Aに変更してください。"
    messages = importlib.import_module("board.messages")
    previous = messages.ask_human(
        {**p.env, "CLAUDE_CODE_SESSION_ID": "former-owner"},
        subject="引継ぎ前",
        operation="実施しますか",
        options="A 実施",
        while_waiting="既存条件を続ける",
    )["post"]

    storage.Store(directory).migrate_sessions(access.registry(p.env))
    # Both parent histories already contain their registration event. Change
    # only the verified ownership in the fixture to model multiple assignments.
    with registry.locked():
        first = registry.parents["o/r#1"]
        second = registry.parents["o/r#2"]
        second["session"] = first["session"]
        for row in (first, second):
            state.confirm_owner_mode(row, "manual")
        registry.save()
    with pytest.raises(ValueError, match="sender or recipient"):
        messages.resolve_human(
            p.env, post_id=previous["id"], source="会話", answer=other_source
        )
    with storage.Store(directory).read() as connection:
        old_question = importlib.import_module("board.records").post_view(
            connection, previous["id"]
        )
        assert old_question["thread_id"] == previous["id"]
        assert old_question["recipients"][0]["response_state"] is None

    answers = {}
    for number in (1, 2):
        asked = run_board(
            p.env,
            "question",
            "--parent",
            str(number),
            "--subject",
            f"条件{number}",
            "--operation",
            "CIの実行を決める",
            "--options",
            "A 全push",
            "--while-waiting",
            "既存の検証を進める",
        )
        assert asked.returncode == 0, asked.stderr
        question = json.loads(asked.stdout)["post"]
        quote = f"課題{number}の条件に同意します。"
        answer = messages.reply(p.env, post_id=question["id"], human=True, body=quote)[
            "post"
        ]
        assert answer["recipients"][0]["parent"] is None
        answers[number] = (quote, f"board:{answer['id']}", f"board:{question['id']}")
    assert answers[1][1] != answers[2][1]

    quote, source, question_ref = answers[1]
    wrong = p.cli(
        "agree",
        "--spec",
        agreement_spec(p, f"{quote}\n出典 {source}"),
        parent="2",
        ok=False,
    )
    assert "does not answer this parent's question" in wrong.stderr

    for number in (1, 2):
        target = str(number)
        quote, source, question_ref = answers[number]
        p.cli(
            "agree",
            "--spec",
            agreement_spec(p, f"{quote}\n出典 {source}"),
            parent=target,
        )
        change = notification(p, "agreement", "board-agreement", parent=target)
        change["resolves"] = [answers[3 - number][2]]
        change["details"]["answers"] = [{"source": source, "quote": quote}]
        rejected = notify(p, change, parent=target, ok=False)
        assert "answered board question from this parent" in rejected.stderr
        change["resolves"] = [question_ref]
        result = json.loads(notify(p, change, parent=target).stdout)
        assert result["parent"] == number
    assert json.loads(run_board(p.env, "questions").stdout) == {"questions": []}


def test_v8_web_reply_to_peer_question_requires_matching_optional_subject(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    p.cli("register")
    peer = json.loads(
        p.cli(
            "register", parent="2", extra={"CLAUDE_CODE_SESSION_ID": "peer-owner"}
        ).stdout
    )["board_sync"]["name"]
    monkeypatch.syspath_prepend(p.env["PYTHONPATH"])
    access = importlib.import_module("board.access")
    storage = importlib.import_module("board.storage")
    state = importlib.import_module("parent.state")
    directory = storage.directory(p.env)
    storage.Store(directory).migrate_sessions(access.registry(p.env))
    registry = state.Store(directory.parent / "parent-sessions")
    with registry.locked():
        first, second = registry.parents["o/r#1"], registry.parents["o/r#2"]
        registry.parents["o/r#3"] = {
            "session": second["session"],
            "generation": 1,
            "status": "active",
            "tasks": {},
            "reviews": [],
        }
        second["session"] = first["session"]
        for row in (first, second):
            state.confirm_owner_mode(row, "manual")
        registry.save()

    board = importlib.import_module("board.web")
    citations = []
    with TestClient(
        board.create_app(p.env, notification_routes={}), base_url="http://127.0.0.1"
    ) as client:
        for scope, quote in (
            (("--parent", "1"), "課題1の条件を承認します。"),
            ((), "条件を承認します。"),
        ):
            asked = run_board(
                p.env,
                "post",
                "--kind",
                "question",
                "--to",
                peer,
                "--subject",
                "条件の確認",
                "--body-file",
                p.note("承認をお願いします。"),
                *scope,
            )
            assert asked.returncode == 0, asked.stderr
            question = json.loads(asked.stdout)["post"]
            assert [r["name"] for r in question["recipients"]] == [peer]
            answer = client.post(
                f"/api/posts/{question['id']}/replies",
                json={"body": quote},
                headers=write_headers(client),
            )
            assert answer.status_code == 200, answer.text
            citations.append(
                {"source": f"board:{answer.json()['post']['id']}", "quote": quote}
            )

    scoped, unscoped = citations
    spec = notification(p, "agreement", "web-reply", parent="2")
    spec["details"]["answers"] = [scoped]
    mismatched = agreement_spec(p, f"{scoped['quote']}\n出典 {scoped['source']}")
    before = p.state()["comments"]
    refused_agree = p.cli("agree", "--spec", mismatched, parent="2", ok=None)
    refused_notice = notify(p, spec, parent="2", ok=None)
    assert (refused_agree.returncode, refused_notice.returncode) == (2, 2)
    assert all(
        "does not answer this parent's question" in result.stderr
        for result in (refused_agree, refused_notice)
    )
    assert p.state()["comments"] == before

    for target, answer in (("1", scoped), ("2", unscoped)):
        p.cli(
            "agree",
            "--spec",
            agreement_spec(p, f"{answer['quote']}\n出典 {answer['source']}"),
            parent=target,
        )
        spec = notification(p, "agreement", "web-reply", parent=target)
        spec["details"]["answers"] = [answer]
        assert json.loads(notify(p, spec, parent=target).stdout)["parent"] == int(
            target
        )


def test_standalone_human_post_and_conversation_are_valid_confirmation_sources(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    registration = json.loads(p.cli("register").stdout)
    monkeypatch.syspath_prepend(p.env["PYTHONPATH"])
    messages = importlib.import_module("board.messages")
    quote = "CIの確認を始めてください。"
    post = messages.post(
        p.env,
        human=True,
        kind="info",
        subject="承認",
        body=quote,
        to=[registration["board_sync"]["name"]],
    )["post"]
    p.cli("agree", "--spec", agreement_spec(p, f"{quote}\n出典 board:{post['id']}"))

    question = messages.ask_human(
        p.env,
        subject="実行条件",
        operation="適用を判断する",
        options="現在のCIを使う案を推奨",
        while_waiting="構成を確認する",
    )["post"]
    source = "会話 2026-12-01 14:10 JST"
    answer = "今のCI構成で進めてください。"
    messages.resolve_human(p.env, post_id=question["id"], source=source, answer=answer)
    spec = notification(p, "agreement", "conversation-confirmation")
    spec["details"]["answers"] = [{"source": source, "quote": answer}]
    spec["resolves"] = [f"board:{question['id']}"]
    notify(p, spec)
    published = p.state()["comments"]["1"][-1]["body"]
    assert source in published and answer in published


def test_completion_is_fixed_across_retry_release_and_new_generation(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    spec = notification(p, "completion", "completion")
    first = json.loads(notify(p, spec).stdout)
    note = p.root / "ended.md"
    note.write_text(
        "Five training and nine evaluation conditions; human acceptance remains."
    )
    notify(p, spec)
    legacy_ended(p)
    p.cli(
        "handoff",
        "--accept",
        "--note-file",
        str(note),
        extra={"CLAUDE_CODE_SESSION_ID": "next-owner"},
    )
    again = json.loads(
        notify(p, spec, extra={"CLAUDE_CODE_SESSION_ID": "next-owner"}).stdout
    )
    assert again["url"] == first["url"]
    assert (
        sum('"event": "notification",' in c["body"] for c in p.state()["comments"]["1"])
        == 1
    )
    assert "Human demonstration unverified" in p.state()["issues"]["1"]["body"]
    spec["details"]["remaining"] = []
    assert (
        "conflict"
        in notify(
            p, spec, extra={"CLAUDE_CODE_SESSION_ID": "next-owner"}, ok=False
        ).stderr
    )


def test_notification_response_loss_reconciles_without_reposting(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    spec = notification(p)
    notify(p, spec, extra={"PARENT_FAIL_AFTER_COMMENT": "1"}, ok=False)
    notify(p, spec)
    assert len(p.state()["comments"]["1"]) == 1


@pytest.mark.parametrize(
    "fault", ["missing_evidence", "unknown_kind", "unresolved_key"]
)
def test_invalid_notification_never_posts_to_parent(
    parent_env: ParentEnv, fault: str
) -> None:
    p = parent_env
    p.cli("register")
    spec = notification(p)
    if fault == "missing_evidence":
        spec["evidence"] = ["https://github.com/o/r/issues/1#issuecomment-999999"]
    elif fault == "unknown_kind":
        spec["kind"] = "routine"
    else:
        spec["resolves"] = ["unknown-question"]
    notify(p, spec, ok=False)
    assert not p.state()["comments"].get("1")


def test_uncertain_parent_post_never_retries_without_remote_evidence(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    spec = notification(p)
    notify(p, spec, extra={"PARENT_FAIL_PATH": "repos/o/r/issues/1/comments"}, ok=False)
    for _ in range(2):
        assert "uncertain" in notify(p, spec, ok=False).stderr
    assert not p.state()["comments"]["1"]
    assert (
        len(
            [c for c in p.calls() if "POST" in c and "repos/o/r/issues/1/comments" in c]
        )
        == 1
    )


def test_later_human_close_approval_is_a_difference_and_keeps_unverified_work(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.agreed()
    done = json.loads(notify(p, notification(p, "completion", "completion")).stdout)
    quote = "これについては人間の合意済みとしてクローズしちゃっていいです。"
    state = p.state()
    state["comments"]["1"].append(
        {"id": 10000, "user": {"login": "operator"}, "body": quote}
    )
    p.save(state)
    spec = {
        "schema_version": 1,
        "key": "human-close",
        "kind": "agreement",
        "summary": "クローズ承認の差分。実演確認を実施した記録ではない。",
        "evidence": [done["record_url"]],
        "resolves": [],
        "details": {
            "change": "人間がクローズを承認",
            "impact": "完了報告の未確認事項・残課題は保持",
            "answers": [
                {
                    "source": "https://github.com/o/r/issues/1#issuecomment-10000",
                    "quote": quote,
                }
            ],
        },
    }
    approved = json.loads(notify(p, spec).stdout)
    rows = p.state()["comments"]["1"]
    marked = [
        json.loads(c["body"].splitlines()[0][len("<!-- parent-session:v1 ") : -4])
        for c in rows
        if c["body"].startswith("<!-- parent-session:")
    ]
    assert [r["key"] for r in marked].count("completion") == 1
    assert len(marked) == 2 and len(rows) == 3
    summary = p.state()["issues"]["1"]["body"]
    assert done["url"] in summary and approved["url"] in summary
    assert "Human demonstration unverified" in summary
    assert any(c["body"] == quote for c in rows)
    assert 10000 in [
        c["id"] for c in json.loads(p.cli("status").stdout)["input_changes"]["comments"]
    ]


@pytest.mark.parametrize("standalone", [False, True])
def test_progress_preserves_human_notes_and_unchanged_sync_does_not_patch(
    parent_env: ParentEnv,
    standalone: bool,
) -> None:
    p = parent_env
    if standalone:
        state = p.state()
        state["issues"]["1"].update(
            title="Human standalone task",
            labels=[{"name": "bug"}],
            body="Original human description.\n",
        )
        p.save(state)
    p.cli("register")
    state = p.state()
    state["issues"]["1"]["body"] += "\nHuman note outside generated progress.\n"
    p.save(state)
    spec = notification(p)
    notify(p, spec)
    assert "Human note outside generated progress." in p.state()["issues"]["1"]["body"]
    assert "Full training after evaluation repair" in p.state()["issues"]["1"]["body"]
    if standalone:
        issue = p.state()["issues"]["1"]
        assert issue["body"].startswith("Original human description.")
        assert issue["labels"] == [{"name": "bug"}] and p.state()["parents"] == {}
    offset = len(p.calls())
    p.cli("reconcile", "--repair-progress")
    p.cli("reconcile", "--repair-progress")
    assert not any("PATCH" in c for c in p.calls()[offset:])


@pytest.mark.parametrize("kind", ["impact", "completion"])
def test_progress_does_not_apply_an_outcome_before_the_current_agreement(
    parent_env: ParentEnv, kind: str
) -> None:
    p = parent_env
    p.agreed()
    spec = notification(
        p, kind, "completion" if kind == "completion" else "training-wait"
    )
    result = json.loads(notify(p, spec).stdout)
    before = p.state()["issues"]["1"]["body"]
    assert "未達・残件: " in before and "過去の成果:" not in before
    p.agreed()
    body = p.state()["issues"]["1"]["body"]
    assert "現在の段階: agreed" in body
    assert "現在の受入: 未確認" in body
    assert "過去の成果:" in body
    assert "現在の未達・残件: 未確認" in body
    assert (
        "過去の通知に記録した残件: " + " / ".join(spec["details"]["remaining"]) in body
    )
    assert result["url"] in body


def test_current_incomplete_acceptance_overrides_a_notice_with_no_remaining_work(
    parent_env: ParentEnv,
) -> None:
    from tests.e2e.agents_ops.test_parent_completion_records import agree
    from tests.support.agents_ops.improvements import acceptance_for

    p = parent_env
    agree(p)
    spec = notification(p, "completion", "completion")
    spec["details"]["remaining"] = []
    result = json.loads(notify(p, spec).stdout)
    finish = acceptance_for(p)
    finish["acceptance"][-1].update(state="unverified", evidence="失敗の表示が未確認。")
    outcome = json.loads(p.cli("release", "--ended", "--spec", p.spec(finish)).stdout)
    assert outcome["assignment"] == "active"
    body = p.state()["issues"]["1"]["body"]
    assert "現在の受入: 未完了" in body
    assert "現在の未達・残件: 未完了" in body
    assert "未達・残件: なし" not in body
    assert "全体の受入は未記録" not in body
    assert "現在の段階: workflow完了照合済み" not in body
    assert "現在の受入記録:" in body and result["url"] in body
    assert "失敗の表示が未確認。" in "\n".join(c["body"] for c in p.comments())


def test_unagreed_acceptance_change_does_not_inherit_reported_no_remaining_work(
    parent_env: ParentEnv,
) -> None:
    from tests.e2e.agents_ops.test_parent_completion_records import agree

    p = parent_env
    agree(p)
    spec = notification(p, "completion", "completion")
    spec["details"]["remaining"] = []
    result = json.loads(notify(p, spec).stdout)
    state = p.state()
    policy = importlib.import_module("parent.policy")
    body = state["issues"]["1"]["body"]
    state["issues"]["1"]["body"] = policy.replace_section(
        body,
        "全体の完了条件",
        policy.raw_section(body, "全体の完了条件") + "\n- [ ] 新しい形式にも対応する。",
    )
    p.save(state)
    p.cli("reconcile", "--repair-progress")
    current = json.loads(p.cli("status").stdout)["completion"]
    assert current["acceptance"] == "unverified" and current["record"] is None
    assert current["requirements"]["available"] is False
    body = p.state()["issues"]["1"]["body"]
    assert "現在の未達・残件: 未確認" in body
    assert "未達・残件: なし" not in body
    assert "通知に記録した残件: なし" in body and result["url"] in body


def test_corrupted_notification_outbox_is_not_reset_to_an_empty_state(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    spec = notification(p)
    notify(p, spec)
    directory = (
        Path(p.env["XDG_STATE_HOME"])
        / "tennis-lab-agents/parent-sessions/comment-outbox"
    )
    path = next(
        f
        for f in directory.glob("*.json")
        if json.loads(f.read_text())["key"] == "notification:training-wait"
    )
    path.write_text("{}")
    before = p.state()
    assert "invalid comment journal" in notify(p, spec, ok=False).stderr
    assert p.state() == before and path.read_text() == "{}"


def test_legacy_only_parent_continues_without_copying_or_filling_fields(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    policy = importlib.import_module("parent.policy")
    agreement = {
        "purpose": "Legacy experiment",
        "scope": "Parent and child",
        "behavior": "Continue with fixed inputs",
        "acceptance": "Published evidence",
        "human_confirmation": "Human: proceed with these conditions",
    }
    old = [
        {
            "id": 1,
            "user": {"login": "operator"},
            "body": policy.marker({"parent": 1, "event": "assigned", "generation": 1})
            + "\n\n担当開始。担当指定と要件合意は別段階です。要件を確認してから分割・委任します。",
        },
        {
            "id": 2,
            "user": {"login": "operator"},
            "body": policy.marker(
                {
                    "parent": 1,
                    "event": "agreed",
                    "revision": 1,
                    "agreement": agreement,
                    "agreement_sha256": policy.digest(agreement),
                }
            ),
        },
    ]
    state = p.state()
    state["comments"]["1"] = old
    p.save(state)
    registry = (
        Path(p.env["XDG_STATE_HOME"])
        / "tennis-lab-agents/parent-sessions/registry.json"
    )
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(
        json.dumps(
            {
                "version": 1,
                "parents": {
                    "o/r#1": {
                        "session": "claude:" + p.env["CLAUDE_CODE_SESSION_ID"],
                        "status": "active",
                        "generation": 1,
                        "tasks": {},
                        "reviews": [],
                    }
                },
            }
        )
    )
    assert json.loads(p.cli("status").stdout)["phase"] == "要件合意済み"
    p.cli(
        "note",
        "--body-file",
        p.note("Continuing the old parent with new evidence storage."),
    )
    p.child("legacy-next")
    assert p.state()["comments"]["1"] == old
    assert evidence_number(p.state()) != 1
    assert "requirements_sha256" not in json.loads(
        old[1]["body"].splitlines()[0][len(policy.PREFIX) : -4]
    )


@pytest.mark.parametrize("case", ["ci-policy", "training-wait", "training-milestone"])
def test_historical_parent_decisions_remain_reachable(
    parent_env: ParentEnv, case: str
) -> None:
    p = parent_env
    p.cli("register")
    source, kind, details, units = {
        "ci-policy": (
            "https://github.com/Motoki0705/tennis-lab/issues/1349#issuecomment-6522107679",
            "agreement",
            {
                "change": "朝のCI・自律修復を廃止し、CIはPR pushごとに戻す",
                "impact": "#1495を取消、#1461は多段探索を継続",
                "answers": [
                    {
                        "source": "conversation:2026-10-30",
                        "quote": "設計を根本から変更してCIはPR pushごとに戻します。",
                    }
                ],
            },
            ["PR push", "#1495", "#1461"],
        ),
        "training-wait": (
            "https://github.com/Motoki0705/tennis-lab/issues/1367#issuecomment-6379838901",
            "impact",
            {
                "result": "別配布testを評価CLIが拒否する",
                "decision": "修正を#1476へ分離",
                "affected": ["本学習#1377"],
                "next_action": "#1476の修正を含む固定版まで本学習を待機",
                "achievements": [],
                "remaining": ["#1476の修正確認", "#1377の本学習"],
            },
            ["#1476", "#1377", "待機"],
        ),
        "training-milestone": (
            "https://github.com/Motoki0705/tennis-lab/issues/1581#issuecomment-6759472046",
            "impact",
            {
                "result": "新5ペアの学習と9条件の評価を完了",
                "decision": "追加学習は行わない",
                "affected": ["#1586の集計"],
                "next_action": "比較とknowledge/PRを仕上げる",
                "achievements": ["新5ペア学習・9条件評価", "Drive照合と所有VM停止"],
                "remaining": ["#1586の比較・knowledge/PR"],
            },
            ["新5ペア", "9条件", "#1586", "Drive"],
        ),
    }[case]
    evidence = json.loads(
        p.cli(
            "note",
            "--body-file",
            p.note(
                "原出典: " + source + "\n" + json.dumps(details, ensure_ascii=False)
            ),
        ).stdout
    )["url"]
    spec = {
        "schema_version": 1,
        "kind": kind,
        "key": case,
        "summary": "原記録に基づく親の判断",
        "evidence": [evidence],
        "resolves": [],
        "details": details,
    }
    result = json.loads(notify(p, spec).stdout)
    parent = p.state()["comments"]["1"][0]["body"]
    assert all(unit in parent for unit in units)
    assert result["url"] in p.state()["issues"]["1"]["body"]
    assert evidence in parent
    assert source in next(
        c["body"] for c in p.comments() if c["id"] == int(evidence.rsplit("-", 1)[1])
    )
