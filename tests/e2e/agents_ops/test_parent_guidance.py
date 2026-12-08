"""Recovery commands use the same validation and writes as normal operations."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, cast

from tests.e2e.agents_ops.test_manual_worker_runs import store
from tests.e2e.agents_ops.test_parent_records_automation import child_input, follow
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env


def test_common_parent_refusals_offer_readable_recovery(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    policy = importlib.import_module("parent.policy")
    remote = p.state()
    issue = remote["issues"]["1"]
    issue["body"] = policy.replace_section(
        issue["body"], "全体の完了条件", "- [ ] 終了結果を照合する。"
    )
    p.save(remote)
    p.agreed()
    p.child("existing")

    def refusal(
        command: str, *arguments: str, stdin: str | None = None
    ) -> dict[str, Any]:
        result = p.cli(command, *arguments, stdin=stdin, ok=False)
        error = cast(dict[str, Any], json.loads(result.stderr.splitlines()[-1]))
        assert result.returncode == 2
        assert error["reason"] and error["repair"] and error["applied"] == "none"
        return error

    syntax = refusal("create-child", "--spec", "-", stdin='{"key":\n?}')
    assert syntax["error"] == "invalid_json" and syntax["facts"] == {
        "line": 2,
        "column": 1,
    }
    template = json.loads(p.cli(*follow(syntax, "create-child-template")).stdout)
    assert [
        child["number"] for child in template["facts"]["eligible_dependencies"]
    ] == [10]
    spec = child_input(template)
    spec["dependencies"] = [11]
    wrong_dependency = refusal("create-child", "--spec", "-", stdin=json.dumps(spec))
    assert wrong_dependency["error"] == "child_dependency_invalid"
    assert wrong_dependency["facts"] == {"invalid": [11], "eligible": [10]}
    assert follow(wrong_dependency, "create-child-template") == (
        "create-child-template",
    )

    reservation = refusal(
        "record-worker-run", "--child", "10", "--run-dir", str(p.root)
    )
    assert reservation["error"] == "reservation_mismatch"
    assert reservation["facts"]["reserved"] is False
    assert follow(reservation, "reconcile") == ("reconcile",)

    missing = "https://github.com/o/r/issues/1#issuecomment-999"
    spec = {
        "schema_version": 1,
        "kind": "impact",
        "key": "verify",
        "summary": "検証結果",
        "evidence": [missing],
        "resolves": [],
        "details": {
            "result": "結果",
            "decision": "判断",
            "next_action": "次の対応",
            "affected": ["作業"],
            "achievements": [],
            "remaining": [],
        },
    }
    evidence = refusal("notify", "--spec", "-", stdin=json.dumps(spec))
    assert evidence["error"] == "notification_evidence_missing"
    assert evidence["facts"]["missing"] == [missing]
    records = json.loads(p.cli(*follow(evidence, "evidence")).stdout)["records"]
    assert {record["url"] for record in records} >= set(evidence["facts"]["available"])

    template = json.loads(p.cli("acceptance-template").stdout)
    spec = template["input"]
    spec["acceptance"] = [{"id": "agreement", "state": "met", "evidence": "照合した。"}]
    acceptance = refusal("release", "--ended", "--spec", "-", stdin=json.dumps(spec))
    assert acceptance["error"] == "acceptance_incomplete"
    assert acceptance["facts"]["missing"] == ["ac-1"]
    assert follow(acceptance, "acceptance-template") == ("acceptance-template",)
    assert json.loads(p.cli("inbox").stdout)["assignment"] == "active"


def save_progression(
    p: ParentEnv,
    serial: str,
    *,
    status: str,
    kind: str | None,
    pr: int,
    at: float | None = None,
) -> tuple[str, str | None]:
    registry = store(p)
    progress = importlib.import_module("lib.ops_review.progression")
    notify = importlib.import_module("lib.ops_review.progression_notify")
    run = f"parent-1-{serial * 32}"
    with registry.locked():
        row = registry.parents["o/r#1"]
        state = progress.new_state(
            {
                "schema_version": 4,
                "review_run_id": run,
                "repo": "o/r",
                "parent_issue": 1,
                "prs": [{"number": pr, "head_sha": "a" * 40, "issues": [10]}],
            },
            owner=row["session"],
            generation=row["generation"],
        )
        state["status"] = status
        identifier = None
        if kind is not None:
            target = state["targets"][str(pr)]
            target["stage"] = status
            event = {
                "id": 1,
                "kind": kind,
                "pr": pr,
                "at": int(serial) if at is None else at,
                "delivered": True,
            }
            if kind == "blocker_objection":
                target["resume_stage"] = "blocker_wait"
                event["reason"] = "blocker_decisions_required"
                event["blocker_responses"] = [
                    {
                        "pr": pr,
                        "finding": {"id": "B1"},
                        "response": {
                            "status": "objected",
                            "reason": "合意範囲を照合する。",
                        },
                    },
                ]
            elif kind == "blockers_resolved":
                target["stage"] = "dependency_wait"
                event["blocker_responses"] = [
                    {
                        "pr": pr,
                        "finding": {"id": "B1"},
                        "response": {"status": "fixed", "head_sha": "a" * 40},
                    },
                ]
            state["events"].append(event)
            if notify.handles_event(event):
                row.setdefault("progression_notifications", {})[f"{run}:1"] = (
                    notify.record(state, event, float(serial))
                )
            identifier = notify.receipt_id(run, 1)
        runs = row.setdefault("post_merge_confirmations", [])
        if run not in runs:
            runs.append(run)
            row["latest_progression_id"] = run
        path = registry.directory / "progressions" / run / "state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        progress.save(path, state)
        registry.save()
    return run, identifier


def test_receive_ignores_unreceived_completion_from_previous_assignment(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    old, _ = save_progression(
        p, "1", status="completed", kind="completed", pr=100
    )
    p.cli("release", "--note-file", p.note("次の担当へ移る。"))
    p.cli("register")
    current, _ = save_progression(p, "2", status="running", kind=None, pr=101)
    args = ("receive-worker", "--timeout", "0")
    result = p.cli(*args, ok=False)
    assert result.returncode == 124 and json.loads(result.stdout)["event"] is None
    board = importlib.import_module("board.display")
    assert "[merge-progression]" not in board.context(p.env)

    save_progression(p, "2", status="completed", kind="completed", pr=101)
    received = json.loads(p.cli(*args).stdout)
    assert received["event"]["run_id"] == current
    assert p.cli(*args, ok=False).returncode == 124
    assert p.cli(*args, "--run-id", old, ok=False).returncode == 124


def test_receive_drains_all_parallel_progressions_once(parent_env: ParentEnv) -> None:
    p = parent_env
    p.cli("register")
    for serial, pr in (("1", 100), ("2", 101), ("3", 102)):
        save_progression(p, serial, status="running", kind=None, pr=pr)

    args = ("receive-worker", "--timeout", "0")
    save_progression(p, "3", status="completed", kind="completed", pr=102, at=4)
    received = [json.loads(p.cli(*args).stdout)]
    save_progression(p, "2", status="completed", kind="completed", pr=101, at=5)
    save_progression(p, "1", status="completed", kind="completed", pr=100, at=6)
    received.extend(json.loads(p.cli(*args).stdout) for _ in range(2))

    assert [
        (value["status"], value["event"]["kind"], value["event"]["pr"])
        for value in received
    ] == [
        ("received", "completed", 102),
        ("received", "completed", 100),
        ("received", "completed", 101),
    ]
    assert follow(received[0], "receive-worker") == ("receive-worker", "--timeout", "300")
    assert p.cli(*args, ok=False).returncode == 124
    identifier = received[1]["event"]["id"]
    replay = json.loads(p.cli("receive-worker", "--result-id", identifier).stdout)
    assert replay["status"] == "already_received"
    assert replay["event"] == received[1]["event"]


def test_receive_timeout_guides_to_results_available_by_run_id(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.cli("register")
    run, identifier = save_progression(
        p, "1", status="running", kind="blockers_resolved", pr=100
    )
    withdrawn, withdrawal_id = save_progression(
        p, "2", status="withdrawn", kind="pr_withdrawn", pr=101
    )
    unscoped_args = ("receive-worker", "--timeout", "0")
    unscoped = p.cli(*unscoped_args, ok=False)
    assert unscoped.returncode == 124
    timeout = json.loads(unscoped.stdout)
    assert timeout["error"] == "receipt_timeout" and timeout["event"] is None
    assert all(
        term in timeout["repair"]
        for term in ("--run-id", "blockers_resolved", "pr_withdrawn")
    )
    assert follow(timeout, "receive-worker") == unscoped_args

    args = ("receive-worker", "--run-id", run, "--timeout", "0")
    received = json.loads(p.cli(*args).stdout)
    event = received["event"]
    assert (event["id"], event["kind"]) == (identifier, "blockers_resolved")
    assert event["blocker_responses"][0]["response"]["status"] == "fixed"
    assert received["next_actions"][0]["arguments"]["run_id"] == run
    assert p.cli(*args, ok=False).returncode == 124
    withdrawal = json.loads(p.cli(*unscoped_args, "--run-id", withdrawn).stdout)["event"]
    assert (withdrawal["id"], withdrawal["kind"]) == (withdrawal_id, "pr_withdrawn")


def save_manual_turn(p: ParentEnv, directory: Path, state: str) -> str | None:
    registry = store(p)
    workers = importlib.import_module("parent.worker_notifications")
    directory.mkdir()
    delegation_id = "a" * 32
    with registry.locked():
        row = registry.parents["o/r#1"]
        task = row["tasks"]["10"]
        if previous := task.get("manual_followup"):
            task.setdefault("manual_followup_history", {})[previous["id"]] = previous
        followup = {
            "id": directory.name,
            "delegation_id": delegation_id,
            "run_dir": str(directory),
            "run_dirs": [str(directory)],
            "owner": row["session"],
            "generation": row["generation"],
            "state": state,
            "reason": "判断が必要" if state == "needs_parent" else None,
            "wait": None,
            "resumptions": [],
        }
        task.update(delegation_id=delegation_id, manual_followup=followup)
        task.setdefault("worker_runs", []).append({
            "delegation_id": delegation_id,
            "run_dir": str(directory),
            "kind": "registered",
            "recorded_at": "2026-12-07T00:00:00+00:00",
        })
        notice = workers.record(row, followup, 10, "primary") if state != "running" else None
        registry.save()
    return None if notice is None else str(notice["id"])


def test_receive_and_hook_use_the_current_manual_attempt(
    parent_env: ParentEnv, tmp_path: Path
) -> None:
    p = parent_env
    p.agreed()
    p.child("worker")
    old = save_manual_turn(p, tmp_path / "old", "needs_parent")
    assert old is not None
    board = importlib.import_module("board.display")
    assert "[worker-result]" in board.context(p.env)

    save_manual_turn(p, tmp_path / "active", "running")
    assert "[worker-result]" not in board.context(p.env)
    args = ("receive-worker", "--child", "10", "--timeout", "0")
    pending = p.cli(*args, ok=False)
    assert pending.returncode == 124 and json.loads(pending.stdout)["event"] is None

    current = save_manual_turn(p, tmp_path / "finished", "needs_parent")
    assert "[worker-result] 未対応:1件" in board.context(p.env)
    assert json.loads(p.cli(*args).stdout)["event"]["id"] == current
    explicit = json.loads(p.cli("receive-worker", "--result-id", old).stdout)
    assert explicit["event"]["id"] == old


def test_inbox_shows_mixed_pending_items_without_receiving_them(
    parent_env: ParentEnv, tmp_path: Path
) -> None:
    p = parent_env
    p.agreed()
    p.child("worker")
    _, parent_wait = save_progression(
        p, "1", status="parent_wait", kind="parent_wait", pr=100
    )
    _, objection = save_progression(
        p, "2", status="parent_wait", kind="blocker_objection", pr=101
    )
    save_progression(p, "3", status="running", kind=None, pr=102)
    board = importlib.import_module("board.messages")
    details = importlib.import_module("board.questions").Details
    question = board.post(
        p.env,
        to=["human"],
        kind="question",
        subject="合意の確認",
        body="変更範囲を確認する。",
        question_details=details("作業範囲を確定する", "現行の範囲", "回帰を準備する"),
        question_parent=1,
    )["post"]
    answer = board.reply(
        p.env,
        post_id=question["id"],
        body="現在の対象範囲で進めてください。",
        human=True,
    )["post"]
    registry = store(p)
    identifier = save_manual_turn(p, tmp_path / "saved-worker", "needs_parent")
    assert identifier is not None
    before = registry.read_data()
    inbox = json.loads(p.cli("inbox").stdout)
    assert inbox["worker_results"] == [
        {"child": 10, "worker": "primary", "id": identifier, "state": "needs_parent"}
    ]
    assert [(review["id"], review["kind"]) for review in inbox["review_decisions"]] == [
        (objection, "blocker_objection"),
        (parent_wait, "parent_wait"),
    ]
    assert inbox["human_answers"][0]["source"] == f"board:{answer['id']}"
    assert [task["child"] for task in inbox["remaining"]["tasks"]] == [10]
    template = json.loads(p.cli("agreement-template").stdout)
    assert (
        template["input"]["human_confirmation"]
        == f"{answer['body']}\n出典 board:{answer['id']}"
    )
    assert registry.read_data() == before
    args = ("receive-worker", "--timeout", "0")
    received_objection = json.loads(p.cli(*args).stdout)
    assert received_objection["event"]["id"] == objection
    decision = received_objection["next_actions"][0]
    assert decision["required_input"]["input"]["decisions"][0]["id"] == "B1"
    assert json.loads(p.cli(*args).stdout)["event"]["id"] == parent_wait
    assert json.loads(p.cli(*args).stdout)["event"]["id"] == identifier
    assert p.cli(*args, ok=False).returncode == 124
    received = json.loads(p.cli("inbox").stdout)
    assert received["worker_results"] == [{**inbox["worker_results"][0], "received": True}]
    assert any(
        row["arguments"].get("result_id") == identifier for row in received["next_actions"]
    )
    save_manual_turn(p, tmp_path / "continued", "running")
    assert json.loads(p.cli("inbox").stdout)["worker_results"] == []


def test_child_creation_retries_registry_conflict_after_confirmed_post(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    p.agreed()
    template = json.loads(p.cli("create-child-template").stdout)
    assert follow(template, "create-child") == ("create-child", "--spec", "-")
    result = p.cli(
        "create-child", "--spec", p.spec(child_input(template)),
        entry=(
            "-c",
            """
import json, sys
from pathlib import Path

from issues.transport import HTTPClient
from parent import command_attempt
from parent.cli_impl import main
from parent.github import GitHub
from parent.state import Store, state_directory

request = HTTPClient.request_response
issue_rows = GitHub.issue_rows
changed = False

def update_between_observation_and_revalidation(client, method, endpoint, payload=None, **kw):
    global changed
    response = request(client, method, endpoint, payload, **kw)
    if method == "POST" and endpoint == "repos/o/r/issues" and 200 <= response.status < 300 and not changed:
        changed = True
        spec_file = Path(sys.argv[sys.argv.index("--spec") + 1])
        revised = json.loads(spec_file.read_text())
        revised["key"] = "edited-while-request-was-running"
        spec_file.write_text(json.dumps(revised))
        token = command_attempt.ACTIVE.set(None)
        try:
            with Store(state_directory()).locked() as peer:
                peer.parents["o/r#1"]["launch_policy"] = {
                    "schema_version": 1, "max_parallel_children": 3, "reason": "別プロセスの更新"
                }
                peer.save()
        finally:
            command_attempt.ACTIVE.reset(token)
    return response

def delayed_listing(client):
    return [issue for issue in issue_rows(client) if not (changed and issue["number"] == 10)]

HTTPClient.request_response = update_between_observation_and_revalidation
GitHub.issue_rows = delayed_listing
raise SystemExit(main())
""",
        ),
    )
    value = json.loads(result.stdout)
    assert value["child"] == 10 and value["reused"] is True
    assert list(p.state()["parents"].values()) == [1]
    assert "key=worker" in p.state()["issues"]["10"]["body"]
    state = store(p).read_record("o/r#1")
    assert state["launch_policy"]["max_parallel_children"] == 3
    assert "10" in state["tasks"]
