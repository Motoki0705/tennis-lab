"""Review findings exercised through real CLI/adapters and bounded fake GitHub."""

from __future__ import annotations

import copy
import fcntl
import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.agents_ops.test_dispatcher_supervisor import d as d
from tests.e2e.agents_ops.test_manual_worker_runs import reserved as reserved
from tests.e2e.agents_ops.test_parent_session import (
    ParentEnv,
    evidence_number,
    make_review_env,
    run_git,
)
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_progression_cli import (
    join_controller,
    prepared,
    progression_path,
    request,
)
from tests.support.agents_ops.model_pins import (
    CONFIG,
    OLD_SOL,
    REVIEW_FIXED_MODEL,
    previous_config,
)
from tests.support.agents_ops.runtime_dev import use_repository


def registry(p: ParentEnv) -> Any:
    return importlib.import_module("parent.state").Store(
        Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    )


@pytest.mark.parametrize("source", ["registry", "body"])
def test_stopped_direct_work_never_merges_and_independent_pr_finishes(
    parent_env: ParentEnv,
    source: str,
) -> None:
    p = parent_env
    review = make_review_env(p, independent=True, pr_count=2)
    p.cli("stop", "--child", "10", "--spec", p.detail())
    if source == "body":
        with registry(p).locked() as saved:
            saved.parents["o/r#1"]["tasks"]["10"]["stopped"] = False
            saved.save()
    else:
        remote = p.state()
        policy = importlib.import_module("parent.policy")
        remote["issues"]["10"]["body"] = policy.replace_section(
            remote["issues"]["10"]["body"], "作業状況・停止事項", "継続する。"
        )
        p.save(remote)
    value = json.loads(
        p.cli(
            "merge-continue",
            "--instruction-file",
            p.note("独立した成果だけ進める。"),
            "--wait",
        ).stdout
    )
    rows = {r["number"]: r for r in value["prs"]}
    assert rows[100]["stage"] == "parent_wait" and "stopped" in rows[100]["reason"]
    path = (
        registry(p).directory
        / "progressions"
        / review.request["review_run_id"]
        / "state.json"
    )
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text())
    assert state["targets"]["101"]["stage"] == "completed"
    assert [c[2] for c in p.calls() if c[:2] == ["pr", "merge"]] == ["101"]


@pytest.mark.parametrize(
    "fault", [None, "open_pr", "issue_open", "main_ci", "missing_commit"]
)
def test_legacy_merged_prs_can_be_confirmed_without_review_or_merge(
    parent_env: ParentEnv,
    fault: str | None,
) -> None:
    p = parent_env
    numbers, _, calls = prepared(p, count=2)
    for n in (10, 11):
        p.cli(
            "record-result",
            "--child",
            str(n),
            "--evidence-file",
            p.note("旧方式の受入済み成果。"),
        )
    for n in numbers:
        done = subprocess.run(
            [
                "gh",
                "pr",
                "merge",
                str(n),
                "--merge",
                "--match-head-commit",
                next(pr["head"]["sha"] for pr in p.state()["prs"] if pr["number"] == n),
            ],
            cwd=p.repo,
            env=p.env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
    archived = {
        "state": "complete",
        "request": {
            "schema_version": 1,
            "review_run_id": "parent-1-legacy",
            "prs": [{"number": n} for n in numbers],
        },
    }
    with registry(p).locked() as saved:
        saved.parents["o/r#1"]["reviews"].append(copy.deepcopy(archived))
        saved.save()
    remote = p.state()
    if fault == "open_pr":
        remote["prs"][0].update(
            state="open", merged=False, merged_at=None, merge_commit_sha=None
        )
    elif fault == "issue_open":
        remote["issues"]["10"].update(state="open", state_reason=None)
    elif fault == "main_ci":
        # Confirmation does not wait for or judge the merge commit's main CI.
        remote["prs"][0]["statusCheckRollup"][0]["conclusion"] = "FAILURE"
    p.save(remote)
    p.env.pop("AGENT_AUTO_MERGE", None)  # Confirmation has no merge permission.
    if fault == "missing_commit":
        p.env["PARENT_FAIL_GET_PATH"] = (
            "repos/o/r/commits/" + remote["prs"][0]["merge_commit_sha"]
        )
    confirmed = fault in {None, "main_ci"}
    before = len(p.calls())
    response = p.cli(
        "merge-confirm",
        "--prs",
        *map(str, numbers),
        "--wait",
        ok=None,
    )
    if fault in {"open_pr", "missing_commit"}:
        assert response.returncode == 2
        assert ("merged" if fault == "open_pr" else "503") in response.stderr
    else:
        assert response.returncode == 0, response.stderr
        value = json.loads(response.stdout)
        if confirmed:
            assert value["status"] == "completed"
        else:
            assert value["status"] in {"parent_wait", "running"}
            assert (
                next(t for t in value["prs"] if t["number"] == 100)["stage"]
                == "parent_wait"
            )
        if confirmed:
            with registry(p).locked() as saved:
                # The production completion consumer reads the new receipt, not legacy approval.
                check = importlib.import_module(
                    "lib.ops_review.merge_gate_impl"
                ).completion
                for n in numbers:
                    assert check(saved, "o/r", 1, n)["issues_confirmed"]
    if confirmed:
        # --wait reports persisted state. The controller captures the event
        # after that state becomes visible; join it before reading the capture.
        join_controller(progression_path(p, value))
        capture_file = (
            registry(p).directory
            / "progressions"
            / value["review_run_id"]
            / "decision-capture.json"
        )
        captured = importlib.import_module("decision_logs.capture").Operation.load(
            Path(json.loads(capture_file.read_text())["operation"])
        )
        assert captured.row["operation"] == "verify"
        results = [
            entry["record"]
            for entry in captured.row["entries"]
            if entry["record"]["kind"] == "result"
        ]
        assert results and all(r["data"]["observer"] == "machine" for r in results)
    if confirmed:
        import sys

        script = p.root / "confirm-completion.py"
        script.write_text(
            "from parent.state import Store,state_directory\nfrom parent.github import GitHub\nfrom parent.session import ParentSession\nfrom parent.development import verify_completion\nimport json,os\ns=Store(state_directory())\nwith s.locked():\n p=ParentSession(GitHub('o/r',store=s),s,1,'claude:'+os.environ['CLAUDE_CODE_SESSION_ID'])\n print(json.dumps(verify_completion(p)))\n"
        )
        completed = subprocess.run(
            [sys.executable, str(script)],
            cwd=p.repo,
            env=p.env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout) == numbers
    assert calls.read_text() == ""
    assert not any(c[:2] == ["pr", "merge"] for c in p.calls()[before:])
    assert registry(p).read_data()["parents"]["o/r#1"]["reviews"] == [archived]


@pytest.mark.parametrize(
    "prior", ["review_paused", "repair_paused", "running", "active", "legacy_ci_wait"]
)
def test_merge_confirm_takes_over_a_manual_merge_from_a_paused_progression(
    parent_env: ParentEnv,
    prior: str,
) -> None:
    # #2875: the run that owned the PR stopped in parent_wait and could not
    # recover, so the parent merged by hand. Confirmation used to refuse while
    # that run kept the PR's lease.
    p = parent_env
    numbers, fake, calls = prepared(p, count=1)
    (n,) = numbers
    remote = p.state()
    if prior == "legacy_ci_wait":
        remote["prs"][0]["mergeable"] = False
    else:
        remote["prs"][0]["labels"] = [{"name": "needs-human"}]
    p.save(remote)
    value = request(p, numbers, fake)
    assert value["status"] == "parent_wait"
    path = progression_path(p, value)
    join_controller(path)
    remote = p.state()
    remote["prs"][0].update(labels=[], mergeable=True)
    p.save(remote)
    done = subprocess.run(
        [
            "gh",
            "pr",
            "merge",
            str(n),
            "--merge",
            "--match-head-commit",
            p.state()["prs"][0]["head"]["sha"],
        ],
        cwd=p.repo,
        env=p.env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    after_manual_merge = len(p.calls())
    before = json.loads(path.read_text())
    if prior == "active":
        before["status"] = "running"
    elif prior == "repair_paused":
        # The #2875 incident: a repair attempt whose runtime never completed.
        before["targets"][str(n)].update(
            stage="parent_wait",
            resume_stage="repair_pending",
            reason="recovery_required",
        )
    elif prior == "legacy_ci_wait":
        target = before["targets"][str(n)]
        assert before["review"]["stage"] == "accepted"
        assert target["stage"] == "parent_wait"
        review_calls = calls.read_bytes()
        target.update(
            resume_stage="ci_wait",
            reason="ci_timeout",
            ci_head=target["head_sha"],
            ci_since=1000,
        )
    path.write_text(json.dumps(before))
    if prior == "legacy_ci_wait":
        result = json.loads(
            p.cli(
                "merge-continue",
                "--run-id",
                value["review_run_id"],
                "--instruction-file",
                p.note("現在のPR状態を照合する。"),
                "--wait",
            ).stdout
        )
        assert result["status"] == "parent_wait"
        (target,) = result["prs"]
        assert target["reason"] == "PR merged outside this progression"
        assert target["resume_stage"] == "gate_wait"
        join_controller(path)
        assert calls.read_bytes() == review_calls
    p.env.pop("AGENT_AUTO_MERGE", None)
    with path.with_suffix(".lock").open("a") as lock:
        if prior == "running":
            fcntl.flock(lock, fcntl.LOCK_EX)
        response = p.cli("merge-confirm", "--prs", str(n), "--wait", ok=None)
    state = json.loads(path.read_text())
    if prior in {"running", "active"}:
        assert response.returncode == 2
        expected = "is running" if prior == "running" else "is not paused"
        assert f"PR #{n}: progression {value['review_run_id']} {expected}" in (
            response.stderr
        )
        assert state == before
        assert (
            registry(p)
            .read_data()["parents"]["o/r#1"]
            .get("post_merge_confirmations", [])
            == []
        )
        return
    assert response.returncode == 0, response.stderr
    confirmed = json.loads(response.stdout)
    assert confirmed["status"] == "completed"
    assert not any(
        c[:2] == ["pr", "merge"] for c in p.calls()[after_manual_merge:]
    )
    target = state["targets"][str(n)]
    assert "resume_stage" not in target
    assert (target["stage"], target["transferred_to"]) == (
        "transferred",
        confirmed["review_run_id"],
    )
    assert state["status"] == "completed"
    check = importlib.import_module("lib.ops_review.merge_gate_impl").completion
    with registry(p).locked() as saved:
        assert check(saved, "o/r", 1, n)["issues_confirmed"]
    # Confirming again reuses the finished run.
    again = json.loads(p.cli("merge-confirm", "--prs", str(n)).stdout)
    assert again == {
        "review_run_id": confirmed["review_run_id"],
        "reused": True,
        "runtime": {"mode": "dev"},
        "status": "completed",
    }


def test_rerun_merge_confirm_releases_a_confirmation_blocked_before_takeover(
    parent_env: ParentEnv,
) -> None:
    # #2875: a confirmation saved before takeover existed stopped on the
    # paused run's lease. Re-running merge-confirm hands the PR over, and
    # merge-continue then finishes the same confirmation.
    import sys

    p = parent_env
    numbers, fake, _ = prepared(p, count=1)
    (n,) = numbers
    remote = p.state()
    remote["prs"][0]["labels"] = [{"name": "needs-human"}]
    p.save(remote)
    paused = request(p, numbers, fake)
    assert paused["status"] == "parent_wait"
    join_controller(progression_path(p, paused))
    remote = p.state()
    remote["prs"][0]["labels"] = []
    p.save(remote)
    head = remote["prs"][0]["head"]["sha"]
    merged = subprocess.run(
        ["gh", "pr", "merge", str(n), "--merge", "--match-head-commit", head],
        cwd=p.repo,
        env=p.env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert merged.returncode == 0, merged.stderr
    p.env.pop("AGENT_AUTO_MERGE", None)
    script = p.root / "confirm-without-takeover.py"
    script.write_text(f"""\
import contextlib, json, os
from lib.ops_review import post_merge
from parent.github import GitHub
from parent.session import ParentSession
from parent.state import Store, state_directory

@contextlib.contextmanager
def before_takeover(*args):
    yield (lambda: None), {{}}

post_merge.parked_claims = before_takeover
store = Store(state_directory())
with store.locked():
    session = ParentSession(
        GitHub("o/r", store=store),
        store,
        1,
        "claude:" + os.environ["CLAUDE_CODE_SESSION_ID"],
    )
    print(json.dumps(post_merge.register(session, [{n}])))
""")
    saved = subprocess.run(
        [sys.executable, str(script)],
        cwd=p.repo,
        env=p.env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert saved.returncode == 0, saved.stderr
    identifier = json.loads(saved.stdout)["review_run_id"]
    blocked = p.cli(
        "merge-continue",
        "--run-id",
        identifier,
        "--instruction-file",
        p.note("確認を続ける。"),
        "--wait",
        ok=None,
    )
    assert "PR has an unfinished progression" in blocked.stdout + blocked.stderr

    reused = json.loads(p.cli("merge-confirm", "--prs", str(n)).stdout)
    assert reused["review_run_id"] == identifier and reused["reused"] is True
    prior = json.loads(progression_path(p, paused).read_text())
    assert prior["targets"][str(n)]["transferred_to"] == identifier
    finished = json.loads(
        p.cli(
            "merge-continue",
            "--run-id",
            identifier,
            "--instruction-file",
            p.note("止まったrunから引き継いだ。"),
            "--wait",
        ).stdout
    )
    assert finished["status"] == "completed"
    check = importlib.import_module("lib.ops_review.merge_gate_impl").completion
    with registry(p).locked() as row:
        assert check(row, "o/r", 1, n)["issues_confirmed"]


def test_review_context_and_mcp_include_bound_evidence_and_dependency_pr(
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = parent_env
    numbers, fake, calls = prepared(p, count=2)
    remote = p.state()
    policy = importlib.import_module("parent.policy")
    remote["issues"]["10"]["body"] = policy.replace_section(
        remote["issues"]["10"]["body"], "依存関係", "#11 の後。"
    )
    remote["prs"][1].update(
        merged=True, state="closed", merged_at="2026-11-16T00:00:00Z"
    )
    remote["issues"]["11"].update(state="closed", state_reason="completed")
    p.save(remote)
    with registry(p).locked() as saved:
        saved.parents["o/r#1"]["tasks"]["10"]["dependencies"] = [11]
        saved.save()
    evidence = evidence_number(remote)
    original = [c["body"] for c in remote["comments"][str(evidence)]]
    value = request(p, [numbers[0]], fake)
    assert value["status"] == "completed", value
    context = json.loads(calls.read_text().splitlines()[0])["context"]
    by_issue = {r["issue"]["number"]: r for r in context["issues"]}
    assert evidence in by_issue, (
        "reviewer must receive the agreement's actual evidence container"
    )
    assert [c["body"] for c in by_issue[evidence]["comments"]] == original
    assert {r["pr"]["number"] for r in context["prs"]} == set(numbers)
    config = json.loads(
        (
            registry(p).directory
            / "progressions"
            / value["review_run_id"]
            / "review-1/retrieval-config.json"
        ).read_text()
    )
    assert evidence in config["github_scope"]["issues"]
    assert set(numbers) <= set(config["github_scope"]["prs"])
    dependency_head = remote["prs"][1]["head"]["sha"]
    assert dependency_head in config["github_scope"]["ci_heads"]
    for k, v in p.env.items():
        monkeypatch.setenv(k, v)
    server = importlib.import_module(
        "lib.review_tools.review_server_impl"
    ).ReviewRetrieval(config)
    response = server.call("github_item", {"kind": "issue", "number": evidence})
    assert response["ok"], response
    assert server.call("github_item", {"kind": "pr", "number": numbers[1]})["ok"]
    dependency_ci = server.call("ci_runs", {"head_sha": dependency_head})
    assert dependency_ci["ok"], dependency_ci
    assert (
        server.call("github_item", {"kind": "issue", "number": 999})["error"]["code"]
        == "FORBIDDEN_SCOPE"
    )


def archived_blocker_progression(session: Any, pr: int, options: dict[str, Any]) -> Path:
    gate = importlib.import_module("lib.ops_review.merge_gate_impl")
    settings = importlib.import_module("lib.review_settings")
    choice = settings.choose(
        settings.load_policy(), model=REVIEW_FIXED_MODEL, reason="Fixture broad review"
    )
    with session.store.locked():
        response = gate.register(
            session, [pr], "Review requirement", None, choice, options
        )
    path = gate.state_path(session.store, response["review_run_id"])
    state = json.loads(path.read_text())
    state["status"] = "parent_wait"
    state["review"] = {
        "stage": "parent_wait",
        "round": 1,
        "result": {
            "verdict": "major",
            "summary": "Fix behavior",
            "major": [
                {
                    "prs": [pr],
                    "title": "Incorrect behavior",
                    "detail": "Repair with the creator",
                }
            ],
        },
    }
    gate.save(path, state)
    return Path(path)


def test_dispatcher_blocker_continuation_rebinds_same_worker_then_merges(
    d: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import sys

    from tests.e2e.agents_ops.test_parent_development import (
        child_tree,
        drain,
        launch,
        workflow,
    )
    from tests.e2e.agents_ops.test_parent_session import FAKE_GH

    mod, session, env = workflow(d, monkeypatch, family=True)
    tree = child_tree(d)
    config = previous_config(d.h.root / "worker-agents.conf")
    shim = d.h.root / "configured-runner"
    with d.h.store.locked():
        schedule = d.schedule.read()
        runner = schedule["config"]["runner"]
        shim.write_text(
            f"#!{sys.executable}\n"
            "import os, sys\n"
            f"os.execv({runner!r}, [{runner!r}, *sys.argv[1:], "
            f"'--config-file', {str(config)!r}])\n"
        )
        shim.chmod(0o700)
        schedule["config"]["runner"] = str(shim)
        d.schedule.write(schedule)
    first = mod.start_worker(
        session,
        d.schedule.directory,
        env,
        child=10,
        prompt="Initial implementation",
        model=None,
        branch="codex/parser",
        worktree=tree,
    )
    try:
        launch(d, monkeypatch)
        previous = drain(d, first["job_id"])
        config.write_bytes(CONFIG.read_bytes())
        head = d.h.git("rev-parse", "HEAD")
        d.h.gh.prs = [
            {
                "number": 50,
                "title": "Implementation",
                "state": "open",
                "body": "Closes #10",
                "merged_at": None,
                "draft": False,
                "labels": [],
                "mergeable": True,
                "head": {
                    "ref": "codex/parser",
                    "sha": head,
                    "repo": {"full_name": "o/r"},
                },
                "base": {
                    "ref": "test",
                    "sha": head,
                    "repo": {"full_name": "o/r", "default_branch": "test"},
                },
                "statusCheckRollup": [
                    {
                        "__typename": "CheckRun",
                        "name": "Python",
                        "status": "COMPLETED",
                        "conclusion": "SUCCESS",
                    }
                ],
            }
        ]
        path = archived_blocker_progression(
            session, 50, {"dispatcher_state_dir": str(d.schedule.directory)}
        )
        second = mod.start_worker(
            session,
            d.schedule.directory,
            env,
            child=10,
            prompt="Fix blocker",
            model=None,
            continuation="Major fix on the same session",
        )
        launch(d, monkeypatch)
        current = drain(d, second["job_id"])
        assert current["delegation_id"] != previous["delegation_id"]
        assert current["resume_from"] == str(Path(previous["directory"]) / "runtime")
        result = json.loads(
            (Path(current["directory"]) / "runtime/result.json").read_text()
        )
        assert result["runtime"]["effective"]["model"]["value"] == OLD_SOL
        assert (
            result["contract"]["settings"]["model_continuation"]
            == "CODEX_CONTINUATION_MODELS"
        )
        # Exercise the public continuation/controller with the actual scoped HTTP adapter.
        state_file = d.h.root / "continuation-github.json"
        state_file.write_text(
            json.dumps(
                {
                    "issues": d.h.gh.issues,
                    "parents": d.h.gh.parents,
                    "comments": d.h.gh.comment_rows,
                    "prs": d.h.gh.prs,
                    "default_branch": "test",
                    "next_number": 9000,
                    "next_comment_id": 100000,
                }
            )
        )
        calls_file = d.h.root / "continuation-gh-calls.jsonl"
        calls_file.touch()
        fake = d.h.root / "bin/gh"
        fake.write_text(f"#!{sys.executable}\n" + FAKE_GH)
        fake.chmod(0o700)
        p = ParentEnv(
            d.h.root,
            d.h.work,
            {
                **os.environ,
                "PARENT_GH_STATE": str(state_file),
                "PARENT_GH_CALLS": str(calls_file),
                "XDG_STATE_HOME": str(d.h.store.directory.parent.parent),
                "CLAUDE_CODE_SESSION_ID": "fixture-session",
                "CODEX_SESSION_ID": "",
                "CODEX_THREAD_ID": "",
                "AGENT_AUTO_MERGE": "1",
                "AGENTS_TEST_DIRECT_MERGE_GATE": "1",
                "PYTHONPATH": str(Path(__file__).resolve().parents[3] / ".agents/ops"),
            },
            state_file,
            calls_file,
            importlib.import_module("issues"),
        )
        # This fixture's Store is not the usual state_directory location; bind the public flag.
        response = p.cli(
            "--state-dir",
            str(d.h.store.directory),
            "merge-continue",
            "--run-id",
            path.parent.name,
            "--blocker-decisions",
            p.spec(
                {
                    "schema_version": 1,
                    "decisions": [
                        {
                            "pr": 50,
                            "id": "B1",
                            "action": "withdraw",
                            "reason": "旧指摘の適用条件を確認。",
                        }
                    ],
                }
            ),
            "--wait",
            ok=None,
        )
        assert response.returncode == 0, response.stderr
        value = json.loads(response.stdout)
        assert value["status"] == "completed", value
        after = json.loads(path.read_text())
        worker = after["targets"]["50"]["worker"]
        assert worker["delegation_id"] == current["delegation_id"]
        registration = d.row()["repair_progressions"][worker["progression_id"]]
        assert registration["delegation_id"] == current["delegation_id"]
        assert len((d.h.root / "runtime-calls.jsonl").read_text().splitlines()) == 2
    finally:
        d.control.reconcile(stop=True)


@pytest.mark.parametrize(
    "outcome", ["fixed", "objected", "missing_report", "changed_session", "stale_head"]
)
def test_blocker_routes_to_creating_session_and_receipts_explain_outcome(
    reserved: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    from tests.e2e.agents_ops.test_manual_worker_runs import latest, state_dir, store
    from tests.e2e.agents_ops.test_repair_workers import creating_worker

    p = reserved
    first = creating_worker(p)
    remote = p.state()
    remote["prs"][0].update(
        mergeable=True,
        statusCheckRollup=[
            {
                "__typename": "CheckRun",
                "name": "Python",
                "status": "COMPLETED",
                "conclusion": "SUCCESS",
            }
        ],
    )
    p.save(remote)
    for k, v in p.env.items():
        monkeypatch.setenv(k, v)
    use_repository(monkeypatch, p.repo)
    monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    monkeypatch.setenv("MANUAL_STATE_DIR", str(state_dir(p)))
    monkeypatch.setenv("MANUAL_RUNNER_CALLS", str(p.root / "runner-calls.jsonl"))
    api = importlib.import_module("parent.manual_workers")
    monkeypatch.setattr(api, "RUNNER", p.root / "fake-runner")
    gh = importlib.import_module("parent.github").GitHub("o/r", store=store(p))
    session_type = importlib.import_module("parent.session").ParentSession
    with gh._store.locked():
        session = session_type(
            gh, gh._store, 1, "claude:" + p.env["CLAUDE_CODE_SESSION_ID"]
        )
    path = archived_blocker_progression(session, 42, {})
    state = json.loads(path.read_text())
    finding = state["review"]["result"]["major"][0]
    state.update(status="requested", review={"stage": "requested", "round": 1})
    path.write_text(json.dumps(state))
    worktree = p.repo / ".claude/worktrees/worker"
    (worktree / "fix.txt").write_text("Corrected behavior\n")
    run_git(worktree, "add", "fix.txt")
    run_git(worktree, "commit", "-m", "Fix reviewed behavior")
    fixed_head = run_git(worktree, "rev-parse", "HEAD")
    if outcome == "fixed":
        monkeypatch.setenv(
            "MANUAL_PR_UPDATES_SEQUENCE",
            json.dumps(
                {
                    "2": {
                        "number": 42,
                        "head": {**remote["prs"][0]["head"], "sha": fixed_head},
                    },
                }
            ),
        )
    if outcome == "changed_session":
        record_path = first / "result.json"
        record = json.loads(record_path.read_text())
        record["runtime"]["session_id"] = "different-worker"
        record_path.write_text(json.dumps(record))
    if outcome in {"fixed", "objected", "stale_head"}:
        response = (
            {
                "id": "B1",
                "status": "fixed",
                "verification": [{"status": "passed", "summary": "Reran regression"}],
            }
            if outcome in {"fixed", "stale_head"}
            else {
                "id": "B1",
                "status": "objected",
                "reason": "Scope excludes this feature",
            }
        )
        monkeypatch.setenv(
            "MANUAL_BLOCKER_REPORT",
            json.dumps(
                {
                    "schema_version": 2,
                    "pr": 42,
                    "responses": [response],
                    "wait": None,
                    "head_sha": fixed_head
                    if outcome in {"fixed", "stale_head"}
                    else remote["prs"][0]["head"]["sha"],
                }
            ),
        )
    elif outcome == "missing_report":
        monkeypatch.setenv("MANUAL_PLANNING_FINAL", "")

    backend_type = importlib.import_module(
        "lib.ops_review.progression_backend"
    ).LiveBackend
    engine_type = importlib.import_module("lib.ops_review.progression").Engine
    backend = backend_type(state, store(p))
    reviews = []

    def review(value: dict[str, Any], directory: Path) -> dict[str, Any]:
        reviews.append(directory)
        return {
            "summary": "Test review",
            "blockers": [finding],
            "minors": [],
            "unchecked": [],
        }

    monkeypatch.setattr(backend, "review", review)
    result = engine_type(path, backend, state=state).run()
    assert len(reviews) == 1
    if outcome != "changed_session":
        repair = latest(p)
        assert repair != first
        second_record = json.loads((repair / "result.json").read_text())
        assert second_record["previous_run"] == str(first)
        assert (
            second_record["runtime"]["session_id"]
            == json.loads((first / "result.json").read_text())["runtime"]["session_id"]
        )
        prompt = (repair / "prompt.md").read_text()
        assert "Incorrect behavior" in prompt and '"id": "B1"' in prompt
    else:
        assert latest(p) == first

    recorded = result["events"][-1]
    expected_kind = {"fixed": "completed", "objected": "blocker_objection"}.get(
        outcome, "parent_wait"
    )
    assert recorded["kind"] == expected_kind, result
    inbox = importlib.import_module("lib.ops_review.progression_receipt")
    identifier = inbox.progression_notify.receipt_id(state["id"], recorded["id"])
    received = json.loads(p.cli("receive-worker", "--result-id", identifier).stdout)
    assert received["event"]["kind"] == expected_kind
    assert received["event"]["blocker_responses"] == recorded["blocker_responses"]
    if outcome == "fixed":
        assert result["targets"]["42"]["merge_head"] == fixed_head
        assert received["event"]["merges"][0]["head"] == fixed_head
    else:
        assert not any(c[:2] == ["pr", "merge"] for c in p.calls())
        if outcome == "missing_report":
            assert "final report is unusable" in recorded["reason"]
        if outcome == "changed_session":
            assert "session" in recorded["reason"]
        if outcome == "stale_head":
            assert "new pushed PR HEAD" in recorded["reason"]
        if outcome == "objected":
            refused = p.cli(
                "merge-continue",
                "--run-id",
                state["id"],
                "--instruction-file",
                p.note("Proceed without a disposition."),
                extra={"AGENT_AUTO_MERGE": "1"},
                ok=False,
            )
            assert "require --blocker-decisions" in refused.stderr


def test_revoked_adoption_holds_only_the_affected_reviewed_pr(
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e.agents_ops.test_merge_gate import make_gate_env
    from tests.e2e.agents_ops.test_merge_gate_reads import bind_task_adoption

    g = make_gate_env(parent_env, monkeypatch, "independent")
    p = g.review.p
    bind_task_adoption(g, 10)
    remote = p.state()
    remote["issues"]["77"]["body"] = remote["issues"]["77"]["body"].replace(
        "- [x] **", "- [ ] **"
    )
    p.save(remote)
    response = g.cli("merge")
    assert response.returncode == 0, response.stderr
    path = (
        registry(p).directory
        / "progressions"
        / g.review.request["review_run_id"]
        / "state.json"
    )
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = json.loads(path.read_text())
    assert saved["targets"]["100"]["stage"] == "parent_wait"
    assert all(
        t["stage"] == "completed" for n, t in saved["targets"].items() if n != "100"
    )
    assert "100" not in [c[2] for c in g.merge_calls()]
    assert len(g.review.calls()) == 1
