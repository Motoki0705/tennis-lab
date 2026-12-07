"""Public delegation and receipt through a separate worker service."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

from tests.e2e.agents_ops.test_human_agreement import delegation_args
from tests.e2e.agents_ops.test_manual_worker_runs import (  # noqa: F401
    latest,
    reserved,
    state_dir,
    task,
    update,
)
from tests.e2e.agents_ops.test_parent_session import (  # noqa: F401
    ParentEnv,
    run_git,
)
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.e2e.agents_ops.test_progression_cli import (
    fake_reviewer,
    join_controller,
    progression_path,
    request,
    run_review_controller,
)
from tests.e2e.agents_ops.test_worker_followup import prepare_service
from tests.e2e.agents_ops.test_worker_followup import service as service
from tests.e2e.agents_ops.test_worker_receipt import connected, listening, message
from tests.support.agents_ops.runtime_dev import INJECTED


def install_runner(p: ParentEnv) -> None:
    runner = p.root / "fake-runner"
    runner.write_text(
        f"#!{sys.executable}\n"
        + Path(__file__).with_name("fake_manual_worker_runner.py").read_text()
    )
    runner.chmod(0o700)


@pytest.mark.parametrize("engine", ["claude", "codex"])
def test_delegate_returns_on_start_and_receive_delivers_once(
    service: ParentEnv,
    engine: str,
) -> None:
    p = service
    if engine == "codex":
        note = p.note("保存済みworktreeをCodexの手動親へ引き継ぐ。")
        p.cli("handoff", "--note-file", note)
        p.env.pop("CLAUDE_CODE_SESSION_ID")
        p.env["CODEX_SESSION_ID"] = "fixture-codex-parent"
        p.cli("handoff", "--accept", "--note-file", note)
    install_runner(p)
    report = {
        "schema_version": 2,
        "state": "done",
        "wait": None,
        "pr": 123,
        "head": "a" * 40,
        "verification": [{"status": "passed", "summary": "回帰1件通過"}],
    }
    with tempfile.TemporaryDirectory(prefix="worker-launch-") as short:
        address = Path(short) / "start.sock"
        with listening(address) as gate:
            env = {
                "MANUAL_STATE_DIR": str(state_dir(p)),
                "MANUAL_PARENT_KEY": "o/r#1",
                "MANUAL_RUNNER_CALLS": str(p.root / "runner-calls.jsonl"),
                "MANUAL_RUNNER_PROMPTS": str(p.root / "runner-prompts.jsonl"),
                "MANUAL_STARTUP_SOCKET": str(address),
                "MANUAL_FINAL_SEQUENCE": json.dumps(
                    ["作業完了。\n\nPARENT_RESULT " + json.dumps(report)] * 3
                ),
            }
            if engine == "codex":
                env["FAKE_LAUNCH_CONFLICT"] = "1"
                refused = p.cli(
                    "delegate",
                    "--child",
                    "10",
                    extra={**env, "FAKE_LAUNCH_SERVICE_REFUSED": "1"},
                    ok=False,
                )
                failure = json.loads(refused.stdout)
                assert refused.returncode == 2
                assert failure["applied"] == "request_saved"
                (recovery,) = failure["next_actions"]
                assert recovery["command"] == "delegate" and recovery["repeat_request"]
                assert recovery["purpose"] and "delegate --child 10" in recovery["shell"]
            started = json.loads(p.cli("delegate", "--child", "10", extra=env).stdout)
            assert started["launch_state"] == "started"
            if engine == "codex":
                assert started["launch_id"] == failure["launch_id"]
            with connected(gate) as connection:
                assert message(connection) == b"started\n"
                repeated = json.loads(
                    p.cli("delegate", "--child", "10", extra=env).stdout
                )
                assert repeated["run_id"] == started["run_id"]
                timed = p.cli("receive-worker", "--timeout", "0", ok=False)
                assert (
                    timed.returncode == 124
                    and json.loads(timed.stdout)["event"] is None
                )
                connection.sendall(b"F")

        received = json.loads(p.cli("receive-worker", "--timeout", "15").stdout)
        event = received["event"]
        assert event["kind"] == "worker_result"
        assert (event["child"], event["pr"], event["head"]) == (10, 123, "a" * 40)
        assert event["verification"] == report["verification"]
        assert event["final_report"].startswith("作業完了。")
        assert received["next_actions"][0]["command"] == "review-request"
        assert p.cli("receive-worker", "--timeout", "0", ok=False).returncode == 124
        replayed = json.loads(
            p.cli("receive-worker", "--result-id", event["id"]).stdout
        )
        assert replayed["status"] == "already_received"
        assert replayed["event"] == event
    prompts = (p.root / "runner-prompts.jsonl").read_text().splitlines()
    assert len(prompts) == 1
    prompt = json.loads(prompts[0])["prompt"]
    assert "親の具体的な指示" not in prompt
    assert "担当issueの原文" in prompt
    assert "## Acceptance checklist" in prompt
    if engine == "codex":
        assert (p.root / "conflict-injected").is_file()
        del env["MANUAL_STARTUP_SOCKET"]
        reply = "報告を確認した。受入条件の回帰を追加で確認する。"
        command = (
            "delegate",
            "--child",
            "10",
            "--resume",
            "--instruction-file",
            p.note(reply),
        )
        anchored = (*command, "--result-id", event["id"])
        p.cli(*anchored, extra=env)  # The caller lost its startup reply.
        next_result = json.loads(p.cli("receive-worker", "--timeout", "15").stdout)[
            "event"
        ]
        continued = json.loads(p.cli(*anchored, extra=env).stdout)
        assert continued["launch_state"] == "started"
        assert continued["delegation_id"] == started["delegation_id"]
        assert continued["run_id"] != started["run_id"]
        assert next_result["id"] != event["id"]
        assert continued["run_dir"] == next_result["run_dir"]
        refused = p.cli(*command, extra=env, ok=None)
        assert refused.returncode == 2 and "--result-id" in refused.stdout
        assert len(task(p)["worker_runs"]) == 2
        assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 2
        saved = json.loads((Path(continued["run_dir"]) / "result.json").read_text())
        assert saved["previous_run"] == started["run_dir"]
        assert reply in (Path(continued["run_dir"]) / "prompt.md").read_text()


def test_delegate_resumes_creating_session_after_automatic_blocker_repair(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    remote = p.state()
    sections = p.formats.parse_sections(remote["issues"]["1"]["body"])
    sections.pop(p.formats.TASKS_HEADING)
    sections["全体の完了条件"] = "- [ ] Verify and merge the current implementation."
    remote["issues"]["1"]["body"] = p.formats.render_parent_body(sections, [])
    p.save(remote)
    p.agreed()
    p.child("worker")
    p.cli(*delegation_args(p.worktree("worker")))
    prepare_service(p)
    install_runner(p)
    # Both the public command and its detached review controller use the same
    # fake runner. The launch service already installs it for delegate.
    hook = p.root / "repair-runner-hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(
        "import json, os\nfrom pathlib import Path\n"
        "from parent import improvement_runtime, manual_workers\n"
        'manual_workers.RUNNER = Path(os.environ["FAKE_SERVICE_ROOT"]) / "fake-runner"\n'
        "if os.environ.get('HOLD_REPAIR_ON_LAUNCH'):\n"
        "    check_labels = improvement_runtime.require_repair_labels\n"
        "    def hold(session, child, pr):\n"
        "        path = Path(os.environ['PARENT_GH_STATE'])\n"
        "        remote = json.loads(path.read_text())\n"
        "        target = next(item for item in remote['prs'] if item['number'] == pr)\n"
        "        target['labels'].append({'name': 'needs-human'})\n"
        "        path.write_text(json.dumps(remote))\n"
        "        check_labels(session, child, pr)\n"
        "    improvement_runtime.require_repair_labels = hold\n"
        "if os.environ.get('INTERRUPT_REPAIR_AFTER_RUNNER_EXIT'):\n"
        "    execute = improvement_runtime.execute_manual\n"
        "    def interrupted(*args, **kwargs):\n"
        "        result = execute(*args, **kwargs)\n"
        "        if '--repair-id' in result.completed.args and result.spawned:\n"
        "            os._exit(75)\n"
        "        return result\n"
        "    improvement_runtime.execute_manual = interrupted\n"
    )
    p.env.update(
        {
            INJECTED: str(hook),
            "PYTHONPATH": os.pathsep.join((str(hook), p.env["PYTHONPATH"])),
            "MANUAL_STATE_DIR": str(state_dir(p)),
            "MANUAL_PARENT_KEY": "o/r#1",
            "MANUAL_RUNNER_CALLS": str(p.root / "runner-calls.jsonl"),
            "PARENT_MERGE_ADVANCE_BASE": "1",
        }
    )

    (p.repo / "AGENTS.md").write_text("# Fixture rules\n")
    run_git(p.repo, "add", "AGENTS.md")
    run_git(p.repo, "commit", "-m", "Add review rules")
    tree = p.repo / ".claude/worktrees/worker"
    run_git(tree, "merge", "--ff-only", "main")
    change = tree / "change.txt"
    change.write_text("Original implementation\n")
    run_git(tree, "add", change.name)
    run_git(tree, "commit", "-m", "Implement feature")
    head = run_git(tree, "rev-parse", "HEAD")
    pr = p.pr(42, 10, head, "codex/worker")
    pr.update(mergeable=True, labels=[])
    report = {
        "schema_version": 2,
        "state": "done",
        "wait": None,
        "pr": 42,
        "head": head,
        "verification": [{"status": "passed", "summary": "Verified implementation"}],
    }
    initial = json.loads(
        p.cli(
            "delegate",
            "--child",
            "10",
            extra={
                "MANUAL_PR_AFTER_START": json.dumps(pr),
                "MANUAL_FINAL_SEQUENCE": json.dumps(
                    [
                        f"https://github.com/o/r/pull/42 {head}\nPARENT_RESULT "
                        + json.dumps(report)
                    ]
                ),
            },
        ).stdout
    )
    original = json.loads(
        p.cli("receive-worker", "--child", "10", "--timeout", "10").stdout
    )
    assert original["event"]["pr"] == 42 and original["event"]["head"] == head

    reviewer, review_calls = fake_reviewer(p)

    def repair_inputs(number: int, turn: int) -> dict[str, str]:
        change.write_text(f"Corrected implementation for PR {number}\n")
        run_git(tree, "commit", "-am", "Correct reviewed behavior")
        fixed = run_git(tree, "rev-parse", "HEAD")
        Path(p.env["REVIEW_AGENT_OUTPUT"]).write_text(
            json.dumps(
                {
                    "summary": "One blocker",
                    "blockers": [
                        {
                            "prs": [number],
                            "title": "Incorrect behavior",
                            "detail": "Fix and verify",
                        }
                    ],
                    "minors": [],
                    "unchecked": [],
                }
            )
        )
        return {
            "MANUAL_PR_UPDATES_SEQUENCE": json.dumps(
                {str(turn): {"number": number, "head": {**pr["head"], "sha": fixed}}}
            ),
            "MANUAL_BLOCKER_REPORT": json.dumps(
                {
                    "schema_version": 2,
                    "pr": number,
                    "head_sha": fixed,
                    "wait": None,
                    "responses": [
                        {
                            "id": "B1",
                            "status": "fixed",
                            "verification": report["verification"],
                        }
                    ],
                }
            ),
        }

    first_repair_inputs = repair_inputs(42, 2)
    progress = request(
        p, [42], reviewer, HOLD_REPAIR_ON_LAUNCH="1", **first_repair_inputs
    )
    join_controller(progression_path(p, progress))
    run_id = progress["review_run_id"]
    receive_review = ("receive-worker", "--run-id", run_id, "--timeout", "0")
    held = json.loads(p.cli(*receive_review).stdout)
    assert held["event"]["kind"] == "parent_wait"
    assert "needs-human on PR #42" in held["event"]["reason"]
    assert str(latest(p)) == initial["run_dir"]
    assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 1

    remote = p.state()
    remote["prs"][0]["labels"] = []
    p.save(remote)
    diagnostics = json.loads(p.cli("worker-diagnostics", "--child", "10").stdout)
    assert diagnostics["worker_result_id"] == original["event"]["id"]
    p.cli(
        "merge-continue",
        "--run-id",
        run_id,
        "--blocker-decisions",
        p.spec(
            {
                "schema_version": 1,
                "decisions": [
                    {
                        "pr": 42,
                        "id": "B1",
                        "action": "request_fix",
                        "reason": "Resolved the decision and cleared needs-human.",
                    }
                ],
            }
        ),
        "--wait",
        extra=first_repair_inputs,
    )
    join_controller(progression_path(p, progress))
    status = json.loads(p.cli("merge-status", "--run-id", run_id).stdout)
    assert status["status"] == "completed", status
    assert p.state()["prs"][0]["merged_at"]
    assert p.state()["issues"]["10"]["state_reason"] == "completed"
    assert len(review_calls.read_text().splitlines()) == 1
    received = json.loads(p.cli(*receive_review).stdout)
    if received["event"]["kind"] == "blockers_resolved":
        received = json.loads(p.cli(*receive_review).stdout)
    assert received["event"]["kind"] == "completed"

    reply = "同じ担当でマージ後の追加修正を行う。"
    resume = (
        "delegate",
        "--child",
        "10",
        "--resume",
        "--instruction-file",
        p.note(reply),
        "--result-id",
    )
    rejected = p.cli(*resume, original["event"]["id"], ok=False)
    failure = json.loads(rejected.stdout)
    assert rejected.returncode == 2
    assert "no longer the latest turn" in failure["reason"]
    assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 2
    (action,) = failure["next_actions"]
    assert action["command"] == "worker-diagnostics"
    arguments = action["arguments"]
    assert arguments["child"] == 10 and arguments["worker"] == "primary"
    diagnosed = json.loads(
        p.cli(
            action["command"],
            "--child",
            str(arguments["child"]),
            "--worker",
            arguments["worker"],
            parent=str(arguments["parent"]),
        ).stdout
    )
    assert diagnosed["termination_confirmed"]
    repair = Path(diagnosed["run_dir"])
    assert repair != Path(initial["run_dir"])
    identifier = diagnosed["worker_result_id"]
    assert identifier != original["event"]["id"]

    remote = p.state()
    remote["prs"].append(p.pr(44, 10, branch="codex/unrelated"))
    p.save(remote)
    conflict = json.loads(p.cli(*resume, identifier, ok=False).stdout)
    assert "Open PR conflict for Issue #10 (#44)" in conflict["reason"]
    (inspect_conflict,) = conflict["next_actions"]
    assert inspect_conflict["command"] == "review-inspect"
    inspect_prs = list(map(str, inspect_conflict["arguments"]["prs"]))
    observed_prs = json.loads(p.cli("review-inspect", "--prs", *inspect_prs).stdout)
    assert [item["number"] for item in observed_prs["prs"]] == [44]
    assert len(task(p)["worker_runs"]) == 2
    remote = p.state()
    remote["prs"][-1]["body"] = "Refs #10"
    p.save(remote)

    run_git(tree, "merge", "--ff-only", "main")
    change.write_text("Follow-up implementation\n")
    run_git(tree, "commit", "-am", "Implement follow-up")
    second = p.pr(43, 10, run_git(tree, "rev-parse", "HEAD"), "codex/worker")
    second.update(mergeable=True, labels=[], body="Closes #10")
    resumed = json.loads(
        p.cli(
            *resume,
            identifier,
            extra={
                "MANUAL_PR_AFTER_START": json.dumps(second),
                "MANUAL_FINAL_SEQUENCE": json.dumps(
                    [
                        "",
                        "",
                        "PARENT_RESULT "
                        + json.dumps(
                            {
                                **report,
                                "pr": 43,
                                "head": second["head"]["sha"],
                                "verification": [],
                            }
                        ),
                    ]
                ),
            },
        ).stdout
    )
    assert resumed["launch_state"] == "started"
    assert resumed["delegation_id"] == initial["delegation_id"]
    ended = json.loads(
        p.cli("receive-worker", "--child", "10", "--timeout", "10").stdout
    )
    assert ended["event"]["run_dir"] == resumed["run_dir"]
    assert (
        ended["event"]["pr"] == 43 and ended["event"]["head"] == second["head"]["sha"]
    )
    assert json.loads(p.cli(*resume, identifier).stdout)["run_id"] == resumed["run_id"]
    runs = [
        json.loads((directory / "result.json").read_text())
        for directory in (Path(initial["run_dir"]), repair, Path(resumed["run_dir"]))
    ]
    assert len({r["runtime"]["session_id"] for r in runs}) == 1
    assert runs[-1]["previous_run"] == str(repair)
    assert reply in (Path(resumed["run_dir"]) / "prompt.md").read_text()
    assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 3

    # Cut the detached controller after the repair runner exits and before the
    # repair receipt commits. The restarted controller reads the saved report.
    pending = request(p, [43], reviewer, AGENT_AUTO_MERGE="0")
    state_file = progression_path(p, pending)
    join_controller(state_file)
    p.env.update(repair_inputs(43, 4))
    p.env["INTERRUPT_REPAIR_AFTER_RUNNER_EXIT"] = "1"
    interrupted = run_review_controller(p, state_file, boundary="")
    assert interrupted.returncode == 75, interrupted.stdout + interrupted.stderr
    del p.env["INTERRUPT_REPAIR_AFTER_RUNNER_EXIT"]
    assert (
        json.loads(state_file.read_text())["targets"]["43"]["stage"] == "repair_pending"
    )
    second_repair = latest(p)
    assert (second_repair / "final.md").is_file()
    assert "worker_ended" not in task(p)
    assert any(
        attempt["launch_state"] == "starting"
        for attempt in task(p)["repair_attempts"].values()
    )

    recovered = run_review_controller(p, state_file, boundary="")
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr
    assert json.loads(recovered.stdout)["status"] == "completed"
    assert all(pr["merged_at"] for pr in p.state()["prs"] if pr["number"] in {42, 43})
    assert len(review_calls.read_text().splitlines()) == 2
    assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 4
    diagnosed = json.loads(p.cli("worker-diagnostics", "--child", "10").stdout)
    assert diagnosed["termination_confirmed"] and diagnosed["run_dir"] == str(
        second_repair
    )
    # Close the interrupted runner's lifecycle without registering verification
    # for #43. The only accepted evidence still belongs to #42.
    p.cli(
        "record-worker-ended",
        "--child",
        "10",
        "--delegation-id",
        initial["delegation_id"],
        "--evidence-file",
        p.note("The recovered repair runner has terminated."),
    )
    assert task(p)["verification"]["prs"] == [42]
    template = json.loads(p.cli("acceptance-template").stdout)
    assert template["facts"]["verified_prs"] == []
    missing = "verification evidence for current repair PR #43 is missing"
    assert missing in template["facts"]["blocked"]
    spec = template["input"]
    for criterion in spec["acceptance"]:
        criterion.update(state="met", evidence="Implementation review passed.")
    release = p.cli("release", "--ended", "--spec", p.spec(spec), ok=False)
    assert missing in release.stdout + release.stderr
    p.cli(
        "verify-result",
        "--child",
        "10",
        "--evidence-file",
        p.note("Verified the merged head of PR #43."),
    )
    template = json.loads(p.cli("acceptance-template").stdout)
    assert template["facts"]["blocked"] is None
    assert template["facts"]["verified_prs"] == [43]

    continued = json.loads(p.cli(*resume, diagnosed["worker_result_id"]).stdout)
    p.cli("receive-worker", "--child", "10", "--timeout", "10")
    final = json.loads((Path(continued["run_dir"]) / "result.json").read_text())
    assert final["previous_run"] == str(second_repair)
    assert final["runtime"]["session_id"] == runs[0]["runtime"]["session_id"]
    assert len((p.root / "runner-calls.jsonl").read_text().splitlines()) == 5


@pytest.mark.parametrize("exit_evidence", ["pid_identity", "reaped"])
def test_cancel_unstarted_launch_closes_log_and_retries_same_delegation(
    service: ParentEnv, exit_evidence: str
) -> None:
    p = service
    install_runner(p)
    env = {
        "MANUAL_STATE_DIR": str(state_dir(p)),
        "MANUAL_PARENT_KEY": "o/r#1",
        "MANUAL_RUNNER_CALLS": str(p.root / "runner-calls.jsonl"),
    }
    command = ("delegate", "--child", "10")
    failed = p.cli(*command, ok=False, extra={**env, "MANUAL_PREFLIGHT_FAILURE": "1"})
    output = json.loads(failed.stdout)
    assert output["exit_code"] == failed.returncode == 2
    assert output["launch_state"] == "runtime_unconfirmed"
    current = task(p)
    directory = latest(p)
    assert output["run_dir"] == str(directory) and not directory.exists()
    assert "worker_ended" not in current
    log = Path(current["preflight"]["turns"][-1]["log"]["journal"])
    assert json.loads(log.read_text())["stage"] == "awaiting_final"
    assert p.cli(*command, extra=env, ok=False).returncode == 2
    assert task(p) == current
    inspection = json.loads(p.cli("worker-diagnostics", "--child", "10").stdout)
    assert inspection["run_dir"] == str(directory)
    assert inspection["result"] == "runtime_unconfirmed"

    launcher = current["manual_launcher"]
    if exit_evidence == "pid_identity":
        assert launcher["process"] is not None
        launcher.pop("exit_code")
    else:
        assert launcher["exit_code"] == 2
        launcher["process"] = None
    update(p, manual_launcher=launcher)
    result = p.cli("cancel-worker-launch", "--child", "10", "--run-dir", str(directory))
    cancelled = json.loads(result.stdout)
    assert cancelled["result"] == "cancelled_unstarted"
    assert cancelled["log_publication"]["stage"] == "not_started"
    updated = task(p)
    assert updated["worker_runs"] == [] and "manual_launcher" not in updated
    assert updated["preflight"]["turns"][-1]["cancelled"]

    restarted = json.loads(p.cli(*command, extra=env).stdout)
    assert restarted["launch_id"] == output["launch_id"]
    assert (
        restarted["delegation_id"]
        == current["delegation_id"]
        == cancelled["delegation_id"]
    )
    assert restarted["run_dir"] != str(directory) and not directory.exists()
    event = json.loads(p.cli("receive-worker", "--timeout", "10").stdout)["event"]
    assert event["run_dir"] == restarted["run_dir"] and event["result"] == "done"
    status = p.cli("worker-log-status", "--child", "10", "--turn", "1", ok=False)
    (old,) = json.loads(status.stdout)["logs"]
    assert (old["state"], old["stage"], old["error"]) == (
        "worker_failed",
        "not_started",
        "runner_not_started",
    )
