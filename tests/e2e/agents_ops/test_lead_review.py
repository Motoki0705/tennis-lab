"""``tl lead review|gate|merge`` through the real common runner and fake CLIs.

Contract: a review reads the lead's worktree only when it is exactly the PR
HEAD with no tracked changes and no untracked (not ignored) file, and only for
a PR whose body references the Issue; a completed round saves ``review.json``
and posts one marked comment; the gate accepts only an approving review of the
current HEAD; merge sends ``--match-head-commit`` only with
``AGENT_AUTO_MERGE=1``. One review per issue runs at a time, and a PR reviewed
under one issue is refused under another.
Misses we guard against: a later commit passing on an old approval, a round 2
prompt without the previous blockers or the lead's answer, a review of a
worktree that is not the PR HEAD, a failed reviewer leaving a record the gate
could accept, a private path reaching a PR comment, the review profile
refusing the lead's arguments (no ``--mcp-config``/``--review-selection-file``)
for either agent, an untracked file the reviewer could read, two concurrent
rounds taking the same number, a diff taken from a ``HEAD`` that moved after
the check, and a timed-out runner leaving its reviewer alive.
Layer: e2e. The handlers run in-process; the runner is the repository's
``agent-runtime`` launched through the fake ``tl`` of ``runtime_dev`` with the
shared ``fake_agent_cli.py``. ``gh`` is a small fake on PATH (this file).
Cost: one or two runner launches per case, under 5 seconds each.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tests.support.agents_ops.model_pins import switched_review_config

ROOT = Path(__file__).resolve().parents[3]
FAKE_AGENT = Path(__file__).with_name("fake_agent_cli.py").read_text(encoding="utf-8")
FAKE_GH = r"""#!{python}
import json, os, sys

args = sys.argv[1:]
with open(os.environ["LEAD_FAKE_GH_CALLS"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\n")
path = os.environ["LEAD_FAKE_GH_STATE"]
with open(path, encoding="utf-8") as fh:
    state = json.load(fh)


def save():
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh)


def opt(name):
    return args[args.index(name) + 1]


def emit(row):
    print(json.dumps({key: row[key] for key in opt("--json").split(",")}))


if args[:2] == ["repo", "view"]:
    print(json.dumps({"defaultBranchRef": {"name": "main"}}))
elif args[:2] == ["pr", "view"]:
    emit(state["prs"][args[2]])
elif args[:2] == ["issue", "view"]:
    emit(state["issues"][args[2]])
elif args[:2] == ["pr", "comment"]:
    state["comments"].append({"pr": int(args[2]), "body": sys.stdin.read()})
    save()
    print(f"https://github.com/o/r/pull/{args[2]}#issuecomment-{len(state['comments'])}")
elif args[:2] == ["pr", "merge"]:
    pr = state["prs"][args[2]]
    if opt("--match-head-commit") != pr["headRefOid"]:
        print("head changed", file=sys.stderr)
        sys.exit(1)
    pr.update(state="MERGED", mergeCommit={"oid": "f" * 40})
    save()
else:
    print("unsupported: " + " ".join(args), file=sys.stderr)
    sys.exit(2)
"""
APPROVE: dict[str, Any] = {
    "summary": "問題なし",
    "blockers": [],
    "minors": [],
    "unchecked": [],
}
BLOCK: dict[str, Any] = {
    "summary": "欠陥あり",
    "blockers": [
        {
            "prs": [7, 88],
            "title": "境界で壊れる",
            "trigger": "空の入力",
            "failure": "例外で停止",
            "detail": "feature.py:1",
        }
    ],
    "minors": [{"prs": [7], "title": "命名", "detail": "改善案"}],
    "unchecked": [],
}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: Path, name: str, text: str) -> str:
    (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", f"change {name}")
    return _git(repo, "rev-parse", "HEAD")


class Lead:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.repo = tmp_path / "work"
        self.repo.mkdir()
        _git(self.repo, "init", "-q", "-b", "main")
        _git(self.repo, "config", "user.email", "t@example.com")
        _git(self.repo, "config", "user.name", "t")
        _git(self.repo, "remote", "add", "origin", "https://github.com/o/r.git")
        _commit(self.repo, "README.md", "base\n")
        _git(self.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
        _git(self.repo, "checkout", "-q", "-b", "lead-5")
        head = _commit(self.repo, "feature.py", "x = 1\n")
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        for name, body in (
            ("gh", FAKE_GH.replace("{python}", sys.executable)),
            ("codex", FAKE_AGENT),
            ("claude", FAKE_AGENT),
        ):
            path = bin_dir / name
            path.write_text(body, encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IEXEC)
        self.state_path = tmp_path / "gh-state.json"
        self.calls = tmp_path / "gh-calls.jsonl"
        self.calls.touch()
        self.args_file = tmp_path / "agent-args.txt"
        self.output = tmp_path / "structured.json"
        self.write_state(
            {
                "prs": {
                    "7": {
                        "number": 7,
                        "state": "OPEN",
                        "isDraft": False,
                        "headRefOid": head,
                        "baseRefName": "main",
                        "baseRefOid": _git(self.repo, "rev-parse", "origin/main"),
                        "title": "Fix the feature",
                        "body": "Closes #5",
                        "closingIssuesReferences": [
                            {"number": 5, "url": "https://github.com/o/r/issues/5"}
                        ],
                        "url": "https://github.com/o/r/pull/7",
                        "labels": [],
                        "mergeable": "MERGEABLE",
                        "mergeCommit": None,
                    }
                },
                "issues": {
                    "5": {
                        "number": 5,
                        "state": "OPEN",
                        "title": "Feature request",
                        "body": "受入条件: x を 1 にする",
                        "url": "https://github.com/o/r/issues/5",
                        "labels": [],
                    }
                },
                "comments": [],
            }
        )
        for key, value in {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "LEAD_FAKE_GH_STATE": str(self.state_path),
            "LEAD_FAKE_GH_CALLS": str(self.calls),
            "FAKE_ARGS": str(self.args_file),
            "FAKE_CWD": str(tmp_path / "agent-cwd.txt"),
            "CODEX_HOME": str(tmp_path / "codex-home"),
            "FAKE_STRUCTURED_OUTPUT_FILE": str(self.output),
        }.items():
            monkeypatch.setenv(key, value)
        monkeypatch.chdir(self.repo)
        monkeypatch.syspath_prepend(str(ROOT / ".agents/ops"))
        self.review_module = importlib.import_module("lead.review")
        self.gate_module = importlib.import_module("lead.gate")
        self.records = importlib.import_module("lead.records")

    def state(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(self.state_path.read_text(encoding="utf-8"))
        return value

    def write_state(self, value: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(value), encoding="utf-8")

    def set_pr(self, **fields: Any) -> None:
        value = self.state()
        value["prs"]["7"].update(fields)
        self.write_state(value)

    def gh_calls(self) -> list[list[str]]:
        return [json.loads(line) for line in self.calls.read_text().splitlines()]

    def reviewer_returns(self, payload: dict[str, Any]) -> None:
        self.output.write_text(json.dumps(payload), encoding="utf-8")

    def run(self, *argv: str) -> dict[str, Any]:
        parser = argparse.ArgumentParser()
        commands = parser.add_subparsers(required=True)
        self.review_module.register(commands)
        self.gate_module.register(commands)
        args = parser.parse_args(list(argv))
        result: dict[str, Any] = args.handler(args)
        return result

    def refused(self, *argv: str) -> Any:
        with pytest.raises(self.records.LeadError) as caught:
            self.run(*argv)
        return caught.value

    def reviews_dir(self) -> Path:
        path: Path = self.records.issue_dir("o/r", 5) / "reviews"
        return path


@pytest.fixture
def lead(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lead:
    return Lead(tmp_path, monkeypatch)


def test_approved_review_passes_gate_and_merges_only_with_permission(
    lead: Lead,
) -> None:
    lead.reviewer_returns(APPROVE)
    head = lead.state()["prs"]["7"]["headRefOid"]

    reviewed = lead.run("review", "--issue", "5", "--pr", "7")

    assert reviewed["verdict"] == "approved" and reviewed["round"] == 1
    assert reviewed["comment"] == "posted"
    args = lead.args_file.read_text(encoding="utf-8").splitlines()
    assert args[args.index("--cd") + 1] == str(lead.repo)  # the lead's worktree
    assert "read-only" in args and "--output-schema" in args
    assert not any("mcp_servers" in a for a in args)
    saved = json.loads(Path(reviewed["review_json"]).read_text(encoding="utf-8"))
    assert saved["head_sha"] == head and saved["comment_url"] == reviewed["comment_url"]
    (comment,) = lead.state()["comments"]
    assert comment["body"].startswith(f"<!-- lead-review:v1 round=1 head={head} -->\n")

    gate = lead.run("gate", "--issue", "5", "--pr", "7")
    assert gate["ready"] is True and gate["head_sha"] == head
    # The branch name and HEAD alone do not determine the reviewed diff.
    original = lead.state()["prs"]["7"]["baseRefOid"]
    lead.set_pr(baseRefOid=head)
    assert not lead.run("gate", "--issue", "5", "--pr", "7")["ready"]
    lead.set_pr(baseRefOid=original)

    waiting = lead.run("merge", "--issue", "5", "--pr", "7")
    assert waiting["status"] == "ready_for_human"
    assert not any(call[:2] == ["pr", "merge"] for call in lead.gh_calls())

    lead.monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    # A valid review belongs to the PR, but does not transfer merge authority.
    registry = importlib.import_module("registry.state")
    lead.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "merge-owner")
    lead.monkeypatch.delenv("CODEX_SESSION_ID", raising=False)
    store = registry.Store(registry.state_directory())

    def own(owner: str, number: int, status: str) -> None:
        with store.ownership(), store.locked():
            store.parents.clear()
            store.parents[f"{owner}#{number}"] = {
                "session": "claude:merge-owner",
                "generation": 1,
                "status": status,
                "tasks": {},
                "reviews": [],
            }
            store.save()

    for owner, number, status in (
        ("o/r", 5, "handoff_pending"),
        ("o/r", 6, "active"),
        ("another/repo", 5, "active"),
    ):
        own(owner, number, status)
        denied = lead.refused("merge", "--issue", "5", "--pr", "7")
        assert denied.reason == "not_current_lead"
        assert not any(c[:2] == ["pr", "merge"] for c in lead.gh_calls())

    own("O/R", 5, "active")
    merged = lead.run("merge", "--issue", "5", "--pr", "7")
    assert merged["status"] == "merged" and merged["merge_commit"] == "f" * 40
    (call,) = [c for c in lead.gh_calls() if c[:2] == ["pr", "merge"]]
    assert call[call.index("--match-head-commit") + 1] == head
    assert "--merge" in call


def test_blocked_round_needs_review_of_new_head_with_previous_blockers(
    lead: Lead, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lead.reviewer_returns(BLOCK)
    first = lead.run("review", "--issue", "5", "--pr", "7")
    assert first["verdict"] == "blocked"
    assert first["blockers"] == [{"id": "B1", "title": "境界で壊れる"}]
    gate = lead.run("gate", "--issue", "5", "--pr", "7")
    assert gate["ready"] is False
    assert {c["name"] for c in gate["checks"] if not c["ok"]} == {"review_approved"}
    # Through the CLI entry: a refusal exits 2 and carries the failed checks.
    capsys.readouterr()
    cli = importlib.import_module("lead.cli")
    assert cli.main(["merge", "--issue", "5", "--pr", "7"]) == 2
    refusal = json.loads(capsys.readouterr().out)
    assert refusal["status"] == "refused" and refusal["reason"] == "gate_not_ready"
    assert {c["name"] for c in refusal["checks"] if not c["ok"]} == {"review_approved"}

    fixed = _commit(lead.repo, "feature.py", "x = 1 if True else 0\n")
    lead.set_pr(headRefOid=fixed)
    moved = lead.run("gate", "--issue", "5", "--pr", "7")
    assert {c["name"] for c in moved["checks"] if not c["ok"]} == {
        "review_current",
        "review_approved",
    }
    assert lead.refused("review", "--issue", "5", "--pr", "7").reason == (
        "response_required"
    )

    response = tmp_path / "response.md"
    response.write_text("B1 は空入力の分岐を追加して修正した。", encoding="utf-8")
    lead.reviewer_returns(APPROVE)
    second = lead.run(
        "review", "--issue", "5", "--pr", "7", "--response-file", str(response)
    )

    assert second["round"] == 2 and second["verdict"] == "approved"
    prompt = (Path(second["review_json"]).parent / "prompt.md").read_text()
    assert "### B1 境界で壊れる" in prompt and "空の入力" in prompt
    assert "B1 は空入力の分岐を追加して修正した。" in prompt
    assert "#88" in prompt and "#88" in lead.state()["comments"][0]["body"]
    assert lead.state()["comments"][-1]["body"].startswith(
        f"<!-- lead-review:v1 round=2 head={fixed} -->"
    )
    assert lead.run("gate", "--issue", "5", "--pr", "7")["ready"] is True


@pytest.mark.parametrize("problem", ["pr_head_differs", "dirty"])
def test_review_refuses_a_worktree_that_is_not_the_pr_head(
    lead: Lead, problem: str
) -> None:
    lead.reviewer_returns(APPROVE)
    if problem == "pr_head_differs":
        lead.set_pr(headRefOid="c" * 40)
        expected = "worktree_not_pr_head"
    else:
        (lead.repo / "feature.py").write_text("x = 2\n", encoding="utf-8")
        expected = "worktree_dirty"

    assert lead.refused("review", "--issue", "5", "--pr", "7").reason == expected

    assert not lead.args_file.exists()  # no agent started
    assert not lead.reviews_dir().exists()


@pytest.mark.parametrize("failure", ["exit_error", "foreign_pr"])
def test_failed_reviewer_leaves_no_review_record(lead: Lead, failure: str) -> None:
    if failure == "exit_error":
        lead.reviewer_returns(APPROVE)
        lead.monkeypatch.setenv("FAKE_SCENARIO", "exit_error")
    else:  # schema-valid output naming a PR that was not reviewed
        lead.reviewer_returns(
            {**BLOCK, "blockers": [{**BLOCK["blockers"][0], "prs": [99]}]}
        )

    result = lead.run("review", "--issue", "5", "--pr", "7")

    assert result["status"] == "review_failed" and result["exit_code"] != 0
    assert result["reason"] == (
        "reviewer_failed" if failure == "exit_error" else "invalid_output"
    )
    assert not list(lead.reviews_dir().glob("*/review.json"))
    assert Path(result["run_dir"]).is_dir()
    assert lead.state()["comments"] == []
    gate = lead.run("gate", "--issue", "5", "--pr", "7")
    assert gate["ready"] is False and gate["review"] is None


def test_local_paths_in_review_are_made_public_before_posting(lead: Lead) -> None:
    """Checkout paths become repository-relative, other local paths are masked."""
    lead.reviewer_returns(
        {
            **APPROVE,
            "summary": f"{lead.repo}/feature.py と /var/tmp/scratch.log を確認した",
        }
    )

    result = lead.run("review", "--issue", "5", "--pr", "7")

    assert result["comment"] == "posted"
    (comment,) = lead.state()["comments"]
    assert "./feature.py と [local path] を確認した" in comment["body"]
    assert str(lead.repo) not in comment["body"]
    saved = json.loads(Path(result["review_json"]).read_text(encoding="utf-8"))
    # The local record keeps the reviewer's own text.
    assert str(lead.repo) in saved["summary"]


@pytest.mark.parametrize(
    "summary",
    [
        "設定に password: hunter2 が残っている",
        "POSTGRES_PASSWORD=hunter2",
        "Authorization: Bearer hunter2",
        "Authorization: Basic ZHVtbXk6ZHVtbXk=",
        "AWS_SECRET_ACCESS_KEY=dummy",
        "psql --password dummy",
        "セッション12345678-1234-1234-1234-123456789abcを調査",
        "設定に%50OSTGRES%5FPASSWORD%3Dhunter2",
    ],
)
def test_secret_in_review_posts_only_the_outcome(lead: Lead, summary: str) -> None:
    """Text that cannot be made public never reaches the PR, the verdict does."""
    lead.reviewer_returns({**APPROVE, "summary": summary})

    result = lead.run("review", "--issue", "5", "--pr", "7")

    assert result["comment"] == "reduced"
    assert "public check failed" in result["comment_reason"]
    (comment,) = lead.state()["comments"]
    assert comment["body"].startswith(
        f"<!-- lead-review:v1 round=1 head={result['head_sha']} -->"
    )
    assert "承認" in comment["body"] and "blocker 0 件" in comment["body"]
    assert summary not in comment["body"] and "hunter2" not in comment["body"]
    saved = json.loads(Path(result["review_json"]).read_text(encoding="utf-8"))
    assert saved["verdict"] == "approved" and saved["comment"] == "reduced"
    assert saved["comment_url"] == result["comment_url"]
    assert saved["summary"] == summary


def test_comment_masks_runtime_and_caller_identifiers(lead: Lead) -> None:
    lead.monkeypatch.setenv("CODEX_THREAD_ID", "local-caller-example")
    lead.monkeypatch.setenv("FAKE_SESSION_ID", "local-reviewer-example")
    lead.reviewer_returns(
        {**APPROVE, "summary": "担当local-caller-exampleと審査local-reviewer-example"}
    )
    lead.run("review", "--issue", "5", "--pr", "7")
    (comment,) = lead.state()["comments"]
    assert "local-reviewer-example" not in comment["body"]
    assert "local-caller-example" not in comment["body"]


def test_review_uses_one_history_across_origin_case_changes(lead: Lead) -> None:
    lead.reviewer_returns(BLOCK)
    _git(lead.repo, "remote", "set-url", "origin", "https://github.com/O/R.git")
    first = lead.run("review", "--issue", "5", "--pr", "7")
    original = Path(first["review_json"]).parents[3]
    # A single legacy directory may have mixed case. Two are ambiguous.
    mixed = original.with_name("O__R")
    original.rename(mixed)
    _git(lead.repo, "remote", "set-url", "origin", "https://github.com/o/r.git")
    assert (
        lead.refused("review", "--issue", "5", "--pr", "7").reason
        == "response_required"
    )
    mixed.with_name("o__r").mkdir()
    assert (
        lead.refused("gate", "--issue", "5", "--pr", "7").reason == "ambiguous_records"
    )


def test_remote_must_identify_a_single_github_repository(lead: Lead) -> None:
    _git(lead.repo, "remote", "set-url", "origin", "git@other.example:o/r.git")
    assert lead.refused("review", "--issue", "5", "--pr", "7").reason == "repo_unknown"
    _git(lead.repo, "remote", "set-url", "origin", "git@github.com:o/r.git")
    _git(lead.repo, "remote", "set-url", "--push", "origin", "git@github.com:x/y.git")
    assert lead.refused("review", "--issue", "5", "--pr", "7").reason == "repo_unknown"
    assert not lead.gh_calls()


def test_review_refuses_private_records_in_checkout(lead: Lead, tmp_path: Path) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(lead.repo, target_is_directory=True)
    lead.monkeypatch.setenv("XDG_STATE_HOME", str(alias / ".local/state"))
    lead.reviewer_returns(APPROVE)
    err = lead.refused("review", "--issue", "5", "--pr", "7")
    assert err.reason == "state_in_worktree"
    assert not (lead.repo / ".local").exists() and not lead.args_file.exists()


def test_review_directory_cannot_redirect_private_diff_into_repo(lead: Lead) -> None:
    reviews = lead.reviews_dir()
    reviews.parent.mkdir(parents=True)
    reviews.symlink_to(lead.repo, target_is_directory=True)
    lead.reviewer_returns(APPROVE)
    err = lead.refused("review", "--issue", "5", "--pr", "7")
    assert err.reason == "state_in_worktree"
    assert not (lead.repo / "001").exists() and not lead.args_file.exists()


def test_claude_review_profile_runs_without_mcp_or_selection(
    lead: Lead, tmp_path: Path
) -> None:
    # The lead passes neither --mcp-config nor --review-selection-file; with
    # REVIEW_AGENT=claude the fixed policy must still accept the launch.
    lead.reviewer_returns(APPROVE)
    inputs = tmp_path / "input"
    inputs.mkdir()
    prompt = tmp_path / "prompt.md"
    prompt.write_text("review\n", encoding="utf-8")
    run_dir = tmp_path / "claude-run"
    done = subprocess.run(
        [
            "bash",
            str(ROOT / ".agents/ops/lib/agent_exec.sh"),
            "--agent",
            "claude",
            "--profile",
            "review",
            "--mode",
            "read-only",
            "--config-file",
            str(switched_review_config(tmp_path / "c.conf", "claude")),
            "--cwd",
            str(lead.repo),
            "--read-dir",
            str(inputs),
            "--prompt-file",
            str(prompt),
            "--json-schema",
            str(ROOT / ".agents/ops/lead/result_schema.json"),
            "--run-dir",
            str(run_dir),
        ],  # fmt: skip
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    args = lead.args_file.read_text(encoding="utf-8").splitlines()
    assert args[args.index("--add-dir") + 1] == str(inputs)
    assert "--mcp-config" not in args
    assert json.loads((run_dir / "final.md").read_text()) == APPROVE


def test_untracked_file_refuses_review_but_ignored_file_does_not(lead: Lead) -> None:
    # The reviewer reads the whole worktree, so a file outside HEAD is refused
    # like a tracked change; an ignored file (.git/info/exclude) is not.
    lead.reviewer_returns(APPROVE)
    (lead.repo / ".git/info/exclude").write_text("scratch/\n", encoding="utf-8")
    (lead.repo / "scratch").mkdir()
    (lead.repo / "scratch/cache.bin").write_text("ignored\n", encoding="utf-8")
    (lead.repo / "notes.txt").write_text("not in HEAD\n", encoding="utf-8")

    refused = lead.refused("review", "--issue", "5", "--pr", "7")

    assert refused.reason == "worktree_dirty"
    assert refused.detail == "untracked files not in HEAD: notes.txt"
    assert not lead.args_file.exists()
    (lead.repo / "feature.py").write_text("x = 2\n", encoding="utf-8")
    both = lead.refused("review", "--issue", "5", "--pr", "7").detail
    assert both == (
        "tracked files have uncommitted changes: feature.py; "
        "untracked files not in HEAD: notes.txt"
    )
    _git(lead.repo, "checkout", "--", "feature.py")
    (lead.repo / "notes.txt").unlink()
    assert lead.run("review", "--issue", "5", "--pr", "7")["verdict"] == "approved"


def test_pr_body_must_reference_the_issue_for_review_and_merge(lead: Lead) -> None:
    lead.reviewer_returns(APPROVE)
    lead.set_pr(body="Closes #55")  # #5 must not match #55

    refused = lead.refused("review", "--issue", "5", "--pr", "7")

    assert refused.reason == "pr_does_not_reference_issue"
    assert not lead.args_file.exists() and not lead.reviews_dir().exists()
    lead.set_pr(body="変更\n\nfixes: https://github.com/o/r/issues/5")
    assert lead.run("review", "--issue", "5", "--pr", "7")["verdict"] == "approved"
    lead.set_pr(body="Refs #55", closingIssuesReferences=[])
    gate = lead.run("gate", "--issue", "5", "--pr", "7")
    assert gate["ready"] is False
    assert {c["name"] for c in gate["checks"] if not c["ok"]} == {"pr_references_issue"}
    lead.monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    assert lead.refused("merge", "--issue", "5", "--pr", "7").reason == (
        "gate_not_ready"
    )
    assert not any(call[:2] == ["pr", "merge"] for call in lead.gh_calls())


def test_pr_reviewed_under_another_issue_is_refused(lead: Lead) -> None:
    lead.reviewer_returns(APPROVE)
    lead.run("review", "--issue", "5", "--pr", "7")
    state = lead.state()
    state["issues"]["6"] = {**state["issues"]["5"], "number": 6}
    state["prs"]["7"]["body"] = "Refs #5\nRefs #6"  # passes the body check
    state["prs"]["7"]["closingIssuesReferences"] = []
    lead.write_state(state)
    lead.monkeypatch.setenv("AGENT_AUTO_MERGE", "1")
    lead.args_file.unlink()

    for command in ("review", "gate", "merge"):
        refused = lead.refused(command, "--issue", "6", "--pr", "7")
        assert refused.reason == "pr_reviewed_under_other_issue", command
        assert "Issue #5 (reviews 001)" in refused.detail

    assert not lead.args_file.exists()  # no reviewer started under Issue 6
    assert not (lead.records.issue_dir("o/r", 6) / "reviews").exists()
    assert not any(call[:2] == ["pr", "merge"] for call in lead.gh_calls())
    assert lead.run("gate", "--issue", "5", "--pr", "7")["ready"] is True


def test_review_refuses_while_another_review_of_the_issue_runs(lead: Lead) -> None:
    # The test holds the issue's review lock as a running review would.
    lead.reviewer_returns(APPROVE)
    records = lead.records.issue_dir("o/r", 5)
    records.mkdir(parents=True)
    with (records / "review.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)

        refused = lead.refused("review", "--issue", "5", "--pr", "7")

    assert refused.reason == "review_in_progress"
    assert not lead.args_file.exists() and not lead.reviews_dir().exists()
    assert lead.run("review", "--issue", "5", "--pr", "7")["round"] == 1


def test_review_diff_is_pinned_to_the_checked_pr_head(lead: Lead) -> None:
    # HEAD moves right after the first worktree check: the diff given to the
    # reviewer must still be the PR HEAD's, and the round must fail.
    lead.reviewer_returns(APPROVE)
    head = lead.state()["prs"]["7"]["headRefOid"]
    check = lead.review_module._require_worktree
    calls: list[str] = []

    def moving(root: Path, expected: str) -> None:
        check(root, expected)
        if not calls:
            _commit(lead.repo, "late.py", "late = True\n")
        calls.append(expected)

    lead.monkeypatch.setattr(lead.review_module, "_require_worktree", moving)

    result = lead.run("review", "--issue", "5", "--pr", "7")

    assert result["status"] == "review_failed"
    assert result["reason"] == "worktree_changed"
    directory = Path(result["run_dir"]).parent
    diff = (directory / "input/diff.patch").read_text(encoding="utf-8")
    assert "feature.py" in diff and "late.py" not in diff
    prompt = (directory / "prompt.md").read_text(encoding="utf-8")
    assert f"..{head}）" in prompt and "late.py" not in prompt
    assert not (directory / "review.json").exists()


def test_runner_timeout_stops_the_run_and_its_reviewer(
    lead: Lead, tmp_path: Path
) -> None:
    # The outer wait expires while the reviewer hangs; review must stop the
    # run through the runner (as worker stop does) before it reports.
    lead.reviewer_returns(APPROVE)
    child = tmp_path / "child.pid"
    lead.monkeypatch.setenv("FAKE_SCENARIO", "hang")
    lead.monkeypatch.setenv("FAKE_CHILD", str(child))
    # The runner's own limit (--timeout 120) is never reached.
    lead.monkeypatch.setattr(lead.review_module, "_runner_wait", lambda _: 3)

    result = lead.run("review", "--issue", "5", "--pr", "7", "--timeout", "120")

    assert result["status"] == "review_failed"
    assert result["reason"] == "runner_timeout"
    assert result["detail"].endswith("runner and reviewer stopped"), result["detail"]
    record = json.loads((Path(result["run_dir"]) / "result.json").read_text())
    assert record["result"] != "running"
    pid = int(child.read_text())
    # The killed process can remain a zombie until the host reaps it.
    # Check the runner's actual liveness contract, independent of PID 1.
    identity = importlib.import_module("lib.opsproc").process_identity
    deadline = time.monotonic() + 5
    while identity(pid) is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert identity(pid) is None
