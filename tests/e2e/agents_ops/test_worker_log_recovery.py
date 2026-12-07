"""Existing journals and lost-journal PRs through real Git and a GET-only preview."""

from __future__ import annotations

import base64
import copy
import errno
import fcntl
import importlib
import json
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import pytest

from tests.e2e.agents_ops.test_manual_worker_runs import reserved as reserved
from tests.e2e.agents_ops.test_manual_worker_runs import run, state_dir, task
from tests.e2e.agents_ops.test_parent_session import ParentEnv, run_git
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.improvements import (
    end_after_verified_merge,
    fixture_acceptance,
)
from tests.support.agents_ops.runtime_dev import use_repository
from tests.support.agents_ops.worker_logs import (
    FakeGitHub,
    LogEnv,
    git,
    journal,
    sources,
)

recovery: Any = importlib.import_module("worker_logs.reconciliation")
orphans: Any = importlib.import_module("worker_logs.orphans")
publication: Any = importlib.import_module("worker_logs.publication")
service: Any = importlib.import_module("worker_logs.service")


def use_parent_cli_environment(
    p: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "CODEX_SESSION_ID", "CODEX_THREAD_ID", "ANTIGRAVITY_CONVERSATION_ID",
        "CLAUDE_CODE_PARENT_SESSION_ID", "CLAUDE_CODE_AGENT_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in p.env.items():
        monkeypatch.setenv(key, value)
    use_repository(monkeypatch, p.repo)


class PublicGitHub(FakeGitHub):
    """Expose actual Git objects over the public endpoints used by orphan recovery."""

    def __init__(self, logs: LogEnv) -> None:
        super().__init__(logs.root, logs.upstream)
        self.rows = copy.deepcopy(logs.github.rows)
        self.comments: dict[int, list[dict[str, Any]]] = {}
        self.requests: list[tuple[str, str]] = []

    def get(self, number: int) -> dict[str, Any]:
        value = dict(super().get(number))
        value["commits"] = len(
            git(self.upstream, "rev-list", f"main..{value['head']['sha']}").splitlines()
        )
        if value["merged"]:
            value["commits"] = 1
        return value

    def files(self, number: int) -> list[dict[str, Any]]:
        # GitHub retains a merged PR's diff. A comparison against today's main
        # would incorrectly turn it into an empty list after the merge.
        row = self.rows[number]
        if not row["merged"]:
            return list(super().files(number))
        head = row["head"]["sha"]
        fields = git(
            self.upstream,
            "diff",
            "--name-status",
            "--no-renames",
            "-z",
            head + "^",
            head,
        ).split("\0")
        return [
            {
                "filename": fields[i + 1],
                "status": {"A": "added", "M": "modified", "D": "removed"}[fields[i]],
            }
            for i in range(0, len(fields) - 1, 2)
        ]

    def request(
        self, endpoint: str, method: str = "GET", payload: dict | None = None
    ) -> Any:
        self.requests.append((method, endpoint))
        suffix = endpoint.removeprefix("repos/o/r/").split("?")[0]
        if suffix == "git/ref/heads/main":
            return {"object": {"sha": self.main()}}
        if suffix.startswith("git/commits/"):
            sha = suffix.removeprefix("git/commits/")
            return {
                "sha": sha,
                "tree": {"sha": git(self.upstream, "rev-parse", sha + "^{tree}")},
                "parents": [
                    {"sha": p}
                    for p in git(
                        self.upstream, "rev-list", "--parents", "-n", "1", sha
                    ).split()[1:]
                ],
            }
        if suffix.startswith("git/trees/"):
            rows = []
            for line in git(
                self.upstream, "ls-tree", suffix.removeprefix("git/trees/")
            ).splitlines():
                metadata, name = line.split("\t")
                mode, kind, sha = metadata.split()
                rows.append({"path": name, "type": kind, "mode": mode, "sha": sha})
            return {"truncated": False, "tree": rows}
        if suffix.startswith("git/blobs/"):
            sha = suffix.removeprefix("git/blobs/")
            raw = subprocess.check_output(
                ["git", "cat-file", "blob", sha], cwd=self.upstream
            )
            return {
                "sha": sha,
                "encoding": "base64",
                "content": base64.b64encode(raw).decode(),
                "size": len(raw),
            }
        if suffix.startswith("compare/"):
            base, head = suffix.removeprefix("compare/").split("...")
            files = []
            fields = git(
                self.upstream, "diff", "--no-renames", "--name-status", "-z", base, head
            ).split("\0")
            for i in range(0, len(fields) - 1, 2):
                files.append(
                    {
                        "filename": fields[i + 1],
                        "status": {
                            "A": "added",
                            "M": "modified",
                            "D": "removed",
                            "T": "modified",
                        }[fields[i]],
                    }
                )
            count = int(git(self.upstream, "rev-list", "--count", f"{base}..{head}"))
            return {
                "ahead_by": count,
                "total_commits": count,
                "files": files,
                "merge_base_commit": {
                    "sha": git(self.upstream, "merge-base", base, head)
                },
            }
        if suffix.startswith("pulls/") and suffix.endswith("/commits"):
            row = self.rows[int(suffix.split("/")[1])]
            return [{"sha": row["head"]["sha"]}]
        if suffix.startswith("issues/") and suffix.endswith("/comments"):
            number = int(suffix.split("/")[1])
            if method == "POST":
                self.calls.append("comment")
                self.comments.setdefault(number, []).append(
                    {"id": 1, **(payload or {})}
                )
                return self.comments[number][-1]
            return copy.deepcopy(self.comments.get(number, []))
        if suffix.startswith("pulls/") and method == "PATCH":
            self.calls.append("close")
            self.rows[int(suffix.split("/")[1])]["state"] = "closed"
            return {}
        raise AssertionError((method, endpoint))


@pytest.fixture
def logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LogEnv:
    return LogEnv(tmp_path, monkeypatch)


@pytest.fixture
def worker_cli(
    logs: LogEnv, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Callable[..., tuple[int, dict[str, Any]]]:
    cli = importlib.import_module("parent.cli_impl")
    owner = {
        "session": "codex:recovery",
        "status": "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    journal.atomic(
        logs.state / "registry.json", {"version": 1, "parents": {"o/r#1": owner}}
    )
    monkeypatch.setattr(cli, "GitHub", lambda *a, **kw: SimpleNamespace(repo="o/r"))
    monkeypatch.setattr(cli, "session_identity", lambda _: owner["session"])
    monkeypatch.setattr(service, "Publisher", lambda root, path: logs.publisher(path))
    use_repository(monkeypatch, logs.root)
    options = ["--repo", "o/r", "--parent", "1", "--state-dir", str(logs.state)]

    def invoke(*args: str) -> tuple[int, dict[str, Any]]:
        code = cli._main([*options, *args])
        captured = capsys.readouterr()
        assert captured.out, captured.err
        return code, json.loads(captured.out)

    return invoke


@pytest.mark.parametrize(
    ("foreign", "switch_generation"),
    [
        pytest.param(foreign, False, id=str(foreign))
        for foreign in (
            None,
            "ignored_file",
            "index",
            "branch",
            "lock_reason",
            "late_file",
            "late_lock",
            "successor_registration",
            "interrupted_retirement",
        )
    ]
    + [pytest.param(None, True, id="generation-switch")],
)
def test_cli_reopens_only_the_interrupted_worktree(
    logs: LogEnv,
    worker_cli: Callable[..., tuple[int, dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    foreign: str | None,
    switch_generation: bool,
) -> None:
    class Interrupted(BaseException):
        pass

    path = logs.ready()
    publisher = logs.publisher(path)
    if switch_generation:

        def interrupt_index(*_: Any) -> None:
            raise Interrupted()

        with monkeypatch.context() as patch:
            patch.setattr(publisher, "commit_from_index", interrupt_index)
            with pytest.raises(Interrupted):
                publisher.publish()
        prepared = journal.read(path)
        assert prepared["base"] == logs.base
        assert prepared["commit_method"] == "index" and "head" not in prepared
        # An older publisher ignores commit_method and uses the legacy checkout.
        monkeypatch.setattr(publisher, "commit", publisher.commit_from_worktree)
    else:
        logs.pin_legacy_publication(path)
    original_git = publisher.git

    def interrupt(*args: str, **kwargs: Any) -> bytes:
        if args[:3] == ("worktree", "add", "-b"):
            _, _, _, branch, tree, base = args
            git(
                logs.root,
                "worktree",
                "add",
                "--no-checkout",
                "--lock",
                "--reason",
                "manual" if foreign == "lock_reason" else "initializing",
                "-b",
                "other-branch" if foreign == "branch" else branch,
                tree,
                base,
            )
            if foreign == "ignored_file":
                (logs.root / ".git/info/exclude").write_text("keep.txt\n")
                (Path(tree) / "keep.txt").write_text("unknown local data")
            if foreign == "index":
                git(Path(tree), "read-tree", base)
            raise Interrupted()
        raw: bytes = original_git(*args, **kwargs)
        return raw

    monkeypatch.setattr(publisher, "git", interrupt)
    with pytest.raises(Interrupted):
        publisher.publish()
    frozen = journal.read(path)
    if switch_generation:
        assert frozen == prepared
        assert git(logs.root, "rev-parse", frozen["branch"]) == frozen["base"]
    tree = publisher.worktree(frozen)
    index = git(tree, "ls-files")
    assert bool(index) is (foreign == "index")
    registry = git(logs.root, "worktree", "list", "--porcelain")
    before = snapshot(tree)
    if foreign in {"late_file", "late_lock", "successor_registration"}:
        rename = publication.rename_no_replace
        admin = Path(git(tree, "rev-parse", "--absolute-git-dir"))
        injected = False

        def add_foreign_data(src: int, name: str, dst: int, target: str) -> None:
            nonlocal injected
            if foreign == "late_file" and target == "checkout":
                (tree / "late.txt").write_bytes(b"concurrent local data")
                injected = True
            if foreign == "late_lock" and target == "registration":
                (admin / "locked").write_text("manual\n")
                injected = True
            rename(src, name, dst, target)
            if foreign == "successor_registration" and target == "registration":
                admin.mkdir()
                (admin / "locked").write_text("manual successor\n")
                injected = True

        monkeypatch.setattr(publication, "rename_no_replace", add_foreign_data)
        if foreign == "late_file":
            before["late.txt"] = b"concurrent local data"
        elif foreign == "late_lock":
            registry = registry.replace("locked initializing", "locked manual")
    command = ("publish-worker-log", "--child", "10", "--turn", "1")
    if foreign == "interrupted_retirement":
        rename = publication.rename_no_replace

        def after_rename(src: int, name: str, dst: int, target: str) -> None:
            rename(src, name, dst, target)
            if target == "checkout":
                raise Interrupted()

        monkeypatch.setattr(publication, "rename_no_replace", after_rename)
        with pytest.raises(Interrupted):
            worker_cli(*command)
        assert not tree.exists() and "worktree_recovery" in journal.read(path)
        monkeypatch.setattr(publication, "rename_no_replace", rename)
    code, value = worker_cli(*command)
    row = value["logs"][0]
    saved = journal.read(path)
    for key in ("source", "receipt", "files", "base", "branch", "directory"):
        assert saved[key] == frozen[key]
    if foreign and foreign != "interrupted_retirement":
        assert code == 2 and not row["saved_to_main"]
        assert row["error"] == (
            "worktree_changed" if foreign == "branch" else "worktree_dirty"
        )
        assert logs.github.main() == logs.base and not logs.github.calls
        if foreign == "successor_registration":
            name = ".worker-log-recovery-" + saved["worktree_recovery"]["id"]
            assert injected and not tree.exists()
            assert snapshot(tree.parent / name / "checkout") == before
            assert (admin / "locked").read_text() == "manual successor\n"
            assert (
                admin.parent.parent / name / "registration/locked"
            ).read_text().strip() == "initializing"
        else:
            assert snapshot(tree) == before
            assert git(logs.root, "worktree", "list", "--porcelain") == registry
            assert git(tree, "ls-files") == index
            if foreign in {"late_file", "late_lock"}:
                assert injected and "worktree_recovery" not in saved
    else:
        assert code == 0 and row["saved_to_main"], value
        assert "worktree_recovery" not in saved
        assert not tree.exists() and logs.github.calls == ["create", "merge"]
        if switch_generation:
            assert git(
                logs.upstream, "rev-list", "--parents", "-n", "1", saved["head"]
            ) == (f"{saved['head']} {prepared['base']}")
            assert worker_cli(*command)[0] == 0
            assert logs.github.calls == ["create", "merge"]
        for name, content in frozen["files"].items():
            actual = subprocess.check_output(
                ["git", "show", f"main:{saved['directory']}/{name}"], cwd=logs.upstream
            )
            assert actual == content.encode("utf-8")


def test_cli_preserves_private_failure_diagnosis_and_shows_explicit_retry(
    logs: LogEnv,
    worker_cli: Callable[..., tuple[int, dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = logs.ready()
    secret = "unrecognized-private-value"
    render = publication.render

    def fail_render(*args: Any) -> Any:
        raise PermissionError(errno.EACCES, secret, str(path))

    monkeypatch.setattr(publication, "render", fail_render)
    target = ("--child", "10", "--turn", "1")
    code, value = worker_cli("publish-worker-log", *target)
    assert code == 2 and value["logs"][0]["error"] == "publication_failed"
    saved = journal.read(path)
    diagnostic = saved["diagnostic"]
    assert "PermissionError" in diagnostic and "EACCES" in diagnostic
    assert secret not in diagnostic and str(path) not in diagnostic

    # Include a prior blocked receipt from before the prepared files were saved.
    saved.pop("files")
    saved.pop("individual_publication")
    journal.atomic(path, saved)
    before = path.read_bytes()
    for command in ("worker-log-status", "publish-worker-log"):
        code, value = worker_cli(command, *target)
        row = value["logs"][0]
        assert code == 2 and row["error"] == "publication_failed"
        assert "--retry" in row["next_action"]
        assert "diagnostic" not in row
        assert secret not in json.dumps(value) and str(path) not in json.dumps(value)
        assert path.read_bytes() == before
    assert logs.github.calls == []

    monkeypatch.setattr(publication, "render", render)
    code, value = worker_cli("publish-worker-log", *target, "--retry")
    assert code == 0 and value["logs"][0]["saved_to_main"], value


def public_pr(logs: LogEnv, *, erase: bool = True) -> tuple[Path, PublicGitHub]:
    path = logs.ready(legacy=True)
    logs.github.pause_reads = True
    assert logs.publisher(path).publish()["state"] == "pending"
    logs.github.pause_reads = False
    github = PublicGitHub(logs)
    if erase:
        path.unlink()
    return path, github


def snapshot(path: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()
    }


def test_orphan_preview_then_merge_preserves_public_bytes_and_reuses_pr(
    logs: LogEnv,
) -> None:
    _, github = public_pr(logs)
    worker = orphans.OrphanRecovery(
        "o/r", state_dir=logs.state, root=logs.root, github=github
    )
    before = snapshot(logs.state)
    head = github.rows[100]["head"]["sha"]
    preview = worker.recover(100, dry_run=True)
    assert (
        preview["state"] == "eligible"
        and preview["original_journal_available"] is False
    )
    assert snapshot(logs.state) == before and github.calls == []
    assert all(method == "GET" for method, _ in github.requests)
    assert worker.recover(100, dry_run=False)["saved_to_main"] is True
    assert github.calls == ["merge"]
    assert git(logs.upstream, "merge-base", "--is-ancestor", head, "main") == ""
    assert worker.recover(100, dry_run=False)["saved_to_main"] is True
    assert github.calls == ["merge"]


def test_orphan_lost_merge_response_is_reconciled_without_a_second_merge(
    logs: LogEnv,
) -> None:
    _, github = public_pr(logs)
    github.failure = "merge_response_lost"
    worker = orphans.OrphanRecovery(
        "o/r", state_dir=logs.state, root=logs.root, github=github
    )
    first = worker.recover(100, dry_run=False)
    assert first["state"] == "pending" and first["error"] == "merge_response_uncertain"
    assert not first["saved_to_main"] and github.calls == ["merge"]
    recovered = worker.recover(100, dry_run=False)
    assert recovered["saved_to_main"] and recovered["error"] is None
    assert github.calls == ["merge"]


def test_orphan_recovery_does_not_close_an_unrelated_pr(logs: LogEnv) -> None:
    _, github = public_pr(logs)
    worker = orphans.OrphanRecovery(
        "o/r", state_dir=logs.state, root=logs.root, github=github
    )
    assert worker.recover(100, dry_run=True)["state"] == "eligible"
    github.rows[100]["head"]["ref"] = "feature/other-work"
    assert worker.recover(100, dry_run=True)["action"] == "out_of_scope"
    assert worker.recover(100, dry_run=False)["state"] == "blocked"
    assert github.rows[100]["state"] == "open" and github.calls == []


def test_private_journal_symlink_does_not_close_a_valid_orphan_or_write_outside_state(
    logs: LogEnv,
) -> None:
    path, github = public_pr(logs)
    outside = logs.root.parent / "outside-turn"
    path.parent.rename(outside)
    path.parent.symlink_to(outside, target_is_directory=True)
    worker = orphans.OrphanRecovery(
        "o/r", state_dir=logs.state, root=logs.root, github=github
    )
    before = snapshot(outside)
    preview = worker.recover(100, dry_run=True)
    assert preview["state"] == "blocked" and preview["action"] == "retry_inspection"
    result = worker.recover(100, dry_run=False)
    assert result["error"] == "private_storage_symlink" and result["state"] == "blocked"
    assert github.calls == [] and github.rows[100]["state"] == "open"
    assert snapshot(outside) == before


def test_orphan_audit_lock_is_never_created_through_a_symlink(
    logs: LogEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, github = public_pr(logs)
    outside = logs.root.parent / "outside-audit"
    outside.mkdir()
    (logs.state / "orphan-worker-prs").symlink_to(outside, target_is_directory=True)
    worker = orphans.OrphanRecovery(
        "o/r", state_dir=logs.state, root=logs.root, github=github
    )
    monkeypatch.setattr(orphans, "OrphanRecovery", lambda *a, **kw: worker)
    value = orphans.recover_orphans(
        "o/r", state_dir=logs.state, root=logs.root, numbers=[100], dry_run=False
    )
    assert value[0]["error"] == "private_storage_symlink"
    assert not list(outside.iterdir()) and github.calls == []


@pytest.mark.parametrize(
    "fault",
    [
        "marker",
        "extra_file",
        "wrong_digest",
        "credential",
        "path",
        "private_identifier",
        "mode",
        "second_commit",
    ],
)
def test_orphan_reinspection_refuses_unsafe_pr_and_comments_before_close(
    logs: LogEnv,
    fault: str,
) -> None:
    path, github = public_pr(logs)
    row = github.rows[100]
    head = row["head"]["sha"]
    if fault == "marker":
        row["body"] = "wrong marker"
    else:
        tree = logs.root.parent / "changed-orphan-head"
        git(logs.root, "worktree", "add", "--detach", str(tree), head)
        meta_file = next(
            name
            for name in git(tree, "ls-files").splitlines()
            if name.endswith("/meta.json")
        )
        meta_path = tree / meta_file
        final = meta_path.with_name("final.md")
        if fault == "extra_file":
            (tree / "extra.txt").write_text("unexpected")
        elif fault in {"wrong_digest", "credential", "path", "private_identifier"}:
            final.write_text(
                "Changed report"
                if fault == "wrong_digest"
                else "ghp_" + "x" * 30
                if fault == "credential"
                else "/private/user/file"
                if fault == "path"
                else "codex:12345678-1234-1234-1234-123456789abc"
            )
            if fault != "wrong_digest":
                meta = json.loads(meta_path.read_text())
                meta["files"]["final.md"] = importlib.import_module(
                    "worker_logs.schema"
                ).sha(final.read_bytes())
                meta_path.write_text(json.dumps(meta))
        elif fault == "mode":
            final.chmod(0o755)
        git(tree, "add", "--all")
        if fault == "second_commit":
            git(tree, "commit", "--allow-empty", "-m", "extra commit")
        else:
            git(tree, "commit", "--amend", "--no-edit")
        new_head = git(tree, "rev-parse", "HEAD")
        branch_ref = f"refs/heads/{row['head']['ref']}"
        git(
            tree,
            "push",
            f"--force-with-lease={branch_ref}:{head}",
            "origin",
            f"HEAD:{branch_ref}",
        )
        row["body"] = row["body"].replace(head, new_head)
        row["head"]["sha"] = new_head
    worker = orphans.OrphanRecovery(
        "o/r", state_dir=logs.state, root=logs.root, github=github
    )
    before = snapshot(logs.state)
    preview = worker.recover(100, dry_run=True)
    assert preview["state"] == "rejected" and preview["error"]
    assert github.calls == [] and snapshot(logs.state) == before
    refused = worker.recover(100, dry_run=False)
    assert refused["state"] == "closed" and refused["error"]
    assert github.calls == ["comment", "close"] and "merge" not in github.calls
    assert not path.exists()  # Never reconstruct an original journal.


def test_orphan_existing_journal_routes_to_normal_recovery(
    logs: LogEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, github = public_pr(logs, erase=False)
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: logs.publisher(target)
    )
    worker = orphans.OrphanRecovery(
        "o/r", state_dir=logs.state, root=logs.root, github=github
    )
    value = worker.recover(100, dry_run=False)
    assert (
        value["state"] == "journal_present"
        and value["original_journal_available"] is True
    )
    assert journal.read(path)["state"] == "merged" and github.calls == []


def test_foreign_unassigned_journal_replay_and_inventory_are_read_only_until_execution(
    logs: LogEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = logs.ready(legacy=True, parent=1723, child=1727)
    before = snapshot(logs.state)
    inventory = recovery.remaining_publications("o/r", 1723, state_dir=logs.state)
    assert inventory[0]["kind"] == "worker_log" and inventory[0]["issue"] == 1727
    assert (
        inventory[0]["public_key"] == "d-" + journal.read(path)["source"]["public_key"]
    )
    assert str(logs.state) not in json.dumps(inventory)
    preview = recovery.continue_workers("o/r", None, state_dir=logs.state, dry_run=True)
    assert preview[0]["action"] == "continue_publication"
    assert snapshot(logs.state) == before and logs.github.calls == []
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: logs.publisher(target)
    )
    result = recovery.continue_workers("o/r", None, state_dir=logs.state)
    assert result[0]["saved_to_main"] is True
    assert journal.read(path)["source"]["public_key"] == inventory[0]["public_key"][2:]
    assert logs.github.calls == ["create", "merge"]


def test_cancel_and_publish_retry_leaves_no_publication_at_parent_exit(
    reserved: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    p = reserved
    failed = json.loads(run(p, ok=False, MANUAL_PREFLIGHT_FAILURE="1").stdout)
    p.cli("cancel-worker-launch", "--child", "10", "--run-dir", failed["run_dir"])
    resumed = json.loads(run(p).stdout)
    assert resumed["delegation_id"] == failed["delegation_id"]
    assert resumed["log_publication"]["state"] == "ready", resumed

    upstream = p.root / "upstream.git"
    run_git(p.root, "clone", "--bare", str(p.repo), str(upstream))
    run_git(p.repo, "remote", "add", "origin", str(upstream))
    run_git(p.repo, "fetch", "origin")
    github = FakeGitHub(p.repo, upstream)
    monkeypatch.setattr(
        service,
        "Publisher",
        lambda root, path: publication.Publisher(root, path, github),
    )
    # Worker journals go through the real publisher backed by Git. The
    # independent decision-log publisher already has an empty backlog here.
    log_publication = importlib.import_module("parent.log_publication")
    monkeypatch.setattr(
        log_publication, "publish_decisions", lambda *a, **kw: {"error": None}
    )
    monkeypatch.setattr(
        importlib.import_module("decision_logs.lifecycle"),
        "capture_checkpoint",
        lambda *a, **kw: True,
    )
    monkeypatch.setattr(
        recovery,
        "decision_journal",
        lambda repo, parent, **kw: SimpleNamespace(
            path=p.root / "decision" / "journal.json",
            repo=repo,
            status=lambda: [],
        ),
    )
    use_parent_cli_environment(p, monkeypatch)
    cli = importlib.import_module("parent.cli_impl")

    def invoke(*args: str) -> dict[str, Any]:
        code = cli.main(["--repo", "o/r", "--parent", "1", *args])
        captured = capsys.readouterr()
        assert code == 0, captured.err + captured.out
        value: dict[str, Any] = json.loads(captured.out)
        return value

    assert [
        item["sequence"]
        for item in recovery.remaining_publications("o/r", 1, state_dir=state_dir(p))
    ] == [2]
    published = invoke("publish-worker-log", "--child", "10")["logs"]
    assert [(item["sequence"], item["state"]) for item in published] == [
        (1, "worker_failed"),
        (2, "merged"),
    ]
    assert github.calls == ["create", "merge"]
    assert [turn.get("cancelled", False) for turn in task(p)["preflight"]["turns"]] == [
        True,
        False,
    ]
    assert recovery.remaining_publications("o/r", 1, state_dir=state_dir(p)) == []
    assert invoke("status")["remaining_publications"] == []
    monkeypatch.setattr(
        importlib.import_module("parent.development"),
        "verify_completion",
        lambda _: [100],
    )
    checkpoint = invoke("release", "--ended", "--spec", p.spec(fixture_acceptance(p)))[
        "publication_exit"
    ]
    assert checkpoint["remaining_complete"] and checkpoint["remaining"] == []
    assert checkpoint["error"] is None


def test_unstarted_marker_with_runtime_receipt_is_a_corrupt_inventory(
    logs: LogEnv,
) -> None:
    path = logs.ready()
    row = journal.read(path)
    row.update(state="worker_failed", stage="not_started", error="runner_not_started")
    journal.atomic(path, row)
    logs.ready(legacy=True, child=11)
    invalid, ready = recovery.remaining_publications("o/r", 1, state_dir=logs.state)
    assert invalid["state"] == "blocked" and invalid["error"] == "journal_unavailable"
    assert invalid["journal_reason"] == "journal_invalid"
    assert invalid["journal_identity"] == "path_only" and invalid["sequence"] is None
    assert ready["issue"] == 11 and ready["state"] == "ready"


def test_bulk_recovery_requires_recovery_owner_and_reuses_foreign_journal(
    logs: LogEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = importlib.import_module("parent.state")
    path = logs.ready(legacy=True, parent=1723, child=1727)
    owner = {
        "session": "codex:recovery",
        "status": "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    journal.atomic(
        logs.state / "registry.json", {"version": 1, "parents": {"o/r#1900": owner}}
    )
    store = state.Store(logs.state)
    args = SimpleNamespace(
        source_parent=[1723],
        pr=None,
        adopt_orphan_prs=False,
        turn=None,
        delegation_key=None,
        dry_run=True,
    )
    before = snapshot(logs.state)
    preview = recovery.bulk_command(
        "o/r", 1900, None, store=store, args=args, root=logs.root
    )
    assert preview["logs"][0]["owner_status"] == "unassigned"
    assert snapshot(logs.state) == before
    args.dry_run = False
    with pytest.raises(journal.PublicationError, match="log_owner_mismatch"):
        recovery.bulk_command(
            "o/r", 1900, "codex:other", store=store, args=args, root=logs.root
        )
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: logs.publisher(target)
    )
    first = recovery.bulk_command(
        "o/r", 1900, "codex:recovery", store=store, args=args, root=logs.root
    )
    assert first["logs"][0]["saved_to_main"] and first["generation"] == 1
    assert (
        recovery.bulk_command(
            "o/r", 1900, "codex:recovery", store=store, args=args, root=logs.root
        )["logs"]
        == []
    )
    assert journal.read(path)["state"] == "merged"
    assert logs.github.calls == ["create", "merge"]


def test_bulk_recovery_records_generation_change_without_overwriting_successor(
    logs: LogEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = importlib.import_module("parent.state")
    owner = {
        "session": "codex:recovery",
        "status": "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    document = {"version": 1, "parents": {"o/r#1900": owner}}
    journal.atomic(logs.state / "registry.json", document)

    def transfer(*args: Any, **kwargs: Any) -> list:
        owner.update(generation=2, session="codex:successor")
        journal.atomic(logs.state / "registry.json", document)
        return []

    monkeypatch.setattr(recovery, "continue_workers", transfer)
    args = SimpleNamespace(
        source_parent=[1723],
        pr=None,
        adopt_orphan_prs=False,
        turn=None,
        delegation_key=None,
        dry_run=False,
    )
    result = recovery.bulk_command(
        "o/r",
        1900,
        "codex:recovery",
        store=state.Store(logs.state),
        args=args,
        root=logs.root,
    )
    assert result["error"] == "log_owner_mismatch" and result["generation"] == 1
    assert state.Store(logs.state).read_data()["parents"]["o/r#1900"] == owner


@pytest.mark.parametrize(
    "entry",
    [
        "continuation",
        "supervisor",
        "bulk",
        "orphan",
        "explicit",
        "explicit_generation",
        "orphan_adopt",
        "supervisor_active",
    ],
)
def test_handoff_during_first_worker_merge_stops_later_journals(
    logs: LogEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry: str,
) -> None:
    module = importlib.import_module("parent.log_publication")
    lifecycle = importlib.import_module("worker_logs.lifecycle")
    state = importlib.import_module("parent.state")
    first = logs.ready(legacy=True, child=10)
    if entry.startswith("explicit"):
        source = journal.read(first)["source"]
        session = logs.sessions[-1]
        phase = session.row["tasks"]["10"]["preflight"]
        turn = copy.deepcopy(phase["turns"][-1])
        turn["snapshot"].update(
            turn_id="private-resume-turn", previous_turn_id=source["turn_id"]
        )
        directory = logs.state / "runner-resume"
        directory.mkdir()
        for name in ("prompt.md", "final.md", "result.json"):
            (directory / name).write_bytes(
                (Path(source["run_directory"]) / name).read_bytes()
            )
        record = json.loads((directory / "result.json").read_text())
        record["run_id"] = directory.name
        (directory / "result.json").write_text(json.dumps(record))
        turn["source"] = str(directory)
        phase["turns"].append(turn)
        second = sources.freeze(
            session,
            10,
            (directory / "prompt.md").read_bytes().decode("utf-8"),
            logs.standard,
        )
        assert (
            sources.receive(
                second,
                {
                    "record": record,
                    "summary": dict.fromkeys(
                        ("runner_alive", "agent_alive", "agent_group_alive"), False
                    ),
                },
            )["state"]
            == "ready"
        )
    else:
        second = logs.ready(legacy=True, child=11)
    later = (
        logs.ready(legacy=True, child=11) if entry == "explicit_generation" else None
    )
    actor = 1900 if entry in {"bulk", "orphan", "orphan_adopt"} else 1
    owner: dict[str, Any] = {
        "session": "codex:previous",
        "status": "ended" if entry == "supervisor" else "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    key = f"o/r#{actor}"
    document = {"version": 1, "parents": {key: owner}}
    journal.atomic(logs.state / "registry.json", document)
    if entry in {"orphan", "orphan_adopt"}:
        logs.github.pause_reads = True
        for path in (first, second):
            assert logs.publisher(path).publish()["state"] == "pending"
        logs.github.pause_reads = False
        github = PublicGitHub(logs)
        monkeypatch.setattr(orphans, "GitHub", lambda *a, **kw: github)
        if entry == "orphan_adopt":
            first.unlink()
            second.unlink()
            held_turns: set[Path] = set()
            original_locked = journal.locked
            original_operation = state.Store.operation

            @contextmanager
            def turn_locked(path: Path) -> Iterator[None]:
                with original_locked(path):
                    if path in {first, second}:
                        held_turns.add(path)
                    try:
                        yield
                    finally:
                        held_turns.discard(path)

            @contextmanager
            def owner_operation(current: Any, key: str) -> Iterator[None]:
                assert not held_turns, (
                    "publication ownership must be checked before the turn lock"
                )
                with original_operation(current, key):
                    yield

            monkeypatch.setattr(journal, "locked", turn_locked)
            monkeypatch.setattr(state.Store, "operation", owner_operation)
    monkeypatch.setattr(service, "Publisher", lambda root, path: logs.publisher(path))
    merging = github if entry == "orphan_adopt" else logs.github
    merge = merging.merge
    later_journals = [second] if later is None else [second, later]
    before = {
        path: path.read_bytes() if path.exists() else None for path in later_journals
    }

    def transfer_after_merge(number: int, head: str) -> None:
        merge(number, head)
        owner.update(store.read_data()["parents"][key])
        owner.update(
            session="codex:previous"
            if entry == "explicit_generation"
            else "codex:successor",
            generation=2,
            status="active",
        )
        journal.atomic(logs.state / "registry.json", document)

    monkeypatch.setattr(merging, "merge", transfer_after_merge)
    store = state.Store(logs.state)
    if entry == "continuation":
        args = SimpleNamespace(command="note", dry_run=False)
        continuation = module.Continuation(args, store, "o/r", 1, "codex:previous")
        continuation.sweep()
        assert continuation.error == "log_owner_mismatch"
    elif entry == "supervisor":
        checkpoint = lifecycle.finish_supervised(
            "o/r",
            1,
            1,
            state_dir=logs.state,
            root=logs.root,
            owner_check=lambda: (
                store.read_data()["parents"][key]["generation"] == 1,
                1,
            ),
        )
        assert checkpoint["error"] == "log_owner_mismatch"
    elif entry.startswith("explicit"):
        cli = importlib.import_module("parent.cli_impl")
        monkeypatch.setattr(cli, "GitHub", lambda *a, **kw: SimpleNamespace(repo="o/r"))
        monkeypatch.setattr(cli, "session_identity", lambda env: "codex:previous")
        use_repository(monkeypatch, logs.root)
        code = cli._main(
            [
                "--repo",
                "o/r",
                "--parent",
                "1",
                "--state-dir",
                str(logs.state),
                "publish-worker-log",
                "--child",
                "10",
            ]
        )
        value = json.loads(capsys.readouterr().out)
    elif entry == "supervisor_active":
        supervisor = importlib.import_module("dispatcher.supervisor")
        jobs = {}
        for n, path in enumerate((first, second)):
            directory = logs.state / f"job-{n}"
            (directory / "runtime").mkdir(parents=True)
            record = {
                "run_id": str(n),
                "contract": {
                    "cwd": str(logs.root),
                    "task_id": f"task-{n}",
                    "mode": "write",
                    "settings": {"role": "parent", "agent": "claude", "profile": None},
                },
            }
            (directory / "runtime/result.json").write_text(json.dumps(record))
            jobs[str(n)] = {
                "id": str(n),
                "role": "parent",
                "child": None,
                "cwd": str(logs.root),
                "task_id": f"task-{n}",
                "phase": "starting",
                "directory": str(directory),
                "runner": "unused",
                "worker": None,
                "log_journal": str(path),
            }
        owner["dispatch"] = {"phase": "waiting", "jobs": jobs}
        journal.atomic(logs.state / "registry.json", document)
        schedule_module = importlib.import_module("dispatcher.schedule")
        schedule = schedule_module.Schedule(logs.state / "schedule")
        store = importlib.import_module("dispatcher.state").DispatchStore(
            logs.state, schedule
        )
        with store.locked():
            schedule.initialize(
                {
                    "repo": "o/r",
                    "cwd": str(logs.root),
                    "runner": str(logs.root / "unused-runner"),
                    "max_parents": 1,
                    "max_children": 2,
                    "judgement_timeout": 10,
                },
                schedule_module.local_time("2026-10-22T07:00:00+09:00"),
            )
        control = supervisor.Supervisor(
            importlib.import_module("parent.github").GitHub("o/r", store=store),
            store,
            schedule,
        )
        # Admission/end-evidence have their own tests. Here both jobs have ended;
        # the real reconcile loop must freeze ownership before releasing its lock.
        monkeypatch.setattr(supervisor, "managed", lambda row: row.get("dispatch"))
        monkeypatch.setattr(
            supervisor,
            "Runtime",
            lambda runner: SimpleNamespace(
                inspect=lambda directory, **kw: {
                    "record": json.loads((directory / "result.json").read_text())
                },
                ended=lambda _: True,
            ),
        )
        monkeypatch.setattr(
            control, "_finish", lambda key, row, job, proof: job.update(phase="ended")
        )
        control.reconcile()
    else:
        args = SimpleNamespace(
            source_parent=[] if entry in {"orphan", "orphan_adopt"} else [1],
            pr=[100, 101] if entry in {"orphan", "orphan_adopt"} else None,
            adopt_orphan_prs=entry in {"orphan", "orphan_adopt"},
            turn=None,
            delegation_key=None,
            dry_run=False,
        )
        value = recovery.bulk_command(
            "o/r", actor, "codex:previous", store=store, args=args, root=logs.root
        )
        assert value["error"] == "log_owner_mismatch"
    if entry == "orphan_adopt":
        assert github.rows[100]["merged"] and not github.rows[101]["merged"], (
            "the former owner started another orphan after handoff"
        )
        assert not first.exists() and not second.exists()
    else:
        assert journal.read(first)["state"] == "merged"
        assert journal.read(second)["state"] == (
            "pending" if entry == "orphan" else "ready"
        ), "the former owner started another journal after handoff"
    if later is not None:
        assert journal.read(later)["state"] == "ready", (
            "the former CLI operation resumed publication in its successor generation"
        )
    assert merging.calls.count("merge") == 1
    assert store.read_data()["parents"][key] == owner
    assert {
        path: path.read_bytes() if path.exists() else None for path in later_journals
    } == before
    directory = recovery.decision_journal("o/r", 1, state_dir=logs.state).path.parent
    attempts = {
        operation["worker_log_path"]
        for path in (directory / "captures").glob("*.json")
        if (operation := journal.decode(path.read_bytes())).get("worker_log_path")
        and operation["operation"] in {"publish", "retry_publication"}
    }
    assert not attempts.intersection(str(path.resolve()) for path in later_journals)
    if entry == "continuation":
        assert str(first.resolve()) in attempts
    if entry.startswith("explicit"):
        assert code == 2 and value["logs"][-1]["error"] == "log_owner_mismatch"


@pytest.mark.parametrize("snapshot_unavailable", [False, True])
def test_decision_publication_postlude_keeps_its_original_generation(
    logs: LogEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    snapshot_unavailable: bool,
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    decisions = importlib.import_module("decision_logs.publication")
    path = logs.ready(legacy=True)
    owner: dict[str, Any] = {
        "session": "codex:previous",
        "status": "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    document = {"version": 1, "parents": {"o/r#1": owner}}
    journal.atomic(logs.state / "registry.json", document)
    if snapshot_unavailable:

        def unavailable(self: Any) -> dict[str, Any]:
            raise OSError("injected registry snapshot failure")

        monkeypatch.setattr(cli.Continuation, "_owner_snapshot", unavailable)

    published_generations: list[int] = []

    def published_before_registration(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["owner_check"]()
        published_generations.append(owner["generation"])
        owner["generation"] = 2
        journal.atomic(logs.state / "registry.json", document)
        return {
            "state": "merged",
            "error": None,
            "blocked": False,
            "unpublished": 0,
            "saved_to_main": True,
        }

    # The decision publisher's byte/merge contracts are exercised separately.
    # Its completed publication must not authorize the old worker-log postlude.
    monkeypatch.setattr(
        decisions,
        "Publisher",
        lambda *a, **kw: SimpleNamespace(publish=published_before_registration),
    )
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: logs.publisher(target)
    )
    monkeypatch.setattr(cli, "GitHub", lambda *a, **kw: SimpleNamespace(repo="o/r"))
    monkeypatch.setattr(cli, "session_identity", lambda env: "codex:previous")
    use_repository(monkeypatch, logs.root)
    code = cli._main(
        [
            "--repo",
            "o/r",
            "--parent",
            "1",
            "--state-dir",
            str(logs.state),
            "publish-decision-log",
        ]
    )
    output = capsys.readouterr()
    if snapshot_unavailable:
        assert code == 2 and "log_owner_mismatch" in output.err
        assert not output.out and not published_generations
    else:
        assert code == 0 and published_generations == [1]
        assert json.loads(output.out)["saved_to_main"] is True
    assert journal.read(path)["state"] == "ready", (
        "the old decision-publication postlude adopted a successor generation"
    )
    assert not logs.github.calls
    state = importlib.import_module("parent.state")
    saved_owner = state.Store(logs.state).read_data()["parents"]["o/r#1"]
    assert saved_owner == owner
    assert saved_owner["generation"] == (1 if snapshot_unavailable else 2)


def test_existing_journal_merge_refusal_reaches_orphan_cli_exit(
    logs: LogEnv, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    path, github = public_pr(logs, erase=False)
    owner = {
        "session": "codex:recovery",
        "status": "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    journal.atomic(
        logs.state / "registry.json",
        {"version": 1, "parents": {"o/r#1900": owner}},
    )

    def refuse(number: int, head: str) -> None:
        raise publication.MergeRejected(403, "merge_rejected", "private diagnostic")

    monkeypatch.setattr(logs.github, "merge", refuse)
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: logs.publisher(target)
    )
    monkeypatch.setattr(orphans, "GitHub", lambda *a, **kw: github)
    monkeypatch.setattr(cli, "GitHub", lambda *a, **kw: SimpleNamespace(repo="o/r"))
    monkeypatch.setattr(cli, "session_identity", lambda env: "codex:recovery")
    use_repository(monkeypatch, logs.root)
    code = cli._main(
        [
            "--repo",
            "o/r",
            "--parent",
            "1900",
            "--state-dir",
            str(logs.state),
            "publish-worker-log",
            "--adopt-orphan-prs",
            "--pr",
            "100",
        ]
    )
    value = json.loads(capsys.readouterr().out)
    assert code == 2, "a rejected nested publication was reported as CLI success"
    row = value["logs"][0]
    assert row["error"] == row["logs"][0]["error"] == "merge_rejected"
    saved = journal.read(path)
    assert saved["state"] == "blocked" and saved["merge_http_status"] == 403
    assert not journal.view(saved)["saved_to_main"] and not github.calls


def test_exit_checkpoint_marks_corrupt_inventory_as_unknown(logs: LogEnv) -> None:
    path = logs.ready(legacy=True)
    path.write_text("invalid JSON")
    logs.ready(legacy=True, child=11)
    lifecycle = importlib.import_module("worker_logs.lifecycle")
    value = lifecycle.record_exit(
        "o/r", 1, 1, "ended", state_dir=logs.state, root=logs.root
    )
    assert (
        value["remaining_complete"] is False and value["error"] == "journal_unavailable"
    )
    assert [r["issue"] for r in value["remaining"]] == [11]
    assert value["resume_command"] and value["publication_actor"] == "unassigned"


def test_bulk_and_status_identify_unreadable_namespaces(parent_env: ParentEnv) -> None:
    p = parent_env
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    sha = importlib.import_module("worker_logs.schema").sha
    digest = sha(b"o/r")
    root = Path("worker-logs") / digest
    private_keys = ("a" * 32, "b" * 32, "c" * 32)
    worker = [
        root / "1" / "10" / private_keys[0] / "1" / "journal.json",
        root / "1" / "11" / private_keys[1] / "invalid-turn" / "journal.json",
        root / "private-unknown" / "12" / private_keys[2] / "x" / "journal.json",
    ]
    decision = Path("decision-logs") / digest / "parent-1" / "publication.json"
    (directory / worker[0]).mkdir(parents=True)
    for path in [*worker[1:], decision]:
        (directory / path).parent.mkdir(parents=True)
        (directory / path).write_text("private raw input")

    before = snapshot(directory)
    bulk = p.cli("publish-worker-log", "--all-parents", "--dry-run", ok=None)
    assert bulk.returncode == 2, bulk.stderr
    rows = json.loads(bulk.stdout)["logs"]
    assert {r["namespace_sha256"] for r in rows} == {
        sha(str(path).encode()) for path in worker
    }
    assert [r["parent"] for r in rows] == [1, 1, None]
    assert [r["journal_identity"] for r in rows] == ["path_only", "unknown", "unknown"]
    assert [r["journal_reason"] for r in rows] == [
        "journal_read_failed",
        "journal_invalid",
        "journal_invalid",
    ]
    assert all(
        r["error"] == "journal_unavailable" and not r["saved_to_main"] for r in rows
    )

    status = json.loads(p.cli("status").stdout)
    assert status["publication_inventory_error"] == "journal_unavailable"
    assert {r["namespace_sha256"] for r in status["remaining_publications"]} == {
        sha(str(path).encode()) for path in (*worker[:2], decision)
    }
    assert {r["journal_reason"] for r in status["remaining_publications"]} == {
        "journal_read_failed",
        "journal_invalid",
        "invalid_json_object",
    }
    for row in [*rows, *status["remaining_publications"]]:
        assert row["public_key"] is row["issue"] is row["sequence"] is None
    assert all(key not in bulk.stdout + json.dumps(status) for key in private_keys)
    assert "private raw input" not in json.dumps(status) + bulk.stdout
    assert "private-unknown" not in bulk.stdout and str(directory) not in bulk.stdout
    assert snapshot(directory) == before


@pytest.mark.parametrize("levels", [1, 2, 3, 4], ids=["parent", "issue", "key", "turn"])
def test_wrong_namespace_type_is_unavailable_at_exit(
    logs: LogEnv,
    worker_cli: Callable[..., tuple[int, dict[str, Any]]],
    levels: int,
) -> None:
    lifecycle = importlib.import_module("worker_logs.lifecycle")
    sha = importlib.import_module("worker_logs.schema").sha
    root = Path("worker-logs") / sha(b"o/r")
    relative = root.joinpath(*("1", "10", "a" * 32, "1")[:levels])
    malformed = logs.state / relative
    malformed.parent.mkdir(parents=True)
    malformed.write_text("unexpected regular file")
    before = snapshot(logs.state)

    code, bulk = worker_cli("publish-worker-log", "--all-parents", "--dry-run")
    assert code == 2
    inventory = recovery.remaining_publications("o/r", 1, state_dir=logs.state)
    checkpoint = lifecycle.record_exit(
        "o/r", 1, 1, "ended", state_dir=logs.state, root=logs.root, persist=False
    )
    assert checkpoint["remaining_complete"] is False
    assert checkpoint["error"] == "journal_unavailable"
    assert checkpoint["unavailable_namespaces"] == inventory
    expected_digest = sha(str(relative).encode())
    for rows in (bulk["logs"], inventory):
        assert len(rows) == 1
        row = rows[0]
        assert row["parent"] == 1 and row["state"] == "blocked"
        assert row["namespace_sha256"] == expected_digest
        assert row["error"] == "journal_unavailable"
        assert row["journal_reason"] == "journal_read_failed"
    assert snapshot(logs.state) == before


@pytest.mark.parametrize(
    "status,error",
    [(405, "merge_conflict"), (409, "pr_identity_changed"), (403, "merge_rejected")],
)
def test_definite_merge_rejection_stays_failed_and_only_405_retries(
    logs: LogEnv,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    error: str,
) -> None:
    path = logs.ready(legacy=True)
    merge = logs.github.merge

    def refuse(number: int, head: str) -> None:
        raise publication.MergeRejected(status, error, "private HTTP diagnostic")

    monkeypatch.setattr(logs.github, "merge", refuse)
    first = logs.publisher(path).publish()
    row = journal.read(path)
    assert (
        first["state"] == "blocked"
        and first["error"] == error
        and not first["saved_to_main"]
    )
    assert row["merge_attempted"] is False and row["merge_http_status"] == status
    monkeypatch.setattr(logs.github, "merge", merge)
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: logs.publisher(target)
    )
    resumed = recovery.continue_workers("o/r", 1, state_dir=logs.state)
    assert resumed[0]["saved_to_main"] is (status == 405)
    assert logs.github.calls.count("create") == 1


@pytest.mark.parametrize("status", [200, 405, 409, 403, 404, 422])
def test_http_merge_status_and_sha_are_preserved(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    head = "a" * 40

    def run(command: list[str], **kwargs: Any) -> Any:
        if command[command.index("--method") + 1] == "GET":
            return SimpleNamespace(
                returncode=0, stdout=json.dumps({"head": {"sha": "b" * 40}}).encode()
            )
        assert "--include" in command and json.loads(kwargs["input"])["sha"] == head
        raw = json.dumps(
            {"merged": True, "sha": "c" * 40}
            if status == 200
            else {"message": "rejected"}
        ).encode()
        return SimpleNamespace(
            returncode=0 if status == 200 else 1,
            stdout=f"HTTP/2.0 {status} status\r\nX-Test: yes\r\n\r\n".encode() + raw,
            stderr=b"private error",
        )

    monkeypatch.setattr(publication.subprocess, "run", run)
    if status == 200:
        publication.GitHub("o/r").merge(100, head)
    else:
        with pytest.raises(publication.MergeRejected) as rejected:
            publication.GitHub("o/r").merge(100, head)
        assert rejected.value.status == status
        assert str(rejected.value) == (
            "merge_conflict"
            if status == 405
            else "pr_identity_changed"
            if status == 409
            else "merge_rejected"
        )


def test_409_followup_read_failure_keeps_the_known_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    github = publication.GitHub("o/r")

    def request(endpoint: str, method: str = "GET", payload: Any = None) -> Any:
        if method == "PUT":
            raise publication.GitHubHTTPError(409, "head changed")
        raise journal.PublicationError("github_failed")

    monkeypatch.setattr(github, "request", request)
    with pytest.raises(publication.MergeRejected) as rejected:
        github.merge(100, "a" * 40)
    assert rejected.value.status == 409 and str(rejected.value) == "merge_conflict"


@pytest.mark.parametrize("body", [b'{"merged": false}', b"not JSON"])
def test_http_200_without_merge_confirmation_is_an_uncertain_response(
    monkeypatch: pytest.MonkeyPatch, body: bytes
) -> None:
    monkeypatch.setattr(
        publication.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0, stdout=b"HTTP/2.0 200 OK\r\n\r\n" + body, stderr=b""
        ),
    )
    with pytest.raises(publication.GitHubHTTPError) as uncertain:
        publication.GitHub("o/r").merge(100, "a" * 40)
    assert uncertain.value.status == 200 and str(uncertain.value) == "github_failed"


@pytest.mark.parametrize("failure", ["server", "timeout"])
def test_uncertain_merge_remains_pending_without_blind_retry(
    logs: LogEnv, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    path = logs.ready(legacy=True)
    calls = []

    def uncertain(number: int, head: str) -> None:
        calls.append(head)
        if failure == "server":
            raise publication.GitHubHTTPError(503, "server response")
        raise subprocess.TimeoutExpired("gh api", 60)

    monkeypatch.setattr(logs.github, "merge", uncertain)
    for _ in range(2):
        value = logs.publisher(path).publish()
        assert (
            value["state"] == "pending" and value["error"] == "merge_response_uncertain"
        )
        assert not value["saved_to_main"]
    assert len(calls) == 1 and journal.read(path)["merge_attempted"] is True
    if failure == "server":
        assert value["merge_http_status"] == 503


@pytest.mark.parametrize(
    "command",
    ["status", "worker-log-status", "worker-diagnostics", "publish-worker-log"],
)
def test_read_only_completion_never_creates_or_changes_state(
    logs: LogEnv, command: str
) -> None:
    module = importlib.import_module("parent.log_publication")
    state = importlib.import_module("parent.state")
    logs.ready(legacy=True)
    before = snapshot(logs.state)
    args = SimpleNamespace(command=command, dry_run=command == "publish-worker-log")
    continuation = module.Continuation(args, state.Store(logs.state), "o/r", 1, None)
    assert continuation.complete(args, {"state": "observed"}) == {"state": "observed"}
    assert snapshot(logs.state) == before and logs.github.calls == []


@pytest.mark.parametrize(
    "command",
    [
        "note",
        "release",
        "handoff",
        "delegate",
        "workflow-report",
        "improvement-propose",
        "improvement-extract",
        "improvement-decide",
    ],
)
def test_common_continuation_visits_pending_turn_once_outside_operation_lock(
    logs: LogEnv,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    module = importlib.import_module("parent.log_publication")
    state = importlib.import_module("parent.state")
    path = logs.ready(legacy=True)
    owner = logs.sessions[0].row
    owner.update(
        status="ended"
        if command == "release"
        else "handoff_pending"
        if command == "handoff"
        else "active",
        generation=1,
        reviews=[],
    )
    journal.atomic(
        logs.state / "registry.json", {"version": 1, "parents": {"o/r#1": owner}}
    )
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: logs.publisher(target)
    )
    merge = logs.github.merge

    def unlocked_merge(number: int, head: str) -> None:
        for filename in (
            "registry.lock",
            f"operation-{importlib.import_module('parent.policy').digest('o/r#1')}.lock",
        ):
            with (logs.state / filename).open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        merge(number, head)

    monkeypatch.setattr(logs.github, "merge", unlocked_merge)
    monkeypatch.setattr(
        module, "publish_decisions", lambda *a, **kw: {"error": "github_failed"}
    )
    args = SimpleNamespace(command=command, dry_run=False, accept=False)
    continuation = module.Continuation(
        args, state.Store(logs.state), "o/r", 1, owner["session"]
    )
    if command in module.BEFORE_WORKER:
        continuation.sweep()  # Called before the command reserves its next turn.
        assert journal.read(path)["state"] == "merged"
    value = continuation.complete(args, {"parent_action_applied": True})
    assert journal.read(path)["state"] == "merged"
    assert logs.github.calls == ["create", "merge"]
    if command in {"release", "handoff"}:
        checkpoint = value["publication_exit"]
        assert checkpoint["event"] == (
            "ended" if command == "release" else "handoff_pending"
        )
        assert checkpoint["publication_actor"] == "unassigned"
        assert checkpoint["error"] == "github_failed" and checkpoint["resume_command"]
        assert str(logs.state) not in json.dumps(checkpoint)


@pytest.mark.parametrize(
    "command,accept,handoff_after_workers",
    [("release", False, False)]
    + [
        ("handoff", accept, handoff)
        for accept in (False, True)
        for handoff in (False, True)
    ],
)
def test_saved_assignment_exit_is_reconciled_even_when_the_original_command_fails(
    logs: LogEnv,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    accept: bool,
    handoff_after_workers: bool,
) -> None:
    module = importlib.import_module("parent.log_publication")
    state = importlib.import_module("parent.state")
    path = logs.ready(legacy=True)
    owner: dict[str, Any] = {
        "session": "codex:previous",
        "status": "handoff_pending" if accept else "active",
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    document = {"version": 1, "parents": {"o/r#1": owner}}
    journal.atomic(logs.state / "registry.json", document)
    identity = "codex:next" if accept else owner["session"]
    args = SimpleNamespace(command=command, accept=accept, ended=True, dry_run=False)
    store = state.Store(logs.state)
    continuation = module.Continuation(args, store, "o/r", 1, identity)
    owner.update(
        session=identity,
        generation=2 if accept else 1,
        status="active"
        if accept
        else "ended"
        if command == "release"
        else "handoff_pending",
    )
    if command == "release":
        with (
            pytest.raises(OSError, match="fixture failed after saving the exit"),
            store.locked(),
            continuation.ending_assignment(),
        ):
            store.parents["o/r#1"] = owner
            store.save()
            raise OSError("fixture failed after saving the exit")
    else:
        journal.atomic(logs.state / "registry.json", document)
    applied_status, applied_generation = owner["status"], owner["generation"]
    monkeypatch.setattr(
        service, "Publisher", lambda root, target: logs.publisher(target)
    )
    continue_workers = module.continue_workers

    def workers(*args: Any, **kwargs: Any) -> list:
        assert command != "release", "ended release started worker publication"
        value: list = continue_workers(*args, **kwargs)
        if handoff_after_workers:
            owner.update(
                session="codex:successor",
                generation=applied_generation + 1,
                status="active",
            )
            journal.atomic(logs.state / "registry.json", document)
        return value

    def decisions(*args: Any, **kwargs: Any) -> dict:
        assert command != "release", "ended release started decision publication"
        assert not handoff_after_workers, "old generation started another publication"
        return {"error": "github_failed"}

    monkeypatch.setattr(module, "continue_workers", workers)
    monkeypatch.setattr(module, "publish_decisions", decisions)
    observed = continuation.failed()
    assert observed["assignment_observed"] == applied_status
    assert "parent_action_applied" not in observed
    assert observed["publication_exit"]["generation"] == applied_generation
    assert observed["publication_exit"]["event"] == (
        "handoff_accepted"
        if accept
        else "ended"
        if command == "release"
        else "handoff_pending"
    )
    assert (
        observed["remaining_publications"] == observed["publication_exit"]["remaining"]
    )
    assert observed["publication_exit"]["error"] == (
        None
        if command == "release"
        else "log_owner_mismatch"
        if handoff_after_workers
        else "github_failed"
    )
    current = state.Store(logs.state).read_data()["parents"]["o/r#1"]
    if command == "release":
        assert current == owner
        assert journal.read(path)["state"] == "ready" and logs.github.calls == []
    elif handoff_after_workers:
        assert current == owner
    else:
        assert {field: current[field] for field in owner} == owner
        assert current["publication_continuation"]["logs"][0]["saved_to_main"] is True
    if command == "handoff":
        assert journal.read(path)["state"] == "merged" and logs.github.calls == [
            "create",
            "merge",
        ]


@pytest.mark.parametrize("handoff_at", ["worker", "decision", "capture_release"])
def test_exit_checks_generation_before_decision_publication_and_after_it_finishes(
    logs: LogEnv, monkeypatch: pytest.MonkeyPatch, handoff_at: str
) -> None:
    module = importlib.import_module("parent.log_publication")
    state = importlib.import_module("parent.state")
    deferred = handoff_at == "capture_release"
    event = "ended" if deferred else "handoff_pending"
    owner: dict[str, Any] = {
        "session": "codex:previous",
        "status": event,
        "generation": 1,
        "tasks": {},
        "reviews": [],
    }
    document = {"version": 1, "parents": {"o/r#1": owner}}
    journal.atomic(logs.state / "registry.json", document)
    args = SimpleNamespace(
        command="release" if deferred else "handoff",
        accept=False,
        ended=deferred,
        dry_run=False,
    )
    store = state.Store(logs.state)
    continuation = module.Continuation(args, store, "o/r", 1, owner["session"])
    if deferred:
        with store.locked(), continuation.ending_assignment():
            pass  # The fixture has already written the confirmed assignment.
    calls = []

    def handoff() -> None:
        owner.update(session="codex:successor", generation=2, status="active")
        journal.atomic(logs.state / "registry.json", document)

    def workers(*a: Any, **kw: Any) -> list:
        assert not deferred, "ended release started worker publication"
        if handoff_at == "worker":
            handoff()
        return []

    def decisions(*a: Any, **kw: Any) -> dict:
        assert handoff_at == "decision", "old generation started another publication"
        calls.append("decision")
        handoff()
        return {"error": None}

    monkeypatch.setattr(module, "continue_workers", workers)
    monkeypatch.setattr(module, "publish_decisions", decisions)
    if deferred:
        capture_exit = module.capture_exit

        def capture(*a: Any, **kw: Any) -> Any:
            result = capture_exit(*a, **kw)
            handoff()
            return result

        monkeypatch.setattr(module, "capture_exit", capture)
    original = {"assignment": event, "parent_action_applied": True}
    value = continuation.complete(args, original)
    assert value["parent_action_applied"] is True and value["assignment"] == event
    checkpoint = value["publication_exit"]
    assert checkpoint["generation"] == 1 and checkpoint["error"] == "log_owner_mismatch"
    assert checkpoint["publication_actor"] == 1 and checkpoint["event"] == event
    assert calls == (["decision"] if handoff_at == "decision" else [])
    assert state.Store(logs.state).read_data()["parents"]["o/r#1"] == owner


@pytest.mark.parametrize(
    "arguments",
    [
        ["--child", "10", "--source-parent", "2"],
        ["--child", "10", "--pr", "100"],
        ["--all-parents", "--pr", "100"],
        ["--all-parents", "--turn", "0"],
        ["--adopt-orphan-prs", "--retry"],
    ],
)
def test_bulk_scope_flags_are_never_silently_ignored(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str]
) -> None:
    cli = importlib.import_module("parent.cli_impl")

    def no_github(*args: Any, **kwargs: Any) -> None:
        pytest.fail("invalid scope reached GitHub/state initialization")

    monkeypatch.setattr(cli, "GitHub", no_github)
    assert (
        cli._main(["--repo", "o/r", "--parent", "1", "publish-worker-log", *arguments])
        == 2
    )


def test_ops_tests_cannot_write_default_state_outside_their_private_root(
    tmp_path: Path,
) -> None:
    state = importlib.import_module("parent.state")
    support = importlib.import_module("tests.support.agents_ops.decision_logs")
    root = state.state_directory()
    assert root.is_relative_to(tmp_path)
    log = support.journal.Journal(root, "o/r", 1)
    record = support.result()
    log.capture(record["id"], record)
    assert log.path.is_relative_to(tmp_path) and log.path.is_file()


@pytest.mark.parametrize(
    "command",
    [
        ["status"],
        ["worker-log-status", "--child", "11"],
        ["decision-log-status"],
        ["publish-decision-log", "--dry-run"],
        ["publish-worker-log", "--child", "11", "--dry-run"],
        ["publish-worker-log", "--all-parents", "--dry-run"],
        ["worker-diagnostics", "--child", "11"],
        ["improvement-expire", "--dry-run"],
    ],
)
def test_status_and_dry_run_cli_preserve_every_state_file(
    parent_env: ParentEnv,
    command: list[str],
) -> None:
    p = parent_env
    p.agreed()
    directory = Path(p.env["XDG_STATE_HOME"])
    before = snapshot(directory)
    value = p.cli(*command, ok=None)
    expected = (
        2
        if command[0] in {"worker-diagnostics", "publish-decision-log"}
        or command[:2] == ["publish-worker-log", "--child"]
        else 0
    )
    assert value.returncode == expected, value.stderr
    if command == ["improvement-expire", "--dry-run"]:
        # Expiry previews serialize with mutations, so their first invocation
        # may create only the empty repo operation lock, never business state.
        policy = importlib.import_module("parent.policy")
        improvements = importlib.import_module("parent.improvements")
        lock = (
            "tennis-lab-agents/parent-sessions/"
            f"operation-{policy.digest(improvements.lock_key('o/r'))}.lock"
        )
        before.setdefault(lock, b"")
    assert snapshot(directory) == before


@pytest.mark.parametrize(
    "command,event", [("release", "ended"), ("handoff", "handoff_pending")]
)
def test_lifecycle_cli_records_remaining_publication_without_refusing_exit(
    parent_env: ParentEnv,
    command: str,
    event: str,
    record_property: Callable[[str, Any], None],
) -> None:
    p = parent_env
    p.agreed()
    directory = state_dir(p)
    args = [command, "--note-file", p.note("終了・引継ぎと未公開記録の確認。")]
    if command == "release":
        args.append("--ended")
        support = importlib.import_module("tests.support.agents_ops.decision_logs")
        log = support.journal.Journal(directory, "o/r", 1)
        row = log.read()
        for _ in range(659):
            item = support.result()
            row["entries"].append(
                {
                    "sequence": len(row["entries"]) + 1,
                    "event": "capture",
                    "key": item["id"],
                    "record": item,
                    "private": support.private_runs(),
                }
            )
        journal.atomic(log.path, row)
    started = perf_counter()
    value = json.loads(p.cli(*args).stdout)
    if command == "release":
        elapsed = perf_counter() - started
        record_property("release_seconds", elapsed)
        assert elapsed < 60
    assert value["assignment"] == event and value["parent_action_applied"] is True
    checkpoint = value["publication_exit"]
    assert checkpoint["event"] == event and checkpoint["generation"] == 1
    assert checkpoint["publication_actor"] == "unassigned"
    assert any(
        r["kind"] == "decision_log"
        and r["unpublished_count"] > (659 if command == "release" else 0)
        for r in checkpoint["remaining"]
    )
    assert value["remaining_publications"] == checkpoint["remaining"]
    assert value["decision_resume_command"] == checkpoint["decision_resume_command"]
    assert checkpoint["resume_command"] and checkpoint["observed_at"]
    saved = (
        directory
        / "publication-exits"
        / importlib.import_module("worker_logs.schema").sha(b"o/r")
        / "1"
        / f"1-{event}.json"
    )
    assert json.loads(saved.read_text()) == checkpoint


def test_ended_release_records_reregistered_generation_under_lock(
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    p = parent_env
    p.cli("register")
    end_after_verified_merge(p)
    directory = state_dir(p)
    schema = importlib.import_module("worker_logs.schema")
    checkpoints = directory / "publication-exits" / schema.sha(b"o/r") / "1"
    previous = checkpoints / "1-ended.json"
    old_checkpoint = previous.read_bytes()

    cli = importlib.import_module("parent.cli_impl")
    snapshot = cli.Continuation._owner_snapshot

    def reregister_after_initial_read(instance: Any) -> Any:
        owner = snapshot(instance)
        assert owner["status"] == "ended" and owner["generation"] == 1
        assert json.loads(p.cli("register").stdout)["assignment"] == "active"
        return owner

    use_parent_cli_environment(p, monkeypatch)
    monkeypatch.setattr(
        cli.Continuation, "_owner_snapshot", reregister_after_initial_read
    )
    monkeypatch.setattr(
        importlib.import_module("parent.development"),
        "verify_completion",
        lambda _: [100],
    )
    spec = p.spec(fixture_acceptance(p))
    assert (
        cli.main(
            [
                "--repo",
                "o/r",
                "--parent",
                "1",
                "release",
                "--ended",
                "--spec",
                spec,
            ]
        )
        == 0
    )
    response = json.loads(capsys.readouterr().out)
    assert response["assignment"] == "ended"
    checkpoint = response["publication_exit"]
    assert checkpoint["generation"] == 2 and checkpoint["error"] is None
    assert previous.read_bytes() == old_checkpoint
    assert json.loads((checkpoints / "2-ended.json").read_bytes()) == checkpoint

    store = cli.Store(directory)
    owner = store.read_record("o/r#1")
    assert owner["status"] == "ended" and owner["generation"] == 2
    log = recovery.decision_journal("o/r", 1, state_dir=directory)
    observations = [
        entry["record"]["data"].get("observation", {})
        for entry in log.read()["entries"]
        if entry["event"] == "capture" and entry["record"]["kind"] == "result"
    ]
    assert [
        o["generation"] for o in observations if o.get("kind") == "termination"
    ] == [1, 2]


@pytest.mark.parametrize(
    "case", ["recovered", "unfinished", "fatal", "late", "missing_errors"]
)
def test_worker_receipt_uses_the_same_error_classification(
    logs: LogEnv, case: str
) -> None:
    path, proof = logs.turn()
    source = journal.read(path)["source"]
    directory = Path(source["run_directory"])
    record = proof["record"]
    record.update(
        run_dir=str(directory), exit_code=0, cli_exit_code=0, terminated_pids=[]
    )
    error = {
        "type": "error",
        "message": "authentication failed"
        if case == "fatal"
        else "Reconnecting... 2/5 (workspace routing discovery timed out)",
    }
    record["runtime"]["runtime_errors"] = [error]
    if case == "missing_errors":
        record["runtime"].pop("runtime_errors")
    final = (directory / "final.md").read_text()
    start = [
        {"type": "thread.started", "thread_id": record["runtime"]["session_id"]},
        {"type": "turn.started"},
    ]
    end = [
        {"type": "item.completed", "item": {"type": "agent_message", "text": final}},
        {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}},
    ]
    events = start + [error] + end
    if case == "unfinished":
        events = start + [error]
    if case == "late":
        events = start + end + [error]
    (directory / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    result = importlib.import_module("worker_logs.sources").receive(path, proof)
    assert result["state"] == ("ready" if case == "recovered" else "worker_failed")
