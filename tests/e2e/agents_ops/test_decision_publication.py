"""Public publication entry with real Git, fake GitHub, and no AI execution."""

from __future__ import annotations

import copy
import importlib
import json
import signal
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.agents_ops.decision_logs import (
    PublicationError,
    decision,
    history,
    result,
    schema,
)
from tests.support.agents_ops.decision_publication import (
    DecisionEnv,
    navigation,
    publication,
)
from tests.support.agents_ops.runtime_dev import use_repository
from tests.support.agents_ops.worker_logs import git
from tests.support.agents_ops.worker_logs import journal as worker_journal
from tests.support.agents_ops.worker_logs import schema as worker_schema


def parent_readmes(files: dict[str, bytes], parent: int) -> dict[str, bytes]:
    parents = frozenset(
        int(match[1])
        for name in files
        if (
            match := navigation.PARENT_DIRECTORY.fullmatch(
                "/".join(name.split("/")[:4])
            )
        )
        is not None
    ) | {parent}
    prefix = f"{navigation.ROOT}/parent-{parent}/"
    own_files = {name: raw for name, raw in files.items() if name.startswith(prefix)}
    return dict(navigation.snapshot(own_files, parents).readmes)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DecisionEnv:
    return DecisionEnv(tmp_path, monkeypatch)


@pytest.fixture
def legacy_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    def commit(
        self: Any,
        batch: dict[str, Any],
        revision: dict[str, Any],
        files: dict[str, bytes],
    ) -> str:
        head: str = self.commit_from_worktree(
            batch, revision, files, self.worktree(batch)
        )
        self.verify(batch, revision, head)
        return head

    monkeypatch.setattr(publication.Publisher, "commit_from_index", commit)


def saved_revision(args: tuple[str, ...]) -> bool:
    return args[0] == "update-ref" and args[1].startswith(
        "refs/tennis-lab/decision-logs/"
    )


@pytest.mark.parametrize("kind", ["decision", "worker"])
@pytest.mark.parametrize("stage", ["pr_create", "merge_attempted"])
@pytest.mark.parametrize("dispatch", [False, True])
def test_deadline_does_not_strand_a_publication_attempt(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    stage: str,
    dispatch: bool,
) -> None:
    deadline = importlib.import_module("parent.publication_deadline")
    if kind == "decision":
        publisher = env.decision_publisher(env.capture())
        module = publication
    else:
        publisher = env.publisher(env.ready())
        module = worker_journal
    if stage == "merge_attempted":
        env.github.pause_reads = True
        assert publisher.publish()["state"] == "pending"
        env.github.pause_reads = False
    real_save = module.atomic
    armed = False

    def interrupt_after_intent(path: Path, document: dict[str, Any]) -> None:
        nonlocal armed
        real_save(path, document)
        row = document["batches"][-1] if kind == "decision" else document
        if dispatch and not armed and path == publisher.path and row["stage"] == stage:
            armed = True
            signal.raise_signal(signal.SIGALRM)

    with monkeypatch.context() as patch:
        patch.setattr(module, "atomic", interrupt_after_intent)
        with (
            pytest.raises(deadline.PublicationBudgetExpired),
            deadline.publication_budget(25 if dispatch else 8),
        ):
            publisher.publish()
    document = json.loads(publisher.path.read_bytes())
    row = document["batches"][-1] if kind == "decision" else document
    flag = "pr_create_attempted" if stage == "pr_create" else "merge_attempted"
    assert armed is dispatch
    assert bool(row.get(flag)) is dispatch
    assert env.github.calls.count("create" if stage == "pr_create" else "merge") == int(
        dispatch
    )
    assert publisher.publish()["saved_to_main"]
    assert env.github.calls == ["create", "merge"]


def recovery_owner(
    status: str = "active", *, session: str = "codex:recovery"
) -> dict[str, Any]:
    return {
        "session": session,
        "status": status,
        "generation": 3,
        "tasks": {},
        "reviews": [],
    }


def private_files(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }


def unassigned_cli(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    *,
    target_status: str | None = None,
    issue_state: str = "open",
) -> list[str]:
    cli = importlib.import_module("parent.cli_impl")
    parents = {"o/r#1900": recovery_owner()}
    if target_status:
        parents["o/r#2"] = recovery_owner(target_status, session="codex:previous")
    worker_journal.atomic(
        env.state / "registry.json", {"version": 1, "parents": parents}
    )
    if issue_state == "closed":
        # Cover the split registry used by active parents, as well as legacy v1.
        store = cli.Store(env.state)
        with store.locked():
            store.migrate()
    # The issue exists with this state, but registry-only admission must not
    # query it or try to register/reopen the target before publishing its log.
    issue = {"number": 2, "state": issue_state}

    def forbidden_issue(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Publication consulted issue lifecycle: {issue}")

    monkeypatch.setattr(
        cli,
        "GitHub",
        lambda *a, **kw: SimpleNamespace(repo="o/r", issue=forbidden_issue),
    )
    monkeypatch.setattr(cli, "session_identity", lambda _: "codex:recovery")
    monkeypatch.setattr(publication, "GitHub", lambda _: env.github)
    use_repository(monkeypatch, env.root)
    return [
        "--repo",
        "o/r",
        "--parent",
        "1900",
        "--state-dir",
        str(env.state),
        "publish-decision-log",
        "--unassigned-parent",
        "2",
    ]


@pytest.mark.parametrize(
    "issue_state,target_status",
    [("open", None), ("closed", "ended"), ("open", "released")],
)
def test_unassigned_parent_cli_publishes_open_and_closed_without_assignment(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    issue_state: str,
    target_status: str | None,
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    reconciliation = importlib.import_module("worker_logs.reconciliation")
    log = env.capture(parent=2)
    args = unassigned_cli(
        env, monkeypatch, target_status=target_status, issue_state=issue_state
    )
    before, refs = private_files(env.state), git(env.root, "show-ref")
    assert cli.main(args + ["--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["preview_records"] == 6 and preview["prepared_records"] == 0
    assert ".agents/logs/parents/parent-2/README.md" in preview["preview_readmes"]
    assert private_files(env.state) == before and git(env.root, "show-ref") == refs
    assert env.github.calls == []
    inventory = reconciliation.remaining_publications("O/R", 2, state_dir=env.state)
    assert len(inventory) == 1 and inventory[0]["unpublished_count"] == 6
    status_args = args[: args.index("publish-decision-log")] + ["decision-log-status"]
    status_args[status_args.index("--parent") + 1] = "2"
    assert cli.main(status_args) == 0
    status = json.loads(capsys.readouterr().out)
    assert (
        "--parent RECOVERY_PARENT publish-decision-log --unassigned-parent 2"
        in status["decision_resume_command"]
    )
    assert len(status["records"]) == 6 and private_files(env.state) == before

    assert cli.main(args) == 0
    saved = json.loads(capsys.readouterr().out)
    assert (
        saved["saved_to_main"]
        and saved["parent"] == 2
        and saved["recovery_parent"] == 1900
    )
    actor = saved["publication_actor"]
    assert actor["parent"] == 1900
    files = env.upstream_files()
    records = navigation.records(files)
    assert len(records) == 7 and {r["scope"]["parent"] for r in records} == {2}
    request = next(r for r in records if r["id"] == actor["request_id"])
    assert request["kind"] == "action" and request["data"]["operation"] == "publish"
    assert (
        request["data"]["state"] == "requested"
    )  # No invented acceptance/merge result.
    assert "公開の担当: 親 #1900" in unescape(
        files[navigation.event_path(request).rsplit("/", 1)[0] + "/README.md"].decode()
    )
    assert all(b"codex:recovery" not in raw for raw in files.values())
    assert all(s["publication_actor"] == actor for s in log.status())
    assert next(
        e
        for e in log.read()["entries"]
        if e["event"] == "capture" and e["record"]["id"] == actor["request_id"]
    )["private"]["sessions"] == ["codex:recovery"]
    registry_paths = {
        n for n in before if n == "registry.json" or n.startswith("parents/")
    }
    assert all((env.state / n).read_bytes() == before[n] for n in registry_paths)
    assert reconciliation.remaining_publications("O/R", 2, state_dir=env.state) == []
    complete = private_files(env.state)
    assert cli.main(args + ["--retry"]) == 0
    assert json.loads(capsys.readouterr().out)["saved_to_main"]
    assert private_files(env.state) == complete and env.github.calls == [
        "create",
        "merge",
    ]


@pytest.mark.parametrize(
    "fault",
    [
        "missing_actor",
        "other_actor",
        "ended_actor",
        "released_actor",
        "handoff_actor",
        "active_target",
        "handoff_target",
        "malformed_target",
        "same_parent",
        "negative_target",
        "missing_identity",
    ],
)
def test_unassigned_parent_cli_refuses_ownership_before_any_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str,
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    from tests.support.agents_ops.decision_logs import journal

    log = journal.Journal(tmp_path, "o/r", 2)
    item = result()
    item["scope"]["parent"] = 2
    log.capture("original", item)
    parents = {"o/r#1900": recovery_owner()}
    if fault == "missing_actor":
        parents.clear()
    elif fault == "other_actor":
        parents["o/r#1900"]["session"] = "codex:other"
    elif fault.endswith("_actor"):
        parents["o/r#1900"]["status"] = (
            "handoff_pending"
            if fault == "handoff_actor"
            else fault.removesuffix("_actor")
        )
    elif fault in {"active_target", "handoff_target"}:
        parents["o/r#2"] = recovery_owner(
            "active" if fault == "active_target" else "handoff_pending",
            session="codex:previous",
        )
    elif fault == "malformed_target":
        parents["o/r#2"] = {"status": "unknown"}
    worker_journal.atomic(
        tmp_path / "registry.json", {"version": 1, "parents": parents}
    )
    monkeypatch.setattr(cli, "GitHub", lambda *a, **kw: SimpleNamespace(repo="o/r"))

    def identity(_: Any) -> str:
        if fault == "missing_identity":
            raise ValueError("session identity required")
        return "codex:recovery"

    monkeypatch.setattr(cli, "session_identity", identity)

    def forbidden(*a: Any, **kw: Any) -> None:
        raise AssertionError("Refused request entered Git publication")

    monkeypatch.setattr(publication, "Publisher", forbidden)
    target = (
        "1900"
        if fault == "same_parent"
        else "-2"
        if fault == "negative_target"
        else "2"
    )
    args = [
        "--repo",
        "o/r",
        "--parent",
        "1900",
        "--state-dir",
        str(tmp_path),
        "publish-decision-log",
        "--unassigned-parent",
        target,
    ]
    before = private_files(tmp_path)
    for flags in ([], ["--dry-run"]):
        assert cli.main(args + flags) == 2
        assert capsys.readouterr().err
        assert private_files(tmp_path) == before


@pytest.mark.parametrize(
    "boundary,change",
    [
        ("repository", "target"),
        ("plan", "target"),
        ("staged", "target"),
        ("verified", "target"),
        ("push", "target"),
        ("pushed", "target"),
        ("create", "target"),
        ("created", "target"),
        ("merge", "target"),
        ("merge", "actor"),
        ("merge", "generation"),
        ("merge", "target_generation"),
        ("merge", "corrupt"),
    ],
)
def test_unassigned_publication_rechecks_before_external_writes(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    boundary: str,
    change: str,
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    log = env.capture(parent=2, prepare=True)
    args = unassigned_cli(
        env,
        monkeypatch,
        target_status="released" if change == "target_generation" else None,
    )
    registry = env.state / "registry.json"
    original_registry = registry.read_bytes()
    boundary_files: dict[str, bytes] = {}

    def reassign() -> None:
        nonlocal boundary_files
        row = json.loads(registry.read_bytes())
        if change == "corrupt":
            registry.write_text("invalid JSON")
        else:
            if change == "target":
                row["parents"]["o/r#2"] = recovery_owner(session="codex:successor")
            elif change == "target_generation":
                row["parents"]["o/r#2"]["generation"] += 1
            elif change == "actor":
                row["parents"]["o/r#1900"]["status"] = "ended"
            else:
                row["parents"]["o/r#1900"]["generation"] += 1
            worker_journal.atomic(registry, row)
        boundary_files = private_files(env.state)

    target, name = {
        "repository": (env.github, "repository"),
        "plan": (publication.Publisher, "plan"),
        "staged": (publication.GitTransport, "git"),
        "verified": (publication.Publisher, "verify"),
        "push": (publication.Publisher, "remote"),
        "pushed": (publication.Publisher, "git"),
        "create": (env.github, "find"),
        "created": (env.github, "create"),
        "merge": (publication.policy, "pr_changes"),
    }[boundary]
    original = getattr(target, name)
    fired = False

    def racing(*a: Any, **kw: Any) -> Any:
        nonlocal fired
        value = original(*a, **kw)
        if not fired and (
            boundary not in {"staged", "pushed"}
            or a[1] == ("update-index" if boundary == "staged" else "push")
        ):
            fired = True
            reassign()
        return value

    monkeypatch.setattr(target, name, racing)
    assert cli.main(args) == 2
    refused = json.loads(capsys.readouterr().out)
    assert refused["error"] == "log_owner_mismatch" and not refused["saved_to_main"]
    assert fired and private_files(env.state) == boundary_files
    assert "merge" not in env.github.calls
    assert all(s["publication_status"] != "blocked" for s in log.status())
    assert len(navigation.records(env.upstream_files())) == 0
    if boundary in {"plan", "staged", "verified"}:
        document = json.loads(log.path.with_name("publication.json").read_bytes())
        batch = document["batches"][0]
        assert batch["stage"] != "committed" and batch["revisions"][-1]["head"] is None
        publisher = env.decision_publisher(log)
        assert publisher.local_revision(publisher.revision_ref(batch, 1)) is None
        assert not publisher.worktree(batch).exists()
    # Return only this isolated fixture's assignment to retry the saved batch.
    registry.write_bytes(original_registry)
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["saved_to_main"]
    assert env.github.calls.count("create") == env.github.calls.count("merge") == 1


@pytest.mark.parametrize("admission_race", [False, True])
def test_unassigned_publication_reuses_existing_batch_and_records_recovery_actor(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    admission_race: bool,
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    continuation = importlib.import_module("parent.log_publication")
    log = env.capture(parent=2)
    worker = env.decision_publisher(log)
    first: dict[str, Any] = {}
    old_batch: dict[str, Any] = {}

    def prepare_old_batch() -> None:
        nonlocal first, old_batch
        env.github.pause_reads = True
        first = worker.publish()
        old_batch = json.loads(worker.path.read_bytes())["batches"][0]
        env.github.pause_reads = False

    if admission_race:
        check = continuation.require_batch_captures

        def late_batch(*a: Any) -> None:
            check(*a)
            prepare_old_batch()

        monkeypatch.setattr(continuation, "require_batch_captures", late_batch)
    else:
        prepare_old_batch()
    args = unassigned_cli(env, monkeypatch)
    assert cli.main(args + ["--retry"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["saved_to_main"]
    batches = json.loads(worker.path.read_bytes())["batches"]
    assert len(batches) == 2 and all(b["state"] == "merged" for b in batches)
    assert batches[0]["key"] == old_batch["key"]
    assert batches[0]["payloads"] == old_batch["payloads"]
    assert batches[0]["pr_number"] == old_batch["pr_number"]
    assert batches[0]["revisions"] == old_batch["revisions"]
    assert env.github.calls == ["create", "merge", "create", "merge"]
    assert first["pr"] != value["pr"]  # A separate bounded attribution batch.
    assert len(navigation.records(env.upstream_files())) == 7


class Crash(BaseException):
    """Process death skips the publisher's ordinary error handler."""


@pytest.mark.parametrize("point", ["request_published", "merge_recorded"])
@pytest.mark.parametrize("legacy_batch", [False, True])
def test_unassigned_publication_resumes_frozen_actor_after_partial_confirmation(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    point: str,
    legacy_batch: bool,
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    log = env.capture(parent=2)
    args = unassigned_cli(env, monkeypatch)
    record_publication = type(log).publication_many
    note = publication.Publisher.note

    def interrupted_record(self: Any, facts: Any, **kw: Any) -> Any:
        actor = kw.get("publication_actor")
        if point == "request_published" and kw["status"] == "published" and actor:
            # Recreate the durable prefix an earlier per-record writer left.
            key = actor["request_id"]
            record_publication(self, {key: facts[key]}, **kw)
            raise Crash()
        return record_publication(self, facts, **kw)

    def interrupted_note(self: Any, batch: Any, state: str, **kw: Any) -> Any:
        if point == "merge_recorded" and state == "published":
            raise Crash()
        return note(self, batch, state, **kw)

    monkeypatch.setattr(type(log), "publication_many", interrupted_record)
    monkeypatch.setattr(publication.Publisher, "note", interrupted_note)
    with pytest.raises(Crash):
        cli.main(args)
    capsys.readouterr()
    path = log.path.with_name("publication.json")
    document = json.loads(path.read_bytes())
    assert len(document["batches"]) == 1 and document["batches"][0]["state"] == "merged"
    captures = [e for e in log.read()["entries"] if e["event"] == "capture"]
    request = next(
        e for e in captures if e["key"].startswith("unassigned-publication:")
    )
    actor = {"parent": 1900, "request_id": request["record"]["id"]}
    states = {s["id"]: s["publication_status"] for s in log.status()}
    assert any(v != "published" for v in states.values())
    if point == "request_published":
        assert states[actor["request_id"]] == "published"
    if legacy_batch:
        document["batches"][0].pop("publication_actor", None)
        worker_journal.atomic(path, document)
    saved_files = env.upstream_files()
    monkeypatch.setattr(type(log), "publication_many", record_publication)
    monkeypatch.setattr(publication.Publisher, "note", note)
    assert cli.main(args + ["--retry"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["saved_to_main"]
    assert env.github.calls == ["create", "merge"]
    assert len(json.loads(path.read_bytes())["batches"]) == 1
    assert [e for e in log.read()["entries"] if e["event"] == "capture"] == captures
    assert {
        json.dumps(s["publication_actor"], sort_keys=True) for s in log.status()
    } == {json.dumps(actor, sort_keys=True)}
    assert env.upstream_files() == saved_files
    completed = private_files(env.state)
    assert cli.main(args + ["--retry"]) == 0
    assert json.loads(capsys.readouterr().out)["saved_to_main"]
    assert private_files(env.state) == completed and env.github.calls == [
        "create",
        "merge",
    ]


def test_unassigned_publication_rechecks_confirmation_after_merge(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    env.capture(parent=2)
    args = unassigned_cli(env, monkeypatch)
    registry = env.state / "registry.json"
    original_registry = registry.read_bytes()
    merge = env.github.merge
    boundary: dict[str, bytes] = {}

    def racing(number: int, head: str) -> None:
        nonlocal boundary
        merge(number, head)
        data = json.loads(registry.read_bytes())
        data["parents"]["o/r#2"] = recovery_owner(session="codex:successor")
        worker_journal.atomic(registry, data)
        boundary = private_files(env.state)

    monkeypatch.setattr(env.github, "merge", racing)
    assert cli.main(args) == 2
    value = json.loads(capsys.readouterr().out)
    assert value["error"] == "log_owner_mismatch" and not value["saved_to_main"]
    assert private_files(env.state) == boundary
    # The refused publisher stops before fetching the newly merged commit.
    # Inspect upstream independently instead of relying on its local Git cache.
    git(env.root, "fetch", "origin")
    assert len(navigation.records(env.upstream_files())) == 7
    registry.write_bytes(original_registry)
    monkeypatch.setattr(env.github, "merge", merge)
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["saved_to_main"]
    assert env.github.calls == ["create", "merge"]


def test_unassigned_successor_records_its_request_for_unmerged_batch(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    log = env.capture(parent=2)
    args = unassigned_cli(env, monkeypatch)
    env.github.pause_reads = True
    assert cli.main(args) == 2
    capsys.readouterr()
    env.github.pause_reads = False
    registry = env.state / "registry.json"
    data = json.loads(registry.read_bytes())
    data["parents"]["o/r#1900"]["status"] = "ended"
    data["parents"]["o/r#1901"] = recovery_owner(session="codex:successor")
    worker_journal.atomic(registry, data)
    monkeypatch.setattr(cli, "session_identity", lambda _: "codex:successor")
    args[args.index("--parent") + 1] = "1901"
    assert cli.main(args + ["--retry"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["saved_to_main"] and value["publication_actor"]["parent"] == 1901
    requests = [
        e
        for e in log.read()["entries"]
        if e["event"] == "capture" and "publication_actor" in e["private"]
    ]
    assert {e["private"]["publication_actor"]["parent"] for e in requests} == {
        1900,
        1901,
    }
    assert len(requests) == 2 and env.github.calls == [
        "create",
        "merge",
        "create",
        "merge",
    ]
    assert "親 #1901" in unescape(
        "\n".join(
            raw.decode()
            for n, raw in env.upstream_files().items()
            if n.endswith("README.md")
        )
    )


@pytest.mark.parametrize("dispatch", ["create", "merge"])
def test_publication_rechecks_owner_after_saving_dispatch_intent(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    dispatch: str,
) -> None:
    log = env.capture()
    publisher = env.decision_publisher(log)
    authorized = True
    frozen: dict[str, bytes] = {}
    save = publisher.save

    def racing() -> None:
        nonlocal authorized, frozen
        save()
        active = publisher.document["batches"][-1]
        if active["stage"] == (
            "pr_create" if dispatch == "create" else "merge_attempted"
        ):
            authorized = False
            frozen = private_files(env.state)

    monkeypatch.setattr(publisher, "save", racing)
    value = publisher.publish(owner_check=lambda: authorized)
    assert value["error"] == "log_owner_mismatch" and not value["saved_to_main"]
    assert frozen and private_files(env.state) == frozen
    assert env.github.calls == ([] if dispatch == "create" else ["create"])


@pytest.mark.parametrize("dispatch", ["create", "merge"])
def test_failed_dispatch_does_not_save_bookkeeping_after_owner_change(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    dispatch: str,
) -> None:
    publisher = env.decision_publisher(env.capture())
    authorized = True
    frozen: dict[str, bytes] = {}

    def fail(*a: Any, **kw: Any) -> None:
        nonlocal authorized, frozen
        authorized = False
        frozen = private_files(env.state)
        raise PublicationError("github_failed")

    monkeypatch.setattr(env.github, dispatch, fail)
    value = publisher.publish(owner_check=lambda: authorized)
    assert value["error"] == "log_owner_mismatch" and not value["saved_to_main"]
    assert frozen and private_files(env.state) == frozen
    assert env.github.calls == ([] if dispatch == "create" else ["create"])


@pytest.mark.parametrize("damage", ["planned_bytes", "outside_plan", "ignored_plan"])
@pytest.mark.usefixtures("legacy_checkout")
def test_interrupted_publication_rejects_worktree_changes_outside_frozen_plan(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    log = env.capture()
    publisher = env.decision_publisher(log)
    authorized = True
    run_git = publisher.git
    if damage == "ignored_plan":
        (env.root / ".git/info/exclude").write_text(".agents/logs/\n")

    def racing(*args: str, **kw: Any) -> bytes:
        nonlocal authorized
        if damage == "ignored_plan" and args[0] == "add":
            raise Crash()
        value: bytes = run_git(*args, **kw)
        if args[0] == "add":
            authorized = False
        return value

    monkeypatch.setattr(publisher, "git", racing)
    if damage == "ignored_plan":
        with pytest.raises(Crash):
            publisher.publish(owner_check=lambda: authorized)
    else:
        assert (
            publisher.publish(owner_check=lambda: authorized)["error"]
            == "log_owner_mismatch"
        )
    batch = json.loads(publisher.path.read_bytes())["batches"][0]
    tree = publisher.worktree(batch)
    target = tree / (
        ".agents/logs/parents/parent-1/README.md"
        if damage in {"planned_bytes", "ignored_plan"}
        else "code.py"
    )
    target.write_text("unrecognized worktree edit\n")
    if damage != "ignored_plan":
        git(tree, "add", "--force", "--", str(target))
    authorized = True
    value = env.decision_publisher(log).publish(owner_check=lambda: authorized)
    assert value["error"] == "worktree_dirty" and not value["saved_to_main"]
    assert git(tree, "rev-parse", "HEAD") == batch["revisions"][-1]["base"]
    assert (
        target.read_text() == "unrecognized worktree edit\n" and env.github.calls == []
    )


@pytest.mark.parametrize("unassigned", [False, True], ids=["own", "unassigned"])
@pytest.mark.parametrize("point", ["staged", "committed"])
@pytest.mark.usefixtures("legacy_checkout")
def test_publication_resume_retains_ignored_outside_plan_files(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unassigned: bool,
    point: str,
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    env.advance({".gitignore": b"*.json\n"})
    args = unassigned_cli(env, monkeypatch)
    if not unassigned:
        args = args[:-2]
    log = env.capture([decision()], parent=2 if unassigned else 1900)
    registry = env.state / "registry.json"
    original_registry = registry.read_bytes()
    run_git = publication.Publisher.git

    def interrupted(self: Any, *a: str, **kw: Any) -> bytes:
        value: bytes = run_git(self, *a, **kw)
        if a[0] == ("add" if point == "staged" else "commit"):
            if not unassigned:
                raise Crash()
            data = json.loads(registry.read_bytes())
            data["parents"]["o/r#2"] = recovery_owner(session="codex:successor")
            worker_journal.atomic(registry, data)
        return value

    monkeypatch.setattr(publication.Publisher, "git", interrupted)
    if unassigned:
        assert cli.main(args) == 2
        assert json.loads(capsys.readouterr().out)["error"] == "log_owner_mismatch"
    else:
        with pytest.raises(Crash):
            cli.main(args)
    monkeypatch.setattr(publication.Publisher, "git", run_git)
    publisher = env.decision_publisher(log)
    batch = json.loads(publisher.path.read_bytes())["batches"][0]
    tree = publisher.worktree(batch)
    original_head = git(tree, "rev-parse", "HEAD")
    target = tree / "scratch/recovery-notes.json"
    target.parent.mkdir()
    target.write_bytes(b'{"recovery": "keep these notes"}\n')
    assert git(tree, "check-ignore", "scratch/recovery-notes.json")
    assert "recovery-notes" not in git(
        tree, "status", "--porcelain", "--untracked-files=all"
    )
    registry.write_bytes(original_registry)
    for retry in ([], ["--retry"]):
        assert cli.main(args + retry) == 2
        value = json.loads(capsys.readouterr().out)
        assert value["error"] == "worktree_dirty" and not value["saved_to_main"]
        assert git(tree, "rev-parse", "HEAD") == original_head
        assert target.read_bytes() == b'{"recovery": "keep these notes"}\n'
        assert registry.read_bytes() == original_registry
        assert env.github.calls == []
    assert not navigation.records(env.upstream_files())
    entries = log.read()["entries"]
    captures = [e for e in entries if e["event"] == "capture"]
    target.unlink()  # Explicit fixture repair releases the retained worktree.
    assert cli.main(args + ["--retry"]) == 0
    assert json.loads(capsys.readouterr().out)["saved_to_main"]
    assert not tree.exists() and env.github.calls == ["create", "merge"]
    assert [e for e in log.read()["entries"] if e["event"] == "capture"] == captures
    assert len(json.loads(publisher.path.read_bytes())["batches"]) == 1


@pytest.mark.parametrize("unassigned", [False, True], ids=["own", "unassigned"])
@pytest.mark.usefixtures("legacy_checkout")
def test_publication_cleanup_retains_ignored_outside_plan_files(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    unassigned: bool,
) -> None:
    cli = importlib.import_module("parent.cli_impl")
    env.advance({".gitignore": b"*.json\n"})
    args = unassigned_cli(env, monkeypatch)
    if not unassigned:
        args = args[:-2]
    log = env.capture([decision()], parent=2 if unassigned else 1900)
    publisher = env.decision_publisher(log)
    merge = env.github.merge
    retained: list[Path] = []

    def add_notes(*a: Any, **kw: Any) -> None:
        merge(*a, **kw)
        batch = json.loads(publisher.path.read_bytes())["batches"][0]
        tree = publisher.worktree(batch)
        target = tree / "recovery-notes.json"
        target.write_bytes(b'{"recovery": "keep after confirmation"}\n')
        assert git(tree, "check-ignore", "recovery-notes.json")
        assert not git(tree, "status", "--porcelain", "--untracked-files=all")
        retained.append(target)

    monkeypatch.setattr(env.github, "merge", add_notes)
    for _ in range(2):
        assert cli.main(args) == 0
        value = json.loads(capsys.readouterr().out)
        assert value["saved_to_main"] and value["retained_worktrees"] == 1
        assert retained[0].read_bytes() == b'{"recovery": "keep after confirmation"}\n'
        assert env.github.calls == ["create", "merge"]
    assert all(s["publication_status"] == "published" for s in log.status())
    entries = log.read()["entries"]
    retained[0].unlink()  # Explicit fixture repair makes cleanup safe.
    assert cli.main(args) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["saved_to_main"] and value["retained_worktrees"] == 0
    assert not retained[0].parent.exists()
    assert log.read()["entries"] == entries
    assert env.github.calls == ["create", "merge"]


@pytest.mark.parametrize(
    "damage", ["missing", "empty", "unrelated", "unprepared", "different_envelope"]
)
def test_pending_batch_requires_its_captured_prepared_payloads(
    env: DecisionEnv, damage: str
) -> None:
    reconciliation = importlib.import_module("worker_logs.reconciliation")
    lifecycle = importlib.import_module("worker_logs.lifecycle")
    log = env.capture()
    env.github.pause_reads = True
    assert env.decision_publisher(log).publish()["state"] == "pending"
    env.github.pause_reads = False
    document = log.read()
    if damage == "missing":
        log.path.unlink()
    elif damage == "different_envelope":
        prepared = next(e for e in document["entries"] if e["event"] == "prepare")
        prepared["payload"]["record"]["data"]["reason"] += " Different projection."
        prepared["snapshot_sha256"] = importlib.import_module(
            "decision_logs.journal"
        ).preparation_sha(prepared)
        worker_journal.atomic(log.path, document)
        log.read()  # A valid journal with the same identity and different content.
    else:
        document["entries"] = (
            [e for e in document["entries"] if e["event"] == "capture"]
            if damage == "unprepared"
            else []
        )
        worker_journal.atomic(log.path, document)
        if damage == "unrelated":
            log.capture("unrelated", result())
    before = {str(p): p.read_bytes() for p in env.state.rglob("*") if p.is_file()}
    with pytest.raises(PublicationError, match="input_capture_failed"):
        reconciliation.remaining_publications("o/r", 1, state_dir=env.state)
    assert before == {
        str(p): p.read_bytes() for p in env.state.rglob("*") if p.is_file()
    }
    checkpoint = lifecycle.record_exit(
        "o/r", 1, 1, "ended", state_dir=env.state, root=env.root
    )
    assert checkpoint["remaining_complete"] is False
    assert checkpoint["error"] and checkpoint["resume_command"]
    with pytest.raises(PublicationError, match="input_capture_failed"):
        lifecycle.publish_decisions("o/r", 1, state_dir=env.state, root=env.root)
    assert env.github.calls == ["create"]


def test_batch_publication_replay_and_no_self_generated_publication_loop(
    env: DecisionEnv,
) -> None:
    rows = history()
    log = env.capture(rows)
    publisher = env.decision_publisher(log)
    first = publisher.publish()
    assert first["state"] == "merged" and first["saved_to_main"], first
    assert env.github.calls == ["create", "merge"]
    assert first["retained_worktrees"] == 0
    assert not list((env.root / ".claude/worktrees").glob("decision-log-*"))
    saved = env.upstream_files()
    assert len(navigation.records(saved)) == 6
    assert all(saved[n] == raw for n, raw in parent_readmes(saved, 1).items())
    assert all(r["publication_status"] == "published" for r in log.status())
    entries = copy.deepcopy(log.read()["entries"])
    env.capture(rows)  # Delivery replay reuses every original record ID.
    again = publisher.publish()
    assert again["saved_to_main"] and again["pr"] == first["pr"], again
    assert log.read()["entries"] == entries
    assert env.github.calls == ["create", "merge"] and env.upstream_files() == saved
    assert "[skip ci]" not in git(env.upstream, "log", "-3", "--format=%s")
    assert publisher.path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("status", [405, 409, 403, 404, 422])
def test_http_merge_rejection_is_durable_and_405_rechecks_before_retry(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    merge_rejected = importlib.import_module("worker_logs.publication").MergeRejected
    log = env.capture()
    worker = env.decision_publisher(log)
    merge = env.github.merge

    def refuse(number: int, head: str) -> None:
        raise merge_rejected(
            status, "merge_conflict" if status in {405, 409} else "merge_rejected"
        )

    monkeypatch.setattr(env.github, "merge", refuse)
    result_value = worker.publish()
    batch = json.loads(worker.path.read_text())["batches"][0]
    assert result_value["state"] == "blocked" and not result_value["saved_to_main"]
    assert batch["merge_http_status"] == status and batch["merge_attempted"] is False
    assert batch["stage"] == "merge_rejected"
    monkeypatch.setattr(env.github, "merge", merge)
    retried = worker.publish()
    assert retried["saved_to_main"] is (status == 405)
    assert env.github.calls.count("create") == 1


def test_null_mergeability_proceeds_but_explicit_conflict_stays_blocked(
    env: DecisionEnv,
) -> None:
    first = env.capture(parent=1)
    env.github.mergeable = None
    assert env.decision_publisher(first).publish()["saved_to_main"]
    second = env.capture(parent=2)
    env.github.mergeable = False
    refused = env.decision_publisher(second).publish()
    assert refused["state"] == "blocked" and refused["error"] == "merge_conflict"
    assert env.github.calls.count("merge") == 1


@pytest.mark.parametrize("handoff_after_first_batch", [False, True])
def test_exit_decision_publication_finishes_old_batch_and_fixed_capture_boundary(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    handoff_after_first_batch: bool,
) -> None:
    lifecycle = importlib.import_module("worker_logs.lifecycle")
    reconciliation = importlib.import_module("worker_logs.reconciliation")
    first, second, concurrent = result(), result(), result()
    log = env.capture([first])
    env.github.pause_reads = True
    assert env.decision_publisher(log).publish()["state"] == "pending"
    env.github.pause_reads = False
    env.capture([second])
    merge = env.github.merge
    current_owner = True

    def arriving_record(number: int, head: str) -> None:
        nonlocal current_owner
        merge(number, head)
        if len([c for c in env.github.calls if c == "merge"]) == 1:
            env.capture([concurrent])
            current_owner = not handoff_after_first_batch

    monkeypatch.setattr(env.github, "merge", arriving_record)
    publisher = publication.Publisher
    monkeypatch.setattr(
        publication,
        "Publisher",
        lambda root, journal, record_ids: publisher(
            root, journal, env.github, record_ids=record_ids
        ),
    )
    saved = lifecycle.publish_decisions(
        "o/r", 1, state_dir=env.state, root=env.root, owner_check=lambda: current_owner
    )
    assert (
        saved["state"] == "merged"
        and not saved["saved_to_main"]
        and env.github.calls
        == ["create", "merge"] * (1 if handoff_after_first_batch else 2)
    ), saved
    assert saved["error"] == (
        "log_owner_mismatch" if handoff_after_first_batch else None
    )
    states = {s["id"]: s["publication_status"] for s in log.status()}
    assert states[first["id"]] == "published"
    assert (states[second["id"]] == "published") is (not handoff_after_first_batch)
    assert states[concurrent["id"]] != "published"
    remaining = reconciliation.remaining_publications("o/r", 1, state_dir=env.state)
    assert len(remaining) == 1 and remaining[0]["kind"] == "decision_log"
    assert remaining[0]["unpublished_count"] == (2 if handoff_after_first_batch else 1)
    assert remaining[0]["batch_key"] is None


@pytest.mark.parametrize("recoverable", [True, False])
def test_exit_replays_frozen_capture_delivery_and_reports_unrecoverable_capture(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch, recoverable: bool
) -> None:
    capture = importlib.import_module("decision_logs.capture")
    lifecycle = importlib.import_module("worker_logs.lifecycle")
    reconciliation = importlib.import_module("worker_logs.reconciliation")
    log = reconciliation.decision_journal("o/r", 1, state_dir=env.state)
    op = capture.Operation.begin(env.state, "o/r", 1, "parent.note", "record")
    if recoverable:
        # Drop only the destination journal. The original outbox still freezes
        # IDs and bytes; replay must deliver those records without a new action.
        assert log.path.is_relative_to(env.state) and env.state.is_relative_to(
            env.root.parent
        )
        log.path.unlink()
    else:
        op.mark_failed(lost_source="parent.note.response")
    before = {e["record"]["id"] for e in op.row["entries"]}
    inventory = reconciliation.remaining_publications("o/r", 1, state_dir=env.state)
    assert inventory[0]["unpublished_count"] is None
    publisher = publication.Publisher
    monkeypatch.setattr(
        publication,
        "Publisher",
        lambda root, journal, record_ids: publisher(
            root, journal, env.github, record_ids=record_ids
        ),
    )
    value = lifecycle.publish_decisions("o/r", 1, state_dir=env.state, root=env.root)
    assert value["saved_to_main"] is recoverable
    assert value["error"] == (None if recoverable else "input_capture_failed")
    assert {r["id"] for r in log.status()} == before
    assert env.github.calls == ["create", "merge"]
    remaining = reconciliation.remaining_publications("o/r", 1, state_dir=env.state)
    assert bool(remaining) is (not recoverable)
    if remaining:
        assert (
            remaining[0]["stage"] == "capture_incomplete"
            and remaining[0]["unpublished_count"] is None
        )


@pytest.mark.parametrize(
    "point",
    [
        "before_commit",
        "after_commit",
        "after_push",
        "create_response_lost",
        "merge_response_lost",
        "after_merge_recorded",
    ],
)
def test_publication_reconciles_boundary_response_loss(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    log = env.capture()
    publisher = env.decision_publisher(log)
    if point in {"before_commit", "after_commit", "after_push"}:
        real = publisher.git
        fired = False

        def interrupted(*args: str, **kwargs: Any) -> bytes:
            nonlocal fired
            if not fired and point == "before_commit" and args[0] == "for-each-ref":
                fired = True
                raise Crash()
            raw: bytes = real(*args, **kwargs)
            if not fired and (
                point == "after_commit"
                and saved_revision(args)
                or point == "after_push"
                and args[0] == "push"
            ):
                fired = True
                raise Crash()
            return raw

        monkeypatch.setattr(publisher, "git", interrupted)
        with pytest.raises(Crash):
            publisher.publish()
        monkeypatch.setattr(publisher, "git", real)
    elif point == "after_merge_recorded":
        real_note = publisher.note

        def interrupted_note(batch: Any, state: str, **kwargs: Any) -> None:
            if state == "published":
                raise Crash()
            real_note(batch, state, **kwargs)

        monkeypatch.setattr(publisher, "note", interrupted_note)
        with pytest.raises(Crash):
            publisher.publish()
    else:
        env.github.failure = point
        first = publisher.publish()
        assert not first["saved_to_main"]
    recovered = env.decision_publisher(log).publish(retry=True)
    assert recovered["saved_to_main"] and recovered["state"] == "merged", recovered
    assert env.github.calls == ["create", "merge"]
    assert len(navigation.records(env.upstream_files())) == 6


def test_main_advance_preserves_other_parents_and_reuses_open_pr(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left, right = env.capture(parent=1), env.capture(parent=2)
    env.github.pause_reads = True
    a, b = env.decision_publisher(left), env.decision_publisher(right)
    assert a.publish()["stage"] == b.publish()["stage"] == "pr_create"
    env.github.pause_reads = False
    for pr in env.github.rows.values():
        pr["mergeable"] = True
    assert a.publish()["saved_to_main"]
    first = env.upstream_files()
    snapshot = b.snapshot

    def scoped_snapshot(ref: str, *, paths: tuple[str, ...]) -> dict[str, bytes]:
        assert navigation.ROOT not in paths
        assert f"{navigation.ROOT}/parent-1" not in paths
        return dict(snapshot(ref, paths=paths))

    monkeypatch.setattr(b, "snapshot", scoped_snapshot)
    b_result = b.publish()
    assert b_result["saved_to_main"], b_result
    saved = env.upstream_files()
    assert len(navigation.records(saved)) == 12
    assert all(saved[n] == raw for n, raw in parent_readmes(saved, 2).items())
    assert all(saved[n] == raw for n, raw in first.items() if "/parent-1/" in n)
    index = saved[".agents/logs/parents/README.md"].decode()
    assert "](parent-1)" in index and "](parent-2)" in index
    assert env.github.calls.count("create") == 2
    document = json.loads(b.path.read_text())
    assert len(document["batches"][0]["revisions"]) == 2


def test_unrelated_main_advances_keep_open_revision_and_full_generation_bytes(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = env.capture(parent=1)
    assert env.decision_publisher(first).publish()["saved_to_main"]
    second = env.capture(parent=2)
    env.github.pause_reads = True
    publisher = env.decision_publisher(second)
    assert publisher.publish()["state"] == "pending"
    env.github.pause_reads = False
    frozen = json.loads(publisher.path.read_bytes())["batches"][0]["revisions"]
    env.advance({"code.py": b"value = 2\n"})
    main = publisher.main
    reads = 0

    def advance_at_check() -> str:
        nonlocal reads
        reads += 1
        if reads in {2, 3}:
            env.advance({"code.py": f"value = {reads + 1}\n".encode()})
        return str(main())

    monkeypatch.setattr(publisher, "main", advance_at_check)
    response = publisher.publish()
    assert response["saved_to_main"] and response["head"] == frozen[0]["head"]
    batch = json.loads(publisher.path.read_bytes())["batches"][0]
    assert batch["revisions"] == frozen and env.github.calls == ["create", "merge"] * 2
    assert git(env.upstream, "show", "main:code.py") == "value = 4"
    saved = env.upstream_files()
    assert len(navigation.records(saved)) == 12
    assert {name: raw for name, raw in saved.items() if name.endswith("README.md")} == (
        {**parent_readmes(saved, 1), **parent_readmes(saved, 2)}
    )


def test_parent_index_keeps_legacy_navigation_and_confirmed_history(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = env.decision_publisher(env.capture(parent=1))
    commit = legacy.commit

    def commit_legacy(batch: dict[str, Any], revision: dict[str, Any]) -> None:
        revision.pop("navigation", None)
        commit(batch, revision)

    with monkeypatch.context() as old_generation:
        old_generation.setattr(legacy, "commit", commit_legacy)
        published = legacy.publish()
    assert published["saved_to_main"]
    prior = env.upstream_files()
    root_index = f"{navigation.ROOT}/README.md"
    assert not prior[root_index].startswith(navigation.PARENT_INDEX_MARKER)

    current = env.decision_publisher(env.capture(parent=2)).publish()
    assert current["saved_to_main"]
    saved = env.upstream_files()
    assert saved[root_index].startswith(navigation.PARENT_INDEX_MARKER)
    assert b"](parent-1)" in saved[root_index]
    assert all(
        saved[path] == raw for path, raw in prior.items() if "/parent-1/" in path
    )
    replay = env.decision_publisher(legacy.journal).publish()
    assert replay["saved_to_main"] and replay["head"] == published["head"]
    assert env.github.calls == ["create", "merge"] * 2


def test_snapshot_matches_individual_blobs_with_binary_and_duplicate_contents(
    env: DecisionEnv,
) -> None:
    publisher = env.decision_publisher(env.capture([]))
    blob = bytes(range(256)) * 400
    root = navigation.ROOT
    revision = env.advance(
        {f"{root}/large": blob, f"{root}/copy": blob, f"{root}/empty": b""}
    )
    names = publisher.git("ls-tree", "-r", "--name-only", "-z", revision, "--", root)
    expected = {
        name: publisher.git("cat-file", "blob", f"{revision}:{name}")
        for name in names.decode().strip("\0").split("\0")
    }
    assert publisher.snapshot(revision) == expected
    assert expected[f"{root}/large"] == blob and expected[f"{root}/empty"] == b""


def advance_other_parent(env: DecisionEnv, note: bytes) -> str:
    log = env.capture([result()], parent=2)
    events = {
        navigation.event_path(p["record"]): schema.json_bytes(p)
        for p in log.preview_publication()["payloads"]
    }
    return str(env.advance({"upstream-note.txt": note, **events}))


@pytest.mark.parametrize("recovered", [True, False])
def test_pr_head_lag_during_reconciliation_and_after_revision_push(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch, recovered: bool
) -> None:
    worker_publication = importlib.import_module("worker_logs.publication")
    log = env.capture()
    publisher = env.decision_publisher(log)
    env.github.pause_reads = True
    assert publisher.publish()["state"] == "pending"
    env.github.pause_reads = False
    original = json.loads(publisher.path.read_text())["batches"][0]
    old_head = original["revisions"][-1]["head"]
    main = advance_other_parent(env, b"Independent main advance\n")
    delays: list[float] = []
    snapshots: list[bytes] = []
    get = env.github.get
    saw_new_head = False

    def observe(number: int) -> dict[str, Any]:
        nonlocal saw_new_head
        pr: dict[str, Any] = get(number)
        snapshots.append(publisher.path.read_bytes())
        if len(snapshots) == 2 or not recovered and len(snapshots) > 1:
            pr["head"]["sha"] = ""
        elif pr["head"]["sha"] != old_head and not saw_new_head:
            saw_new_head = True
            pr["head"]["sha"] = old_head
        return pr

    monkeypatch.setattr(worker_publication, "sleep", delays.append, raising=False)
    monkeypatch.setattr(env.github, "get", observe)
    value = publisher.publish()
    saved = json.loads(publisher.path.read_text())["batches"][0]
    for key in ("branch", "pr_number", "payloads"):
        assert saved[key] == original[key]
    if recovered:
        assert value["saved_to_main"] and env.github.calls == ["create", "merge"]
        assert saw_new_head and len(delays) == 2
        assert saved["revisions"][0] == original["revisions"][0]
        assert len(saved["revisions"]) == 2 and saved["revisions"][1]["base"] == main
    else:
        assert value["error"] == "pr_identity_changed" and not value["saved_to_main"]
        assert len(snapshots) == 5 and len(delays) == 3
        assert all(raw == snapshots[0] for raw in snapshots)
        assert (
            saved["revisions"] == original["revisions"] and not saved["merge_attempted"]
        )
        assert env.github.calls == ["create"] and env.github.main() == main
        assert git(env.upstream, "rev-parse", original["branch"]) == old_head


@pytest.mark.parametrize(
    "point",
    [
        "before_commit",
        "after_commit",
        "before_push",
        "after_push",
        "after_commit_main_advanced_again",
    ],
)
def test_open_pr_recovers_interrupted_regeneration_without_losing_revisions(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    log = env.capture()
    publisher = env.decision_publisher(log)
    env.github.pause_reads = True
    first = publisher.publish()
    assert first["stage"] == "pr_create", first
    env.github.pause_reads = False
    original = json.loads(publisher.path.read_text())["batches"][0]
    records = copy.deepcopy(log.public_payloads())
    base = advance_other_parent(env, b"Independent main advance\n")
    real_git = publisher.git
    fired = False

    def interrupted(*args: str, **kwargs: Any) -> bytes:
        nonlocal fired
        if not fired and (
            point == "before_commit"
            and args[0] == "for-each-ref"
            or point == "before_push"
            and args[0] == "push"
        ):
            fired = True
            raise Crash()
        raw: bytes = real_git(*args, **kwargs)
        if not fired and (
            point.startswith("after_commit")
            and saved_revision(args)
            or point == "after_push"
            and args[0] == "push"
        ):
            fired = True
            raise Crash()
        return raw

    monkeypatch.setattr(publisher, "git", interrupted)
    with pytest.raises(Crash):
        publisher.publish()
    monkeypatch.setattr(publisher, "git", real_git)
    pending = json.loads(publisher.path.read_text())["batches"][0]
    assert len(pending["revisions"]) == 2
    assert pending["revisions"][0] == original["revisions"][0]
    assert pending["revisions"][1]["base"] == base
    committed = (
        None
        if point == "before_commit"
        else git(env.root, "rev-parse", publisher.revision_ref(pending, 2))
    )
    assert pending["revisions"][1]["head"] == (
        committed if point in {"before_push", "after_push"} else None
    )
    assert env.github.get(original["pr_number"])["head"]["sha"] == (
        committed if point == "after_push" else first["head"]
    )
    if point == "after_commit_main_advanced_again":
        advance_other_parent(env, b"Another independent main advance\n")
    env.github.rows[original["pr_number"]]["mergeable"] = True
    recovered = env.decision_publisher(log).publish(retry=True)
    assert recovered["saved_to_main"] and recovered["state"] == "merged", json.dumps(
        recovered
    )
    assert recovered["pr"] == first["pr"]
    assert env.github.calls == ["create", "merge"]
    final = json.loads(publisher.path.read_text())["batches"][0]
    assert final["revisions"][0] == original["revisions"][0]
    assert len(final["revisions"]) == 2
    assert final["revisions"][1]["base"] == base
    if committed is not None:
        assert final["revisions"][1]["head"] == committed
    assert log.public_payloads() == records
    saved = env.upstream_files()
    assert len(navigation.records(saved)) == (
        8 if point == "after_commit_main_advanced_again" else 7
    )
    assert all(saved[n] == raw for n, raw in parent_readmes(saved, 1).items())
    assert git(env.upstream, "show", "main:upstream-note.txt") == (
        "Another independent main advance"
        if point == "after_commit_main_advanced_again"
        else "Independent main advance"
    )
    assert env.decision_publisher(log).publish()["saved_to_main"]
    assert env.github.calls == ["create", "merge"]


def test_same_parent_parallel_replay_creates_one_batch(env: DecisionEnv) -> None:
    log = env.capture()
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(
            pool.map(lambda _: env.decision_publisher(log).publish(), range(2))
        )
    assert all(r["saved_to_main"] for r in outcomes), outcomes
    assert env.github.calls == ["create", "merge"]


def test_new_captures_wait_for_active_batch_then_publish_together(
    env: DecisionEnv,
) -> None:
    initial = history()
    log = env.capture(initial)
    env.github.pause_reads = True
    first = env.decision_publisher(log).publish()
    env.github.pause_reads = False
    later = [result(), result()]
    env.capture(later)
    for pr in env.github.rows.values():
        pr["mergeable"] = True
    partial = env.decision_publisher(log).publish()
    assert partial["pr"] == first["pr"] and partial["unpublished"] == 2
    assert not partial["saved_to_main"] and env.github.calls.count("create") == 1
    env.github.mergeable = True
    final = env.decision_publisher(log).publish()
    assert final["saved_to_main"] and env.github.calls.count("create") == 2, final
    assert len(navigation.records(env.upstream_files())) == 8


def test_existing_worker_files_are_immutable_and_legacy_turns_have_navigation(
    env: DecisionEnv,
) -> None:
    worker_path = env.ready()
    assert env.publisher(worker_path).publish()["saved_to_main"]
    original = env.upstream_files()
    log = env.capture()
    value = env.decision_publisher(log).publish()
    assert value["saved_to_main"], value
    saved = env.upstream_files()
    assert all(saved[n] == raw for n, raw in original.items())
    legacy = [
        raw.decode()
        for name, raw in saved.items()
        if name.endswith("/0001-initial/README.md")
        and "対応イベントなし" in raw.decode()
    ]
    assert legacy and all("instruction.md" in r and "final.md" in r for r in legacy)
    navigation.validate_links(saved, parent_readmes(saved, 1))


def test_typed_termination_after_prior_publication_recovers_without_rewriting_history(
    env: DecisionEnv,
) -> None:
    from tests.support.agents_ops.traceability import (
        observation_record,
        termination_observation,
        worker_observation,
    )

    first = env.capture([observation_record(worker_observation("ended", "absent"))])
    assert env.decision_publisher(first).publish()["saved_to_main"]
    original = env.upstream_files()
    closing = observation_record(termination_observation(), issue=None, delegation=None)
    log = env.capture([closing])
    env.github.failure = "merge_response_lost"
    result = env.decision_publisher(log).publish()
    assert not result["saved_to_main"]
    recovered = env.decision_publisher(log).publish(retry=True)
    assert recovered["saved_to_main"], recovered
    saved = env.upstream_files()
    assert all(
        saved[name] == value for name, value in original.items() if "/event-" in name
    )
    parent = saved[".agents/logs/parents/parent-1/README.md"].decode()
    assert "担当終了" in parent and "最終報告なし" in parent
    assert env.decision_publisher(log).publish()["saved_to_main"]
    assert env.github.calls == ["create", "merge", "create", "merge"]


@pytest.mark.parametrize("prepared", [False, True])
def test_dry_run_is_read_only_and_does_not_prepare_or_publish(
    env: DecisionEnv, prepared: bool
) -> None:
    log = env.capture(prepare=prepared)
    publisher = env.decision_publisher(log)
    original = log.path.read_bytes()
    refs = git(env.root, "show-ref")
    preview = publisher.publish(dry_run=True)
    assert preview["dry_run"] and preview["prepared_records"] == (6 if prepared else 0)
    assert preview["preview_records"] == 6 and preview["preview_blocked"] == []
    assert preview["generated_readmes"] == 6
    assert (
        "Reuse the code check"
        in preview["preview_readmes"][".agents/logs/parents/parent-1/README.md"]
    )
    assert all(
        len(raw.encode()) < navigation.PAGE_BYTES
        for raw in preview["preview_readmes"].values()
    )
    assert not publisher.path.exists() and log.path.read_bytes() == original
    assert git(env.root, "show-ref") == refs and env.github.calls == []


@pytest.mark.parametrize(
    "fault",
    ["code", "old_event", "readme", "symlink", "remote_head", "pr_files", "marker"],
)
def test_publication_gate_rejects_tampering_before_merge(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    log = env.capture()
    env.github.pause_reads = True
    publisher = env.decision_publisher(log)
    pending = publisher.publish()
    env.github.pause_reads = False
    assert pending["state"] == "pending", pending
    document = json.loads(publisher.path.read_text())
    batch = document["batches"][0]
    revision = batch["revisions"][-1]
    if fault in {"code", "old_event", "readme", "symlink"}:
        tree = publisher.worktree(batch)
        git(env.root, "worktree", "add", "--detach", str(tree), revision["head"])
        if fault == "code":
            (tree / "code.py").write_text("injected = True\n")
        elif fault == "old_event":
            target = tree / navigation.event_path(batch["payloads"][0]["record"])
            payload = json.loads(target.read_text())
            payload["record"]["data"]["reason"] = "Changed fixed projection"
            target.write_bytes(schema.json_bytes(payload))
        elif fault == "readme":
            with (tree / ".agents/logs/parents/README.md").open("ab") as stream:
                stream.write(b"arbitrary prose\n")
        else:
            target = tree / ".agents/logs/parents/README.md"
            target.unlink()
            target.symlink_to("code.py")
        git(tree, "add", "--all")
        git(tree, "commit", "--amend", "--no-edit", "-q")
        revision["head"] = git(tree, "rev-parse", "HEAD")
        publisher.document = document
        publisher.save()
        git(tree, "push", "--force", "origin", f"HEAD:refs/heads/{batch['branch']}")
    elif fault == "remote_head":
        git(env.root, "push", "--force", "origin", f"main:refs/heads/{batch['branch']}")
    elif fault == "pr_files":
        real = env.github.files
        monkeypatch.setattr(
            env.github,
            "files",
            lambda n: [*real(n), {"filename": "code.py", "status": "modified"}],
        )
    else:
        env.github.rows[batch["pr_number"]]["body"] = "wrong marker"
    for pr in env.github.rows.values():
        pr["mergeable"] = True
    refused = env.decision_publisher(log).publish(retry=True)
    assert not refused["saved_to_main"] and refused["error"], refused
    assert "merge" not in env.github.calls and not env.upstream_files()


def test_blocked_projection_does_not_hide_safe_records_or_start_an_ai(
    env: DecisionEnv,
) -> None:
    good = result()
    bad = result()
    bad["data"]["summary"] = "ghp_" + "x" * 30
    dependent = decision([bad])
    log = env.capture([good, bad, dependent])
    original = log.path.read_bytes()
    preview = env.decision_publisher(log).publish(dry_run=True)
    assert preview["preview_records"] == 1 and preview["blocked"] == 2
    assert {r["id"] for r in preview["preview_blocked"]} == {bad["id"], dependent["id"]}
    assert "ghp_" not in json.dumps(preview)
    assert log.path.read_bytes() == original and env.github.calls == []
    value = env.decision_publisher(log).publish()
    assert (
        value["state"] == "merged"
        and value["blocked"] == 2
        and not value["saved_to_main"]
    ), value
    assert len(navigation.records(env.upstream_files())) == 1
    assert env.github.calls == ["create", "merge"]


def test_existing_published_event_cannot_be_changed_in_a_later_batch(
    env: DecisionEnv,
) -> None:
    old = result()
    log = env.capture([old])
    assert env.decision_publisher(log).publish()["saved_to_main"]
    original = env.upstream_files()[navigation.event_path(old)]
    env.capture([result()])
    env.github.pause_reads = True
    publisher = env.decision_publisher(log)
    assert publisher.publish()["stage"] == "pr_create"
    env.github.pause_reads = False
    document = json.loads(publisher.path.read_text())
    batch = document["batches"][-1]
    tree = publisher.worktree(batch)
    git(
        env.root,
        "worktree",
        "add",
        "--detach",
        str(tree),
        batch["revisions"][-1]["head"],
    )
    target = tree / navigation.event_path(old)
    payload = json.loads(target.read_text())
    payload["record"]["data"]["summary"] = "Rewritten earlier observation"
    target.write_bytes(schema.json_bytes(payload))
    # Even an attacker who regenerates the READMEs cannot rewrite old events.
    snapshot = publisher.snapshot(batch["revisions"][-1]["head"])
    snapshot[navigation.event_path(old)] = target.read_bytes()
    for name, raw in parent_readmes(snapshot, 1).items():
        (tree / name).write_bytes(raw)
    git(tree, "add", "--all")
    git(tree, "commit", "--amend", "--no-edit", "-q")
    batch["revisions"][-1]["head"] = git(tree, "rev-parse", "HEAD")
    publisher.document = document
    publisher.save()
    git(tree, "push", "--force", "origin", f"HEAD:refs/heads/{batch['branch']}")
    for pr in env.github.rows.values():
        if pr["state"] == "open":
            pr["mergeable"] = True
    value = env.decision_publisher(log).publish(retry=True)
    assert value["state"] == "blocked" and value["error"] == "record_already_exists", (
        value
    )
    assert env.upstream_files()[navigation.event_path(old)] == original
    assert env.github.calls.count("merge") == 1


@pytest.mark.parametrize("authorized", [True, False])
def test_parent_cli_checks_owner_and_never_captures_its_own_publication(
    env: DecisionEnv,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    authorized: bool,
) -> None:
    cli: Any = importlib.import_module("parent.cli_impl")
    log = env.capture()
    use_repository(monkeypatch, env.root)
    monkeypatch.setattr(cli, "session_identity", lambda _: "codex:current-owner")
    worker_journal.atomic(
        env.state / "registry.json",
        {
            "version": 1,
            "parents": {
                "o/r#1": recovery_owner(
                    session="codex:current-owner"
                    if authorized
                    else "codex:another-owner"
                ),
            },
        },
    )
    monkeypatch.setattr(publication, "GitHub", lambda _: env.github)

    def forbidden_capture(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Publication entered the capture adapter")

    monkeypatch.setattr(cli.decision_capture, "begin", forbidden_capture)
    args = [
        "--repo",
        "o/r",
        "--parent",
        "1",
        "--state-dir",
        str(env.state),
        "publish-decision-log",
    ]
    code = cli.main(args)
    captured = capsys.readouterr()
    if authorized:
        assert code == 0 and json.loads(captured.out)["saved_to_main"]
        assert cli.main(args) == 0
        assert env.github.calls == ["create", "merge"]
    else:
        assert code == 2 and "assigned parent" in captured.err
        assert env.github.calls == []
    assert len([e for e in log.read()["entries"] if e["event"] == "capture"]) == 6


def test_last_boundary_main_advance_has_explicit_readme_only_recovery(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = worker_journal.read(env.ready(parent=2, child=20))
    worker_files = {n: raw.encode() for n, raw in worker["files"].items()}
    directory = worker_schema.path(worker_schema.validate(worker_files))
    addition = {directory + "/" + n: raw for n, raw in worker_files.items()}
    real_merge = env.github.merge
    fired = False

    def racing(number: int, head: str) -> None:
        nonlocal fired
        if not fired:
            fired = True
            env.advance(addition)
        real_merge(number, head)

    monkeypatch.setattr(env.github, "merge", racing)
    log = env.capture()
    publisher = env.decision_publisher(log)
    first = publisher.publish()
    assert first["stage"] == "readme_refresh_required" and not first["saved_to_main"], (
        first
    )
    assert len(env.github.rows) == 1 and env.github.rows[100]["merged"]
    assert publisher.publish()["stage"] == "readme_refresh_required"
    before_repair = env.upstream_files()
    recovered = env.decision_publisher(log).publish(retry=True)
    assert recovered["saved_to_main"] and len(env.github.rows) == 2, recovered
    saved = env.upstream_files()
    expected_readmes = set(parent_readmes(saved, 2))
    assert env.github.rows[101]["changed_files"] == len(expected_readmes)
    assert {
        name
        for name in before_repair.keys() | saved.keys()
        if before_repair.get(name) != saved.get(name)
    } == expected_readmes
    assert all(saved[n] == raw for n, raw in addition.items())
    assert all(saved[n] == raw for n, raw in parent_readmes(saved, 1).items())
    assert len(navigation.records(saved)) == 6
    assert env.decision_publisher(log).publish()["saved_to_main"]
    assert env.github.calls.count("create") == 2


@pytest.mark.parametrize("entry", ["another_parent", "explicit", "maintenance"])
def test_worker_only_parent_gets_full_navigation(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    worker = env.ready(parent=2, child=20)
    assert env.publisher(worker).publish()["saved_to_main"]
    before = env.upstream_files()
    log = env.capture([], parent=2)
    assert not log.status() and not env.decision_publisher(log).path.exists()

    if entry == "another_parent":
        assert env.decision_publisher(env.capture()).publish()["saved_to_main"]
    elif entry == "explicit":
        assert env.decision_publisher(log).publish(retry=True)["saved_to_main"]
    else:
        maintenance = importlib.import_module("parent.publication_maintenance")
        state = importlib.import_module("parent.state")
        worker_journal.atomic(
            env.state / "registry.json",
            {
                "version": 1,
                "parents": {"o/r#2": recovery_owner()},
            },
        )
        monkeypatch.setattr(publication, "GitHub", lambda _: env.github)
        report = maintenance.maintain("o/r", state.Store(env.state), env.root, None)[
            "maintenance"
        ]
        assert report["status"] == "completed" and report["checked"] == 1

    saved = env.upstream_files()
    assert all(saved[n] == raw for n, raw in before.items())
    readmes = parent_readmes(saved, 2)
    assert len(readmes) == 6
    assert all(saved[n] == raw for n, raw in readmes.items())
    assert not log.status()
    assert env.github.calls == ["create", "merge"] * 2


@pytest.mark.parametrize(
    "fault", ["invalid_json", "unknown_version", "unknown_field", "symlink"]
)
def test_private_publication_state_is_never_reset_on_corruption(
    env: DecisionEnv, fault: str
) -> None:
    log = env.capture()
    publisher = env.decision_publisher(log)
    original = log.path.read_bytes()
    if fault == "symlink":
        publisher.path.symlink_to(log.path)
    else:
        document = {"version": 1, "repo": "o/r", "parent": 1, "batches": []}
        if fault == "unknown_version":
            document["version"] = 999
        elif fault == "unknown_field":
            document["extra"] = True
        publisher.path.write_text(
            "not JSON" if fault == "invalid_json" else json.dumps(document)
        )
    corrupted = publisher.path.read_bytes()
    with pytest.raises(ValueError):
        publisher.publish(retry=True)
    assert (
        publisher.path.read_bytes() == corrupted and log.path.read_bytes() == original
    )
    assert env.github.calls == [] and not env.upstream_files()


@pytest.mark.parametrize("point", ["read", "lock", "persist"])
def test_storage_failure_reports_only_a_fixed_error_and_preserves_capture(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    log = env.capture()
    original = [e for e in log.read()["entries"] if e["event"] == "capture"]
    publisher = env.decision_publisher(log)
    if point == "read":
        real_read = Path.read_bytes

        def unreadable(path: Path) -> bytes:
            if path == publisher.path:
                raise PermissionError("private publication storage detail")
            return real_read(path)

        monkeypatch.setattr(Path, "read_bytes", unreadable)
    elif point == "lock":
        real_lock = publication.storage.locked

        def failed_lock(path: Path) -> Any:
            if path == publisher.path:
                raise PermissionError("private publication lock detail")
            return real_lock(path)

        monkeypatch.setattr(publication.storage, "locked", failed_lock)
    else:

        def failed_persistence(*args: Any, **kwargs: Any) -> None:
            raise PermissionError("private publication persistence detail")

        monkeypatch.setattr(publication, "atomic", failed_persistence)
    with pytest.raises(PublicationError, match="^journal_unavailable$"):
        publisher.publish()
    assert [e for e in log.read()["entries"] if e["event"] == "capture"] == original
    assert not publisher.path.exists() and env.github.calls == []


def test_reused_publisher_failure_cannot_overwrite_another_publishers_history(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = env.capture()
    stale = env.decision_publisher(log)
    env.github.pause_reads = True
    assert stale.publish()["stage"] == "pr_create"
    env.github.pause_reads = False
    for pr in env.github.rows.values():
        pr["mergeable"] = True
    assert env.decision_publisher(log).publish()["saved_to_main"]
    completed = stale.path.read_bytes()

    def unavailable_payloads() -> Any:
        raise PublicationError("credential")

    monkeypatch.setattr(log, "public_payloads", unavailable_payloads)
    failed = stale.publish(retry=True)
    assert failed["error"] == "credential" and not failed["saved_to_main"]
    assert stale.path.read_bytes() == completed
    assert all(r["publication_status"] == "published" for r in log.status())
    assert env.github.calls == ["create", "merge"]


def test_late_worker_files_refresh_navigation_without_new_capture_records(
    env: DecisionEnv,
) -> None:
    worker = worker_journal.read(env.ready())
    raw = {n: value.encode() for n, value in worker["files"].items()}
    directory = worker_schema.path(worker_schema.validate(raw))
    log = env.capture()
    assert env.decision_publisher(log).publish()["saved_to_main"]
    journal_before = log.path.read_bytes()
    env.advance({directory + "/" + n: value for n, value in raw.items()})
    stale = env.decision_publisher(log).publish()
    assert stale["stage"] == "readme_refresh_required" and not stale["saved_to_main"]
    refreshed = env.decision_publisher(log).publish(retry=True)
    assert refreshed["saved_to_main"], refreshed
    saved = env.upstream_files()
    assert directory + "/README.md" in saved
    assert all(saved[n] == value for n, value in parent_readmes(saved, 1).items())
    assert (
        len(navigation.records(saved)) == 6 and log.path.read_bytes() == journal_before
    )
    assert env.decision_publisher(log).publish()["saved_to_main"]
    assert env.github.calls == ["create", "merge", "create", "merge"]


def test_renderer_upgrade_uses_the_same_readme_only_publication_exception(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = env.capture()
    render = navigation.render_parent

    def previous_renderer(
        files: dict[str, bytes], rows: list[dict[str, Any]], parents: frozenset[int]
    ) -> dict[str, bytes]:
        generated: dict[str, bytes] = render(files, rows, parents)
        generated[".agents/logs/parents/README.md"] += "\n旧版の派生表示。\n".encode()
        return generated

    with monkeypatch.context() as patch:
        patch.setattr(navigation, "render_parent", previous_renderer)
        patch.setattr(publication.policy, "render_parent", previous_renderer)
        assert env.decision_publisher(log).publish()["saved_to_main"]
    frozen = log.path.read_bytes()
    old_events = {
        name: raw for name, raw in env.upstream_files().items() if "/event-" in name
    }
    stale = env.decision_publisher(log).publish()
    assert stale["stage"] == "readme_refresh_required"
    repaired = env.decision_publisher(log).publish(retry=True)
    assert repaired["saved_to_main"], repaired
    saved = env.upstream_files()
    assert all(saved[name] == raw for name, raw in old_events.items())
    assert all(saved[name] == raw for name, raw in parent_readmes(saved, 1).items())
    assert log.path.read_bytes() == frozen
    repair = env.github.rows[max(env.github.rows)]
    assert all(
        name.endswith("/README.md")
        for name in (r["filename"] for r in env.github.files(repair["number"]))
    )


def test_renderer_upgrade_does_not_excuse_an_unconfirmed_publication(
    env: DecisionEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = env.capture()
    publisher = env.decision_publisher(log)
    original_note = publisher.note
    render = navigation.render_parent

    def previous_renderer(
        files: dict[str, bytes], rows: list[dict[str, Any]], parents: frozenset[int]
    ) -> dict[str, bytes]:
        generated: dict[str, bytes] = render(files, rows, parents)
        generated[".agents/logs/parents/README.md"] += b"\nEarlier derived layout.\n"
        return generated

    def interrupted_note(batch: Any, status: str, **kwargs: Any) -> None:
        if status == "published":
            raise Crash()
        original_note(batch, status, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(navigation, "render_parent", previous_renderer)
        patch.setattr(publication.policy, "render_parent", previous_renderer)
        patch.setattr(publisher, "note", interrupted_note)
        with pytest.raises(Crash):
            publisher.publish()
    assert not any(r["publication_status"] == "published" for r in log.status())
    refused = env.decision_publisher(log).publish(retry=True)
    assert (
        not refused["saved_to_main"] and refused["error"] == "prepared_content_changed"
    )
    assert env.github.calls == ["create", "merge"]
