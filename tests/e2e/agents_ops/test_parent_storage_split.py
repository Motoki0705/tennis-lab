"""Ownership-preserving migration and independent parent transactions."""

from __future__ import annotations

import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env

INTERRUPT_PUBLICATION = """
import json, os, runpy
from parent.registry_native import NativeRegistry
from parent.state import digest

original = NativeRegistry.request
after = None

def request(self, op, **fields):
    global after
    if op == 'prepare':
        after = fields['updates']['o/r#1']
    if op == 'publish':
        directory = self.path.parent
        journal = list(directory.glob('.worktree-expiry-transaction.json.*.tmp'))
        if journal:
            (prepared,) = journal
            prepared.replace(directory / 'worktree-expiry-transaction.json')
        row = directory / 'parents' / (digest('o/r#1') + '.json')
        (prepared,) = [p for p in row.parent.glob(f'.{row.name}.*.tmp')
                       if json.loads(p.read_bytes()) == after]
        prepared.replace(row)
        if os.environ.get('INTERRUPT_AFTER_INDEX') == '1':
            (index,) = directory.glob('.registry.json.*.tmp')
            index.replace(self.path)
        self.process.kill()
        self.process.wait()
        os._exit(81)
    return original(self, op, **fields)

NativeRegistry.request = request
runpy.run_module('parent', run_name='__main__')
"""


def record(session: str) -> dict:
    return {
        "session": session,
        "status": "active",
        "generation": 1,
        "tasks": {"10": {"evidence": "kept"}},
        "reviews": [{"request": {"schema_version": 1}}],
    }


def test_migration_preserves_records_and_only_changes_selected_file(
    parent_env: ParentEnv,
) -> None:
    module = importlib.import_module("parent.state")
    directory = parent_env.root / "split"
    original = {
        "version": 1,
        "parents": {"o/r#1": record("claude:one"), "o/r#2": record("claude:two")},
    }
    module.Store.write_json(directory / "registry.json", original)
    with module.Store(directory).locked() as store:
        store.migrate()
        assert store.parents == original["parents"]
    assert json.loads((directory / "registry-v1.backup.json").read_text()) == original
    index = (directory / "registry.json").read_bytes()
    peer = directory / "parents" / (module.digest("o/r#2") + ".json")
    peer_stamp = peer.stat().st_mtime_ns
    with module.Store(directory).locked() as store:
        store.parents["o/r#1"]["tasks"]["10"]["evidence"] = "updated"
        store.save()
    assert (directory / "registry.json").read_bytes() == index
    assert peer.stat().st_mtime_ns == peer_stamp
    with module.Store(directory).locked() as store:
        assert store.parents["o/r#1"]["tasks"]["10"]["evidence"] == "updated"
        store.migrate()  # Idempotent; no loss of newer evidence.


@pytest.mark.parametrize("replaced", ["registry", "parents"])
def test_directory_replacement_refuses_save_under_an_old_lock(
    parent_env: ParentEnv, replaced: str
) -> None:
    module = importlib.import_module("parent.state")
    directory = parent_env.root / "state"
    store = module.Store(directory)
    with store.locked():
        store.parents["o/r#1"] = record("claude:original")
        store.save()
        store.migrate()
    original = directory if replaced == "registry" else directory / "parents"
    previous = parent_env.root / "previous"
    replacement = parent_env.root / "replacement"
    row_name = module.digest("o/r#1") + ".json"
    row_relative = (
        Path("parents") / row_name if replaced == "registry" else Path(row_name)
    )
    shutil.copytree(original, replacement)
    data = (original / row_relative).read_bytes()

    with store.locked():
        original.rename(previous)
        replacement.rename(original)
        store.parents["o/r#1"]["tasks"]["10"]["evidence"] = "must not be saved"
        with pytest.raises(
            (OSError, ValueError), match="directory.*changed|directory_changed"
        ):
            store.save()

    assert (original / row_relative).read_bytes() == data
    assert (previous / row_relative).read_bytes() == data


@pytest.mark.parametrize("fault", ["symlink", "replace", "interrupted"])
def test_v2_index_failure_preserves_split_registry_for_retry(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    module = importlib.import_module("parent.state")
    directory = parent_env.root / "split"
    store = module.Store(directory)
    with store.locked():
        store.parents["o/r#1"] = record("claude:previous")
        store.save()
        store.migrate()
    index = directory / "registry.json"
    row = directory / "parents" / (module.digest("o/r#1") + ".json")
    before = (index.read_bytes(), row.read_bytes())
    state = store.read_data()
    link = directory / "registry.json.tmp"
    target = parent_env.root / "private-target"
    target.write_text("preserve target")
    native = importlib.import_module("parent.registry_native").NativeRegistry
    request = native.request

    def fail_index(client: object, op: str, **fields: object) -> object:
        if op == "publish":
            if fault == "interrupted":
                raise KeyboardInterrupt
            next(directory.glob(".registry.json.*.tmp")).unlink()
        return request(client, op, **fields)

    with monkeypatch.context() as patch:
        if fault == "symlink":
            link.symlink_to(target)
        else:
            patch.setattr(native, "request", fail_index)
        expected = KeyboardInterrupt if fault == "interrupted" else OSError
        with pytest.raises(expected), store.locked():
            store.parents["o/r#1"]["status"] = "released"
            store.parents["o/r#2"] = record("claude:new")
            store.save()

    assert target.read_text() == "preserve target"
    assert (index.read_bytes(), row.read_bytes()) == before
    assert set(row.parent.iterdir()) == {row}
    assert module.Store(directory).read_data() == state
    link.unlink(missing_ok=True)
    with module.Store(directory).locked() as retry:
        retry.parents["o/r#1"]["status"] = "released"
        retry.save()
    assert (
        module.Store(directory).read_data()["parents"]["o/r#1"]["status"] == "released"
    )


@pytest.mark.parametrize(
    ("operation", "after_index", "expected", "generation"),
    [
        ("release", False, "released", 1),
        ("register", False, "active", 2),
        ("handoff", False, "handoff_pending", 1),
        ("accept", False, "active", 2),
        ("release", True, "released", 1),
    ],
    ids=["release", "register", "handoff", "accept", "committed-index"],
)
def test_interrupted_split_owner_save_preserves_peer_and_can_be_retried(
    parent_env: ParentEnv,
    operation: str,
    after_index: bool,
    expected: str,
    generation: int,
) -> None:
    p = parent_env
    state = importlib.import_module("parent.state")
    directory = Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/parent-sessions"
    store = state.Store(directory)
    outgoing = (
        {"CLAUDE_CODE_SESSION_ID": "outgoing-split-owner"}
        if operation == "accept"
        else {}
    )
    p.cli("register", extra=outgoing)
    p.migrate_board()
    p.agreed(parent="2")
    note = p.note("担当の変更を記録する。")
    if operation == "accept":
        p.cli("handoff", "--note-file", note, extra=outgoing)
    elif operation == "register":
        p.cli("release", "--note-file", note)
    args = {
        "release": ("release", "--note-file", note),
        "register": ("register",),
        "handoff": ("handoff", "--note-file", note),
        "accept": ("handoff", "--accept", "--note-file", note),
    }[operation]
    with store.locked():
        store.migrate()
    index = directory / "registry.json"
    rows = directory / "parents"
    target = rows / f"{state.digest('o/r#1')}.json"
    peer = rows / f"{state.digest('o/r#2')}.json"
    before = index.read_bytes(), target.read_bytes(), peer.read_bytes()
    comments = p.comments(2)
    interrupted = subprocess.run(
        [
            sys.executable,
            "-c",
            INTERRUPT_PUBLICATION,
            "--repo",
            "o/r",
            "--parent",
            "1",
            *args,
        ],
        env={**p.env, "INTERRUPT_AFTER_INDEX": "1" if after_index else "0"},
        cwd=p.repo,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert interrupted.returncode == 81, interrupted.stderr + interrupted.stdout
    assert (index.read_bytes() != before[0]) is after_index
    assert target.read_bytes() != before[1] and peer.read_bytes() == before[2]
    physical = index.read_bytes(), target.read_bytes()
    peer_status = p.cli("status", parent="2", ok=None)
    assert (index.read_bytes(), target.read_bytes()) == physical
    retry = p.cli(*args, ok=None, summary=None)
    assert (peer_status.returncode, retry.returncode) == (0, 0), (
        peer_status.stderr,
        retry.stderr,
        retry.stdout,
    )
    assert json.loads(peer_status.stdout)["current_session_is_owner"] is True
    assert p.comments(2) == comments and peer.read_bytes() == before[2]
    final = json.loads(target.read_bytes())
    assert (final["status"], final["generation"]) == (expected, generation)
    assert not (directory / "worktree-expiry-transaction.json").exists()
    p.cli("note", "--body-file", p.note("残った親の作業を続ける。"), parent="2")
    assert len(p.comments(2)) == len(comments) + 1


def test_split_owner_recovery_preserves_an_unrecorded_change(
    parent_env: ParentEnv,
) -> None:
    state = importlib.import_module("parent.state")
    directory = parent_env.root / "split"
    store = state.Store(directory)
    owner = record("claude:owner")
    with store.locked():
        store.parents["o/r#1"] = owner
        store.migrate()
    index = directory / "registry.json"
    row = directory / "parents" / f"{state.digest('o/r#1')}.json"
    before = json.loads(index.read_bytes())
    after = json.loads(index.read_bytes())
    after["parents"]["o/r#1"]["status"] = "released"
    journal = directory / "worktree-expiry-transaction.json"
    state.Store.write_json(
        journal,
        {
            "schema_version": 2,
            "changes": [
                {
                    "path": str(row.relative_to(directory)),
                    "before": owner,
                    "after": {**owner, "status": "released"},
                },
                {"path": index.name, "before": before, "after": after},
            ],
        },
    )
    state.Store.write_json(
        row, {**owner, "tasks": {"10": {"evidence": "newer evidence"}}}
    )
    saved = {path: path.read_bytes() for path in (index, row, journal)}
    for access in (store.snapshot, store.locked):
        with pytest.raises(state.RegistryStateError) as conflict, access():
            pytest.fail("the unrecorded row was treated as part of the transaction")
        assert conflict.value.reason == "registry_ownership_journal"
        assert {path: path.read_bytes() for path in saved} == saved


@pytest.mark.parametrize("migrate", [False, True])
def test_unrelated_save_does_not_abort_or_overwrite_peer(
    parent_env: ParentEnv, migrate: bool
) -> None:
    module = importlib.import_module("parent.state")
    directory = parent_env.root / "independent"
    module.Store.write_json(
        directory / "registry.json",
        {
            "version": 1,
            "parents": {"o/r#1": record("claude:one"), "o/r#2": record("claude:two")},
        },
    )
    with module.Store(directory).locked() as first:
        if migrate:
            first.migrate()
        first.focus("o/r#1")
        live = first.parents["o/r#1"]
        live["tasks"]["10"]["evidence"] = "unsaved local"
        with first.unlocked_read(), module.Store(directory).locked() as second:
            second.parents["o/r#2"]["tasks"]["10"]["evidence"] = "peer write"
            second.save()
        assert first.parents["o/r#1"] is live
        first.save()
    with module.Store(directory).locked() as result:
        assert result.parents["o/r#2"]["tasks"]["10"]["evidence"] == "peer write"
        assert result.parents["o/r#1"]["tasks"]["10"]["evidence"] == "unsaved local"


@pytest.mark.parametrize("route", ["registry", "preflight"])
def test_same_parent_change_still_rejects_stale_data(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    module = importlib.import_module("parent.state")
    directory = parent_env.root / "conflict"
    module.Store.write_json(
        directory / "registry.json",
        {"version": 1, "parents": {"o/r#1": record("claude:one")}},
    )
    with module.Store(directory).locked() as first:
        first.migrate()
        first.focus("o/r#1")
        preflight = importlib.import_module("parent.worker_preflight")
        value = preflight.new("delegation")
        first.parents["o/r#1"]["tasks"]["10"]["preflight"] = value
        first.save()

        def changed_inputs(*_args: object) -> None:
            with first.unlocked_read(), module.Store(directory).locked() as second:
                second.parents["o/r#1"]["generation"] += 1
                second.save()

        monkeypatch.setattr(preflight, "context", changed_inputs)
        with pytest.raises(ValueError, match="registry changed"):
            if route == "registry":
                changed_inputs()
            else:
                preflight.observe_context(
                    SimpleNamespace(store=first), 10, value, persist=True
                )
        assert first.read_data()["parents"]["o/r#1"]["generation"] == 2
        assert not value["refresh_required"]
        # A surrounding launcher may catch the error to record a rejection.
        # That must not make this stale transaction writable again.
        with pytest.raises(ValueError, match="registry changed"):
            first.save()
        assert first.read_data()["parents"]["o/r#1"]["generation"] == 2
    with first.locked():
        assert first.parents["o/r#1"]["generation"] == 2
        first.save()  # Only an explicitly new transaction can write again.


def test_malformed_legacy_state_is_not_migrated(parent_env: ParentEnv) -> None:
    module = importlib.import_module("parent.state")
    path = parent_env.root / "bad" / "registry.json"
    original = {
        "version": 1,
        "parents": {"o/r#1": record("same"), "o/r#2": record("same")},
    }
    module.Store.write_json(path, original)
    with (
        pytest.raises(ValueError, match="multiple active"),
        module.Store(path.parent).locked() as store,
    ):
        store.migrate()
    assert json.loads(path.read_text()) == original
    assert not (path.parent / "registry-v1.backup.json").exists()


def test_metrics_are_private_and_requests_are_reused(parent_env: ParentEnv) -> None:
    p = parent_env
    p.cli("register")
    log = p.root / "metrics.jsonl"
    result = p.cli(
        "status", extra={"PARENT_METRICS_FILE": str(log), "PARENT_METRICS_ATTEMPT": "2"}
    )
    metrics = json.loads(log.read_text())
    assert metrics["cache_hits"] > 0
    assert metrics["github_requests"] > 0
    assert metrics["attempt"] == 2 and metrics["retry_count"] == 1
    assert metrics["exit_code"] == 0
    assert metrics["elapsed_seconds"] >= metrics["github_seconds"]
    assert p.env["CLAUDE_CODE_SESSION_ID"] not in log.read_text()
    assert str(p.root) not in log.read_text()
    assert result.returncode == 0


def test_metrics_v2_breaks_a_write_down_from_launch_without_names(
    parent_env: ParentEnv,
) -> None:
    p = parent_env
    log = p.root / "metrics.jsonl"
    p.cli(
        "register",
        # The test passes its development launch environment on without tl,
        # so T0 comes from /proc/self/stat; tl's TL_RUNTIME_LAUNCH_NS is
        # covered by test_parent_metrics_entry and the metrics unit tests.
        extra={"PARENT_METRICS_FILE": str(log)},
    )
    text = log.read_text()
    row = json.loads(text)
    assert row["schema_version"] == 2 and row["entry"] is True
    # T0-T3: launcher to entry, the launch check, imports, parse, command.
    assert row["launch_source"] == "proc_stat" and row["launch_seconds"] >= 0
    # The metrics module itself is imported only after the launch check.
    assert set(row["phases"]) == {
        "entry_import",
        "runtime_validate",
        "metrics_import",
        "implementation_import",
        "parser_build",
        "argument_parse",
    }
    assert row["process_elapsed_seconds"] > row["python_elapsed_seconds"]
    assert row["startup_cpu_seconds"] > 0
    # T4/T5/T8: registry work, its exclusive lock and the files it read.
    assert {"import", "registry.read", "registry.save"} <= set(row["components"])
    assert row["locks"]["registry:ex"]["acquisitions"] >= 1
    assert row["locks"]["registry:ex"]["held_at_exit"] == 0
    assert row["files"]["registry_index"]["count"] >= 1
    # T6/T7: requests by fixed route and children by fixed program category;
    # every request and child of this command has a category of its own.
    routes = importlib.import_module("parent.metrics")._GITHUB_ROUTES
    assert row["github_endpoints"]
    for name in row["github_endpoints"]:
        verb, _, route = name.partition(" ")
        assert verb in {"GET", "POST", "PATCH", "PUT", "DELETE"} and route in routes
    assert row["subprocesses"]
    for name in row["subprocesses"]:
        assert re.fullmatch(r"(git|tl) [a-z-]+|python -m [a-z_.]+|[a-z-]+", name)
        assert "other" not in name
    assert (
        sum(e["requests"] for e in row["github_endpoints"].values())
        == (row["github_requests"])
    )
    # T9: resources of this process.
    assert row["resources"]["peak_rss_kib"] > 0
    for private in (p.env["CLAUDE_CODE_SESSION_ID"], str(p.root), "o/r", "#1"):
        assert private not in text


def test_parent_does_not_enumerate_repository_pulls(parent_env: ParentEnv) -> None:
    p = parent_env
    p.agreed()
    p.child("bounded-fetch")
    state = p.state()
    state["prs"] = [{"number": n, "body": "Closes #99999"} for n in range(1000, 3000)]
    p.save(state)
    p.calls_path.write_text("")
    p.cli("status")
    calls = p.calls_path.read_text()
    assert "pulls?state=all" not in calls
    assert "issues/10/timeline" in calls
    assert len(calls.splitlines()) < 15


def test_unstable_pagination_restarts_and_preserves_all_rows(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("parent.github")
    gh = module.GitHub("o/r")
    calls: list[str] = []

    def page(endpoint: str, **kwargs: object) -> object:
        calls.append(endpoint)
        if len(calls) == 2:
            return [{"id": 99}, {"id": 100}]  # New insertion shifted a page boundary.
        if endpoint.endswith("&page=1"):
            return [{"id": n} for n in range(100)]
        return [{"id": 100}, {"id": 101}]

    monkeypatch.setattr(gh, "get", page)
    assert [row["id"] for row in gh.rows("repos/o/r/issues/1/comments")] == list(
        range(102)
    )
    assert len(calls) == 4


def test_persistent_duplicate_pages_never_become_success(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("parent.github")
    gh = module.GitHub("o/r")
    monkeypatch.setattr(gh, "get", lambda *a, **kw: [{"id": 1}, {"id": 1}])
    with pytest.raises(ValueError, match="three bounded attempts"):
        gh.rows("repos/o/r/issues/1/comments")


def test_new_transaction_never_reuses_old_github_facts(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("parent.github")
    state = importlib.import_module("parent.state")
    store = state.Store(parent_env.root / "cache-transactions")
    gh = module.GitHub("o/r", store=store)
    gh.parent = 1
    calls: list[str] = []

    def fetch(self: object, endpoint: str, **kwargs: object) -> object:
        calls.append(endpoint)
        return {"revision": len(calls)}

    monkeypatch.setattr(module.IssueGitHub, "get", fetch)
    with store.locked():
        assert gh.get("user") == {"revision": 1}
        assert gh.get("user") == {"revision": 1}
    with store.locked():
        assert gh.get("user") == {"revision": 2}


@pytest.mark.parametrize("read_only_command", [False, True])
def test_unbound_reader_observes_changes_unless_a_single_cli_opts_into_caching(
    parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch, read_only_command: bool
) -> None:
    module = importlib.import_module("parent.github")
    gh = module.GitHub("o/r")
    gh.parent = 1
    gh._read_only_cache = read_only_command
    remote = {"revision": 1}

    def fetch(self: object, endpoint: str, **kwargs: object) -> object:
        return dict(remote)

    monkeypatch.setattr(module.IssueGitHub, "get", fetch)
    assert gh.get("repos/o/r/issues/1") == {"revision": 1}
    remote["revision"] = 2
    assert gh.get("repos/o/r/issues/1") == {"revision": 1 if read_only_command else 2}
    with gh.fresh_reads():
        assert gh.get("repos/o/r/issues/1") == {"revision": 2}
    detached = gh.detached()
    assert detached.get("repos/o/r/issues/1") == {"revision": 2}
    remote["revision"] = 3
    assert detached.get("repos/o/r/issues/1") == {"revision": 3}


def test_transaction_client_rejects_cache_hits_and_writes_outside_lock(
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("parent.github")
    store = importlib.import_module("parent.state").Store(
        parent_env.root / "client-scope"
    )
    gh = module.GitHub("o/r", store=store)
    gh.parent = 1
    calls: list[str] = []

    def fetch(self: object, endpoint: str, **kwargs: object) -> object:
        calls.append(endpoint)
        return {"revision": len(calls)}

    monkeypatch.setattr(module.IssueGitHub, "get", fetch)
    external = gh.detached()
    with store.locked():
        assert gh.get("user") == {"revision": 1}
        with pytest.raises(ValueError, match="lock to be released"):
            external.get("user")
        with gh.io_scope():
            with pytest.raises(ValueError, match="active registry transaction"):
                gh.get("user")
            with pytest.raises(ValueError, match="active registry transaction"):
                gh.evidence_rows()
            with pytest.raises(ValueError, match="active registry transaction"):
                store.save()
            assert external.get("user") == {"revision": 2}
    for method in (
        lambda: gh.get("user"),
        lambda: gh.evidence_rows(),
        lambda: gh.write("POST", "endpoint", {}),
        lambda: gh.graphql("query {}", {}),
    ):
        with pytest.raises(ValueError, match="active registry transaction"):
            method()
    assert calls == ["user", "user"]
    assert external.get("user") == {"revision": 3}
    assert external.get("user") == {"revision": 4}


def test_each_observation_and_fresh_read_retrieves_new_facts(
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("parent.github")
    store = importlib.import_module("parent.state").Store(
        parent_env.root / "observations"
    )
    gh = module.GitHub("o/r", store=store)
    gh.parent = 1
    revision = [1]
    calls: list[int] = []

    def fetch(self: object, endpoint: str, **kwargs: object) -> object:
        calls.append(revision[0])
        return {"revision": revision[0]}

    monkeypatch.setattr(module.IssueGitHub, "get", fetch)
    with store.locked():
        with gh.history_read_scope():
            assert gh.get("user") == {"revision": 1}
            revision[0] = 2
            assert gh.get("user") == {"revision": 1}
        with gh.history_read_scope():
            assert gh.get("user") == {"revision": 2}
        revision[0] = 3
        with gh.fresh_reads():
            assert gh.get("user") == {"revision": 3}
            revision[0] = 4
            assert gh.get("user") == {"revision": 4}
    assert calls == [1, 2, 3, 4]


def test_external_collection_reuses_discovery_only_within_one_observation(
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = importlib.import_module("parent.github")
    gh = module.GitHub("o/r")
    revision = [1]
    calls: list[int] = []

    def fetch(self: object, endpoint: str, **kwargs: object) -> object:
        calls.append(revision[0])
        return [{"id": revision[0], "number": revision[0]}]

    monkeypatch.setattr(module.IssueGitHub, "get", fetch)
    with gh.history_read_scope():
        assert gh.evidence_rows() == [{"id": 1, "number": 1}]
        revision[0] = 2
        assert gh.evidence_rows() == [{"id": 1, "number": 1}]
    assert gh.evidence_rows() == [{"id": 2, "number": 2}]
    with gh.history_read_scope():
        assert gh.evidence_rows() == [{"id": 2, "number": 2}]
        revision[0] = 3
        with gh.fresh_reads():
            assert gh.evidence_rows() == [{"id": 3, "number": 3}]
            revision[0] = 4
            assert gh.evidence_rows() == [{"id": 3, "number": 3}]
        with gh.fresh_reads():
            assert gh.evidence_rows() == [{"id": 4, "number": 4}]
    assert calls == [1, 2, 2, 3, 4]


@pytest.mark.parametrize(
    "field", ["session", "status", "generation", "tasks", "reviews"]
)
def test_checkpoint_rejects_changes_across_transactions(
    parent_env: ParentEnv, field: str
) -> None:
    state = importlib.import_module("parent.state")
    store = state.Store(parent_env.root / "checkpoint")
    with store.locked():
        store.focus("o/r#1")
        store.parents["o/r#1"] = record("claude:one")
        store.save()
        checkpoint = store.checkpoint()
    with state.Store(store.directory).locked() as peer:
        row = peer.parents["o/r#1"]
        row[field] = {
            "session": "claude:two",
            "status": "released",
            "generation": 2,
            "tasks": {},
            "reviews": [],
        }[field]
        peer.save()
    with store.locked():
        with pytest.raises(state.RegistryConflict):
            store.revalidate(checkpoint)
        with pytest.raises(state.RegistryConflict):
            store.save()


def test_checkpoint_accepts_own_save_and_preserves_peer_updates(
    parent_env: ParentEnv,
) -> None:
    state = importlib.import_module("parent.state")
    store = state.Store(parent_env.root / "checkpoint-peers")
    with store.locked():
        store.focus("o/r#1")
        store.parents["o/r#1"] = record("claude:one")
        store.save()
        checkpoint = store.checkpoint()
    with state.Store(store.directory).locked() as peer:
        peer.parents["o/r#2"] = record("claude:two")
        peer.save()
    with store.locked():
        store.revalidate(checkpoint)
        store.parents["o/r#1"]["tasks"]["10"]["evidence"] = "own change"
        store.save()
        checkpoint = store.checkpoint()
    with store.locked():
        store.revalidate(checkpoint)
        assert store.parents["o/r#2"] == record("claude:two")
