"""Portable v1/v2 fixtures exercised through the parent registry adapter."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests.support.time_limit import time_limit

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"


@pytest.fixture
def state(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("parent.state")


def record(session: str) -> dict[str, Any]:
    return {
        "session": session,
        "status": "active",
        "generation": 1,
        "tasks": {"4": {"payload": ["日本語", {"count": 1234567890123456789012345}]}},
        "reviews": [{"request": {"schema_version": 1}}],
    }


def confirmed(row: dict[str, Any], mode: str = "manual") -> dict[str, Any]:
    owner = {key: row[key] for key in ("session", "status", "generation")}
    return row | {"owner_mode": mode, "assignment_binding": owner}


def write(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def split(path: Path, rows: dict[str, Any]) -> dict[str, Path]:
    (path / "parents").mkdir()
    owners = {}
    files = {}
    for name, row in rows.items():
        owners[name] = {k: row[k] for k in ("session", "status", "generation")}
        digest = hashlib.sha256(
            json.dumps(name, ensure_ascii=False).encode()
        ).hexdigest()
        file = path / "parents" / f"{digest}.json"
        write(file, row)
        files[name] = file
    write(path / "registry.json", {"version": 2, "parents": owners})
    return files


@pytest.mark.parametrize("version", [1, 2])
def test_saved_state_and_legacy_migration(
    state: Any, tmp_path: Path, version: int
) -> None:
    rows = {"o/r#1": record("owner"), "o/r#2": record("peer")}
    if version == 1:
        write(tmp_path / "registry.json", {"version": 1, "parents": rows})
    else:
        split(tmp_path, rows)
    with state.Store(tmp_path).locked() as store:
        assert dict(store.parents) == rows
        store.migrate()
        store.parents["o/r#1"]["tasks"]["4"]["payload"].append("kept")
        store.save()
    backup = tmp_path / "registry-v1.backup.json"
    if version == 1:
        assert json.loads(backup.read_bytes()) == {"version": 1, "parents": rows}
    else:
        assert not backup.exists()
    rows["o/r#1"]["tasks"]["4"]["payload"].append("kept")
    assert state.Store(tmp_path).read_data() == {"version": 2, "parents": rows}


@pytest.mark.parametrize("version", [1, 2])
def test_manual_session_saves_and_loads_multiple_active_parents(
    state: Any, tmp_path: Path, version: int
) -> None:
    first = confirmed(record("manual-owner"))
    second = confirmed(first | {"generation": 2})
    if version == 1:
        write(tmp_path / "registry.json", {"version": 1, "parents": {"o/r#1": first}})
    else:
        split(tmp_path, {"o/r#1": first})
    with state.Store(tmp_path).locked() as store:
        store.parents["o/r#2"] = second
        store.save()
    expected = {"o/r#1": first, "o/r#2": second}
    with state.Store(tmp_path).snapshot() as store:
        assert dict(store.parents) == expected
        assert store.ownership_index()["o/r#2"] == {
            "session": "manual-owner",
            "generation": 2,
            "status": "active",
        }
    if version == 2:
        assert json.loads(store.path.read_bytes())["parents"]["o/r#2"] == {
            "session": "manual-owner",
            "generation": 2,
            "status": "active",
        }


def test_autonomous_session_cannot_save_a_second_active_parent(
    state: Any, tmp_path: Path
) -> None:
    autonomous = confirmed(record("autonomous-owner"), "autonomous")
    split(tmp_path, {"o/r#1": autonomous})
    with state.Store(tmp_path).locked() as store:
        store.parents["o/r#2"] = autonomous
        with pytest.raises(state.RegistryStateError, match="multiple active parents"):
            store.save()
    assert state.Store(tmp_path).read_data()["parents"] == {"o/r#1": autonomous}


def test_stale_manual_mode_does_not_admit_a_duplicate_session(
    state: Any, tmp_path: Path
) -> None:
    binding = {"session": "manual-owner", "status": "active", "generation": 1}
    row = record("manual-owner") | {
        "owner_mode": "manual",
        "assignment_binding": binding,
    }
    # A legacy writer advanced the generation without knowing assignment_binding.
    first = row | {"generation": 2}
    split(tmp_path, {"o/r#1": first})
    with state.Store(tmp_path).locked() as store:
        store.parents["o/r#2"] = row
        with pytest.raises(state.RegistryStateError, match="multiple active parents"):
            store.save()
    assert state.Store(tmp_path).read_data()["parents"] == {"o/r#1": first}


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("nested duplicate", "registry_json"),
        ("invalid utf8", "registry_json"),
        ("bad index", "registry_format"),
        ("missing record", "registry_record_missing"),
        ("different owner", "registry_mismatch"),
        ("duplicate session", "registry_format"),
        ("autonomous duplicate", "registry_format"),
        ("alias collision", "registry_format"),
    ],
)
def test_rejects_invalid_state(
    state: Any, tmp_path: Path, damage: str, reason: str
) -> None:
    rows = {"O/R#1": record("owner")}
    if damage == "duplicate session":
        rows["o/r#2"] = record("owner") | {"status": "handoff_pending"}
    elif damage == "autonomous duplicate":
        rows["O/R#1"] = confirmed(rows["O/R#1"])
        rows["o/r#2"] = confirmed(record("owner"), "autonomous")
    elif damage == "alias collision":
        rows["o/r#1"] = record("another")
    files = split(tmp_path, rows)
    path = files["O/R#1"]
    if damage == "nested duplicate":
        path.write_text(path.read_text().replace('"count":', '"count": 1, "count":'))
    elif damage == "invalid utf8":
        path.write_bytes(b"\xff")
    elif damage == "bad index":
        write(tmp_path / "registry.json", {"version": True, "parents": {}})
    elif damage == "missing record":
        path.unlink()
    elif damage == "different owner":
        write(path, record("another"))
    with (
        pytest.raises(state.RegistryStateError) as failure,
        state.Store(tmp_path).snapshot() as store,
    ):
        dict(store.parents)
    assert failure.value.reason == reason


def test_focused_observation_preserves_live_edit_on_identical_replace(
    state: Any, tmp_path: Path
) -> None:
    path = split(tmp_path, {"O/R#1": record("owner")})["O/R#1"]
    with state.Store(tmp_path).locked() as store:
        store.focus("o/r#1")
        row = store.parents["o/r#1"]
        row["tasks"]["4"]["pending"] = True
        with store.unlocked_read():
            replacement = tmp_path / "new.json"
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
        assert store.parents["o/r#1"] is row
        store.save()
    with state.Store(tmp_path).snapshot() as store:
        assert store.parents["o/r#1"]["tasks"]["4"]["pending"] is True


def test_peer_cannot_claim_the_session_of_an_unsaved_parent(
    state: Any, tmp_path: Path
) -> None:
    split(
        tmp_path,
        {
            "o/r#1": confirmed(record("owner"), "autonomous"),
            "o/r#2": confirmed(record("peer")),
        },
    )
    with state.Store(tmp_path).locked() as first:
        first.focus("o/r#1")
        first.parents["o/r#1"] = confirmed(
            first.parents["o/r#1"] | {"session": "same"}, "autonomous"
        )
        with (
            pytest.raises(state.RegistryConflict, match="same session"),
            first.unlocked_read(),
            state.Store(tmp_path).locked() as second,
        ):
            second.parents["o/r#2"] = confirmed(
                second.parents["o/r#2"] | {"session": "same"}
            )
            second.save()
        with pytest.raises(state.RegistryConflict):
            first.save()
    with state.Store(tmp_path).snapshot() as store:
        assert store.parents["o/r#1"]["session"] == "owner"
        assert store.parents["o/r#2"]["session"] == "same"


def test_revalidation_merges_a_second_manual_assignment(
    state: Any, tmp_path: Path
) -> None:
    first_row = confirmed(record("first"))
    split(tmp_path, {"o/r#1": first_row, "o/r#2": record("peer")})
    with state.Store(tmp_path).locked() as first:
        first.focus("o/r#1")
        first.parents["o/r#1"] = confirmed(first_row | {"session": "same"})
        with first.unlocked_read(), state.Store(tmp_path).locked() as second:
            second.parents["o/r#2"] = confirmed(
                record("same") | {"status": "handoff_pending"}
            )
            second.save()
        first.save()
    with state.Store(tmp_path).snapshot() as store:
        assert store.parents["o/r#1"] == confirmed(first_row | {"session": "same"})
        assert store.parents["o/r#2"]["session"] == "same"
        assert store.parents["o/r#2"]["status"] == "handoff_pending"


def test_revalidation_rejects_competing_sessions_for_the_same_parent(
    state: Any, tmp_path: Path
) -> None:
    original = record("prior") | {"owner_mode": "manual", "status": "released"}
    split(tmp_path, {"o/r#1": original})
    with state.Store(tmp_path).locked() as first:
        first.focus("o/r#1")
        first.parents["o/r#1"].update(session="first", status="active", generation=2)
        with (
            pytest.raises(state.RegistryConflict, match="registry changed"),
            first.unlocked_read(),
            state.Store(tmp_path).locked() as second,
        ):
            second.parents["o/r#1"].update(
                session="second", status="active", generation=2
            )
            second.save()
        with pytest.raises(state.RegistryConflict):
            first.save()
    record_on_disk = state.Store(tmp_path).read_record("o/r#1")
    assert record_on_disk == original | {
        "session": "second",
        "status": "active",
        "generation": 2,
    }


@pytest.mark.parametrize("change", ["new_assignment", "generation", "unrelated"])
def test_assignment_listing_checks_ownership_after_unlocked_history_reads(
    state: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    assignments = importlib.import_module("parent.assignments")
    stamp = "2026-11-30T01:02:03Z"
    original = confirmed(record("manual-owner") | {"assignment_updated_at": stamp})
    split(tmp_path, {"o/r#1": original, "o/r#3": record("unrelated")})
    store = state.Store(tmp_path)

    def history(_gh: Any, parent: int, _login: str) -> Any:
        assert parent == 1
        with (tmp_path / "registry.lock").open("r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
        with state.Store(tmp_path).locked() as other:
            if change == "new_assignment":
                other.parents["o/r#2"] = original
            elif change == "generation":
                other.parents["o/r#1"]["generation"] += 1
            else:
                other.parents["o/r#3"]["generation"] += 1
            other.save()
        return assignments.History((), (), [], [], None)

    monkeypatch.setattr(assignments.GitHub, "authenticated_login", lambda _: "operator")
    monkeypatch.setattr(assignments.GitHub, "record_history", history)
    if change == "unrelated":
        assert assignments.list_assignments(store, "manual-owner") == [
            {
                "repo": "o/r",
                "parent": 1,
                "status": "active",
                "phase": "assigned",
                "assignment_updated_at": stamp,
                "assignment_updated_at_source": "registry",
            }
        ]
    else:
        with pytest.raises(state.RegistryConflict, match="assignments changed"):
            assignments.list_assignments(store, "manual-owner")


def test_index_and_target_lookup_do_not_parse_an_unrelated_record(
    state: Any, tmp_path: Path
) -> None:
    files = split(tmp_path, {"o/r#1": record("owner"), "o/r#2": record("peer")})
    files["o/r#2"].write_text('{"broken":')
    store = state.Store(tmp_path)
    with store.snapshot():
        assert store.ownership_index()["o/r#2"]["session"] == "peer"
        assert store.parents["o/r#1"] == record("owner")
        with pytest.raises(state.RegistryStateError) as failure:
            store.parents["o/r#2"]
        assert failure.value.reason == "registry_json"


def test_legacy_read_preserves_partial_records_and_original_keys(
    state: Any, tmp_path: Path
) -> None:
    row = {"tasks": {"4": {"delegated": True}}}
    data: dict[str, Any] = {"version": 1, "parents": {"O/R#1": row}}
    path = tmp_path / "registry.json"
    write(path, data)
    store = state.Store(tmp_path)
    assert store.read_data() == data
    assert store.read_record("o/r#1") is None
    assert store.read_record("o/r#1", casefold=True) == row
    with (
        pytest.raises(state.RegistryStateError, match="invalid parent-session record"),
        store.snapshot(),
    ):
        pytest.fail("partial record was admitted as an ownership snapshot")
    data["parents"]["o/r#1"] = {"tasks": {}}
    write(path, data)
    assert store.read_data() == data
    with pytest.raises(state.RegistryStateError, match="missing or ambiguous"):
        store.read_record("o/r#1", casefold=True)


def test_split_read_still_requires_matching_ownership_fields(
    state: Any, tmp_path: Path
) -> None:
    row = record("old") | {"generation": 0, "status": "pending"}
    paths = split(tmp_path, {"O/R#1": row})
    store = state.Store(tmp_path)
    assert store.read_record("O/R#1") == row
    with (
        pytest.raises(state.RegistryStateError, match="invalid parent-session record"),
        store.snapshot(),
    ):
        pytest.fail("invalid ownership was admitted")
    write(paths["O/R#1"], row | {"generation": 1})
    with pytest.raises(state.RegistryStateError) as failure:
        store.read_data()
    assert failure.value.reason == "registry_mismatch"


def test_legacy_snapshot_validates_evidence_before_returning(
    state: Any, tmp_path: Path
) -> None:
    row = record("owner") | {"reviews": [{"request": {"schema_version": 99}}]}
    write(tmp_path / "registry.json", {"version": 1, "parents": {"o/r#1": row}})
    store = state.Store(tmp_path)
    assert store.read_record("o/r#1") == row
    with (
        pytest.raises(state.RegistryStateError, match="malformed saved review request"),
        store.locked(),
    ):
        pytest.fail("malformed review was admitted")


@pytest.mark.parametrize(
    ("lookup", "invalid", "message"),
    [
        ("worker_tasks", "task authorization", "expected a lowercase SHA-256 digest"),
        ("worker_tasks", "review authorization", "expected a lowercase SHA-256 digest"),
        ("review_refs", "task authorization", "expected a lowercase SHA-256 digest"),
        ("review_refs", "review selection", "review settings must be an object"),
        ("saved_record", "review run", "invalid source review run ID"),
    ],
)
def test_v2_lookups_keep_saved_evidence_validation(
    state: Any, tmp_path: Path, lookup: str, invalid: str, message: str
) -> None:
    row = record("peer")
    authorization = {
        "generation": 1,
        "execution_basis_kind": "human_agreement",
        "execution_basis_sha256": "a" * 64,
    }
    invalid_authorization = authorization | {"execution_basis_sha256": "bad"}
    request = row["reviews"][0]["request"]
    if invalid == "task authorization":
        row["tasks"]["4"]["authorization"] = invalid_authorization
    elif invalid == "review authorization":
        request.update(schema_version=2, authorization=invalid_authorization)
    else:
        request.update(schema_version=3, authorization=authorization)
        if invalid == "review run":
            request.update(
                schema_version=4,
                review_selection={
                    "kind": "recover",
                    "source_run": "parent-2-" + "a" * 32,
                    "source_request_sha256": "b" * 64,
                    "candidates": [],
                },
                review_run_id="invalid",
            )
    split(tmp_path, {"o/r#2": row})
    with (
        state.Store(tmp_path).snapshot() as store,
        pytest.raises(state.RegistryStateError, match=message) as failure,
    ):
        if lookup == "worker_tasks":
            list(store.worker_tasks())
        elif lookup == "review_refs":
            list(store.review_refs("o/r"))
        else:
            store.saved_record("o/r#2")
    assert failure.value.reason == "registry_format"


def test_review_projection_revalidates_a_peer_after_unlocked_io(
    state: Any, tmp_path: Path
) -> None:
    peer = record("peer")
    files = split(tmp_path, {"o/r#1": record("owner"), "o/r#2": peer})
    with state.Store(tmp_path).locked() as writer:
        writer.focus("o/r#1")
        assert [key for key, _ in writer.review_refs("o/r")] == ["o/r#1", "o/r#2"]
        with writer.unlocked_read(), state.Store(tmp_path).locked():
            replacement = tmp_path / "replacement.json"
            write(replacement, peer | {"reviews": [{"request": {"schema_version": 99}}]})
            replacement.replace(files["o/r#2"])
        with pytest.raises(state.RegistryStateError, match="malformed saved review request"):
            list(writer.review_refs("o/r"))


def test_suspended_writer_rejects_new_expiry_journal(
    state: Any, tmp_path: Path
) -> None:
    rows = {"o/r#1": record("owner"), "o/r#2": record("peer")}
    files = split(tmp_path, rows)
    index = tmp_path / "registry.json"
    before = index.read_bytes()
    expiry = rows["o/r#1"] | {"status": "released"}
    after = json.loads(before)
    after["parents"]["o/r#1"]["status"] = "released"
    journal = tmp_path / "worktree-expiry-transaction.json"
    with state.Store(tmp_path).locked() as writer:
        writer.focus("o/r#2")
        writer.parents["o/r#2"]["tasks"]["4"]["pending"] = True
        with (
            pytest.raises(state.RegistryStateError) as failure,
            writer.unlocked_read(),
            state.Store(tmp_path).locked(),
        ):
            # The legacy expiry writer can be interrupted after publishing the
            # journal and before changing any of the registry fingerprints.
            write(
                journal,
                {
                    "schema_version": 1,
                    "changes": [
                        {
                            "path": files["o/r#1"].relative_to(tmp_path).as_posix(),
                            "before": rows["o/r#1"],
                            "after": expiry,
                        },
                        {"path": index.name, "before": json.loads(before), "after": after},
                    ],
                },
            )
        assert failure.value.reason == "registry_expiry_journal"
        with pytest.raises(state.RegistryConflict):
            writer.save()
    assert index.read_bytes() == before
    assert json.loads(files["o/r#1"].read_bytes()) == rows["o/r#1"]
    assert json.loads(files["o/r#2"].read_bytes()) == rows["o/r#2"]
    assert journal.exists()


def test_failed_migration_preserves_v1_and_its_backup(
    state: Any, tmp_path: Path
) -> None:
    original = {"version": 1, "parents": {"o/r#1": record("owner")}}
    index = tmp_path / "registry.json"
    write(index, original)
    before = index.read_bytes()
    unsafe = tmp_path / "registry.json.tmp"
    unsafe.symlink_to(index)
    with (
        pytest.raises(OSError, match="symlink"),
        state.Store(tmp_path).locked() as store,
    ):
        store.migrate()
    assert index.read_bytes() == before
    assert json.loads((tmp_path / "registry-v1.backup.json").read_bytes()) == original
    unsafe.unlink()
    with state.Store(tmp_path).locked() as store:
        store.migrate()
        assert store.version == 2


def test_shared_snapshot_keeps_original_record_after_peer_rename(
    state: Any, tmp_path: Path
) -> None:
    split(tmp_path, {"o/r#1": record("before")})
    with state.Store(tmp_path).consistent_snapshot() as snapshot:
        with state.Store(tmp_path).locked() as writer:
            writer.parents["o/r#1"]["session"] = "after"
            writer.save()
        assert snapshot.parents["o/r#1"]["session"] == "before"
    assert state.Store(tmp_path).read_record("o/r#1") == record("after")


def test_held_snapshot_allows_readers_and_fences_registry_writes(
    state: Any, tmp_path: Path
) -> None:
    split(tmp_path, {"o/r#1": record("owner")})
    store = state.Store(tmp_path)
    with store.consistent_snapshot(hold_lock=True) as view:
        assert view.parents["o/r#1"]["session"] == "owner"
        with (tmp_path / "registry.lock").open("r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="active registry transaction"):
            view.save()
        with time_limit(2):
            with (
                pytest.raises(ValueError, match="registry lock is already held"),
                view.locked(),
            ):
                pytest.fail("a read view was upgraded through a nested writer")
            with pytest.raises(ValueError, match="must precede"), view.ownership():
                pytest.fail("ownership was acquired after the shared registry lock")
    with (tmp_path / "registry.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_in_place_edit_with_restored_mtime_invalidates_observation(
    state: Any, tmp_path: Path
) -> None:
    row = record("owner")
    path = split(tmp_path, {"o/r#1": row})["o/r#1"]
    original = path.stat()
    with state.Store(tmp_path).locked() as store:
        store.focus("o/r#1")
        with (
            pytest.raises(state.RegistryConflict, match="registry changed"),
            store.unlocked_read(),
        ):
            text = path.read_text()
            path.write_text(text.replace("日本語", "更新後"))
            os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        updated = path.stat()
        assert (original.st_ino, original.st_size, original.st_mtime_ns) == (
            updated.st_ino,
            updated.st_size,
            updated.st_mtime_ns,
        )
        with pytest.raises(state.RegistryConflict):
            store.save()


def test_changed_peer_with_local_edits_cannot_be_adopted(
    state: Any, tmp_path: Path
) -> None:
    split(tmp_path, {"o/r#1": record("owner"), "o/r#2": record("peer")})
    with state.Store(tmp_path).locked() as first:
        first.focus("o/r#1")
        first.parents["o/r#2"]["local"] = 1
        with (
            pytest.raises(state.RegistryConflict, match="concurrent changes"),
            first.unlocked_read(),
            state.Store(tmp_path).locked() as second,
        ):
            second.parents["o/r#2"]["peer"] = 2
            second.save()
        with pytest.raises(state.RegistryConflict):
            first.save()
    assert state.Store(tmp_path).read_record("o/r#2") == record("peer") | {"peer": 2}


def test_missing_native_binary_fails_explicitly(
    state: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = importlib.import_module("runtime.context")
    monkeypatch.setattr(runtime, "code_root", lambda: tmp_path / "empty-generation")
    with pytest.raises(
        runtime.RuntimeContextError, match="native_binary_unavailable"
    ) as failure:
        state.Store(tmp_path / "state").read_record("o/r#1")
    assert failure.value.code == "native_binary_unavailable"
    assert not (tmp_path / "state").exists()
