"""Board contracts through temporary SQLite/registry and fake gh/Herdr only."""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from tests.e2e.agents_ops.test_herdr_labels import Labels
from tests.e2e.agents_ops.test_herdr_labels import labels as labels
from tests.e2e.agents_ops.test_parent_session import ParentEnv
from tests.e2e.agents_ops.test_parent_session import parent_env as parent_env
from tests.support.agents_ops.improvements import end_after_verified_merge

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
NOW = datetime(2026, 10, 22, tzinfo=UTC)


@pytest.fixture
def board(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.syspath_prepend(str(OPS))
    return SimpleNamespace(
        **{
            name: importlib.import_module("board." + name)
            for name in ("activity", "names", "storage", "service", "errors")
        }
    )


def run_board(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "board", *args],
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )


def private_output_absent(output: str, env: dict[str, str]) -> None:
    for key in (
        "CLAUDE_CODE_SESSION_ID",
        "CODEX_SESSION_ID",
        "CODEX_THREAD_ID",
        "HERDR_PANE_ID",
        "XDG_STATE_HOME",
    ):
        if env.get(key):
            assert env[key] not in output
    assert "Traceback" not in output


def test_catalog_is_about_200_short_distinct_public_names(
    board: SimpleNamespace,
) -> None:
    names = board.names.load_names()
    assert 180 <= len(names) <= 220
    assert all(
        2 <= len(name) <= 9 and name.isascii() and name.isalpha() and name[0].isupper()
        for name in names
    )
    # Independent Levenshtein check: also catches a defect in the catalog validator.
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            row = list(range(len(right) + 1))
            for x, a in enumerate(left.lower(), 1):
                nxt = [x]
                for y, b in enumerate(right.lower(), 1):
                    nxt.append(min(nxt[-1] + 1, row[y] + 1, row[y - 1] + (a != b)))
                row = nxt
            assert row[-1] > 1


@pytest.mark.parametrize(
    "values",
    [
        [],
        ["alice"],
        ["Álice"],
        ["Alice", "ALICE"],
        ["All"],
        ["Human"],
        ["HUMAN"],
        ["Ann", "Anna"],
        ["Alain", "Alan"],
        ["Ben", "Bob", "Jen"],
        ["Bob", "Rob"],
        ["Alice "],
    ],
)
def test_invalid_catalog_is_rejected(board: SimpleNamespace, values: list[str]) -> None:
    with pytest.raises(board.errors.BoardError):
        board.names.validate_names(values)


def test_catalog_keeps_names_sharing_different_deletions(
    board: SimpleNamespace,
) -> None:
    values = ["Abc", "Bca", "Bbbb"]
    assert board.names.validate_names(values) == tuple(values)


def test_name_resolution_rejects_reserved_outside_unassigned_and_retired(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction() as connection:
        assigned = board.names.ensure_name(connection, "o/r", 1, "開発", now=NOW)
        assert board.names.resolve_name(connection, assigned.name.lower()) == assigned
        for invalid in (
            "all",
            "ALL",
            "human",
            "HUMAN",
            "NotInCatalog",
            board.names.load_names()[1],
        ):
            with pytest.raises(board.errors.BoardError):
                board.names.resolve_name(connection, invalid)
        board.names.retire_name(connection, "o/r", 1, now=NOW)
        with pytest.raises(board.errors.BoardError, match="retired"):
            board.names.resolve_name(connection, assigned.name)


@pytest.mark.parametrize("unread,waiting", [(0, False), (1, False), (0, True)])
def test_reuse_29_and_30_day_boundary_and_pending_state(
    board: SimpleNamespace,
    tmp_path: Path,
    unread: int,
    waiting: bool,
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction() as connection:
        first = board.names.ensure_name(
            connection, "o/r", 1, "first", now=NOW, catalog=["Alice"]
        )
        post_id = "0" * 32
        stamp = board.names.timestamp(NOW)
        connection.execute(
            "INSERT INTO posts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                post_id,
                stamp,
                first.id,
                first.name,
                first.repo,
                first.parent,
                "question" if waiting else "info",
                0,
                "Reuse guard",
                "Keep this history",
                None,
                post_id,
            ),
        )
        connection.execute(
            "INSERT INTO recipients(post_id,assignment_id,name,repo,parent,read_at) VALUES(?,?,?,?,?,?)",
            (
                post_id,
                first.id,
                first.name,
                first.repo,
                first.parent,
                None if unread else stamp,
            ),
        )
        connection.execute(
            "INSERT INTO deliveries(post_id,assignment_id,idempotency_key,state) VALUES(?,?,?,?)",
            (post_id, first.id, "reuse-key", "pending"),
        )
        assert board.activity.summary(connection, first.id).unread_count == unread
        assert board.activity.summary(connection, first.id).awaiting_response == waiting
        board.names.retire_name(connection, "o/r", 1, now=NOW)
        for age in (timedelta(days=29), timedelta(days=30) - timedelta(microseconds=1)):
            with pytest.raises(board.errors.BoardError, match="exhausted"):
                board.names.ensure_name(
                    connection, "o/r", 2, "second", now=NOW + age, catalog=["Alice"]
                )
        if unread or waiting:
            with pytest.raises(board.errors.BoardError, match="exhausted"):
                board.names.ensure_name(
                    connection,
                    "o/r",
                    2,
                    "second",
                    now=NOW + timedelta(days=30),
                    catalog=["Alice"],
                )
        else:
            second = board.names.ensure_name(
                connection,
                "o/r",
                2,
                "second",
                now=NOW + timedelta(days=30),
                catalog=["Alice"],
            )
            assert first.id != second.id
            assert board.names.for_parent(connection, "o/r", 1).retired_at is not None
            assert (
                board.names.resolve_name(connection, "alice", catalog=["Alice"]).parent
                == 2
            )


def test_resume_preserves_name_until_it_is_reused(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction() as connection:
        first = board.names.ensure_name(
            connection, "o/r", 1, "first", now=NOW, catalog=["Alice", "Bob"]
        )
        board.names.retire_name(connection, "o/r", 1, now=NOW)
        resumed = board.names.ensure_name(
            connection,
            "O/R",
            1,
            "resumed",
            now=NOW + timedelta(days=1),
            catalog=["Alice", "Bob"],
        )
        assert (resumed.id, resumed.name) == (first.id, first.name)
        board.names.retire_name(connection, "o/r", 1, now=NOW + timedelta(days=1))
        board.names.ensure_name(
            connection,
            "o/r",
            2,
            "second",
            now=NOW + timedelta(days=31),
            catalog=["Alice", "Bob"],
        )
        resumed = board.names.ensure_name(
            connection,
            "o/r",
            1,
            "resumed",
            now=NOW + timedelta(days=31),
            catalog=["Alice", "Bob"],
        )
        assert resumed.name == "Bob"
        assert (
            board.names.resolve_name(
                connection, "Alice", catalog=["Alice", "Bob"]
            ).parent
            == 2
        )


def test_allocations_distinguish_initials_across_retirement_and_reuse(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction() as connection:
        assignments = [
            board.names.ensure_name(connection, "o/r", parent, None, now=NOW)
            for parent in range(1, 7)
        ]
        assert [item.name for item in assignments] == [
            "Aaron",
            "Barry",
            "Caleb",
            "Daisy",
            "Edith",
            "Faith",
        ]
        assert len({item.name[0] for item in assignments}) == 6
        board.names.retire_name(connection, "o/r", 1, now=NOW)
        interim = board.names.ensure_name(
            connection, "o/r", 7, None, now=NOW + timedelta(days=29)
        )
        assert interim.name == "Adam"
        board.names.retire_name(connection, "o/r", 7, now=NOW + timedelta(days=29))
        reused = board.names.ensure_name(
            connection, "o/r", 8, None, now=NOW + timedelta(days=30)
        )
        assert reused.name == assignments[0].name
        assert reused.id != assignments[0].id
        assert len({item.name[0] for item in [*assignments[1:], reused]}) == 6


def test_used_initials_are_balanced_with_catalog_order_as_tiebreaker(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    catalog = ["Aaron", "Adam", "Alice", "Barry", "Basil", "Beatrice"]
    with board.storage.Store(tmp_path / "board").transaction() as connection:
        allocated = [
            board.names.ensure_name(
                connection, "o/r", parent, None, now=NOW, catalog=catalog
            ).name
            for parent in range(1, 7)
        ]
        assert allocated == ["Aaron", "Barry", "Adam", "Basil", "Alice", "Beatrice"]
        with pytest.raises(board.errors.BoardError, match="exhausted"):
            board.names.ensure_name(
                connection, "o/r", 7, None, now=NOW, catalog=catalog
            )


def test_rename_preserves_assignment_and_reserves_old_names(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction() as connection:
        first = board.names.ensure_name(connection, "o/r", 1, "開発", now=NOW)
        renamed = board.names.rename_name(
            connection, "o/r", 1, now=NOW + timedelta(days=1), name="bARRY"
        )
        assert renamed == board.names.Assignment(
            first.id,
            "Barry",
            first.repo,
            first.parent,
            first.identifier,
            first.assigned_at,
            first.retired_at,
        )
        assert (
            board.names.rename_name(
                connection, "o/r", 1, now=NOW + timedelta(days=2), name="barry"
            )
            == renamed
        )
        assert connection.execute(
            "SELECT assignment_id,old_name,new_name,renamed_at FROM name_renames"
        ).fetchall() == [
            (
                first.id,
                first.name,
                renamed.name,
                board.names.timestamp(NOW + timedelta(days=1)),
            )
        ]
        second = board.names.ensure_name(connection, "o/r", 2, None, now=NOW)
        assert (
            second.name == "Adam"
        )  # Aaron remains reserved, despite having no live row.
        with pytest.raises(board.errors.BoardError, match="reserved"):
            board.names.rename_name(connection, "o/r", 2, now=NOW, name="aaron")
        # Returning to the same assignment's own historical name is safe.
        board.names.rename_name(connection, "o/r", 1, now=NOW, name="Aaron")
        board.names.retire_name(connection, "o/r", 1, now=NOW)
        with pytest.raises(board.errors.BoardError, match="exhausted"):
            board.names.ensure_name(
                connection,
                "o/r",
                3,
                None,
                now=NOW + timedelta(days=30),
                catalog=["Aaron", "Barry"],
            )
    with store.read() as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM name_assignments").fetchone()[0]
            == 2
        )
        assert (
            connection.execute("SELECT COUNT(*) FROM name_renames").fetchone()[0] == 2
        )


@pytest.mark.parametrize(
    "name", ["all", "ALL", "human", "UnknownName", "Barry", "barry"]
)
def test_rename_rejects_reserved_unknown_and_assigned_names(
    board: SimpleNamespace, tmp_path: Path, name: str
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction() as connection:
        for parent in (1, 2):
            board.names.ensure_name(connection, "o/r", parent, None, now=NOW)
    with pytest.raises(board.errors.BoardError), store.transaction() as connection:
        board.names.rename_name(connection, "o/r", 1, now=NOW, name=name)
    with store.read() as connection:
        assert board.names.for_parent(connection, "o/r", 1).name == "Aaron"
        assert (
            connection.execute("SELECT COUNT(*) FROM name_renames").fetchone()[0] == 0
        )


def test_automatic_rename_distinguishes_legacy_initials_and_retains_ids(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    with board.storage.Store(tmp_path / "board").transaction() as connection:
        previous = [
            board.names.ensure_name(
                connection, "o/r", parent, None, now=NOW, catalog=[name]
            )
            for parent, name in enumerate(("Aaron", "Adrian", "Aidan", "Alan"), 1)
        ]
        renamed = [
            board.names.rename_name(connection, "o/r", parent, now=NOW)
            for parent in range(1, 5)
        ]
        assert [item.name for item in renamed] == ["Barry", "Caleb", "Daisy", "Edith"]
        assert [item.id for item in previous] == [item.id for item in renamed]
        assert len({item.name[0] for item in renamed}) == 4


def test_rename_waits_for_retired_name_reuse_delay(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    with board.storage.Store(tmp_path / "board").transaction() as connection:
        first = board.names.ensure_name(connection, "o/r", 1, None, now=NOW)
        second = board.names.ensure_name(connection, "o/r", 2, None, now=NOW)
        board.names.retire_name(connection, "o/r", 2, now=NOW)
        with pytest.raises(board.errors.BoardError, match="awaiting reuse"):
            board.names.rename_name(
                connection, "o/r", 1, name=second.name, now=NOW + timedelta(days=29)
            )
        renamed = board.names.rename_name(
            connection, "o/r", 1, name=second.name, now=NOW + timedelta(days=30)
        )
        assert renamed.id == first.id and renamed.name == second.name


def test_rename_failure_rolls_back_history_and_name_together(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction() as connection:
        first = board.names.ensure_name(connection, "o/r", 1, None, now=NOW)
        connection.execute(
            "CREATE TRIGGER reject_rename BEFORE UPDATE OF name ON name_assignments "
            "BEGIN SELECT RAISE(ABORT, 'injected rename failure'); END"
        )
    with pytest.raises(board.errors.BoardError), store.transaction() as connection:
        board.names.rename_name(connection, "o/r", 1, now=NOW)
    with store.read() as connection:
        assert board.names.for_parent(connection, "o/r", 1) == first
        assert (
            connection.execute("SELECT COUNT(*) FROM name_renames").fetchone()[0] == 0
        )


def test_original_parent_cannot_resume_a_reused_then_renamed_name(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    with board.storage.Store(tmp_path / "board").transaction() as connection:
        original = board.names.ensure_name(connection, "o/r", 1, None, now=NOW)
        board.names.retire_name(connection, "o/r", 1, now=NOW)
        reused = board.names.ensure_name(
            connection, "o/r", 2, None, now=NOW + timedelta(days=30)
        )
        assert reused.name == original.name
        board.names.rename_name(
            connection, "o/r", 2, name="Barry", now=NOW + timedelta(days=31)
        )
        resumed = board.names.ensure_name(
            connection, "o/r", 1, None, now=NOW + timedelta(days=32)
        )
        assert resumed.name == "Adam" and resumed.id != original.id
        assert board.names.for_parent(connection, "o/r", 2).name == "Barry"
        assert board.names.resolve_name(connection, resumed.name).id == resumed.id


def test_rename_into_a_reused_name_uses_its_live_and_latest_retired_lifetime(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    with board.storage.Store(tmp_path / "board").transaction() as connection:
        first = board.names.ensure_name(connection, "o/r", 1, None, now=NOW)
        second = board.names.ensure_name(connection, "o/r", 2, None, now=NOW)
        board.names.retire_name(connection, "o/r", 2, now=NOW)
        board.names.rename_name(
            connection, "o/r", 1, name=second.name, now=NOW + timedelta(days=30)
        )
        assert first.id < second.id
        assert board.names.resolve_name(connection, second.name).id == first.id
        with pytest.raises(board.errors.BoardError, match="exhausted"):
            board.names.ensure_name(
                connection,
                "o/r",
                3,
                None,
                now=NOW + timedelta(days=30),
                catalog=[second.name],
            )
        board.names.retire_name(connection, "o/r", 1, now=NOW + timedelta(days=31))
        resumed = board.names.ensure_name(
            connection, "o/r", 2, None, now=NOW + timedelta(days=32)
        )
        assert resumed.name != second.name and resumed.id != second.id
        with pytest.raises(board.errors.BoardError, match="exhausted"):
            board.names.ensure_name(
                connection,
                "o/r",
                3,
                None,
                now=NOW + timedelta(days=60),
                catalog=[second.name],
            )
        reused = board.names.ensure_name(
            connection,
            "o/r",
            3,
            None,
            now=NOW + timedelta(days=61),
            catalog=[second.name],
        )
        assert reused.id not in {first.id, second.id}
        assert board.names.resolve_name(connection, second.name).id == reused.id


@pytest.fixture
def v2_store(board: SimpleNamespace, tmp_path: Path) -> SimpleNamespace:
    store = board.storage.Store(tmp_path / "board")
    store.directory.mkdir()
    stamp = board.names.timestamp(NOW)
    post_id = "0" * 32
    with sqlite3.connect(store.path) as connection:
        for migration in board.storage.MIGRATIONS[:2]:
            migration(connection)
        connection.execute("PRAGMA user_version=2")
        connection.executemany(
            "INSERT INTO name_assignments VALUES(?,?,?,?,?,?,?)",
            [
                (1, "Aaron", "o/r", 1, None, stamp, None),
                (2, "Adam", "o/r", 2, "開発", stamp, None),
            ],
        )
        connection.execute(
            "INSERT INTO posts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                post_id,
                stamp,
                1,
                "Aaron",
                "o/r",
                1,
                "question",
                0,
                "依存の確認",
                "確認してください。",
                None,
                post_id,
            ),
        )
        connection.execute(
            "INSERT INTO recipients VALUES(?,?,?,?,?,?,?,?)",
            (post_id, 2, "Adam", "o/r", 2, stamp, "accepted", stamp),
        )
        connection.execute(
            "INSERT INTO deliveries(post_id,assignment_id,idempotency_key,state) VALUES(?,?,?,?)",
            (post_id, 2, "kept-delivery-key", "pending"),
        )
        rows = {
            table: connection.execute(f"SELECT * FROM {table}").fetchall()
            for table in ("name_assignments", "posts", "recipients", "deliveries")
        }
        schema = connection.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
        ).fetchall()
    return SimpleNamespace(store=store, rows=rows, schema=schema)


def test_version_two_migration_preserves_assignments_posts_and_recipient_state(
    board: SimpleNamespace, v2_store: SimpleNamespace
) -> None:
    with (
        pytest.raises(board.errors.BoardError, match="migration"),
        v2_store.store.read(),
    ):
        pass
    v2_store.store.migrate_existing()
    with v2_store.store.transaction() as connection:
        assert (
            connection.execute("PRAGMA user_version").fetchone()[0]
            == board.storage.SCHEMA_VERSION
        )
        for table, rows in v2_store.rows.items():
            assert connection.execute(f"SELECT * FROM {table}").fetchall() == rows
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("SELECT * FROM name_renames").fetchall() == []
        renamed = board.names.rename_name(connection, "o/r", 2, now=NOW)
        assert renamed.id == 2 and renamed.name == "Barry"
        assert connection.execute("SELECT name FROM recipients").fetchone()[0] == "Adam"


def test_version_two_migration_failure_rolls_back_schema_version_and_rows(
    board: SimpleNamespace, v2_store: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    migration = board.storage.MIGRATIONS[2]

    def fail_after_schema(connection: sqlite3.Connection) -> None:
        migration(connection)
        raise RuntimeError("injected rename migration failure")

    monkeypatch.setattr(
        board.storage, "MIGRATIONS", (*board.storage.MIGRATIONS[:2], fail_after_schema)
    )
    with pytest.raises(RuntimeError, match="injected"):
        v2_store.store.migrate_existing()
    with sqlite3.connect(v2_store.store.path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2
        assert (
            connection.execute(
                "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
            ).fetchall()
            == v2_store.schema
        )
        for table, rows in v2_store.rows.items():
            assert connection.execute(f"SELECT * FROM {table}").fetchall() == rows


@pytest.fixture
def v3_store(board: SimpleNamespace, v2_store: SimpleNamespace) -> SimpleNamespace:
    with sqlite3.connect(v2_store.store.path) as connection:
        board.storage.MIGRATIONS[2](connection)
        connection.execute("PRAGMA user_version=3")
        board.names.rename_name(connection, "o/r", 2, now=NOW)
        rows = {
            table: connection.execute(f"SELECT * FROM {table}").fetchall()
            for table in (*v2_store.rows, "name_renames")
        }
        schema = connection.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
        ).fetchall()
    return SimpleNamespace(store=v2_store.store, rows=rows, schema=schema)


def test_version_three_migration_adds_reactions_without_changing_history(
    board: SimpleNamespace, v3_store: SimpleNamespace
) -> None:
    with (
        pytest.raises(board.errors.BoardError, match="migration"),
        v3_store.store.read(),
    ):
        pass
    v3_store.store.migrate_existing()
    with v3_store.store.read() as connection:
        assert (
            connection.execute("PRAGMA user_version").fetchone()[0]
            == board.storage.SCHEMA_VERSION
        )
        for table, rows in v3_store.rows.items():
            assert connection.execute(f"SELECT * FROM {table}").fetchall() == rows
        assert connection.execute("SELECT * FROM reactions").fetchall() == []
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_version_three_migration_failure_rolls_back_reactions_and_version(
    board: SimpleNamespace, v3_store: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    migration = board.storage.MIGRATIONS[3]

    def fail_after_schema(connection: sqlite3.Connection) -> None:
        migration(connection)
        raise RuntimeError("injected reactions migration failure")

    monkeypatch.setattr(
        board.storage, "MIGRATIONS", (*board.storage.MIGRATIONS[:3], fail_after_schema)
    )
    with pytest.raises(RuntimeError, match="injected"):
        v3_store.store.migrate_existing()
    with sqlite3.connect(v3_store.store.path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 3
        assert (
            connection.execute(
                "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
            ).fetchall()
            == v3_store.schema
        )
        for table, rows in v3_store.rows.items():
            assert connection.execute(f"SELECT * FROM {table}").fetchall() == rows


@pytest.fixture
def v4_store(board: SimpleNamespace, v3_store: SimpleNamespace) -> SimpleNamespace:
    with sqlite3.connect(v3_store.store.path) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        board.storage.MIGRATIONS[3](connection)
        connection.execute("PRAGMA user_version=4")
        root = v3_store.rows["posts"][0]
        reply = list(root)
        reply[0], reply[6], reply[10] = "1" * 32, "reply", root[0]
        connection.execute("INSERT INTO posts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", reply)
        connection.executemany(
            "INSERT INTO reactions VALUES(?,?,?,?,?)",
            [
                (root[0], "parent", 2, "+1", board.names.timestamp(NOW)),
                (reply[0], "human", None, "eyes", board.names.timestamp(NOW)),
            ],
        )
        rows = {
            table: connection.execute(f"SELECT * FROM {table}").fetchall()
            for table in (*v3_store.rows, "reactions")
        }
        schema = connection.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
        ).fetchall()
    return SimpleNamespace(store=v3_store.store, rows=rows, schema=schema)


def test_version_four_migration_preserves_thread_graph_reactions_and_history(
    board: SimpleNamespace, v4_store: SimpleNamespace
) -> None:
    v4_store.store.migrate_existing()
    with v4_store.store.read() as connection:
        assert (
            connection.execute("PRAGMA user_version").fetchone()[0]
            == board.storage.SCHEMA_VERSION
        )
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        for table, rows in v4_store.rows.items():
            assert connection.execute(f"SELECT * FROM {table}").fetchall() == rows
    with v4_store.store.read() as connection:
        assert connection.execute("SELECT COUNT(*) FROM posts").fetchone()[0] == 2


def test_version_five_migration_accepts_agy_and_keeps_existing_delivery_history(
    board: SimpleNamespace, v4_store: SimpleNamespace
) -> None:
    root, reply = (row[0] for row in v4_store.rows["posts"])
    with sqlite3.connect(v4_store.store.path) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        board.storage.MIGRATIONS[4](connection)
        connection.execute("PRAGMA user_version=5")
        connection.execute(
            "UPDATE deliveries SET engine='codex', state='notified', attempts=1, notified_at=? "
            "WHERE post_id=?",
            (board.names.timestamp(NOW), root),
        )
        connection.execute(
            "INSERT INTO recipients(post_id,name) VALUES (?, 'human')", (root,)
        )
        connection.execute(
            "INSERT INTO deliveries(post_id,idempotency_key,state) "
            "VALUES (?, 'human-delivery', 'available')",
            (root,),
        )
        connection.execute(
            "INSERT INTO recipients(post_id,assignment_id,name,repo,parent) "
            "VALUES (?,2,'Barry','o/r',2)",
            (reply,),
        )
        rows = connection.execute("SELECT * FROM deliveries ORDER BY state").fetchall()
        auxiliaries = connection.execute(
            "SELECT name,sql FROM sqlite_master WHERE tbl_name='deliveries' "
            "AND type IN ('index','trigger') AND sql IS NOT NULL ORDER BY name"
        ).fetchall()

    v4_store.store.migrate_existing()
    with v4_store.store.transaction() as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (
            board.storage.SCHEMA_VERSION,
        )
        assert (
            connection.execute("SELECT * FROM deliveries ORDER BY state").fetchall()
            == rows
        )
        assert (
            connection.execute(
                "SELECT name,sql FROM sqlite_master WHERE tbl_name='deliveries' "
                "AND type IN ('index','trigger') AND sql IS NOT NULL ORDER BY name"
            ).fetchall()
            == auxiliaries
        )
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        connection.execute(
            "INSERT INTO deliveries(post_id,assignment_id,idempotency_key,engine,state,reason) "
            "VALUES (?,2,'agy-delivery','agy','pending','awaiting_hook')",
            (reply,),
        )
        with pytest.raises(sqlite3.IntegrityError, match="history is append-only"):
            connection.execute("DELETE FROM deliveries WHERE post_id=?", (reply,))


def test_human_migration_failure_rolls_back_the_complete_graph(
    board: SimpleNamespace, v4_store: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    migration = board.storage.MIGRATIONS[4]

    def fail_after_rebuild(connection: sqlite3.Connection) -> None:
        migration(connection)
        raise RuntimeError("injected human migration failure")

    monkeypatch.setattr(
        board.storage, "MIGRATIONS", (*board.storage.MIGRATIONS[:4], fail_after_rebuild)
    )
    with pytest.raises(RuntimeError, match="injected"):
        v4_store.store.migrate_existing()
    with sqlite3.connect(v4_store.store.path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 4
        assert (
            connection.execute(
                "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
            ).fetchall()
            == v4_store.schema
        )
        for table, rows in v4_store.rows.items():
            assert connection.execute(f"SELECT * FROM {table}").fetchall() == rows


def test_private_permissions_wal_and_rollback(
    board: SimpleNamespace, tmp_path: Path
) -> None:
    store = board.storage.Store(tmp_path / "board")
    previous_mask = os.umask(0)
    try:
        with store.transaction() as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert connection.execute("PRAGMA user_version").fetchone() == (
                board.storage.SCHEMA_VERSION,
            )
            assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            board.names.ensure_name(connection, "o/r", 1, "first", now=NOW)
            assert store.directory.stat().st_mode & 0o777 == 0o700
            for file in store.directory.iterdir():
                assert file.stat().st_mode & 0o777 == 0o600
    finally:
        os.umask(previous_mask)
    with pytest.raises(RuntimeError), store.transaction() as connection:
        board.names.ensure_name(connection, "o/r", 2, "rolled back", now=NOW)
        raise RuntimeError("abort transaction")
    with store.read() as connection:
        assert board.names.for_parent(connection, "o/r", 1) is not None
        assert board.names.for_parent(connection, "o/r", 2) is None
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM name_assignments")


def test_parallel_processes_allocate_unique_ordered_names(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    script = """from board.storage import Store, directory
from board.names import ensure_name
from datetime import datetime, UTC
import os, sys
with Store(directory(os.environ)).transaction() as c:
    value = ensure_name(c, 'o/r', int(sys.argv[1]), 'parallel', now=datetime.now(UTC))
print(value.name)
"""

    def allocate(parent: int) -> str:
        result = subprocess.run(
            [sys.executable, "-c", script, str(parent)],
            env=parent_env.env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert result.returncode == 0, "parallel allocation failed"
        return result.stdout.strip()

    with ThreadPoolExecutor(max_workers=4) as pool:
        names = list(pool.map(allocate, range(1, 9)))
    assert len(set(names)) == 8
    assert len({name[0] for name in names}) == 8
    assert set(names) == {
        "Aaron",
        "Barry",
        "Caleb",
        "Daisy",
        "Edith",
        "Faith",
        "Gabriel",
        "Hamish",
    }


def test_version_migration_is_atomic_and_unknown_or_corrupt_is_not_replaced(
    board: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction() as connection:
        board.names.ensure_name(connection, "o/r", 1, "kept", now=NOW)
    base_version = board.storage.SCHEMA_VERSION
    # Exercise the generic activation path independently of the explicit v8
    # session migration, which also requires the parent index.
    monkeypatch.setattr(board.storage, "SESSION_SCHEMA_VERSION", -1)

    def posting_schema(connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE extension_witness(id INTEGER PRIMARY KEY, sender INTEGER REFERENCES name_assignments(id))"
        )

    monkeypatch.setattr(
        board.storage, "MIGRATIONS", (*board.storage.MIGRATIONS, posting_schema)
    )
    monkeypatch.setattr(board.storage, "SCHEMA_VERSION", base_version + 1)
    with pytest.raises(board.errors.BoardError, match="migration"), store.read():
        pass
    before = store.path.read_bytes()
    with (
        pytest.raises(board.errors.SchemaMigrationRequired, match="runtime activation"),
        store.transaction(),
    ):
        pytest.fail("normal write started on the old schema")
    assert store.path.read_bytes() == before
    store.migrate_existing()
    with store.transaction() as connection:
        assert (
            connection.execute("PRAGMA user_version").fetchone()[0] == base_version + 1
        )
        assert board.names.for_parent(connection, "o/r", 1).identifier == "kept"
        connection.execute("INSERT INTO extension_witness(sender) VALUES(1)")

    def broken_schema(connection: sqlite3.Connection) -> None:
        connection.execute("CREATE TABLE should_rollback(id INTEGER)")
        raise RuntimeError("migration interrupted")

    monkeypatch.setattr(
        board.storage, "MIGRATIONS", (*board.storage.MIGRATIONS, broken_schema)
    )
    monkeypatch.setattr(board.storage, "SCHEMA_VERSION", base_version + 2)
    with pytest.raises(RuntimeError):
        store.migrate_existing()
    with sqlite3.connect(store.path) as connection:
        assert (
            connection.execute("PRAGMA user_version").fetchone()[0] == base_version + 1
        )
        assert (
            connection.execute(
                "SELECT name FROM sqlite_master WHERE name='should_rollback'"
            ).fetchall()
            == []
        )
        connection.execute("PRAGMA user_version=999")
    original = store.path.read_bytes()
    with pytest.raises(board.errors.BoardError, match="unknown"), store.transaction():
        pass
    assert store.path.read_bytes() == original


def test_older_writer_with_schema_guard_rejects_write_after_migration(
    board: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = board.storage.Store(tmp_path / "board")
    with store.transaction():
        pass
    connect = store._connect
    old_version = board.storage.SCHEMA_VERSION
    session_version = board.storage.SESSION_SCHEMA_VERSION
    monkeypatch.setattr(board.storage, "SESSION_SCHEMA_VERSION", -1)

    def after_schema_lock(*, create: bool) -> sqlite3.Connection:
        # The older writer uses this release's Store, including its guard
        # after BEGIN IMMEDIATE. A later generation commits before that BEGIN.
        connection: sqlite3.Connection = connect(create=create)
        with monkeypatch.context() as newer:
            newer.setattr(board.storage, "SESSION_SCHEMA_VERSION", session_version)
            board.storage.Store(store.directory).migrate_sessions({})
        return connection

    monkeypatch.setattr(store, "_connect", after_schema_lock)
    with (
        pytest.raises(board.errors.BoardError, match="unknown board schema version"),
        store.transaction() as connection,
    ):
        board.names.ensure_name(connection, "o/r", 1, "old writer", now=NOW)
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (
            old_version + 1,
        )
        assert connection.execute(
            "SELECT count(*) FROM name_assignments"
        ).fetchone() == (0,)


@pytest.mark.parametrize("contents", [b"broken sqlite database", b""])
def test_corrupt_or_unversioned_storage_is_preserved(
    board: SimpleNamespace, parent_env: ParentEnv, contents: bytes
) -> None:
    store = board.storage.Store(board.storage.directory(parent_env.env))
    store.directory.mkdir(parents=True)
    store.path.write_bytes(contents)
    result = parent_env.cli("register", ok=None)
    assert result.returncode == 1
    data = json.loads(result.stdout)
    assert data["parent_action_applied"] is True
    assert data["assignment"] == "active"
    assert data["board_sync"]["status"] == "error"
    assert store.path.read_bytes() == contents
    response = run_board(parent_env.env, "whoami")
    assert response.returncode == 2
    assert response.stdout == ""
    private_output_absent(
        result.stdout + result.stderr + response.stderr, parent_env.env
    )


def test_unknown_version_cli_exit_and_non_destructive_rejection(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    parent_env.cli("register")
    store = board.storage.Store(board.storage.directory(parent_env.env))
    with sqlite3.connect(store.path) as connection:
        connection.execute("PRAGMA user_version=999")
    original = store.path.read_bytes()
    response = run_board(parent_env.env, "agents")
    assert response.returncode == 2
    assert "unknown board schema version" in response.stderr
    assert response.stdout == ""
    assert store.path.read_bytes() == original


def test_parent_lifecycle_names_and_board_failure_recovery(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    p = parent_env
    first = json.loads(p.cli("register").stdout)["board_sync"]
    assert first["status"] == "assigned"
    assert json.loads(p.cli("register").stdout)["board_sync"]["status"] == "retained"
    assert json.loads(run_board(p.env, "whoami").stdout)["name"] == first["name"]
    for action in ("release", "handoff"):
        result = p.cli(action, "--note-file", p.note())
        assert json.loads(result.stdout)["board_sync"]["name"] == first["name"]
        assert json.loads(run_board(p.env, "agents").stdout) == {"agents": []}
        assert run_board(p.env, "whoami").returncode == 2
        p.cli("register") if action == "release" else p.cli(
            "handoff", "--accept", "--note-file", p.note()
        )
    second = {"CLAUDE_CODE_SESSION_ID": "private-second-parent-owner"}
    p.cli("handoff", "--note-file", p.note())
    accepted = p.cli("handoff", "--accept", "--note-file", p.note(), extra=second)
    assert json.loads(accepted.stdout)["board_sync"]["name"] == first["name"]
    assert run_board(p.env, "whoami").returncode == 2
    assert (
        json.loads(run_board({**p.env, **second}, "whoami").stdout)["name"]
        == first["name"]
    )
    ended = end_after_verified_merge(p, extra=second)
    assert json.loads(ended.stdout)["board_sync"]["status"] == "retired"
    with board.storage.Store(board.storage.directory(p.env)).read() as connection:
        assert board.names.for_parent(connection, "o/r", 1).retired_at is not None
    p.cli("register", parent="2")
    with board.storage.Store(board.storage.directory(p.env)).read() as connection:
        assert board.names.for_parent(connection, "o/r", 2).name != first["name"]


def test_renamed_assignment_survives_parent_sync_and_handoff(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    p = parent_env
    first = json.loads(p.cli("register").stdout)["board_sync"]["name"]
    result = run_board(p.env, "rename", "--parent", "1")
    assert result.returncode == 0, result.stderr
    renamed = json.loads(result.stdout)
    assert renamed["old_name"] == first
    assert renamed["new_name"][0] != first[0]
    assert renamed["display_sync"]["status"] == "not_configured"
    assert json.loads(p.cli("reconcile", "--repair-progress").stdout)["board_sync"]["name"] == renamed["new_name"]
    p.cli("handoff", "--note-file", p.note())
    accepted = p.cli(
        "handoff",
        "--accept",
        "--note-file",
        p.note(),
        extra={"CLAUDE_CODE_SESSION_ID": "replacement-parent"},
    )
    assert json.loads(accepted.stdout)["board_sync"]["name"] == renamed["new_name"]
    with board.storage.Store(board.storage.directory(p.env)).read() as connection:
        assert (
            board.names.for_parent(connection, "o/r", 1).id == renamed["assignment_id"]
        )


def test_v8_handoff_retires_predecessor_even_when_title_lookup_fails(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    p = parent_env
    p.cli("register")
    store = board.storage.Store(board.storage.directory(p.env))
    store.migrate_sessions(board.service.registry(p.env))
    predecessor = f"claude:{p.env['CLAUDE_CODE_SESSION_ID']}"
    with store.read() as connection:
        original = board.names.for_session(connection, predecessor)
    assert original is not None
    note = p.note()
    p.cli("handoff", "--note-file", note)
    with store.read() as connection:
        assert board.names.by_id(connection, original.id).retired_at is None

    # The authority operation uses real CLI wiring and fake gh. Fail only the
    # board's metadata callback, after the new owner has been committed.
    script = """
from board import service
from parent.cli_impl import main

class TitleFailure:
    def __init__(self, repo):
        pass

    def issue(self, number):
        raise OSError('fixture title lookup failure')

service.GitHub = TitleFailure
raise SystemExit(main())
"""
    env = {**p.env, "CLAUDE_CODE_SESSION_ID": "replacement-owner-private"}
    accepted = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "--repo",
            "o/r",
            "--parent",
            "1",
            "handoff",
            "--accept",
            "--summary",
            "引継ぎ先の要約",
            "--note-file",
            note,
        ],
        cwd=p.repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert accepted.returncode == 1, accepted.stderr
    result = json.loads(accepted.stdout)
    assert result["parent_action_applied"] is True
    assert result["board_sync"]["status"] == "error"
    assert "GitHub title/label lookup failed" in result["board_sync"]["error"]
    owners = board.service.registry(env)
    assert owners["o/r#1"]["session"] == "claude:replacement-owner-private"
    assert owners["o/r#1"]["status"] == "active"
    with store.read() as connection:
        assert board.names.by_id(connection, original.id).retired_at is not None
        assert board.names.for_session(connection, owners["o/r#1"]["session"]) is None


@pytest.mark.parametrize(
    "condition", ["missing", "ambiguous", "ended", "retired", "unassigned"]
)
def test_rename_requires_an_unambiguous_registered_live_name(
    board: SimpleNamespace, labels: Labels, condition: str
) -> None:
    store = board.storage.Store(board.storage.directory(labels.env))
    with store.transaction() as connection:
        if condition != "unassigned":
            board.names.ensure_name(connection, "o/r", 42, None, now=NOW)
        if condition == "retired":
            board.names.retire_name(connection, "o/r", 42, now=NOW)
        before = list(connection.iterdump())
    if condition == "ambiguous":
        labels.set_registry(
            {
                "o/r#42": labels.owner(),
                "other/repo#42": labels.owner(identity="codex:other-parent"),
            }
        )
    elif condition in {"missing", "ended"}:
        labels.set_registry(
            {} if condition == "missing" else {"o/r#42": labels.owner(status="ended")}
        )
    registry = labels.registry.read_bytes()
    result = run_board(labels.env, "rename", "--parent", "42")
    assert result.returncode == 2
    assert not result.stdout
    private_output_absent(result.stderr, labels.env)
    with store.read() as connection:
        assert list(connection.iterdump()) == before
    assert labels.registry.read_bytes() == registry
    assert labels.mutations() == []


def add_unnamed_parents(p: ParentEnv) -> Path:
    """Model registered peers whose sessions have never run board synchronization."""
    path = (
        Path(p.env["XDG_STATE_HOME"])
        / "tennis-lab-agents/parent-sessions/registry.json"
    )
    registry = json.loads(path.read_text())
    github = p.state()
    for parent, status in (
        (2, "active"),
        (3, "active"),
        (4, "released"),
        (5, "handoff_pending"),
        (6, "ended"),
    ):
        registry["parents"][f"o/r#{parent}"] = {
            "session": f"claude:private-stopped-owner-{parent}",
            "status": status,
            "generation": 4,
            "tasks": {},
            "reviews": [],
            "extension": {"preserved": True},
        }
        github["issues"][str(parent)] = {
            **github["issues"]["1"],
            "id": 10000 + parent,
            "number": parent,
            "title": f"[待機{parent}] 担当中のタスク",
        }
    # Standalone peers receive a name, with no inferred identifier.
    github["issues"]["3"].update(title="単独のタスク", labels=[])
    p.save(github)
    path.write_text(json.dumps(registry))
    return path


@pytest.mark.parametrize(
    "action", ["register", "reconcile", "repair-progress", "release", "ended", "handoff", "accept"]
)
def test_parent_actions_name_all_unnamed_active_peers_without_changing_ownership(
    board: SimpleNamespace, parent_env: ParentEnv, action: str
) -> None:
    p = parent_env
    own = json.loads(p.cli("register").stdout)["board_sync"]
    if action == "accept":
        p.cli("handoff", "--note-file", p.note())
    path = add_unnamed_parents(p)
    peers_before = json.loads(path.read_text())["parents"]
    github_before = p.state()
    args = {
        "repair-progress": ["reconcile", "--repair-progress"],
        "release": ["release", "--note-file", p.note()],
        "handoff": ["handoff", "--note-file", p.note()],
        "accept": ["handoff", "--accept", "--note-file", p.note()],
    }.get(action, [action])
    result = end_after_verified_merge(p) if action == "ended" else p.cli(*args)
    data = json.loads(result.stdout)
    assert data["parent_action_applied"] is True
    assert data["board_sync"]["name"] == own["name"]
    additional = data["board_sync"]["additional_parents"]
    assert [row["parent"] for row in additional] == [2, 3]
    assert all(row["status"] == "assigned" for row in additional)
    with board.storage.Store(board.storage.directory(p.env)).read() as connection:
        for parent in (2, 3):
            assignment = board.names.for_parent(connection, "o/r", parent)
            assert assignment is not None and assignment.retired_at is None
            assert assignment.identifier == ("待機2" if parent == 2 else None)
        for parent in (4, 5, 6):
            assert board.names.for_parent(connection, "o/r", parent) is None
    after = json.loads(path.read_text())["parents"]
    for parent in range(2, 7):
        assert after[f"o/r#{parent}"] == peers_before[f"o/r#{parent}"]
        assert p.state()["issues"][str(parent)] == github_before["issues"][str(parent)]
        assert str(parent) not in p.state()["comments"]
    private_output_absent(result.stdout + result.stderr, p.env)
    assert all(row["session"] not in result.stdout for row in peers_before.values())


def test_peer_sync_fetches_metadata_without_registry_or_board_write_locks(
    board: SimpleNamespace, parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    p.cli("register")
    path = add_unnamed_parents(p)
    before = path.read_bytes()
    store = board.storage.Store(board.storage.directory(p.env))
    fetched = []

    def fetch(_github: object, number: int) -> dict[str, object]:
        fetched.append(number)
        with sqlite3.connect(store.path, timeout=0) as writer:
            writer.execute("BEGIN IMMEDIATE")
        with (path.parent / "registry.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return cast(dict[str, object], p.state()["issues"][str(number)])

    monkeypatch.setattr(board.service.GitHub, "issue", fetch)
    result = board.service.sync_parent(p.env, "o/r", 1)
    assert result["status"] == "retained"
    assert fetched == [1, 2, 3]
    assert path.read_bytes() == before
    fetched.clear()
    board.service.sync_parent(p.env, "o/r", 1)
    assert fetched == [1]  # Named peers need no further metadata lookup.


@pytest.mark.parametrize("change", ["session", "status", "generation", "removed"])
def test_peer_sync_rechecks_ownership_and_continues_after_a_changed_peer(
    board: SimpleNamespace,
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    p = parent_env
    p.cli("register")
    path = add_unnamed_parents(p)

    def fetch(_github: object, number: int) -> dict[str, object]:
        if number == 2:
            data = json.loads(path.read_text())
            if change == "removed":
                del data["parents"]["o/r#2"]
            else:
                data["parents"]["o/r#2"][change] = {
                    "session": "claude:private-replacement-owner",
                    "status": "ended",
                    "generation": 5,
                }[change]
            path.write_text(json.dumps(data))
        return cast(dict[str, object], p.state()["issues"][str(number)])

    monkeypatch.setattr(board.service.GitHub, "issue", fetch)
    result = board.service.sync_parent(p.env, "o/r", 1)
    assert result["status"] == "error"
    failed, assigned = result["additional_parents"]
    assert failed["parent"] == 2 and failed["status"] == "error"
    assert "assignment changed" in failed["error"]
    assert assigned["parent"] == 3 and assigned["status"] == "assigned"
    with board.storage.Store(board.storage.directory(p.env)).read() as connection:
        assert board.names.for_parent(connection, "o/r", 2) is None
        assert board.names.for_parent(connection, "o/r", 3) is not None
    private_output_absent(json.dumps(result), p.env)


def test_peer_lookup_failure_is_explicit_and_broadcast_remains_atomic(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    p = parent_env
    p.cli("register")
    path = add_unnamed_parents(p)
    before = path.read_bytes()
    response = p.cli(
        "register", ok=None, extra={"PARENT_FAIL_GET_PATH": "repos/o/r/issues/2"}
    )
    result = json.loads(response.stdout)
    assert response.returncode == 1 and result["parent_action_applied"] is True
    assert result["display_sync"]["status"] == "not_configured"
    assert result["board_sync"]["status"] == "error"
    failed, assigned = result["board_sync"]["additional_parents"]
    assert failed["parent"] == 2 and failed["status"] == "error"
    assert "GitHub title/label lookup failed" in failed["error"]
    assert assigned["parent"] == 3 and assigned["status"] == "assigned"
    assert run_board(p.env, "whoami").returncode == 0
    assert path.read_bytes() == before
    blocked = run_board(
        p.env,
        "post",
        "--to",
        "all",
        "--kind",
        "info",
        "--subject",
        "共有",
        "--body-file",
        p.note("全員に共有します。"),
    )
    assert blocked.returncode == 2 and blocked.stdout == ""
    # None of these registrations has a confirmed running Herdr conversation.
    assert "post requires at least one recipient" in blocked.stderr
    with board.storage.Store(board.storage.directory(p.env)).read() as connection:
        for table in ("posts", "recipients", "deliveries"):
            assert connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (
                0,
            )
    private_output_absent(response.stdout + response.stderr + blocked.stderr, p.env)
    repaired = json.loads(p.cli("register").stdout)["board_sync"]
    assert repaired["status"] == "retained"
    assert repaired["additional_parents"][0]["parent"] == 2
    assert repaired["additional_parents"][0]["status"] == "assigned"


def test_concurrent_peer_sync_preserves_unique_names_and_registry(
    board: SimpleNamespace, parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    p.cli("register")
    path = add_unnamed_parents(p)
    before = path.read_bytes()
    monkeypatch.setattr(
        board.service.GitHub,
        "issue",
        lambda _github, number: p.state()["issues"][str(number)],
    )
    peer_env = {**p.env, "CLAUDE_CODE_SESSION_ID": "private-stopped-owner-2"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(board.service.sync_parent, env, "o/r", parent)
            for env, parent in ((p.env, 1), (peer_env, 2))
        ]
        assert all(future.result()["status"] != "error" for future in futures)
    assert path.read_bytes() == before
    with board.storage.Store(board.storage.directory(p.env)).read() as connection:
        rows = connection.execute(
            "SELECT name, parent FROM name_assignments"
        ).fetchall()
    assert len(rows) == len({name for name, _parent in rows}) == 3
    assert {parent for _name, parent in rows} == {1, 2, 3}


@pytest.mark.parametrize(
    ("title", "labelled"),
    [("人間が作成した単独タスク", False), ("[Bug] 単独タスク", True)],
)
def test_standalone_parent_has_a_name_and_null_identifier(
    board: SimpleNamespace, parent_env: ParentEnv, title: str, labelled: bool
) -> None:
    p = parent_env
    state = p.state()
    state["issues"]["1"].update(
        title=title,
        labels=[{"name": "bug"}]
        + ([{"name": p.formats.STANDALONE_LABEL}] if labelled else []),
        body="単独タスクを実装する。",
    )
    p.save(state)
    first = json.loads(p.cli("register").stdout)["board_sync"]
    assert first["status"] == "assigned"
    store = board.storage.Store(board.storage.directory(p.env))
    with store.read() as connection:
        assignment = board.names.for_parent(connection, "o/r", 1)
        assert assignment.identifier is None
        assert assignment.public()["identifier"] is None
        assert board.names.resolve_name(connection, first["name"]) == assignment
    roster = run_board(p.env, "agents")
    assert roster.returncode == 0
    assert json.loads(roster.stdout)["agents"] == []  # No confirmed Herdr session.
    identity = run_board(p.env, "whoami")
    assert identity.returncode == 0
    assert json.loads(identity.stdout)["name"] == first["name"]
    # Promotion to a parent and back keeps the assignment, updating only metadata.
    for role_labels, title, identifier in (
        ([{"name": "issue:parent"}], "[開発] 親に移行", "開発"),
        (
            [{"name": "bug"}]
            + ([{"name": p.formats.STANDALONE_LABEL}] if labelled else []),
            "単独タスクに戻す",
            None,
        ),
    ):
        state = p.state()
        state["issues"]["1"].update(title=title, labels=role_labels)
        p.save(state)
        assert (
            json.loads(p.cli("register").stdout)["board_sync"]["status"] == "retained"
        )
        with store.read() as connection:
            updated = board.names.for_parent(connection, "o/r", 1)
            assert updated.id == assignment.id
            assert updated.identifier == identifier
    private_output_absent(roster.stdout + identity.stdout, p.env)


@pytest.mark.parametrize(
    "title", ["識別名のない親", "[閉じていない親", "[開発 #2] 自身の識別名がない親"]
)
def test_malformed_parent_title_is_not_treated_as_standalone(
    board: SimpleNamespace, parent_env: ParentEnv, title: str
) -> None:
    p = parent_env
    state = p.state()
    state["issues"]["1"]["title"] = title
    p.save(state)
    result = p.cli("register", ok=None)
    assert result.returncode == 1
    data = json.loads(result.stdout)
    assert data["parent_action_applied"] is True
    assert data["board_sync"]["status"] == "error"
    store = board.storage.Store(board.storage.directory(p.env))
    if store.path.exists():
        with store.read() as connection:
            assert board.names.for_parent(connection, "o/r", 1) is None
    assert run_board(p.env, "whoami").returncode == 2
    private_output_absent(result.stdout + result.stderr, p.env)


def test_sync_fetches_issue_without_holding_board_write_lock(
    board: SimpleNamespace, parent_env: ParentEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = parent_env
    first = json.loads(p.cli("register").stdout)["board_sync"]
    store = board.storage.Store(board.storage.directory(p.env))

    def fetch(_github: object, number: int) -> dict[str, object]:
        assert number == 1
        # Another writer must be able to acquire the lock during GitHub I/O.
        with sqlite3.connect(store.path, timeout=0) as writer:
            writer.execute("BEGIN IMMEDIATE")
        return {"title": "[同期後] 親", "labels": [{"name": "issue:parent"}]}

    monkeypatch.setattr(board.service.GitHub, "issue", fetch)
    result = board.service.sync_parent(p.env, "o/r", 1)
    assert result["status"] == "retained"
    assert result["name"] == first["name"]
    with store.read() as connection:
        assert board.names.for_parent(connection, "o/r", 1).identifier == "同期後"


@pytest.mark.parametrize("change", ["session", "status", "generation", "removed"])
def test_sync_rejects_assignment_changes_during_github_fetch(
    board: SimpleNamespace,
    parent_env: ParentEnv,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    p = parent_env
    p.cli("register")
    store = board.storage.Store(board.storage.directory(p.env))
    with store.read() as connection:
        original = board.names.for_parent(connection, "o/r", 1)
    registry_path = (
        Path(p.env["XDG_STATE_HOME"])
        / "tennis-lab-agents/parent-sessions/registry.json"
    )

    def fetch(_github: object, number: int) -> dict[str, object]:
        assert number == 1
        state = json.loads(registry_path.read_text())
        if change == "removed":
            del state["parents"]["o/r#1"]
        else:
            state["parents"]["o/r#1"][change] = {
                "session": "claude:private-replacement-owner",
                "status": "ended",
                "generation": 2,
            }[change]
        registry_path.write_text(json.dumps(state))
        return {"title": "[同期後] 親", "labels": [{"name": "issue:parent"}]}

    monkeypatch.setattr(board.service.GitHub, "issue", fetch)
    with pytest.raises(board.errors.BoardError, match="assignment changed"):
        board.service.sync_parent(p.env, "o/r", 1)
    with store.read() as connection:
        assert board.names.for_parent(connection, "o/r", 1) == original


def test_name_failure_does_not_undo_parent_or_skip_display(
    parent_env: ParentEnv, board: SimpleNamespace
) -> None:
    p = parent_env
    store = board.storage.Store(board.storage.directory(p.env))
    with store.transaction() as connection:
        connection.execute("PRAGMA user_version=999")
    response = p.cli("register", ok=None)
    data = json.loads(response.stdout)
    assert response.returncode == 1
    assert data["parent_action_applied"] is True
    assert data["display_sync"]["status"] == "not_configured"
    assert data["board_sync"]["status"] == "error"
    assert json.loads(p.cli("status").stdout)["assignment"] == "active"
    with sqlite3.connect(store.path) as connection:
        connection.execute(f"PRAGMA user_version={board.storage.SCHEMA_VERSION}")
    repaired = p.cli("register")
    assert json.loads(repaired.stdout)["board_sync"]["status"] == "assigned"
    assert len(p.comments()) == 1
    assert not p.state()["comments"]["1"]


@pytest.mark.parametrize(
    "extra",
    [
        {"CLAUDE_CODE_SESSION_ID": ""},
        {"CODEX_SESSION_ID": "ambiguous-private"},
        {
            "CLAUDE_CODE_SESSION_ID": "",
            "CODEX_SESSION_ID": "root-private",
            "CODEX_THREAD_ID": "child-private",
        },
        {"CLAUDE_CODE_PARENT_SESSION_ID": "nested-private"},
        {"CLAUDE_CODE_AGENT_ID": "subagent-private"},
    ],
)
def test_shared_identity_rejection_precedes_state_or_network(
    parent_env: ParentEnv, extra: dict[str, str]
) -> None:
    p = parent_env
    for args in (("whoami",),):
        result = run_board({**p.env, **extra}, *args)
        assert result.returncode == 2
        private_output_absent(result.stdout + result.stderr, {**p.env, **extra})
    assert p.cli("register", ok=False, extra=extra).returncode == 2
    assert p.calls() == []
    assert not (Path(p.env["XDG_STATE_HOME"]) / "tennis-lab-agents/board").exists()


def test_codex_root_identity_and_unassigned_human_reading(
    parent_env: ParentEnv,
) -> None:
    env = {
        **parent_env.env,
        "CLAUDE_CODE_SESSION_ID": "",
        "CODEX_SESSION_ID": "private-codex-root",
        "CODEX_THREAD_ID": "private-codex-root",
    }
    parent_env.cli("register", extra=env)
    result = run_board(env, "whoami")
    assert result.returncode == 0
    assert json.loads(result.stdout)["parent"] == 1
    private_output_absent(result.stdout + result.stderr, env)
    env["CODEX_SESSION_ID"] = ""
    env["CODEX_THREAD_ID"] = ""
    assert run_board(env, "whoami").returncode == 2
    roster = run_board(env, "agents")
    assert roster.returncode == 0
    assert json.loads(roster.stdout)["agents"] == []


def prepare_roster(
    board: SimpleNamespace, labels: Labels, *, assign_names: bool = True
) -> tuple[str, str]:
    identities = ("claude:test-owner", "codex:private-second-owner")
    labels.set_registry(
        {
            "o/r#42": labels.owner(identity=identities[0]),
            "o/r#43": labels.owner(identity=identities[1]),
            "o/r#44": labels.owner(status="released", identity="claude:released-owner"),
            "o/r#45": labels.owner(
                status="handoff_pending", identity="codex:handoff-owner"
            ),
            "o/r#46": labels.owner(status="ended", identity="claude:ended-owner"),
        }
    )
    if assign_names:
        with board.storage.Store(
            board.storage.directory(labels.env)
        ).transaction() as connection:
            for number in (42, 43):
                board.names.ensure_name(
                    connection, "o/r", number, "開発" + str(number), now=NOW
                )
    owners = labels.registry.parent.parent / "herdr-labels/owners"
    for identity, terminal in zip(identities, ("term-a", "term-b"), strict=True):
        (owners / (board.service.owner_token(identity) + ".json")).write_text(
            json.dumps(
                {
                    "version": 1,
                    "scope": board.service.owner_token("/fake/herdr.sock"),
                    "terminal_id": terminal,
                }
            )
        )
    state = labels.read()
    for pane, identity, status in zip(
        ("w1:p1", "w1:p2"), identities, ("working", "idle"), strict=True
    ):
        state["panes"][pane].update(
            state=status, tokens={"tl_owner": board.service.owner_token(identity)}
        )
    state["panes"]["w1:child"] = {
        "pane_id": "w1:child",
        "terminal_id": "term-child",
        "agent": "codex",
        "state": "working",
    }
    labels.write(state)
    return identities


def test_roster_joins_only_active_parents_and_never_mutates_registry(
    board: SimpleNamespace, labels: Labels
) -> None:
    prepare_roster(board, labels)
    before = labels.registry.read_bytes()
    result = run_board(labels.env, "agents")
    assert result.returncode == 0, "roster command failed"
    entries = json.loads(result.stdout)["agents"]
    assert [(row["parent"], row["engine"], row["state"]) for row in entries] == [
        (42, "claude", "working"),
        (43, "codex", "idle"),
    ]
    assert all(
        row["unread_count"] == 0 and row["last_activity"] is None for row in entries
    )
    assert labels.registry.read_bytes() == before
    private_output_absent(result.stdout + result.stderr, labels.env)
    assert "term-a" not in result.stdout and "term-b" not in result.stdout
    assert all("report-metadata" not in call for call in labels.read()["calls"])


@pytest.mark.parametrize("database", ["missing", "empty", "mixed", "retired"])
def test_roster_includes_unassigned_active_parents(
    board: SimpleNamespace, labels: Labels, database: str
) -> None:
    prepare_roster(board, labels, assign_names=False)
    labels.set_registry(
        {
            "o/r#42": labels.owner(),
            "o/r#43": labels.owner(identity="codex:private-second-owner"),
        }
    )
    store = board.storage.Store(board.storage.directory(labels.env))
    if database != "missing":
        with store.transaction() as connection:
            if database in {"mixed", "retired"}:
                board.names.ensure_name(connection, "o/r", 42, "開発42", now=NOW)
            if database == "retired":
                board.names.ensure_name(connection, "o/r", 43, "開発43", now=NOW)
                board.names.retire_name(connection, "o/r", 43, now=NOW)
    before = labels.registry.read_bytes()
    result = run_board(labels.env, "agents")
    assert result.returncode == 0
    entries = json.loads(result.stdout)["agents"]
    assert [row["parent"] for row in entries] == [42, 43]
    if database in {"mixed", "retired"}:
        assert entries[0]["name"] == board.names.load_names()[0]
        assert entries[0]["name_status"] == "assigned"
        assert entries[0]["identifier"] == "開発42"
        entries = entries[1:]
    for entry in entries:
        assert entry["name"] is None
        assert entry["name_status"] == "unassigned"
        assert entry["identifier"] is None
        assert entry["unread_count"] == 0
        assert entry["last_activity"] is None
    response = run_board(
        {
            **labels.env,
            "CLAUDE_CODE_SESSION_ID": "",
            "CODEX_SESSION_ID": "private-second-owner",
            "CODEX_THREAD_ID": "private-second-owner",
        },
        "whoami",
    )
    assert response.returncode == 2
    assert response.stdout == ""
    assert labels.registry.read_bytes() == before
    assert store.path.exists() == (database != "missing")
    if database != "missing":
        with store.read() as connection:
            assignment = board.names.for_parent(connection, "o/r", 43)
            if database == "retired":
                assert assignment.retired_at is not None
            else:
                assert assignment is None
    private_output_absent(result.stdout + result.stderr + response.stderr, labels.env)
    assert "private-second-owner" not in result.stdout + response.stderr


@pytest.mark.parametrize("field", ["state", "agent_status"])
@pytest.mark.parametrize("status", ["idle", "working", "blocked", "done"])
def test_runtime_states_and_post_activity_boundary(
    board: SimpleNamespace,
    labels: Labels,
    status: str,
    field: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare_roster(board, labels)
    state = labels.read()
    state["panes"]["w1:p1"][field] = status
    labels.write(state)
    monkeypatch.setattr(
        board.activity,
        "summary",
        lambda connection, assignment_id: board.activity.Activity(
            3, True, NOW.isoformat()
        ),
    )
    entries = board.service.agents(labels.env)["agents"]
    assert entries[0]["state"] == status
    assert entries[0]["unread_count"] == 3
    assert entries[0]["last_activity"] == NOW.isoformat()


@pytest.mark.parametrize(
    "cause",
    [
        "missing_owner",
        "bad_owner",
        "other_scope",
        "replaced_terminal",
        "foreign_owner",
        "unavailable",
        "bad_runtime",
        "native_mismatch",
        "ended_runtime",
    ],
)
def test_unverified_sessions_are_excluded_and_runtime_errors_are_explicit(
    board: SimpleNamespace, labels: Labels, cause: str
) -> None:
    identities = prepare_roster(board, labels)
    owner_path = (
        labels.registry.parent.parent
        / "herdr-labels/owners"
        / (board.service.owner_token(identities[0]) + ".json")
    )
    state = labels.read()
    if cause == "missing_owner":
        owner_path.unlink()
    elif cause == "bad_owner":
        owner_path.write_text("not json")
    elif cause == "other_scope":
        owner = json.loads(owner_path.read_text())
        owner["scope"] = "other-server"
        owner_path.write_text(json.dumps(owner))
    elif cause == "replaced_terminal":
        state["panes"]["w1:p1"]["terminal_id"] = "new-terminal"
    elif cause == "foreign_owner":
        state["panes"]["w1:p1"]["tokens"]["tl_owner"] = "someone-else"
    elif cause == "bad_runtime":
        state["panes"]["w1:p1"]["state"] = "future-state"
    elif cause == "native_mismatch":
        state["panes"]["w1:p1"]["agent_session"] = {
            "agent": "claude",
            "kind": "id",
            "value": "private-replacement-session",
        }
    elif cause == "ended_runtime":
        root = labels.registry.parent.parent / "herdr-labels/panes"
        root.mkdir()
        key = board.service.owner_token(
            board.service.owner_token("/fake/herdr.sock") + ":term-a"
        )
        (root / (key + ".json")).write_text(
            json.dumps(
                {
                    "version": 1,
                    "owner": board.service.owner_token(identities[0]),
                    "state": "ended",
                }
            )
        )
    else:
        executable = Path(labels.env["PATH"].split(os.pathsep)[0]) / "herdr"
        executable.write_text("#!/bin/sh\necho 'private runtime details' >&2\nexit 3\n")
        executable.chmod(0o755)
    labels.write(state)
    result = run_board(labels.env, "agents")
    if cause in {"bad_owner", "unavailable"}:
        assert result.returncode == 2 and not result.stdout
        assert "private runtime details" not in result.stderr
        return
    assert result.returncode == 0
    assert [
        (row["parent"], row["state"]) for row in json.loads(result.stdout)["agents"]
    ] == [(43, "idle")]
    assert "private runtime details" not in result.stderr


@pytest.mark.parametrize(
    "argument",
    ["/private/invalid-command", "--sender=private-session", "--state=/private/state"],
)
def test_cli_argument_errors_do_not_echo_private_inputs(
    parent_env: ParentEnv, argument: str
) -> None:
    result = run_board(parent_env.env, "whoami", argument)
    assert result.returncode == 2
    assert argument not in result.stderr
    assert result.stdout == ""
    private_output_absent(result.stderr, parent_env.env)


@pytest.mark.parametrize("separator", ["/", "／"])
def test_parent_register_synchronizes_inline_identifier_lists(
    board: SimpleNamespace, parent_env: ParentEnv, separator: str
) -> None:
    p = parent_env
    identifier = f"`_state_dir`{separator}`_issue_lock`"
    state = p.state()
    state["issues"]["1"]["title"] = f"[{identifier}] 名前"
    p.save(state)

    synced = json.loads(p.cli("register").stdout)["board_sync"]
    assert synced["status"] == "assigned"
    store = board.storage.Store(board.storage.directory(p.env))
    with store.read() as connection:
        assignment = board.names.for_parent(connection, "o/r", 1)
        assert assignment.identifier == identifier
        assert assignment.name == synced["name"]


def test_public_identifier_rejects_private_id_or_path(parent_env: ParentEnv) -> None:
    p = parent_env
    for identifier in (
        p.env["CLAUDE_CODE_SESSION_ID"],
        "/private/identifier",
        "調査 `/private/identifier`",
        "保存先：／資料/x",
        "`reports`/`plan`/file",
        "制御\u200b文字",
    ):
        state = p.state()
        state["issues"]["1"]["title"] = f"[{identifier}] 名前"
        p.save(state)
        result = p.cli("register", ok=None)
        assert result.returncode == 1
        assert json.loads(result.stdout)["board_sync"]["status"] == "error"
        assert identifier not in result.stdout + result.stderr


def test_exhausted_catalog_is_a_partial_parent_failure(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    store = board.storage.Store(board.storage.directory(parent_env.env))
    with store.transaction() as connection:
        connection.executemany(
            "INSERT INTO name_assignments(name,repo,parent,identifier,assigned_at) VALUES(?,?,?,?,?)",
            [
                (name, "other/repo", index, "occupied", board.names.timestamp(NOW))
                for index, name in enumerate(board.names.load_names(), 1)
            ],
        )
    result = parent_env.cli("register", ok=None)
    assert result.returncode == 1
    data = json.loads(result.stdout)
    assert data["parent_action_applied"] is True
    assert data["assignment"] == "active"
    assert "exhausted" in data["board_sync"]["error"]
    assert run_board(parent_env.env, "whoami").returncode == 2


def test_corrupt_database_is_rejected_even_with_empty_roster(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    store = board.storage.Store(board.storage.directory(parent_env.env))
    store.directory.mkdir(parents=True)
    store.path.write_bytes(b"corrupt database with no registered parents")
    result = run_board(parent_env.env, "agents")
    assert result.returncode == 2
    assert result.stdout == ""
    private_output_absent(result.stderr, parent_env.env)


def test_timezone_is_required_and_ended_callback_cannot_resurrect_name(
    board: SimpleNamespace, parent_env: ParentEnv
) -> None:
    with pytest.raises(board.errors.BoardError, match="timezone"):
        board.names.timestamp(datetime(2026, 10, 22))
    parent_env.cli("register")
    end_after_verified_merge(parent_env)
    result = board.service.sync_parent(parent_env.env, "o/r", 1)
    assert result["status"] == "retired"
    with board.storage.Store(
        board.storage.directory(parent_env.env)
    ).read() as connection:
        assert board.names.for_parent(connection, "o/r", 1).retired_at is not None


def test_cleared_display_uses_current_pane_record(
    board: SimpleNamespace, labels: Labels
) -> None:
    identities = prepare_roster(board, labels)
    state = labels.read()
    state["panes"]["w1:p1"]["tokens"] = {}
    state["panes"]["w1:p1"]["agent_session"] = {
        "agent": "claude",
        "kind": "id",
        "value": "test-owner",
    }
    labels.write(state)
    root = labels.registry.parent.parent / "herdr-labels/panes"
    root.mkdir()
    key = board.service.owner_token(
        board.service.owner_token("/fake/herdr.sock") + ":term-a"
    )
    (root / (key + ".json")).write_text(
        json.dumps(
            {
                "version": 1,
                "owner": board.service.owner_token(identities[0]),
                "state": "active",
                "processes": board.service.process_stamp(
                    board.service.Herdr(labels.env), state["panes"]["w1:p1"]
                ),
            }
        )
    )
    result = run_board(labels.env, "agents")
    assert result.returncode == 0
    assert json.loads(result.stdout)["agents"][0]["state"] == "working"
