"""Back up a synthetic Web database and serve the restored copy, with real containers.

Each container is disposable, keeps its data in memory and is removed by its ID.
Only `findmnt` is replaced, because the backups are written below `tmp_path`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.support.agents_ops.runtime_dev import dev_command

pytestmark = pytest.mark.postgres

ROOT = Path(__file__).resolve().parents[3]
DEPLOYMENT = ROOT / "src/tennis_web/deployment"
ROLE = "tennis_web_builder"
DATABASE = "tennis_web_dev"
FINDMNT = """#!/bin/sh
case "$*" in *"--target /") disk=8:48 ;; *) disk=8:64 ;; esac
echo '{"filesystems": [{"source": "/dev/fixture", "fstype": "ext4", "maj:min": "'$disk'"}]}'
"""
# Cuts the dump the way a lost connection to the container does, with exit status 0.
CUT_DOCKER = """#!/bin/sh
case "$*" in *" pg_dump "*) "{docker}" "$@" | head -c -600 ;; *) exec "{docker}" "$@" ;; esac
"""


@dataclass(frozen=True)
class Database:
    container: str

    def psql(self, sql: str) -> str:
        return _run(
            "docker", "exec", self.container, "psql", "-X", "-At", "-v", "ON_ERROR_STOP=1",
            "-U", ROLE, "-d", DATABASE, "-c", sql,
        ).stdout.strip()  # fmt: skip

    def migrate(self, module: str, *args: str) -> None:
        address = _run("docker", "port", self.container, "5432/tcp").stdout.strip()
        url = f"postgresql+psycopg://{ROLE}:{ROLE}@{address}/{DATABASE}"
        _run(
            sys.executable, "-m", module, "db", *args,
            env={**os.environ, "DATABASE_URL": url, "TENNIS_WEB_ADMIN_DATABASE_URL": url},
        )  # fmt: skip


def _run(
    *command: str, env: dict[str, str] | None = None, code: int = 0
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command, env=env, cwd=ROOT, capture_output=True, text=True, timeout=180, check=False
    )
    assert result.returncode == code, result.stdout + result.stderr
    return result


def _restore_check(backup: Path, environment: dict[str, str], code: int = 0) -> str:
    """Run the check and confirm that its own container is gone."""
    process = subprocess.Popen(
        ["bash", str(DEPLOYMENT / "restore-check.sh"), str(backup)],
        env=environment, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip
    output, _ = process.communicate(timeout=180)
    assert process.returncode == code, output
    name = f"name=^/tennis-web-restore-check-{process.pid}$"
    assert _run("docker", "ps", "--all", "--quiet", "--filter", name).stdout == ""
    return output


@contextmanager
def _database() -> Iterator[Database]:
    container = _run(
        "docker", "run", "--detach", "--label", "org.tennis-lab.role=web-backup-test",
        "--tmpfs", "/var/lib/postgresql/data", "--publish", "127.0.0.1::5432",
        "--env", f"POSTGRES_DB={DATABASE}", "--env", f"POSTGRES_USER={ROLE}",
        "--env", f"POSTGRES_PASSWORD={ROLE}", "postgres:17",
    ).stdout.strip()  # fmt: skip
    try:
        database = Database(container)
        _wait(database)
        yield database
    finally:
        _run("docker", "rm", "--force", container)


def _wait(database: Database) -> None:
    deadline = time.monotonic() + 60
    command = ["docker", "exec", database.container, "pg_isready", "-q", "-h", "127.0.0.1", "-U", ROLE, "-d", DATABASE]
    while subprocess.run(command, check=False).returncode:
        assert time.monotonic() < deadline, "PostgreSQL did not start"
        time.sleep(0.2)


@pytest.fixture(scope="module")
def source() -> Iterator[Database]:
    """A database in the current schema with two accounts."""
    with _database() as database:
        database.migrate("src.tennis_scene.analytics", "upgrade")
        database.migrate("src.tennis_web.backend.admin", "upgrade")
        database.psql(
            "INSERT INTO tennis_web.accounts (google_sub, email, display_name, status) VALUES "
            "('one', 'one@example.test', '架空 花子', 'approved'), "
            "('two', 'two@example.test', NULL, 'pending')"
        )
        yield database


@pytest.fixture
def environment(source: Database, tmp_path: Path) -> dict[str, str]:
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "findmnt").write_text(FINDMNT)
    (tools / "findmnt").chmod(0o755)
    (tmp_path / "backups").mkdir()
    (tmp_path / "c16").mkdir()
    return {
        **os.environ,
        "PATH": f"{tools}:{os.environ['PATH']}",
        "TENNIS_WEB_DB_CONTAINER": source.container,
        "TENNIS_WEB_BACKUP_DIR": str(tmp_path / "backups"),
        "TENNIS_WEB_BACKUP_KEEP": "3",
        "TENNIS_WEB_C16_DIR": str(tmp_path / "c16"),
        "TENNIS_WEB_MEDIA_ROOT": "",
    }


def _back_up(environment: dict[str, str]) -> Path:
    report = json.loads(_run(*dev_command("web-backup", "run"), env=environment).stdout)
    assert report["rows"] == {"accounts": 2, "matches": 0}
    return Path(environment["TENNIS_WEB_BACKUP_DIR"], report["backup"])


def test_backup_restores_into_an_empty_database_and_is_served(
    source: Database, environment: dict[str, str]
) -> None:
    backup = _back_up(environment)
    assert "ok; accounts=2 matches=0;" in _restore_check(backup, environment)

    with _database() as target:
        restore = ("bash", str(DEPLOYMENT / "restore.sh"), str(backup), target.container)
        # A restore that breaks off reports no success and leaves the database empty.
        broken = shutil.copytree(backup, backup.with_name("broken"))
        dump = broken / "tennis_web_dev.dump"
        dump.write_bytes(dump.read_bytes()[:-600])
        sums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
                for path in (broken / "c16.tar", dump)]  # fmt: skip
        (broken / "SHA256SUMS").write_text("".join(sums))
        assert "restore: ok" not in _run(*restore[:2], str(broken), target.container, code=1).stdout
        assert target.psql("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'") == "0"

        assert _run(*restore).stdout == "restore: ok; accounts=2 matches=0\n"
        rows = "SELECT google_sub, display_name, status FROM tennis_web.accounts ORDER BY google_sub"
        assert target.psql(rows) == "one|架空 花子|approved\ntwo||pending"
        grants = "SELECT has_table_privilege('tennis_web_{}', 'tennis_web.accounts', '{}')"
        assert target.psql(grants.format("reader", "SELECT")) == "t"
        assert target.psql(grants.format("reader", "INSERT")) == "f"

        # A database that already holds rows cannot be restored over.
        target.psql("DELETE FROM tennis_web.accounts WHERE google_sub = 'two'")
        assert "use an empty database" in _run(*restore, code=1).stderr
        assert target.psql("SELECT count(*) FROM tennis_web.accounts") == "1"


def test_changed_or_unlisted_backup_file_is_refused_before_the_database_is_used(
    environment: dict[str, str],
) -> None:
    backup = _back_up(environment)
    restore = ("bash", str(DEPLOYMENT / "restore.sh"), str(backup), "no-such-container")
    (backup / "extra.tar").touch()
    assert "extra.tar" in _run(*restore, code=1).stdout
    (backup / "extra.tar").unlink()
    with (backup / "tennis_web_dev.dump").open("ab") as stream:
        stream.write(b"\0")
    assert "tennis_web_dev.dump: FAILED" in _restore_check(backup, environment, code=1)


def test_cut_dump_never_becomes_a_backup(environment: dict[str, str], tmp_path: Path) -> None:
    backups = Path(environment["TENNIS_WEB_BACKUP_DIR"])
    _back_up(environment).rename(backups / "20260101T000000Z")
    docker = shutil.which("docker")
    assert docker is not None
    (tmp_path / "tools/docker").write_text(CUT_DOCKER.replace("{docker}", docker))
    (tmp_path / "tools/docker").chmod(0o755)
    result = _run(*dev_command("web-backup", "run"), env=environment, code=1)
    assert "the dump is not readable" in json.loads(result.stderr)["error"]
    assert {path.name for path in backups.iterdir()} == {".lock", "20260101T000000Z"}


def test_backup_from_another_schema_version_is_reported(
    source: Database, environment: dict[str, str]
) -> None:
    source.migrate("src.tennis_scene.analytics", "downgrade", "-1")
    try:
        backup = _back_up(environment)
    finally:
        source.migrate("src.tennis_scene.analytics", "upgrade")
    assert "run the deployed release" in _restore_check(backup, environment, code=1)
