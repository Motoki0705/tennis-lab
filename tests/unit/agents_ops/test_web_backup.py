"""What a daily Web backup refuses, keeps and deletes; PostgreSQL is replaced by a file."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import tarfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest

OPS = Path(__file__).resolve().parents[3] / ".agents/ops"
OTHER_DISK = {"source": "/dev/sde", "fstype": "ext4", "maj:min": "8:64"}
ROOT_DISK = {"source": "/dev/sdd", "fstype": "ext4", "maj:min": "8:48"}


@pytest.fixture
def backup(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(OPS))
    module = importlib.import_module("web_backup.backup")
    monkeypatch.setattr(
        module, "_mount", lambda path: ROOT_DISK if path == Path("/") else OTHER_DISK
    )
    monkeypatch.setattr(module, "check_database", lambda container: None)
    monkeypatch.setattr(
        module, "_dump", lambda container, target: target.write_bytes(b"rows of " + container.encode())
    )
    monkeypatch.setattr(module, "_check_dump", lambda container, dump: {"accounts": 2, "matches": 5})
    return module


@pytest.fixture
def environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    (tmp_path / "backups").mkdir()
    registered = tmp_path / "registered"
    registered.mkdir()
    (tmp_path / "observations.json").write_text("{}")
    # The API registers each file as a link named after its digest.
    (registered / "digest.json").symlink_to(tmp_path / "observations.json")
    values = {
        "TENNIS_WEB_DB_CONTAINER": "web-db",
        "TENNIS_WEB_BACKUP_DIR": str(tmp_path / "backups"),
        "TENNIS_WEB_BACKUP_KEEP": "2",
        "TENNIS_WEB_C16_DIR": str(registered),
        "TENNIS_WEB_MEDIA_ROOT": "",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    return values


def _clock(monkeypatch: pytest.MonkeyPatch, backup: ModuleType) -> Callable[[int], None]:
    create = backup.create

    def set_day(day: int) -> None:
        moment = datetime(2026, 12, day, 19, 0, 5, tzinfo=UTC)
        monkeypatch.setattr(backup, "create", lambda settings: create(settings, lambda: moment))

    return set_day


def _names(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()} - {".lock"}


def test_backup_is_complete_private_and_matches_its_checksums(
    backup: ModuleType, environment: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert backup.main(["run"]) == 0
    report = json.loads(capsys.readouterr().out)
    [generation] = Path(environment["TENNIS_WEB_BACKUP_DIR"]).glob("20*Z")
    assert report["backup"] == generation.name
    assert report["rows"] == {"accounts": 2, "matches": 5}
    assert generation.stat().st_mode & 0o077 == 0
    lines = (generation / "SHA256SUMS").read_text().splitlines()
    sums = {name: digest for digest, name in (line.split("  ") for line in lines)}
    # No media is configured, so none is claimed.
    assert sums.keys() == {"tennis_web_dev.dump", "c16.tar"}
    for name, digest in sums.items():
        assert hashlib.sha256((generation / name).read_bytes()).hexdigest() == digest
    with tarfile.open(generation / "c16.tar") as archive:
        member = archive.extractfile("./digest.json")
        assert member is not None and member.read() == b"{}"


def test_expiry_keeps_the_newest_generations_and_never_foreign_entries(
    backup: ModuleType, environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = Path(environment["TENNIS_WEB_BACKUP_DIR"])
    foreign = {"20261201T190005Z", "initial.dump", "20261202T190005Z.bak"}
    (directory / "20261201T190005Z").mkdir()  # Named like a generation, but without sums.
    (directory / "initial.dump").touch()
    (directory / "20261202T190005Z.bak").mkdir()  # A complete backup that someone set aside.
    (directory / "20261202T190005Z.bak/SHA256SUMS").touch()
    (directory / ".partial-20261203T190005Z").mkdir()  # Left by a killed run.
    set_day = _clock(monkeypatch, backup)
    for day in (10, 11, 12):
        set_day(day)
        assert backup.main(["run"]) == 0
    assert _names(directory) == foreign | {"20261211T190005Z", "20261212T190005Z"}


@pytest.mark.parametrize("failure", ["dump", "check", "source"])
def test_failed_backup_keeps_every_older_generation(
    backup: ModuleType,
    environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    directory = Path(environment["TENNIS_WEB_BACKUP_DIR"])
    set_day = _clock(monkeypatch, backup)
    for day in (10, 11):
        set_day(day)
        assert backup.main(["run"]) == 0
    monkeypatch.setenv("TENNIS_WEB_BACKUP_KEEP", "1")
    if failure == "dump":

        def fail(container: str, target: Path) -> None:
            target.write_bytes(b"half")
            raise backup.BackupError("pg_dump failed: no space")

        monkeypatch.setattr(backup, "_dump", fail)
    elif failure == "check":

        def refuse(container: str, dump: Path) -> dict[str, int]:
            raise backup.BackupError("the dump has no accounts")

        monkeypatch.setattr(backup, "_check_dump", refuse)
    else:
        monkeypatch.setenv("TENNIS_WEB_C16_DIR", str(directory / "missing"))
    set_day(12)
    assert backup.main(["run"]) == 1
    assert json.loads(capsys.readouterr().err)["outcome"] == "failed"
    assert _names(directory) == {"20261210T190005Z", "20261211T190005Z"}


def _copy(table: str, rows: str) -> str:
    return f"--\n-- Data for Name: {table}\n--\n\nCOPY {table} (id, name) FROM stdin;\n{rows}\\.\n\n--\n"


@pytest.mark.parametrize(
    ("accounts", "expected"),
    [
        (_copy("tennis_web.accounts", "1\ta\\nb\n2\t\\N\n"), {"accounts": 2, "matches": 0}),
        (_copy("tennis_web.accounts", ""), "the dump has no accounts"),
        ("--\n-- PostgreSQL database dump\n--\n", "no data for tennis_web.accounts"),
    ],
    ids=["rows", "empty", "other-database"],
)
def test_dump_must_bring_back_accounts(
    monkeypatch: pytest.MonkeyPatch, accounts: str, expected: dict[str, int] | str
) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    module = importlib.import_module("web_backup.backup")

    def pg_restore(container: str, dump: Path, *args: str) -> str:
        return accounts if "--table=accounts" in args else _copy("public.match_contexts", "")

    monkeypatch.setattr(module, "_pg_restore", pg_restore)
    if isinstance(expected, str):
        with pytest.raises(module.BackupError, match=expected):
            module._check_dump("web-db", Path("unused"))
    else:
        assert module._check_dump("web-db", Path("unused")) == expected


def test_checksum_describes_the_dump_that_was_checked(
    backup: ModuleType, environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    checked = []

    def check_then_damage(container: str, dump: Path) -> dict[str, int]:
        checked.append(hashlib.sha256(dump.read_bytes()).hexdigest())
        dump.write_bytes(b"damaged")
        return {"accounts": 1, "matches": 1}

    monkeypatch.setattr(backup, "_check_dump", check_then_damage)
    assert backup.main(["run"]) == 0
    [sums] = Path(environment["TENNIS_WEB_BACKUP_DIR"]).glob("*/SHA256SUMS")
    assert f"{checked[0]}  tennis_web_dev.dump" in sums.read_text().splitlines()


def test_disk_that_ignores_permissions_is_refused(
    backup: ModuleType,
    environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mkdir = Path.mkdir

    def mkdir_open_to_all(path: Path, mode: int = 0o777) -> None:
        mkdir(path)
        path.chmod(0o777)

    monkeypatch.setattr(Path, "mkdir", mkdir_open_to_all)
    assert backup.main(["run"]) == 1
    assert "does not keep file permissions" in json.loads(capsys.readouterr().err)["error"]
    assert _names(Path(environment["TENNIS_WEB_BACKUP_DIR"])) == set()


def test_generation_from_the_future_does_not_expire_the_new_backup(
    backup: ModuleType,
    environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_day = _clock(monkeypatch, backup)
    for day in (20, 21):
        set_day(day)
        assert backup.main(["run"]) == 0
    set_day(12)
    assert backup.main(["run"]) == 1
    assert "20261221T190005Z is dated later" in json.loads(capsys.readouterr().err)["error"]
    kept = {"20261212T190005Z", "20261220T190005Z", "20261221T190005Z"}
    assert _names(Path(environment["TENNIS_WEB_BACKUP_DIR"])) == kept


def test_second_run_leaves_the_running_one_alone(
    backup: ModuleType, environment: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    directory = Path(environment["TENNIS_WEB_BACKUP_DIR"])
    (directory / ".partial-20261212T190005Z").mkdir()
    with (directory / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert backup.main(["run"]) == 1
    assert "another backup is running" in json.loads(capsys.readouterr().err)["error"]
    assert _names(directory) == {".partial-20261212T190005Z"}


@pytest.mark.parametrize(
    ("mount", "reason"),
    [
        (ROOT_DISK, "on D:"),
        ({"source": "D:\\", "fstype": "9p", "maj:min": "0:72"}, "on D:"),
        ({"source": "none", "fstype": "tmpfs", "maj:min": "0:40"}, "not on a mounted disk"),
    ],
    ids=["wsl-disk", "drvfs", "unmounted"],
)
def test_destination_that_shares_the_database_disk_is_refused(
    backup: ModuleType,
    environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mount: dict[str, str],
    reason: str,
) -> None:
    monkeypatch.setattr(backup, "_mount", lambda path: ROOT_DISK if path == Path("/") else mount)
    assert backup.main(["run"]) == 1
    assert reason in json.loads(capsys.readouterr().err)["error"]
    assert _names(Path(environment["TENNIS_WEB_BACKUP_DIR"])) == set()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("TENNIS_WEB_BACKUP_DIR", None),
        ("TENNIS_WEB_MEDIA_ROOT", None),
        ("TENNIS_WEB_BACKUP_DIR", "backups"),
        ("TENNIS_WEB_BACKUP_DIR", "/nonexistent/backups"),
        ("TENNIS_WEB_BACKUP_KEEP", "0"),
        ("TENNIS_WEB_DB_CONTAINER", ""),
    ],
    ids=["unset", "unset-source", "relative", "missing", "keep-none", "no-container"],
)
def test_incomplete_settings_fail_instead_of_choosing_a_default(
    backup: ModuleType,
    environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: str,
    value: str | None,
) -> None:
    monkeypatch.delenv(key) if value is None else monkeypatch.setenv(key, value)
    assert backup.main(["run"]) == 1
    assert key in json.loads(capsys.readouterr().err)["error"]
    assert _names(Path(environment["TENNIS_WEB_BACKUP_DIR"])) == set()


def test_start_up_wait_ends_when_the_database_answers_or_the_time_is_over(
    backup: ModuleType, environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 0.0
    ready_at = 12.0

    def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    def check(container: str) -> None:
        if now < ready_at:
            raise backup.NotReady("starting")

    monkeypatch.setattr(backup.time, "sleep", sleep)
    monkeypatch.setattr(backup.time, "monotonic", lambda: now)
    monkeypatch.setattr(backup, "check_database", check)
    assert backup.main(["run", "--wait", "10"]) == 1
    now = 0.0
    assert backup.main(["run", "--wait", "30"]) == 0
    assert now == 15.0
