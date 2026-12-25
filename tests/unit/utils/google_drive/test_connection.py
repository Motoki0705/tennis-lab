"""Which failures of a request are repeated, which are reported, and when."""

from __future__ import annotations

import contextlib
import logging
import ssl
import threading
from pathlib import Path

import pytest

from src.utils.google_drive import DriveClient, DriveError, DriveLogin, DriveUnavailable
from src.utils.google_drive import connection as module
from tests.support.google_drive import SECRETS, FakeDrive
from tests.support.google_drive import account as account
from tests.support.time_limit import time_limit

LISTING = r"^GET /drive/v3/files\?"


@pytest.fixture
def client(account: FakeDrive, tmp_path: Path) -> DriveClient:
    account.put("data/one.txt", b"1")
    return DriveClient(DriveLogin.read(account.login(tmp_path), "gdrive"))


def _names(client: DriveClient, account: FakeDrive) -> set[str]:
    return set(client.tree(account.top.id))


# --- the login ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (("[gdrive]", "[other]"), "no remote gdrive"),
        (("type = drive", "type = s3"), "not a direct Google Drive login"),
        (
            ("team_drive =", "team_drive = 0AbCd"),
            r"unsupported options: \['team_drive'\]",
        ),
        (("client_id =", "# client_id ="), "incomplete; sign in again"),
        (('"refresh_token"', '"access_token"'), "incomplete; sign in again"),
        (("token = {", "token = "), "incomplete; sign in again"),
        (("[gdrive]", ""), "Not a readable rclone configuration"),
    ],
)
def test_an_unusable_login_is_refused_without_showing_a_secret(
    account: FakeDrive, tmp_path: Path, change: tuple[str, str], problem: str
) -> None:
    config = account.login(tmp_path)
    assert config.read_text().count(change[0]) == 1
    config.write_text(config.read_text().replace(*change))
    with pytest.raises(DriveError, match=problem) as failure:
        DriveLogin.read(config, "gdrive")
    # A traceback would show the lines of the file that the cause quotes.
    assert failure.value.__context__ is None or failure.value.__suppress_context__
    assert not any(secret in str(failure.value) for secret in SECRETS.values())


def test_a_login_goes_to_google_unless_the_file_names_another_address(
    client: DriveClient, account: FakeDrive, tmp_path: Path
) -> None:
    _names(client, account)
    assert account.origins == {
        "https://www.googleapis.com",
        "https://oauth2.googleapis.com",
    }
    account.origins.clear()
    login = DriveLogin.read(account.login(tmp_path, "http://127.0.0.1:9"), "gdrive")
    _names(DriveClient(login), account)
    assert account.origins == {"http://127.0.0.1:9"}
    assert not any(secret in repr(login) for secret in list(SECRETS.values())[1:])


def test_a_login_that_google_has_withdrawn_is_reported_at_once(
    client: DriveClient, account: FakeDrive
) -> None:
    account.revoked = True
    with pytest.raises(DriveUnavailable, match="sign in again"):
        client.get("any")
    assert len(account.requests) == 1


def test_an_access_token_is_shared_and_replaced_when_it_has_expired(
    client: DriveClient, account: FakeDrive
) -> None:
    _names(client, account)
    _names(client, account)
    assert account.token == 1
    account.token += 1  # Drive refuses the first one from now on.
    assert _names(client, account) == {"data", "data/one.txt"}
    assert account.token == 3


# --- one request ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "reason"),
    [
        *[("silent", ""), ("lost", ""), ("cut", ""), ("stalled", "")],
        *[(status, "backendError") for status in (408, 429, 500, 502, 503, 504)],
        *[(403, "rateLimitExceeded"), (403, "userRateLimitExceeded")],
    ],
)
def test_a_request_that_can_succeed_later_is_repeated(
    client: DriveClient, account: FakeDrive, kind: str | int, reason: str
) -> None:
    account.fail(LISTING, kind, reason=reason, times=3)
    assert _names(client, account) == {"data", "data/one.txt"}
    assert all(fault.times == 0 for fault in account.faults)


@pytest.mark.parametrize(
    ("status", "reason", "kind"),
    [
        (400, "invalid", DriveError),
        (403, "insufficientFilePermissions", DriveError),
        (404, "notFound", DriveError),
        (403, "storageQuotaExceeded", DriveUnavailable),
        (403, "dailyLimitExceeded", DriveUnavailable),
    ],
)
def test_a_final_refusal_is_reported_at_once(
    client: DriveClient,
    account: FakeDrive,
    status: int,
    reason: str,
    kind: type[DriveError],
) -> None:
    account.fail(LISTING, status, reason=reason)
    with pytest.raises(DriveError, match=f"Refused: {reason} ") as failure:
        _names(client, account)
    assert type(failure.value) is kind
    assert failure.value.reason == reason
    assert len(account.asked(LISTING)) == 1


@pytest.mark.parametrize("offline", [True, False])
def test_waiting_ends_when_nothing_has_worked_for_too_long(
    account: FakeDrive, tmp_path: Path, offline: bool, caplog: pytest.LogCaptureFixture
) -> None:
    client = DriveClient(DriveLogin.read(account.login(tmp_path), "gdrive"), patience=0)
    if offline:
        account.offline = True
    else:
        account.fail(LISTING, 503, reason="backendError", times=100)
    with pytest.raises(DriveUnavailable, match="does not answer: (offline|HTTP 503)"):
        _names(client, account)


def test_the_user_sees_why_it_takes_long(
    client: DriveClient, account: FakeDrive, caplog: pytest.LogCaptureFixture
) -> None:
    account.fail(LISTING, "silent")
    with caplog.at_level(logging.WARNING):
        _names(client, account)
        assert not caplog.messages  # One failure is usual after a pause.
        account.fail(LISTING, "silent", times=4)
        _names(client, account)
    assert caplog.messages == ["Google Drive: no data; trying again"]


# --- connections ------------------------------------------------------------------


def test_requests_in_a_row_share_one_connection(
    client: DriveClient, account: FakeDrive
) -> None:
    for _ in range(5):
        _names(client, account)
    assert account.connections == 2  # one for the login, one for Drive


def test_an_outage_costs_one_attempt_and_not_one_for_each_open_connection(
    client: DriveClient, account: FakeDrive
) -> None:
    about = "https://www.googleapis.com/drive/v3/about?fields=storageQuota"
    with contextlib.ExitStack() as requests:
        for _ in range(5):
            request = client.connection.exchange("GET", about, {})
            assert requests.enter_context(request).read()
    assert account.connections == 1 + 5  # one for the login
    account.hang_up()
    client.connection.patience = 0
    client.children([account.top.id])
    assert account.connections == 1 + 5 + 1


def test_a_connection_that_broke_off_is_not_used_again(
    client: DriveClient, account: FakeDrive
) -> None:
    file = client.tree(account.top.id)["data/one.txt"]
    client.connection.patience = 0
    account.fail("alt=media", "cut", after=0)
    assert client.read(file) == b"1"
    assert account.connections == 3


def test_an_old_connection_is_not_used_again(
    client: DriveClient, account: FakeDrive, monkeypatch: pytest.MonkeyPatch
) -> None:
    _names(client, account)
    monkeypatch.setattr(module, "IDLE_SECONDS", 0.0)
    client.children([account.top.id])
    assert account.connections == 3


def test_only_this_machine_is_reached_without_encryption() -> None:
    with pytest.raises(DriveError, match=r"unencrypted connection to drive\.example"):
        module.connect("http://drive.example")


def test_an_untrusted_server_is_reported_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(_: object) -> None:
        raise ssl.SSLCertVerificationError("unknown issuer")

    monkeypatch.setattr("http.client.HTTPSConnection.connect", refuse)
    with pytest.raises(DriveUnavailable, match="not trusted: .*unknown issuer"):
        module.connect("https://www.googleapis.com")


# --- several requests at once --------------------------------------------------------


def test_one_failure_leaves_the_other_items_alone(client: DriveClient) -> None:
    def work(number: int) -> int:
        if number == 3:
            raise ValueError("three")
        return number * 2

    calls = client.connection.each(work, range(50))
    assert [call.result() for call in calls if not call.exception()] == [
        number * 2 for number in range(50) if number != 3
    ]
    assert str(calls[3].exception()) == "three"


def test_nothing_is_started_once_nothing_can_succeed(
    client: DriveClient, account: FakeDrive
) -> None:
    account.fail(f"/{account.top.id}", 403, reason="storageQuotaExceeded")
    started = []

    def work(number: int) -> None:
        started.append(number)
        if number == 0:
            client.get(account.top.id)
        assert client.connection.stopped.wait(timeout=20)

    with pytest.raises(DriveUnavailable, match="storageQuotaExceeded"):
        client.connection.each(work, range(200))
    assert len(started) <= module.WORKERS + 1
    assert _names(client, account) == {"data", "data/one.txt"}  # usable afterwards


def test_trouble_with_one_file_does_not_end_the_work_on_the_others(
    client: DriveClient, account: FakeDrive
) -> None:
    client.connection.patience = 0
    patience = module.Patience(client.connection)
    patience.wait(module.Trouble("HTTP 500"))
    client.children([account.top.id])  # as another thread does meanwhile
    with pytest.raises(DriveError, match="HTTP 500") as failure:
        patience.wait(module.Trouble("HTTP 500"))
    assert type(failure.value) is DriveError


def test_a_failure_inside_ends_the_work_around_it_too(client: DriveClient) -> None:
    started = threading.Barrier(2)

    def fail(_: object) -> None:
        raise DriveUnavailable("no space")

    def work(number: int) -> None:
        started.wait(timeout=10)
        if number == 0:
            client.connection.each(fail, [1])
        assert client.connection.stopped.wait(timeout=20)

    with time_limit(10), pytest.raises(DriveUnavailable, match="no space"):
        client.connection.each(work, [0, 1])
    assert not client.connection.stopped.is_set()


def test_an_interruption_wakes_all_requests_that_wait_for_another_attempt(
    client: DriveClient, account: FakeDrive, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "PAUSES", (3600.0,))
    client.connection.patience = 10**6
    account.fail(LISTING, 503, times=1000)

    def interrupt() -> None:
        raise KeyboardInterrupt

    with time_limit(20), pytest.raises(KeyboardInterrupt):
        client.connection.each(
            lambda _: client.children([account.top.id]), range(100), tick=interrupt
        )
    assert len(account.asked(LISTING)) <= module.WORKERS
