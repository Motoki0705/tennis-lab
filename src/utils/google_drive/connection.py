"""Authorized requests to Google Drive, repeated until they are answered."""

from __future__ import annotations

import configparser
import contextlib
import functools
import http.client
import json
import logging
import random
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlencode, urlsplit

LOG = logging.getLogger(__name__)
# Small files take a second each, however fast the line is. Drive handled them in
# proportion to this number, and refused none.
WORKERS = 24
CONNECT_SECONDS = 10.0
# A connection to Drive can fall silent; a new one continues where the old one stopped.
SILENCE_SECONDS = 20.0
# Drive answers an upload or a copy only once it has the whole file.
ANSWER_SECONDS = 120.0
PAUSES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
IDLE_SECONDS = 30.0  # The server closes a connection that nobody uses for longer.
# A Python that was built elsewhere does not look where RHEL keeps its certificates.
RHEL_CERTIFICATES = Path("/etc/pki/tls/certs/ca-bundle.crt")

_BUSY_STATUS = {401, 408, 429, 500, 502, 503, 504}
_BUSY_REASONS = {"rateLimitExceeded", "userRateLimitExceeded"}
_FINAL_REASONS = {"storageQuotaExceeded", "quotaExceeded", "dailyLimitExceeded"}
_URLS = ("api_url", "token_url")
_OPTIONS = {
    *("type", "client_id", "client_secret", "scope", "token", "use_trash"),
    *_URLS,
}

Item = TypeVar("Item")
Result = TypeVar("Result")


class DriveError(RuntimeError):
    """Drive refused a request, or holds something that must not be guessed at.

    ``details`` tell the user how to continue.
    """

    def __init__(self, message: str, reason: str = "") -> None:
        super().__init__(message)
        self.reason = reason
        self.details: dict[str, Any] = {}


class DriveUnavailable(DriveError):
    """Nothing else can succeed now either: no answer, no valid login, or no space."""


class Trouble(Exception):
    """One attempt failed; the same request can succeed later."""


@dataclass(frozen=True)
class DriveLogin:
    """What one section of an rclone configuration needs to act for its user."""

    client_id: str
    client_secret: str = field(repr=False)
    refresh_token: str = field(repr=False)
    api_url: str = "https://www.googleapis.com"
    token_url: str = "https://oauth2.googleapis.com/token"

    @classmethod
    def read(cls, config: Path, remote: str) -> DriveLogin:
        """Read one login; no message shows a value from the file."""
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read_string(config.read_text(encoding="utf-8"))
        except (configparser.Error, UnicodeDecodeError):
            raise DriveError(f"Not a readable rclone configuration: {config}") from None
        if remote not in parser:
            raise DriveError(f"There is no remote {remote} in {config}")
        section = {name: value for name, value in parser[remote].items() if value}
        if section.get("type") != "drive":
            raise DriveError(f"The remote {remote} is not a direct Google Drive login")
        if unknown := sorted(section.keys() - _OPTIONS):
            raise DriveError(f"The remote {remote} has unsupported options: {unknown}")
        try:
            token = json.loads(section["token"])["refresh_token"]
            login = cls(section["client_id"], section["client_secret"], token)
        except (KeyError, TypeError, ValueError):
            raise DriveError(
                f"The login of the remote {remote} is incomplete; sign in again"
            ) from None
        return replace(
            login, **{name: section[name] for name in _URLS if name in section}
        )


class Patience:
    """Waits between attempts, until nothing has worked for too long."""

    def __init__(self, connection: DriveConnection) -> None:
        self._connection = connection
        self.worked()

    def worked(self) -> None:
        self._failures, self._failed_at = 0, 0.0

    def wait(self, trouble: Trouble) -> None:
        """Pause before the next attempt, or give up."""
        connection, now = self._connection, time.monotonic()
        if not self._failures:
            self._failed_at = now
        # Threads that failed together must not come back together.
        pause = PAUSES[min(self._failures, len(PAUSES) - 1)] * random.uniform(1, 1.5)
        late = now + pause - self._failed_at > connection.patience
        if late or connection.stopped.is_set():
            # Drive can fail on one file while it works for all others.
            works = connection.answered_at > self._failed_at
            kind = DriveError if works else DriveUnavailable
            raise kind(f"Google Drive does not answer: {trouble}") from trouble
        if self._failures:  # The first failure is often only an old connection.
            connection.warn(f"Google Drive: {trouble}; trying again")
        self._failures += 1
        connection.stopped.wait(pause)


class DriveConnection:
    """Requests to one account; several threads may use it together."""

    def __init__(self, login: DriveLogin, patience: float) -> None:
        self.patience = patience
        self.stopped = threading.Event()
        self._blocks = 0  # of ``workers`` that have not ended
        self.answered_at = 0.0
        self._login = login
        self._lock = threading.Lock()
        self._idle: dict[str, list[tuple[float, http.client.HTTPConnection]]] = {}
        self._busy: set[http.client.HTTPConnection] = set()
        self._token_lock = threading.Lock()
        self._token, self._token_until = "", 0.0
        self._warned_at = float("-inf")

    def warn(self, message: str) -> None:
        """Show a problem that many threads have at the same time only once."""
        with self._lock:
            repeated = time.monotonic() - self._warned_at < 5
            if not repeated:
                self._warned_at = time.monotonic()
        if not repeated:
            LOG.warning(message)

    def _go_on(self) -> None:
        if self.stopped.is_set():
            raise Trouble("stopped")

    def _take(self, origin: str) -> http.client.HTTPConnection:
        with self._lock:
            idle = self._idle.setdefault(origin, [])
            while idle:
                since, connection = idle.pop()
                if time.monotonic() - since < IDLE_SECONDS:
                    return connection
                connection.close()
        return connect(origin)

    def _drop_idle(self) -> None:
        """An outage has usually ended all connections, not only the one in use."""
        with self._lock:
            for idle in self._idle.values():
                while idle:
                    idle.pop()[1].close()

    @contextlib.contextmanager
    def exchange(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | Iterator[bytes] | None = None,
        *,
        answer_seconds: float | None = None,
        authorized: bool = True,
    ) -> Iterator[http.client.HTTPResponse]:
        """Send one request; its answer has to be read inside the block."""
        if authorized:
            headers = {"Authorization": self._authorization(), **headers}
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        self._go_on()
        connection, complete = self._take(origin), False
        self._busy.add(connection)
        try:
            self._go_on()  # ``workers`` ends only the connections that it finds here.
            try:
                _limit(connection, SILENCE_SECONDS)
                target = url.removeprefix(origin)
                connection.request(method, target, body, dict(headers))
                _limit(connection, answer_seconds or SILENCE_SECONDS)
                response = connection.getresponse()
            except (OSError, http.client.HTTPException) as error:
                raise Trouble(_describe(error)) from error
            yield response
            complete = True
            if response.status < 400:
                self.answered_at = time.monotonic()
        except Trouble:
            self._drop_idle()
            raise
        finally:
            self._busy.discard(connection)
            # Before the end of an answer a connection cannot serve again.
            if complete and not response.will_close:
                with self._lock:
                    self._idle[origin].append((time.monotonic(), connection))
            else:
                connection.close()

    def _authorization(self) -> str:
        """Return a valid access token; the login file itself is never changed."""
        with self._token_lock:
            if time.monotonic() > self._token_until:
                form = {
                    "client_id": self._login.client_id,
                    "client_secret": self._login.client_secret,
                    "refresh_token": self._login.refresh_token,
                    "grant_type": "refresh_token",
                }
                with self.exchange(
                    "POST",
                    self._login.token_url,
                    {"Content-Type": "application/x-www-form-urlencoded"},
                    urlencode(form).encode(),
                    authorized=False,
                ) as response:
                    content = read_answer(response)
                if response.status in {400, 401}:
                    raise DriveUnavailable(
                        "Google does not accept the Drive login any more; sign in again"
                    )
                self.check(response.status, content)
                answer = json.loads(content)
                self._token = answer["access_token"]
                self._token_until = time.monotonic() + answer["expires_in"] - 300
            return f"Bearer {self._token}"

    def check(self, status: int, content: bytes) -> None:
        """Tell a refusal that will stay from one that can pass."""
        if status < 300:
            return
        try:
            error = json.loads(content)["error"]
            reason, message = error["errors"][0]["reason"], error["message"]
        except (KeyError, IndexError, TypeError, ValueError):
            reason, message = "", content[:200].decode(errors="replace")
        if status == 401:
            self._token_until = 0.0
        if status in _BUSY_STATUS or reason in _BUSY_REASONS:
            raise Trouble(f"HTTP {status} {reason}".rstrip())
        kind = DriveUnavailable if reason in _FINAL_REASONS else DriveError
        raise kind(f"Google Drive: {message} ({reason or status})", reason)

    def call(
        self,
        method: str,
        url: str,
        query: Mapping[str, str],
        metadata: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        *,
        answer_seconds: float | None = None,
    ) -> tuple[http.client.HTTPMessage, Any]:
        """Send one request until Drive answers it, and return headers and JSON."""
        headers, body = dict(headers or {}), None
        if metadata is not None:
            headers["Content-Type"] = "application/json; charset=UTF-8"
            body = json.dumps(metadata).encode()
        patience, target = Patience(self), f"{url}?{urlencode(query)}"
        while True:
            try:
                with self.exchange(
                    method, target, headers, body, answer_seconds=answer_seconds
                ) as response:
                    content = read_answer(response)
                self.check(response.status, content)
                return response.headers, json.loads(content or b"null")
            except Trouble as trouble:
                patience.wait(trouble)

    @contextlib.contextmanager
    def workers(self) -> Iterator[ThreadPoolExecutor]:
        """Threads for requests, which all end at once when the block fails.

        A failure also ends the blocks that run inside this one or at the same time.
        """
        pool = ThreadPoolExecutor(WORKERS)
        with self._lock:
            self._blocks += 1
        try:
            yield pool
        except BaseException:
            self.stopped.set()
            pool.shutdown(wait=False, cancel_futures=True)
            for connection in list(self._busy):
                _shut(connection)
            raise
        finally:
            pool.shutdown()
            with self._lock:
                self._blocks -= 1
                if not self._blocks:
                    self.stopped.clear()

    def each(
        self,
        function: Callable[[Item], Result],
        items: Iterable[Item],
        *,
        tick: Callable[[], None] | None = None,
    ) -> list[Future[Result]]:
        """Call a function for all items, several at once, and return the ended calls.

        A failure does not hold up the other items, unless nothing can succeed any
        more. ``tick`` is called about once a second.
        """
        with self.workers() as pool:
            calls = [pool.submit(function, item) for item in items]
            waiting = set(calls)
            while waiting:
                ended, waiting = wait(waiting, 1, return_when=FIRST_EXCEPTION)
                for call in ended:
                    if isinstance(error := call.exception(), DriveUnavailable):
                        raise error
                if tick is not None:
                    tick()
            return calls


def connect(origin: str) -> http.client.HTTPConnection:
    """Open a connection; only this machine can be reached without encryption."""
    parts = urlsplit(origin)
    connection: http.client.HTTPConnection
    if parts.scheme == "https":
        connection = http.client.HTTPSConnection(
            parts.netloc, timeout=CONNECT_SECONDS, context=_encryption()
        )
    elif parts.hostname == "127.0.0.1":
        connection = http.client.HTTPConnection(parts.netloc, timeout=CONNECT_SECONDS)
    else:
        raise DriveError(f"Refusing an unencrypted connection to {parts.hostname}")
    try:
        connection.connect()
    except ssl.SSLCertVerificationError as error:
        connection.close()
        raise DriveUnavailable(f"{parts.hostname} is not trusted: {error}") from error
    except OSError as error:
        connection.close()
        raise Trouble(_describe(error)) from error
    return connection


@functools.cache
def _encryption() -> ssl.SSLContext:
    context = ssl.create_default_context()
    if RHEL_CERTIFICATES.is_file():
        context.load_verify_locations(RHEL_CERTIFICATES)
    return context


def _limit(connection: http.client.HTTPConnection, seconds: float) -> None:
    if connection.sock is not None:
        connection.sock.settimeout(seconds)


def _shut(connection: http.client.HTTPConnection) -> None:
    """Wake a thread that waits for this connection.

    An encrypted socket's own method would drop the encryption first, and what the
    thread sends at that moment would leave this machine in the clear.
    """
    with contextlib.suppress(OSError, TypeError):
        socket.socket.shutdown(connection.sock, socket.SHUT_RDWR)


def _describe(error: Exception) -> str:
    if isinstance(error, TimeoutError):
        return "no data"
    return f"{type(error).__name__}: {error}".removesuffix(": ")


def read_answer(response: http.client.HTTPResponse, count: int | None = None) -> bytes:
    """Read an answer, or its next bytes; a broken connection can be tried again."""
    try:
        return response.read() if count is None else response.read(count)
    except (OSError, http.client.HTTPException) as error:
        raise Trouble(_describe(error)) from error
