"""The browser tests' API fixture removes its disposable Web schema when stopped."""

from __future__ import annotations

import signal
from collections.abc import Callable
from typing import Any

import pytest

from scripts.tennis_web import browser_auth_fixture as fixture

pytestmark = pytest.mark.unit


class _App:
    def middleware(self, kind: str) -> Callable[[Any], Any]:
        return lambda handler: handler

    def get(self, path: str) -> Callable[[Any], Any]:
        return lambda handler: handler

    def post(self, path: str) -> Callable[[Any], Any]:
        return lambda handler: handler


def test_a_sigterm_re_raised_after_uvicorn_shuts_down_still_removes_the_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migrations: list[list[str]] = []

    def web_admin(args: list[str], *, url: object, schema: str) -> int:
        migrations.append(args)
        return 0

    monkeypatch.setenv(
        "TENNIS_WEB_BROWSER_DATABASE_URL",
        "postgresql+psycopg://user:pass@127.0.0.1:1/tennis_web_dev",
    )
    monkeypatch.setenv("TENNIS_WEB_BROWSER_SCHEMA", "tennis_web_browser_" + "0" * 32)
    monkeypatch.setattr(fixture, "web_admin", web_admin)
    monkeypatch.setattr(fixture, "create_app", lambda *args, **kwargs: _App())
    # Playwright stops the server with SIGTERM; uvicorn shuts down, restores the previous
    # handler and raises the signal again.
    monkeypatch.setattr(
        fixture.uvicorn,
        "run",
        lambda *args, **kwargs: signal.raise_signal(signal.SIGTERM),
    )
    previous = signal.getsignal(signal.SIGTERM)
    unhandled: list[int] = []
    signal.signal(signal.SIGTERM, lambda signum, frame: unhandled.append(signum))
    try:
        with pytest.raises(SystemExit) as stopped:
            fixture.main()
    finally:
        signal.signal(signal.SIGTERM, previous)

    assert stopped.value.code == 0
    assert migrations == [["db", "upgrade"], ["db", "downgrade"]]
    assert unhandled == []
