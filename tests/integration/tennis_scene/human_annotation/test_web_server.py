"""A launch takes a free port and never opens one match for editing twice."""

import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import uvicorn
from fastapi import FastAPI

from src.tennis_scene.human_annotation.web import server
from src.tennis_scene.human_annotation.web.app import create_app
from src.tennis_scene.human_annotation.web.server import PortUnavailable, reserve_port
from tests.support.tennis_scene.human_annotation.web_fixtures import (
    small_match as small_match,
)
from tests.support.time_limit import time_limit


def port_of(listener: socket.socket) -> int:
    port: int = listener.getsockname()[1]
    return port


@pytest.fixture
def ports(monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """Two ports that are free right now, as the ones tried automatically."""
    with (
        socket.create_server((server.HOST, 0)) as first,
        socket.create_server((server.HOST, 0)) as second,
    ):
        free = (port_of(first), port_of(second))
    monkeypatch.setattr(server, "AUTOMATIC_PORTS", free)
    return free


@contextmanager
def running(app: FastAPI, listener: socket.socket) -> Iterator[None]:
    web = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=web.run, kwargs={"sockets": [listener]})
    thread.start()
    try:
        with time_limit(20):
            while not web.started:
                threading.Event().wait(0.01)
        yield
    finally:
        web.should_exit = True
        thread.join()


def test_the_first_free_port_is_taken_until_none_is_left(ports: tuple[int, int]) -> None:
    with reserve_port(None) as first, reserve_port(None) as second:
        assert (port_of(first), port_of(second)) == ports
        with pytest.raises(PortUnavailable, match="すべて使用中"):
            reserve_port(None)
        with pytest.raises(PortUnavailable, match=f"{ports[0]} は別のプログラムが使用中"):
            reserve_port(ports[0])
    with reserve_port(ports[1]) as chosen:
        assert port_of(chosen) == ports[1]


def test_a_match_already_open_for_editing_is_pointed_to(
    small_match, ports: tuple[int, int]
) -> None:
    runtime, project = small_match
    match_json = runtime.export.layout.match_json
    address = f"http://{server.HOST}:{ports[1]}"
    with (
        reserve_port(ports[1], editing=match_json) as listener,
        running(create_app(runtime, project), listener),
    ):
        # A free port comes first, but a second editor would only cause conflicts.
        for wanted in (None, ports[0], ports[1]):
            with pytest.raises(PortUnavailable, match=address):
                reserve_port(wanted, editing=match_json)
        another = match_json.parents[1] / "match_002" / "match.json"
        reserve_port(None, editing=another).close()
        reserve_port(None).close()


def test_a_read_only_review_does_not_prevent_editing(
    small_match, ports: tuple[int, int]
) -> None:
    runtime, project = small_match
    with (
        reserve_port(ports[0]) as listener,
        running(create_app(runtime, project, read_only=True), listener),
        reserve_port(None, editing=runtime.export.layout.match_json) as editor,
    ):
        assert port_of(editor) == ports[1]
