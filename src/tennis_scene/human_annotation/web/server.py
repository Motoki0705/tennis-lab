"""Choose a local port before touching the match, then serve the page on it."""

from __future__ import annotations

import contextlib
import errno
import http.client
import json
import socket
from pathlib import Path

import uvicorn
from fastapi import FastAPI

HOST = "127.0.0.1"
# Ports tried in order when the caller does not ask for a particular one.
AUTOMATIC_PORTS = range(8765, 8795)


class PortUnavailable(RuntimeError):
    """The page cannot be served; the message tells the annotator what to do."""


def _listen(port: int) -> socket.socket | None:
    """Listen on one port, or return ``None`` when another program has it."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((HOST, port))
        # Listening right away keeps the port ours while the match is loading.
        listener.listen(128)
    except OSError as error:
        listener.close()
        if error.errno == errno.EADDRINUSE:
            return None
        raise
    return listener


def _edits_match(port: int, match_json: Path) -> bool:
    """Whether the program on this port, if any, is an editor of the match."""
    connection = http.client.HTTPConnection(HOST, port, timeout=2)
    try:
        connection.request("GET", "/api/project")
        response = connection.getresponse()
        if response.status != 200:
            return False
        project = json.loads(response.read())
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()
    return (
        isinstance(project, dict)
        and project.get("match_path") == str(match_json)
        and project.get("read_only") is False
    )


def reserve_port(port: int | None, *, editing: Path | None = None) -> socket.socket:
    """Take the requested port, or the first free one when ``port`` is ``None``.

    Args:
        editing: ``match.json`` of the match this server will write to. Two
            editors of one match would reject each other's changes, so an
            editor already running on any of the usual ports is reported.

    Raises:
        PortUnavailable: The requested port is taken, no automatic port is
            free, or another editor already has this match open.
    """
    candidates = AUTOMATIC_PORTS if port is None else (port,)
    if editing is not None:
        for other in sorted({*AUTOMATIC_PORTS, *candidates}):
            if _edits_match(other, editing):
                raise PortUnavailable(
                    f"この試合はすでに http://{HOST}:{other} で開いています。"
                    "そのままブラウザで続けられます。開き直す場合は、起動中の端末で "
                    "Ctrl+C を押してから、もう一度実行してください。"
                )
    for candidate in candidates:
        listener = _listen(candidate)
        if listener is not None:
            return listener
    if port is None:
        raise PortUnavailable(
            f"ポート {candidates[0]}〜{candidates[-1]} がすべて使用中です。"
            "gui.port=番号 で空いているポートを指定してください。"
        )
    raise PortUnavailable(
        f"ポート {port} は別のプログラムが使用中です。別の番号を指定するか、"
        "指定を外して空いているポートを自動で選んでください。"
    )


def serve(app: FastAPI, listener: socket.socket) -> None:
    """Serve until Ctrl+C. Requests are not logged, so the address stays visible."""
    print(
        f"\nブラウザで開いてください: http://{HOST}:{listener.getsockname()[1]}"
        "\n終了するときは、この端末で Ctrl+C を押します。編集内容はその都度保存されています。\n",
        flush=True,
    )
    # An open page keeps video streams connected; do not wait for it to close.
    config = uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2)
    # uvicorn repeats the Ctrl+C after its orderly shutdown; that is no error.
    with contextlib.suppress(KeyboardInterrupt):
        uvicorn.Server(config).run(sockets=[listener])
    print("注釈の画面を終了しました。", flush=True)


__all__ = ["PortUnavailable", "reserve_port", "serve"]
