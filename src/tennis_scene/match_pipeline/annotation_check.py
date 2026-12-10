"""Run the same validation from ./check without exposing the checkout."""

from __future__ import annotations

import json
import socketserver
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Thread
from uuid import uuid4

CHECK = b"""#!/usr/bin/env python
import json
import os
import socket
import sys
from pathlib import Path

try:
    candidate = Path("annotation.json")
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("annotation.json must be a regular file")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect("\\0" + os.environ["TENNIS_MATCH_CHECK_SOCKET"])
        connection.sendall(candidate.read_bytes())
        connection.shutdown(socket.SHUT_WR)
        with connection.makefile("rb") as result:
            error = json.load(result)
    if error is not None:
        raise ValueError(error)
except (OSError, KeyError, ValueError) as error:
    print(error, file=sys.stderr)
    raise SystemExit(1)
print("annotation.json is valid")
"""

_MAX_CANDIDATE_BYTES = 64 << 20


@contextmanager
def annotation_check(validate: Callable[[bytes], object]) -> Iterator[str]:
    """Accept only candidate bytes and return validation diagnostics."""
    address = f"tennis-match-check-{uuid4().hex}"

    class Handler(socketserver.StreamRequestHandler):
        timeout = 10

        def handle(self) -> None:
            try:
                raw = self.rfile.read(_MAX_CANDIDATE_BYTES + 1)
                if len(raw) > _MAX_CANDIDATE_BYTES:
                    raise ValueError(
                        "annotation.json exceeds the checker request limit"
                    )
                validate(raw)
            except (OSError, ValueError) as error:
                result: str | None = str(error)
            else:
                result = None
            self.wfile.write(json.dumps(result).encode())

    # Abstract Unix sockets avoid the filesystem path limit for build worktrees.
    with socketserver.UnixStreamServer("\0" + address, Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        worker.start()
        try:
            yield address
        finally:
            server.shutdown()
            worker.join()
