"""In-process fake GitHub REST server for parent CLI profiling (never production).

Each request runs the existing fake-gh scenario code inside this process, so no
helper process is started per request. Scenario execution is serialized with a
file lock shared with the ``gh`` wrapper used for non-API subcommands; the
injected latency is slept outside that lock, as a real network round trip
would be. GET responses carry an ETag and honour ``If-None-Match`` with 304.
"""

from __future__ import annotations

import builtins
import fcntl
import hashlib
import io
import os
import re
import socket
import subprocess
import sys
import threading
import time
import types
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_STATUS = re.compile(r"HTTP/\S+ (\d{3})")


def gh_wrapper(scenario: str, python: str = sys.executable) -> str:
    """``gh`` executable for CLI subcommands, sharing the server's state lock."""
    return (
        f"#!{python}\n"
        "import fcntl, os\n"
        "_lock = open(os.environ['PARENT_PROFILE_GH_LOCK'], 'a')\n"
        "fcntl.flock(_lock, fcntl.LOCK_EX)\n"
        f"exec(compile({scenario!r}, 'fake-gh', 'exec'))\n"
    )


class _Proxy(types.ModuleType):
    """A module view whose selected attributes are replaced for one request."""

    def __init__(self, module: types.ModuleType, **overrides: Any) -> None:
        super().__init__(module.__name__)
        self._module = module
        self.__dict__.update(overrides)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)


class FakeGitHub:
    def __init__(
        self,
        scenario: str,
        *,
        state: Path,
        calls: Path,
        lock: Path,
        repository: Path,
        latency: float = 0.0,
    ) -> None:
        self.code = compile(scenario, "fake-gh", "exec")
        self.environment = {
            "PARENT_GH_STATE": str(state),
            "PARENT_GH_CALLS": str(calls),
        }
        self.lock_path = lock
        self.repository = repository
        self.latency = latency
        self.requests: Counter[str] = Counter()
        self._guard = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_port}/"

    def __enter__(self) -> FakeGitHub:
        handler = type("Handler", (_Handler,), {"github": self})
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        assert self._server is not None and self._thread is not None
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def take_counts(self) -> Counter[str]:
        with self._guard:
            counts, self.requests = self.requests, Counter()
        return counts

    def run(self, argv: list[str], payload: bytes) -> tuple[int, str, str]:
        """Execute the scenario once; returns (exit code, stdout, stderr)."""
        stdout, stderr = io.StringIO(), io.StringIO()
        repository = str(self.repository)

        def run_git(*args: Any, **options: Any) -> Any:
            options.setdefault("cwd", repository)
            return subprocess.run(*args, **options)

        def check_output(*args: Any, **options: Any) -> Any:
            options.setdefault("cwd", repository)
            return subprocess.check_output(*args, **options)

        modules = {
            "os": _Proxy(os, environ=dict(self.environment)),
            "sys": _Proxy(
                sys,
                argv=argv,
                stdin=io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8"),
                stdout=stdout,
                stderr=stderr,
            ),
            "subprocess": _Proxy(subprocess, run=run_git, check_output=check_output),
        }
        real_import = builtins.__import__

        def scenario_import(name: str, *args: Any, **kwargs: Any) -> Any:
            return modules.get(name) or real_import(name, *args, **kwargs)

        def scenario_print(*values: Any, file: Any = None, **kwargs: Any) -> None:
            print(*values, file=stdout if file is None else file, **kwargs)

        namespace = {
            "__name__": "__main__",
            "__builtins__": {
                **builtins.__dict__,
                "__import__": scenario_import,
                "print": scenario_print,
            },
        }
        code = 0
        with self._guard, self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                exec(self.code, namespace)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (exc.code is not None)
        return code, stdout.getvalue(), stderr.getvalue()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    github: FakeGitHub

    def log_message(self, *args: Any) -> None:
        pass

    def handle_request(self) -> None:
        github = self.github
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        endpoint = self.path.removeprefix("/")
        method = self.command
        payload = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if endpoint == "graphql":
            argv = ["gh", "api", "graphql", "--input", "-"]
        else:
            argv = ["gh", "api"]
            if method == "GET":
                argv.append("--include")
            argv += ["--method", method, endpoint]
            if method != "GET":
                argv += ["--input", "-"]
        code, output, _ = github.run(argv, payload)
        output = output.replace("\r\n", "\n")
        status = _STATUS.match(output)
        location = None
        if status:
            http_status = int(status[1])
            headers, _, body = output.partition("\n\n")
            if http_status == 302:
                found = re.search(r"^Location: ([^\n]+)$", headers, re.M | re.I)
                location = found[1] if found else None
        elif code:
            http_status, body = 503, '{"message": "fake scenario failure"}'
        else:
            http_status, body = 200, output
        encoded = body.encode()
        etag = None
        if method == "GET" and http_status == 200:
            etag = '"' + hashlib.sha256(encoded).hexdigest()[:32] + '"'
            if self.headers.get("If-None-Match") == etag:
                http_status, encoded = 304, b""
        with github._guard:
            github.requests[f"{method} {http_status}"] += 1
        # One fixed round trip per request, outside the scenario lock.
        if github.latency:
            time.sleep(github.latency)
        self.send_response(http_status)
        if location:
            self.send_header("Location", location)
        if etag:
            self.send_header("ETag", etag)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        if http_status != 304:
            self.wfile.write(encoded)

    do_GET = do_POST = do_PATCH = do_PUT = do_DELETE = handle_request
