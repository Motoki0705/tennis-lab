"""A Google Drive account that answers the requests of ``src.utils.google_drive``.

It has the properties that matter to its users: entries are addressed by ID, one folder
may hold several entries with the same name, and any request can fail. Unit tests reach
it in memory, below a real ``http.client``; other tests through a local HTTP server.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import io
import json
import re
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qsl, unquote_plus, urlsplit

import pytest

from src.utils.google_drive import connection

FOLDER = "application/vnd.google-apps.folder"
TIME = "2026-12-14T12:01:02.345Z"
SECRETS = {
    "client_id": "client-id-of-the-test",
    "client_secret": "client-secret-of-the-test",
    "refresh_token": "refresh-token-of-the-test",
}
STEP = 1000  # Drive keeps an interrupted upload only up to a multiple of some size.
Reply = tuple[int, dict[str, str], bytes]


@dataclass
class Node:
    """One Drive entry; ``content`` is None for a folder or a Google document."""

    id: str
    name: str
    parent: str
    content: bytes | None = None
    modified: str = TIME
    trashed: bool = False
    kind: str = ""

    def describe(self, fields: str) -> dict[str, Any]:
        """Return the requested fields only, as Drive does."""
        usual = FOLDER if self.content is None else "application/octet-stream"
        kind = self.kind or usual
        item: dict[str, Any] = {
            **{"id": self.id, "name": self.name, "parents": [self.parent]},
            **{
                "mimeType": kind,
                "modifiedTime": self.modified,
                "trashed": self.trashed,
            },
        }
        if self.content is not None:
            item["size"] = str(len(self.content))
            for name in ("md5", "sha1", "sha256"):
                item[f"{name}Checksum"] = hashlib.new(name, self.content).hexdigest()
        return {name: item[name] for name in fields.split(",") if name in item}


@dataclass
class Fault:
    """What happens to the next requests that match a regular expression.

    A number is an HTTP status. After "silent" nothing arrives any more, after "lost"
    the request was carried out without an answer, and "damaged" changes the content.
    "cut" and "stalled" transfer some bytes of the content; then the connection ends or
    falls silent. An action happens before the request arrives, which then succeeds.
    """

    match: str
    kind: str | int
    reason: str = ""
    after: int = 0
    times: int = 1
    action: Callable[[], object] | None = None


@dataclass
class Session:
    """An upload that was announced, with the bytes that have arrived."""

    target: str
    metadata: dict[str, Any]
    size: int
    fields: str
    content: bytes = b""
    done: Node | None = None


class Refused(Exception):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason


class FakeDrive:
    """One account; the paths of its methods are relative to the project folder."""

    def __init__(self, top: str = "tennis_lab") -> None:
        self.lock = threading.RLock()
        self.nodes: dict[str, Node] = {}
        self.issued: set[str] = set()
        self.sessions: dict[str, Session] = {}
        self.faults: list[Fault] = []
        self.requests: list[str] = []  # "METHOD /path?query bytes=0-9"
        self.sent = 0  # bytes of content that uploads have sent
        self.connections = 0
        self.origin = "https://www.googleapis.com"
        self.origins: set[str] = set()
        self.epoch = 0  # Connections from an earlier one are dead.
        self.token = 0
        self.revoked = False
        self.offline = False
        self.page = 1000
        self.forgets_groups = False  # answers nothing at all for several folders
        self.unlisted: set[str] = set()  # exist, but no listing shows them yet
        self.limit: int | None = 10**9
        self.released = threading.Event()
        self.root = self.add("", "My Drive").id
        self.top = self.add(self.root, top)

    # --- what a test prepares and looks at -----------------------------------

    def _new_id(self) -> str:
        self.issued.add(identifier := f"id-{len(self.issued) + 1}")
        return identifier

    def add(self, parent: Node | str, name: str, content: bytes | None = None) -> Node:
        """Add an entry even when the folder already has one with this name."""
        above = parent.id if isinstance(parent, Node) else parent
        node = Node(self._new_id(), name, above, content)
        self.nodes[node.id] = node
        return node

    def inside(self, folder: str) -> list[Node]:
        nodes = self.nodes.values()
        return [n for n in nodes if n.parent == folder and not n.trashed]

    def at(self, path: str) -> Node | None:
        """Return the only entry at a path, if there is one."""
        node = self.top
        for name in PurePosixPath(path).parts:
            same = [child for child in self.inside(node.id) if child.name == name]
            assert len(same) < 2, f"several entries at {path}"
            if not same:
                return None
            node = same[0]
        return node

    def folder(self, path: str) -> Node:
        """Return a folder, creating what is missing."""
        if (node := self.at(path)) is None:
            pure = PurePosixPath(path)
            node = self.add(self.folder(str(pure.parent)), pure.name)
        return node

    def put(self, path: str, content: bytes) -> Node:
        """Create a file, or change the content of an existing one."""
        if (node := self.at(path)) is None:
            pure = PurePosixPath(path)
            return self.add(self.folder(str(pure.parent)), pure.name, content)
        node.content = content
        return node

    def tree(self, path: str = ".") -> dict[str, bytes | None]:
        """Map the relative path of everything below a folder to its content."""
        found: dict[str, bytes | None] = {}
        start = self.at(path)
        level = [("", start)] if start else []
        while level:
            prefix, folder = level.pop()
            for child in self.inside(folder.id):
                assert prefix + child.name not in found, f"{child.name} exists twice"
                found[prefix + child.name] = child.content
                level.append((f"{prefix}{child.name}/", child))
        return found

    def files(self, path: str = ".") -> dict[str, bytes]:
        tree = self.tree(path).items()
        return {name: content for name, content in tree if content is not None}

    def trash(self, node: Node) -> None:
        """Whatever is inside at this moment becomes part of the trash, too."""
        for child in self.inside(node.id):
            self.trash(child)
        node.trashed = True

    def fail(self, match: str, kind: str | int, **details: Any) -> None:
        self.faults.append(Fault(match, kind, **details))

    def before(self, match: str, action: Callable[[], object]) -> None:
        """Do something when the first matching request is on its way."""
        self.faults.append(Fault(match, "", action=action))

    def hang_up(self) -> None:
        """End all connections that are open now."""
        self.epoch += 1

    def asked(self, match: str) -> list[str]:
        return [request for request in self.requests if re.search(match, request)]

    @property
    def changes(self) -> list[str]:
        """The requests that were meant to change something."""
        return self.asked(r"^(POST|PATCH|PUT) /(drive|upload|session)/")

    def login(self, folder: Path, origin: str | None = None) -> Path:
        """Write a private rclone configuration with a login for this account."""
        lines = [
            *("[gdrive]", "type = drive", "scope = drive", "team_drive =", ""),
            *(f"{name} = {SECRETS[name]}" for name in ("client_id", "client_secret")),
            f"token = {json.dumps({'refresh_token': SECRETS['refresh_token']})}",
        ]
        if origin is not None:
            lines += [f"api_url = {origin}", f"token_url = {origin}/token"]
        config = folder / "rclone.conf"
        config.write_text("\n".join([*lines, ""]))
        config.chmod(0o600)
        return config

    # --- how requests arrive --------------------------------------------------

    def connect(self, origin: str) -> http.client.HTTPConnection:
        """Take the place of ``connection.connect``, without a network."""
        if self.offline:
            raise connection.Trouble("offline")
        with self.lock:
            self.connections += 1
            self.origins.add(origin)
        opened = http.client.HTTPConnection("drive.test")
        opened.sock = _Socket(self)  # type: ignore[assignment]
        return opened

    @contextlib.contextmanager
    def serve(self) -> Iterator[str]:
        """Answer on a local port until the block ends."""
        drive = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _answer(self) -> None:
                headers = dict(self.headers.items())
                request = _Request(drive, self.command, self.path, headers)
                content, end = request.answer(self.rfile.read(request.arriving))
                with contextlib.suppress(ConnectionError):
                    self.wfile.write(content)
                    self.wfile.flush()
                if end == "silent":
                    drive.released.wait(60)
                self.close_connection = bool(end)

            do_GET = do_POST = do_PUT = do_PATCH = _answer

            def log_message(self, *_: object) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 64

            def handle_error(self, *_: object) -> None:
                """A client that was interrupted has closed its connections."""

        server = Server(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        self.origin = f"http://127.0.0.1:{server.server_port}"
        try:
            yield self.origin
        finally:
            self.released.set()
            server.shutdown()
            thread.join()
            server.server_close()

    # --- what Drive does --------------------------------------------------------

    def fault(self, request: str) -> Fault | None:
        with self.lock:
            for fault in self.faults:
                if fault.times and re.search(fault.match, request):
                    fault.times -= 1
                    if fault.action is None:
                        return fault
                    fault.action()
        return None

    def handle(
        self, method: str, target: str, headers: Mapping[str, str], body: bytes
    ) -> Reply:
        """Answer one request that has arrived completely."""
        url = urlsplit(target)
        query = dict(parse_qsl(url.query))
        with self.lock:
            self.requests.append(_readable(method, target, headers))
            try:
                if url.path == "/token":
                    return self._log_in(dict(parse_qsl(body.decode())))
                if headers.get("Authorization") != f"Bearer token-{self.token}":
                    raise Refused(401, "authError")
                if url.path.startswith("/session/"):
                    return self._receive(url.path, headers, body)
                metadata = json.loads(body) if body else {}
                reply = self._route(method, url.path, query, metadata, headers)
            except Refused as error:
                return refusal(error.status, error.reason)
        return (
            reply if isinstance(reply, tuple) else (200, {}, json.dumps(reply).encode())
        )

    def _log_in(self, form: dict[str, str]) -> Reply:
        assert form == {**SECRETS, "grant_type": "refresh_token"}
        if self.revoked:
            return 400, {}, b'{"error": "invalid_grant"}'
        self.token += 1
        answer = {"access_token": f"token-{self.token}", "expires_in": 3599}
        return 200, {}, json.dumps(answer).encode()

    def _route(
        self,
        method: str,
        path: str,
        query: dict[str, str],
        metadata: dict[str, Any],
        headers: Mapping[str, str],
    ) -> Reply | dict[str, Any]:
        path = path.removesuffix("/")
        fields = query.get("fields", "id,name,mimeType")
        if path.startswith("/upload"):
            assert query["uploadType"] == "resumable"
            target = path.removeprefix("/upload/drive/v3/files").lstrip("/")
            size = int(headers["X-Upload-Content-Length"])
            return self._announce(Session(target, metadata, size, fields))
        match (method, *path.removeprefix("/drive/v3/").split("/")):
            case ("GET", "about"):
                return {"storageQuota": self._quota()}
            case ("GET", "files", "generateIds"):
                return {"ids": [self._new_id() for _ in range(int(query["count"]))]}
            case ("GET", "files"):
                return self._list(query)
            case ("GET", "files", identifier) if query.get("alt") == "media":
                return self._content(self._existing(identifier), headers)
            case ("GET", "files", identifier):
                return self._existing(identifier).describe(fields)
            case ("POST", "files"):
                assert metadata["mimeType"] == FOLDER
                return self._create(metadata, None).describe(fields)
            case ("POST", "files", identifier, "copy"):
                content = self._existing(identifier).content
                return self._create(metadata, content).describe(fields)
            case ("PATCH", "files", identifier):
                node = self._existing(identifier)
                assert query.get("removeParents", node.parent) == node.parent
                node.parent = query.get("addParents", node.parent)
                return self._change(node, metadata).describe(fields)
        raise AssertionError(f"Unknown request: {method} {path}")

    def _existing(self, identifier: str) -> Node:
        if (node := self.nodes.get(identifier)) is None:
            raise Refused(404, "notFound")
        return node

    def _create(self, metadata: Mapping[str, Any], content: bytes | None) -> Node:
        identifier, [parent] = metadata["id"], metadata["parents"]
        if identifier in self.nodes:
            raise Refused(409, "fileIdInUse")
        if identifier not in self.issued:
            raise Refused(400, "invalid")
        self._existing(parent)
        node = Node(identifier, metadata["name"], parent, content)
        self.nodes[identifier] = node
        return self._change(node, metadata)

    def _change(self, node: Node, metadata: Mapping[str, Any]) -> Node:
        node.name = metadata.get("name", node.name)
        # Drive takes the present time when a request names none.
        node.modified = metadata.get("modifiedTime", "2030-01-01T00:00:00.000Z")
        if metadata.get("trashed"):
            self.trash(node)
        return node

    def _list(self, query: dict[str, str]) -> dict[str, Any]:
        folders = re.findall(r"'([^']+)' in parents", query["q"])
        assert query["q"].endswith(" and trashed = false")
        if len(folders) > 1 and self.forgets_groups:
            return {"files": []}
        folders = [self.root if name == "root" else name for name in folders]
        found = [n for folder in folders for n in self.inside(folder)]
        found = [node for node in found if node.id not in self.unlisted]
        start = int(query.get("pageToken", 0))
        stop = start + min(self.page, int(query["pageSize"]))
        [fields] = re.findall(r"files\((.*)\)", query["fields"])
        answer: dict[str, Any] = {
            "files": [node.describe(fields) for node in found[start:stop]]
        }
        return answer | ({"nextPageToken": str(stop)} if stop < len(found) else {})

    def _content(self, node: Node, headers: Mapping[str, str]) -> Reply:
        assert node.content is not None
        first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        if first >= len(node.content):
            raise Refused(416, "requestedRangeNotSatisfiable")
        content = node.content[first : last + 1]
        end = first + len(content) - 1
        place = {"Content-Range": f"bytes {first}-{end}/{len(node.content)}"}
        return 206, place, content

    def _quota(self) -> dict[str, str]:
        sizes = [(len(n.content or b""), n.trashed) for n in self.nodes.values()]
        used, trashed = sum(n for n, _ in sizes), sum(n for n, gone in sizes if gone)
        quota = {"usage": used + 7, "usageInDrive": used, "usageInDriveTrash": trashed}
        if self.limit is not None:
            quota["limit"] = self.limit
        return {name: str(value) for name, value in quota.items()}

    # --- uploads ----------------------------------------------------------------

    def _announce(self, session: Session) -> Reply:
        if session.target:
            self._existing(session.target)
        used = sum(len(node.content or b"") for node in self.nodes.values())
        if self.limit is not None and used + session.size > self.limit:
            raise Refused(403, "storageQuotaExceeded")
        path = f"/session/{len(self.sessions) + 1}"
        self.sessions[path] = session
        return 200, {"Location": f"{self.origin}{path}"}, b""

    def _receive(self, path: str, headers: Mapping[str, str], body: bytes) -> Reply:
        if (session := self.sessions.get(path)) is None:
            raise Refused(404, "notFound")
        place, size = headers["Content-Range"].removeprefix("bytes ").split("/")
        assert int(size) == session.size
        if place != "*" and session.done is None:
            first, last = map(int, place.split("-"))
            assert (first, last + 1) == (len(session.content), session.size)
            self.sent += len(body)
            session.content += body
        if len(session.content) < session.size:
            session.content = session.content[: len(session.content) // STEP * STEP]
            stored = len(session.content)
            return 308, {"Range": f"bytes=0-{stored - 1}"} if stored else {}, b""
        if session.done is None:
            session.done = self._finish(session)
        return 200, {}, json.dumps(session.done.describe(session.fields)).encode()

    def _finish(self, session: Session) -> Node:
        if not session.target:
            return self._create(session.metadata, session.content)
        node = self._existing(session.target)
        node.content = session.content
        return self._change(node, session.metadata)


def refusal(status: int, reason: str) -> Reply:
    error = {
        "code": status,
        "message": f"Refused: {reason}",
        "errors": [{"reason": reason}],
    }
    return status, {}, json.dumps({"error": error}).encode()


class _Request:
    """One request, with the fault that it meets."""

    def __init__(
        self, drive: FakeDrive, method: str, target: str, headers: Mapping[str, str]
    ) -> None:
        self._drive, self._request = drive, (method, target, headers)
        self._fault = drive.fault(_readable(method, target, headers))
        size = int(headers.get("Content-Length", 0))
        self.interrupted = self._fault is not None and bool(
            size and self._fault.kind in {"cut", "stalled"}
        )
        self.arriving = self._fault.after if self._fault and self.interrupted else size

    def answer(self, body: bytes) -> tuple[bytes, str]:
        """Return the raw answer, and "closed" or "silent" when nothing follows it."""
        fault, drive = self._fault, self._drive
        if fault is None:
            return _raw(drive.handle(*self._request, body)), ""
        if isinstance(fault.kind, int):
            drive.requests.append(_readable(*self._request))
            return _raw(refusal(fault.kind, fault.reason)), ""
        if fault.kind == "silent":
            return b"", "silent"
        if fault.kind == "damaged" and body:
            return _raw(drive.handle(*self._request, b"?" + body[1:])), ""
        status, headers, content = drive.handle(*self._request, body)
        end = "silent" if fault.kind == "stalled" else "closed"
        if fault.kind == "lost" or self.interrupted:
            return b"", end
        if fault.kind == "damaged":
            return _raw((status, headers, b"?" + content[1:])), ""
        kept = _raw((status, headers, content))
        return kept[: len(kept) - len(content) + fault.after], end


def _readable(method: str, target: str, headers: Mapping[str, str]) -> str:
    place = f" {headers['Range']}" if "Range" in headers else ""
    return f"{method} {unquote_plus(target)}{place}"


def _raw(reply: Reply) -> bytes:
    status, headers, content = reply
    lines = [f"HTTP/1.1 {status} {http.client.responses.get(status, 'Resume')}"]
    lines += [f"{name}: {value}" for name, value in headers.items()]
    lines += [f"Content-Length: {len(content)}", "", ""]
    return "\r\n".join(lines).encode() + content


class _Socket:
    """Takes the place of a connected socket below ``http.client``."""

    def __init__(self, drive: FakeDrive) -> None:
        self._drive, self._epoch = drive, drive.epoch
        self._head = self._body = b""
        self._request: _Request | None = None

    def sendall(self, data: bytes) -> None:
        if self._request is None:
            self._head += data
            if b"\r\n\r\n" not in self._head:
                return
            head, _, data = self._head.partition(b"\r\n\r\n")
            line, _, fields = head.partition(b"\r\n")
            method, target, _ = line.decode().split(" ")
            headers = dict(re.findall("(.+?): (.*)\r\n", fields.decode() + "\r\n"))
            self._request = _Request(self._drive, method, target, headers)
        self._body += data
        if self._request.interrupted and len(self._body) >= self._request.arriving:
            _, end = self._request.answer(self._body[: self._request.arriving])
            raise TimeoutError if end == "silent" else ConnectionResetError

    def makefile(self, _: str) -> io.BufferedReader:
        request, body = self._request, self._body
        self._head = self._body = b""
        self._request = None
        assert request is not None
        if self._epoch != self._drive.epoch:
            return io.BufferedReader(_Answer(b"", ""))
        return io.BufferedReader(_Answer(*request.answer(body)))

    def settimeout(self, _: float) -> None:
        pass

    def close(self) -> None:
        pass


class _Answer(io.RawIOBase):
    def __init__(self, content: bytes, end: str) -> None:
        super().__init__()
        self._content, self._end = io.BytesIO(content), end

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        count = self._content.readinto(buffer)
        if not count and self._end == "silent":
            raise TimeoutError
        return count


@pytest.fixture
def account(monkeypatch: pytest.MonkeyPatch) -> FakeDrive:
    """An account in memory that every client of this process reaches, without waits."""
    drive = FakeDrive()
    monkeypatch.setattr(connection, "connect", drive.connect)
    monkeypatch.setattr(connection, "PAUSES", (0.0,))
    return drive
