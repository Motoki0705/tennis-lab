"""Find, change and transfer the entries of one Google Drive account.

Every request can be repeated. A new entry gets its ID from Drive beforehand, so Drive
refuses to create it twice, and a transfer continues after the bytes that arrived.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import IO, Any

from .connection import (
    ANSWER_SECONDS,
    WORKERS,
    DriveConnection,
    DriveError,
    DriveLogin,
    Patience,
    Trouble,
    read_answer,
)
from .local import refuse_other_kinds

FOLDER = "application/vnd.google-apps.folder"
FOLDERS_PER_QUERY = 50
_BLOCK = 64 * 1024
_FIELDS = (
    "id,name,mimeType,parents,trashed,size,modifiedTime,"
    "md5Checksum,sha1Checksum,sha256Checksum"
)
Count = Callable[[int], None]
Report = Callable[[Mapping[str, int]], None]


class SameName(DriveError):
    """Drive holds several entries under one path, so a path cannot select one."""

    def __init__(self, path: str, identifiers: Iterable[str]) -> None:
        super().__init__(f"Ambiguous Drive path {path}; IDs={list(identifiers)}")
        self.details = {
            "next_step": "Compare them with `drive.py list` on their folder, and ask "
            "the user which one is right. Rename or remove the others in Google "
            "Drive in the browser; this command cannot select one of them"
        }


class Incomplete(DriveError):
    """Some files could not be transferred; all others were."""

    def __init__(self, failures: Mapping[str, BaseException]) -> None:
        shown = [f"{name}: {error}" for name, error in list(failures.items())[:5]]
        more = f" (+{len(failures) - 5} more)" if len(failures) > 5 else ""
        super().__init__(f"Not transferred: {'; '.join(shown)}{more}")
        self.failures = dict(failures)


@dataclass(frozen=True)
class DriveFile:
    """One file or folder, as Drive last described it."""

    id: str
    name: str
    parent: str = ""
    mime_type: str = ""
    modified: str = ""
    size: int | None = None
    hashes: Mapping[str, str] = field(default_factory=dict)
    trashed: bool = False

    @classmethod
    def of(cls, item: Mapping[str, Any]) -> DriveFile:
        hashes = {n: item.get(f"{n}Checksum") for n in ("md5", "sha1", "sha256")}
        return cls(
            id=item["id"],
            name=item["name"],
            parent=(item.get("parents") or [""])[0],
            mime_type=item["mimeType"],
            modified=item["modifiedTime"],
            size=int(item["size"]) if "size" in item else None,
            hashes={name: value for name, value in hashes.items() if value},
            trashed=item.get("trashed", False),
        )

    @property
    def directory(self) -> bool:
        return self.mime_type == FOLDER

    @property
    def md5(self) -> str | None:
        """The hash of the content; an entry without one cannot be downloaded."""
        return self.hashes.get("md5")


class _Reading:
    """The first bytes of an open file, which may grow meanwhile, with their MD5."""

    def __init__(self, stream: IO[bytes], size: int, count: Count) -> None:
        self.size, self.digest = size, hashlib.md5()
        self._stream, self._count = stream, count
        self._hashed = self._counted = 0

    def blocks(self, start: int) -> Iterator[bytes]:
        try:
            self._stream.seek(start)
            while start < self.size:
                block = self._stream.read(min(_BLOCK, self.size - start))
                if not block:
                    raise DriveError("The local file became shorter while it was read")
                start += len(block)
                if start > self._hashed:
                    self.digest.update(block[self._hashed - start :])
                    self._hashed = start
                yield block
                # This goes back when Drive had received less than was sent.
                self._count(start - self._counted)
                self._counted = start
        except OSError as error:
            # Only trouble with the connection is worth another attempt.
            raise DriveError(f"Cannot read the local file: {error}") from error


class _Tally:
    """What several threads have transferred together."""

    def __init__(self, sizes: Iterable[int], report: Report | None) -> None:
        self._lock, self._report = threading.Lock(), report
        self._total, self._bytes, self._files = sum(sizes), 0, 0

    def add(self, count: int) -> None:
        with self._lock:
            self._bytes += count

    def finish(self) -> None:
        with self._lock:
            self._files += 1

    def show(self) -> None:
        if self._report is not None:
            done = {"bytes": self._bytes, "files": self._files}
            self._report({**done, "total_bytes": self._total})


class DriveClient:
    """One Google Drive account; several threads may use it together."""

    def __init__(self, login: DriveLogin, *, patience: float = 90) -> None:
        self.connection = DriveConnection(login, patience)
        self._files = f"{login.api_url}/drive/v3/files"
        self._uploads = f"{login.api_url}/upload/drive/v3/files"
        self._about = f"{login.api_url}/drive/v3/about"
        self._ids_lock = threading.Lock()
        self._ids: list[str] = []
        self._ids_until = 0.0
        self._created: dict[str, DriveFile] = {}

    # --- finding entries ----------------------------------------------------

    def _listing(self, folders: Sequence[str]) -> dict[str, list[DriveFile]]:
        """Ask with one query for what is directly inside some folders."""
        parents = " or ".join(f"'{folder}' in parents" for folder in folders)
        query = {
            "q": f"({parents}) and trashed = false",
            "pageSize": "1000",
            "fields": f"nextPageToken,files({_FIELDS})",
        }
        files: list[DriveFile] = []
        while True:
            _, answer = self.connection.call("GET", self._files, query)
            files += map(DriveFile.of, answer["files"])
            if "nextPageToken" not in answer:
                break
            query["pageToken"] = answer["nextPageToken"]
        if len(folders) == 1:  # "root" has another ID in its entries.
            found = {folders[0]: files}
        else:
            found = {folder: [] for folder in folders if files}
            for file in files:
                found[file.parent].append(file)
        self._add_created(found)
        return found

    def _listings(
        self, folders: Iterable[str], depth: int | None
    ) -> Iterator[tuple[str, list[DriveFile]]]:
        """List some folders and those below them, a folder always before its own."""
        levels = dict.fromkeys(folders, 1)
        waiting, alone = deque(levels), list[str]()
        running: dict[Future[dict[str, list[DriveFile]]], list[str]] = {}
        with self.connection.workers() as pool:
            while waiting or alone or running:
                while (waiting or alone) and len(running) < WORKERS:
                    share = math.ceil(len(waiting) / (WORKERS - len(running)))
                    count = min(share, FOLDERS_PER_QUERY)
                    group = [waiting.popleft() for _ in range(count)] or [alone.pop()]
                    running[pool.submit(self._listing, group)] = group
                for call in wait(running, return_when=FIRST_COMPLETED).done:
                    group, found = running.pop(call), call.result()
                    if not found:
                        # Drive sometimes answers with nothing at all for several:
                        # https://issuetracker.google.com/issues/149522397
                        alone += group
                    for folder, files in found.items():
                        yield folder, files
                        if depth is None or levels[folder] < depth:
                            inner = [file.id for file in files if file.directory]
                            levels.update(dict.fromkeys(inner, levels[folder] + 1))
                            waiting += inner

    def children(self, folders: Iterable[str]) -> dict[str, list[DriveFile]]:
        """List what is directly inside each folder, same-named entries included."""
        return dict(self._listings(folders, 1))

    def _add_created(self, found: Mapping[str, list[DriveFile]]) -> None:
        """Do not let a listing that lags behind lead to a second copy."""
        for file in list(self._created.values()):
            if (siblings := found.get(file.parent)) is None:
                continue
            if all(file.id != sibling.id for sibling in siblings):
                current = self.get(file.id)
                if current and not current.trashed and current.parent == file.parent:
                    siblings.append(current)
                    continue
            self._created.pop(file.id, None)

    def get(self, identifier: str) -> DriveFile | None:
        """Describe one entry, or return None when it does not exist."""
        url = f"{self._files}/{identifier}"
        try:
            _, item = self.connection.call("GET", url, {"fields": _FIELDS})
        except DriveError as error:
            if error.reason != "notFound":
                raise
            return None
        return DriveFile.of(item)

    def follow(
        self, paths: Sequence[str], folder: str = "root", *, path: str = ""
    ) -> list[list[DriveFile]]:
        """Return the entries along each path below a folder, as far as they exist.

        Every folder on the way is listed as a whole, because Drive allows several
        entries with the same name. ``path`` leads to the folder, and completes the
        paths in error messages.
        """
        parts = [PurePosixPath(wanted).parts for wanted in paths]
        found: list[list[DriveFile]] = [[] for _ in paths]
        for depth in range(max(map(len, parts))):
            folders = {
                index: found[index][-1].id if depth else folder
                for index, names in enumerate(parts)
                if depth == len(found[index]) < len(names)
                and (not depth or found[index][-1].directory)
            }
            below = self.children(dict.fromkeys(folders.values()))
            for index, parent in folders.items():
                names = parts[index][: depth + 1]
                same = [file for file in below[parent] if file.name == names[-1]]
                if len(same) > 1:
                    place = str(PurePosixPath(path, *names))
                    raise SameName(place, [file.id for file in same])
                found[index] += same
        return found

    def walk(
        self, folder: str, *, depth: int | None = None
    ) -> list[tuple[str, DriveFile]]:
        """List everything below a folder by relative path, duplicates included."""
        places, found = {folder: ""}, []
        for parent, files in self._listings([folder], depth):
            for file in files:
                path = places[parent] + file.name
                found.append((path, file))
                if file.directory:
                    places[file.id] = f"{path}/"
        return sorted(found, key=lambda entry: (entry[0], entry[1].id))

    def tree(
        self, folder: str, *, path: str = "", depth: int | None = None
    ) -> dict[str, DriveFile]:
        """Map everything below a folder by relative path; each has to be unique.

        ``path`` leads to the folder, and completes the paths in error messages.
        """
        items: dict[str, DriveFile] = {}
        for name, file in self.walk(folder, depth=depth):
            unsafe = any(character in file.name for character in "/\\\0")
            if unsafe or file.name in {"", ".", ".."}:
                raise DriveError(f"Unsafe name in a Drive folder: {f'{path}/{name}'!r}")
            if name in items:
                place = str(PurePosixPath(path, name))
                raise SameName(place, [items[name].id, file.id])
            items[name] = file
        return items

    # --- changing entries ---------------------------------------------------

    def _new_id(self) -> str:
        """Take an ID for a new entry, which makes creating it safe to repeat."""
        with self._ids_lock:
            if not self._ids or time.monotonic() > self._ids_until:
                url, query = f"{self._files}/generateIds", {"count": "100"}
                self._ids = self.connection.call("GET", url, query)[1]["ids"]
                self._ids_until = time.monotonic() + 600
            return self._ids.pop()

    def _create(self, identifier: str, request: Callable[[], DriveFile]) -> DriveFile:
        try:
            file = request()
        except DriveError as error:
            # An earlier attempt had succeeded, and only its answer was lost.
            stored = self.get(identifier) if error.reason == "fileIdInUse" else None
            if stored is None:
                raise
            file = stored
        self._created[file.id] = file
        return file

    def _change(
        self,
        method: str,
        url: str,
        metadata: Mapping[str, Any],
        query: Mapping[str, str] | None = None,
    ) -> DriveFile:
        fields = {"fields": _FIELDS, **(query or {})}
        _, item = self.connection.call(
            method, url, fields, metadata, answer_seconds=ANSWER_SECONDS
        )
        return DriveFile.of(item)

    def make_folder(self, name: str, parent: str) -> DriveFile:
        """Create one folder; the caller has checked that the name is free."""
        identifier = self._new_id()
        metadata = {
            "id": identifier,
            "name": name,
            "mimeType": FOLDER,
            "parents": [parent],
        }
        return self._create(
            identifier, lambda: self._change("POST", self._files, metadata)
        )

    def make_folders(self, names: Iterable[str], parent: DriveFile) -> DriveFile:
        """Create one folder inside the other, and return the last one."""
        for name in names:
            parent = self.make_folder(name, parent.id)
        return parent

    def open_folder(self, path: str) -> DriveFile:
        """Follow a path from My Drive, and create what is missing below its start."""
        names = PurePosixPath(path).parts
        [found] = self.follow([path])
        if not found:
            raise DriveError(f"There is no folder {names[0]} in My Drive")
        for depth, file in enumerate(found, 1):
            if not file.directory:
                raise DriveError(f"Not a Drive folder: {'/'.join(names[:depth])}")
        return self.make_folders(names[len(found) :], found[-1])

    def move(self, file: DriveFile, name: str, parent: str) -> DriveFile:
        """Give a file, or a folder with all its content, another place and name."""
        parents = {"addParents": parent, "removeParents": file.parent}
        return self._change(
            "PATCH",
            f"{self._files}/{file.id}",
            {"name": name, "modifiedTime": file.modified},
            parents if parent != file.parent else None,
        )

    def trash(self, file: DriveFile) -> None:
        """Move a file, or a folder with all its content, into the trash."""
        url = f"{self._files}/{file.id}"
        if not self._change("PATCH", url, {"trashed": True}).trashed:
            raise DriveError(f"Google Drive did not move {file.name} into the trash")

    def quota(self) -> dict[str, int]:
        """Return the account's space in bytes; some accounts have no limit."""
        query = {"fields": "storageQuota"}
        _, answer = self.connection.call("GET", self._about, query)
        quota = {name: int(value) for name, value in answer["storageQuota"].items()}
        space = {
            "used": quota["usageInDrive"],
            "trashed": quota["usageInDriveTrash"],
            "other": quota["usage"] - quota["usageInDrive"],
        }
        if "limit" in quota:
            space["total"] = quota["limit"]
            space["free"] = quota["limit"] - quota["usage"]
        return space

    # --- content ------------------------------------------------------------

    def _receive(
        self, file: DriveFile, start: int, stop: int, write: Callable[[bytes], object]
    ) -> None:
        """Pass on a range of the content, over as many connections as it takes."""
        connection, patience = self.connection, Patience(self.connection)
        url = f"{self._files}/{file.id}?alt=media"
        while start < stop:
            try:
                headers = {"Range": f"bytes={start}-{stop - 1}"}
                with connection.exchange("GET", url, headers) as response:
                    if response.status != 206:
                        connection.check(response.status, read_answer(response))
                        raise DriveError(f"Unexpected answer: HTTP {response.status}")
                    _, total = response.headers["Content-Range"].split("/")
                    if total != str(file.size):
                        raise DriveError("The file was replaced on Drive meanwhile")
                    while block := read_answer(response, _BLOCK):
                        write(block)
                        start += len(block)
                        patience.worked()
                    if start < stop:
                        raise Trouble("the connection ended early")
            except Trouble as trouble:
                patience.wait(trouble)

    def read(self, file: DriveFile, start: int = 0, stop: int | None = None) -> bytes:
        """Return the content of a small file, or a range of a larger one."""
        assert file.size is not None
        blocks: list[bytes] = []
        self._receive(file, start, file.size if stop is None else stop, blocks.append)
        content = b"".join(blocks)
        if len(content) == file.size and hashlib.md5(content).hexdigest() != file.md5:
            raise DriveError(f"The content of {file.name} arrived damaged")
        return content

    def download(
        self, file: DriveFile, target: Path, count: Count = lambda size: None
    ) -> None:
        """Fetch one file, continuing after the bytes that an interrupted call left."""
        assert file.size is not None
        with target.open("a+b") as stream:
            kept = stream.tell()
            if kept > file.size:
                kept = stream.truncate(0)
            while not self._complete(file, stream, count):
                count(-file.size)
                stream.truncate(0)
                if not kept:
                    raise DriveError("The content differs from what Drive has listed")
                kept = 0  # What was here came from another version of the file.
        changed = round(datetime.fromisoformat(file.modified).timestamp() * 1000)
        os.utime(target, ns=(changed * 1_000_000, changed * 1_000_000))

    def _complete(self, file: DriveFile, stream: IO[bytes], count: Count) -> bool:
        """Append what is missing, and tell whether the whole content is right."""
        assert file.size is not None
        digest = hashlib.md5()

        def keep(block: bytes) -> None:
            digest.update(block)
            count(len(block))

        def write(block: bytes) -> None:
            stream.write(block)
            keep(block)

        stream.seek(0)
        while block := stream.read(_BLOCK):
            keep(block)
        self._receive(file, stream.tell(), file.size, write)
        return digest.hexdigest() == file.md5

    def upload(
        self,
        source: Path,
        name: str,
        parent: str,
        *,
        replaces: str | None = None,
        count: Count = lambda size: None,
    ) -> DriveFile:
        """Store one file as it is now; Drive shows it only when it is complete.

        An entry that is replaced keeps its ID, and until then its old content.
        """
        with source.open("rb") as stream:
            status = os.fstat(stream.fileno())
            reading = _Reading(stream, status.st_size, count)
            changed = datetime.fromtimestamp(status.st_mtime, UTC)
            metadata: dict[str, Any] = {
                "modifiedTime": changed.isoformat(timespec="milliseconds")
            }
            if replaces is not None:
                url = f"{self._uploads}/{replaces}"
                file = self._send("PATCH", url, metadata, reading)
            else:
                identifier = self._new_id()
                metadata |= {"id": identifier, "name": name, "parents": [parent]}
                file = self._create(
                    identifier,
                    lambda: self._send("POST", self._uploads, metadata, reading),
                )
        if (file.size, file.md5) != (reading.size, reading.digest.hexdigest()):
            raise DriveError("Drive has stored other content than was sent")
        return file

    def _send(
        self, method: str, url: str, metadata: Mapping[str, Any], reading: _Reading
    ) -> DriveFile:
        """Send the content at once; after a failure ask first what has arrived."""
        connection, patience = self.connection, Patience(self.connection)
        size = reading.size

        def begin() -> str:
            query = {"uploadType": "resumable", "fields": _FIELDS}
            length = {"X-Upload-Content-Length": str(size)}
            answer, _ = connection.call(method, url, query, metadata, length)
            return answer["Location"]

        session, arrived = begin(), 0
        ask = not size  # Nothing has to be sent for an empty file.
        while True:
            try:
                body = None if ask else reading.blocks(arrived)
                sent = "*" if ask else f"{arrived}-{size - 1}"
                headers = {
                    "Content-Range": f"bytes {sent}/{size}",
                    "Content-Length": "0" if ask else str(size - arrived),
                }
                with connection.exchange(
                    "PUT", session, headers, body, answer_seconds=ANSWER_SECONDS
                ) as response:
                    content = read_answer(response)
                if response.status in {404, 410}:
                    session = begin()
                    raise Trouble("the upload has to start again")
                if response.status != 308:
                    connection.check(response.status, content)
                    return DriveFile.of(json.loads(content))
                if not ask:
                    raise Trouble("only a part of the content has arrived")
                received = response.headers["Range"]
                position = int(received.rpartition("-")[2]) + 1 if received else 0
                if position > arrived:
                    patience.worked()
                arrived, ask = position, False
            except Trouble as trouble:
                patience.wait(trouble)
                ask = True

    # --- many files ---------------------------------------------------------

    def fetch(
        self, files: Mapping[str, DriveFile], folder: Path, report: Report | None = None
    ) -> None:
        """Download files under their relative names below one local folder.

        Files that have arrived stay when another one fails.
        """
        sizes = {name: file.size or 0 for name, file in files.items()}
        tally = _Tally(sizes.values(), report)

        def download(name: str) -> None:
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            self.download(files[name], target, tally.add)
            tally.finish()

        names = sorted(files, key=sizes.__getitem__, reverse=True)
        self._finished(names, self.connection.each(download, names, tick=tally.show))

    def send(
        self,
        paths: Mapping[str, Path],
        folder: str,
        stored: Mapping[str, DriveFile],
        report: Report | None = None,
    ) -> dict[str, DriveFile]:
        """Store files and folders under their relative names below one Drive folder.

        ``stored`` is what the folder holds: an existing file keeps its ID and gets the
        new content. Files that have arrived stay when another one fails.
        """
        refuse_other_kinds(paths, stored)
        kinds = {name: path.is_dir() for name, path in paths.items()}
        known = {name: file.id for name, file in stored.items() if file.directory}
        folders = self._make_folders(kinds, {**known, ".": folder})
        sizes = {name: 0 for name, directory in kinds.items() if not directory}
        for name in sizes:
            with contextlib.suppress(FileNotFoundError):
                sizes[name] = paths[name].stat().st_size
        tally = _Tally(sizes.values(), report)

        def upload(name: str) -> DriveFile:
            path = PurePosixPath(name)
            file = self.upload(
                paths[name],
                path.name,
                folders[str(path.parent)],
                replaces=stored[name].id if name in stored else None,
                count=tally.add,
            )
            tally.finish()
            return file

        names = sorted(sizes, key=sizes.__getitem__, reverse=True)
        uploads = self.connection.each(upload, names, tick=tally.show)
        self._finished(names, uploads)
        return {n: call.result() for n, call in zip(names, uploads, strict=True)}

    def copy(self, items: Mapping[str, DriveFile], folder: str) -> None:
        """Copy files and folders inside Drive to relative names below one folder.

        The names have to be free. A copy keeps the time of its original.
        """
        kinds = {name: item.directory for name, item in items.items()}
        folders = self._make_folders(kinds, {".": folder})

        def copy(name: str) -> DriveFile:
            path, identifier = PurePosixPath(name), self._new_id()
            url = f"{self._files}/{items[name].id}/copy"
            metadata = {
                "id": identifier,
                "name": path.name,
                "parents": [folders[str(path.parent)]],
                "modifiedTime": items[name].modified,
            }
            return self._create(identifier, lambda: self._change("POST", url, metadata))

        names = [name for name, directory in kinds.items() if not directory]
        self._finished(names, self.connection.each(copy, names))

    def _make_folders(
        self, kinds: Mapping[str, bool], known: Mapping[str, str]
    ) -> dict[str, str]:
        """Create the folders that relative names need, and return the IDs of all.

        ``kinds`` tells which names are folders themselves.
        """
        folders = dict(known)
        above = {str(path) for name in kinds for path in PurePosixPath(name).parents}
        missing = above | {name for name, directory in kinds.items() if directory}
        missing -= folders.keys()

        def make(name: str) -> str:
            path = PurePosixPath(name)
            return self.make_folder(path.name, folders[str(path.parent)]).id

        for depth in sorted({name.count("/") for name in missing}):
            level = [name for name in missing if name.count("/") == depth]
            calls = self.connection.each(make, level)
            folders |= {n: call.result() for n, call in zip(level, calls, strict=True)}
        return folders

    @staticmethod
    def _finished(names: Sequence[str], calls: Sequence[Future[Any]]) -> None:
        errors = {n: call.exception() for n, call in zip(names, calls, strict=True)}
        if failures := {name: error for name, error in errors.items() if error}:
            raise Incomplete(failures)
