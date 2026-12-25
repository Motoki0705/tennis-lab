"""Artifact persistence through the Google Drive API.

Colab ends the VM of a GPU session as soon as ``rclone`` transfers something there, so
this is the store for training on Colab.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from src.utils.google_drive import (
    DriveClient,
    DriveError,
    DriveFile,
    DriveLogin,
    Incomplete,
    LocalHashes,
    local_tree,
)

from .contracts import ArtifactStoreError
from .remote import RemoteArtifactStore

# A run is worth more than the time that an outage costs it.
PATIENCE_SECONDS = 900
ATTEMPTS = 3
Failures = Mapping[str, BaseException]


@contextmanager
def _store_errors() -> Iterator[None]:
    try:
        yield
    except DriveError as error:
        raise ArtifactStoreError(str(error)) from error


class GoogleDriveArtifactStore(RemoteArtifactStore):
    """Mirror a local run tree to one Drive folder, from one thread at a time.

    Drive shows a file only when it is complete. Every operation finds the folder by
    its path, because a remembered one could be in the trash by now.
    """

    def __init__(
        self, local_root: Path, *, remote: str, remote_root: str, config_path: Path
    ) -> None:
        super().__init__(
            local_root, remote=remote, remote_root=remote_root, config_path=config_path
        )
        with _store_errors():
            login = DriveLogin.read(self.config_path, remote)
        self._client = DriveClient(login, patience=PATIENCE_SECONDS)
        self._hashes = LocalHashes()

    def publish_file(self, path: Path) -> None:
        name = self.relative_path(path).as_posix()

        def save() -> Failures:
            if not path.is_file() or path.is_symlink():
                raise ArtifactStoreError(f"artifact is not a regular file: {path}")
            folder = self._client.open_folder(self.remote_root)
            [line] = self._client.follow([name], folder.id, path=self.remote_root)
            parts = PurePosixPath(name).parts
            stored = {
                "/".join(parts[:depth]): file for depth, file in enumerate(line, 1)
            }
            return self._send({name: path}, folder, stored)

        self._repeat(save)

    def sync_tree(self) -> None:
        def save() -> Failures:
            root = self.local_root
            if not root.is_dir() or root.is_symlink():
                raise ArtifactStoreError(
                    f"local artifact root is not a regular directory: {root}"
                )
            folder = self._client.open_folder(self.remote_root)
            stored = self._client.tree(folder.id, path=self.remote_root)
            failures = self._send(local_tree(root), folder, stored)
            # Temporary files come and go while a run is being saved.
            gone = FileNotFoundError
            return {n: e for n, e in failures.items() if not isinstance(e, gone)}

        self._repeat(save)

    def fetch_file(self, path: Path) -> None:
        with _store_errors():
            stored = self._stored(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.downloading-{uuid.uuid4().hex}")
            try:
                self._client.download(stored, temporary)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def remove_file(self, path: Path) -> None:
        with _store_errors():
            self._client.trash(self._stored(path))

    def _stored(self, path: Path) -> DriveFile:
        remote = f"{self.remote_root}/{self.relative_path(path).as_posix()}"
        [line] = self._client.follow([remote])
        if len(line) < len(PurePosixPath(remote).parts) or line[-1].directory:
            raise ArtifactStoreError(f"no such file on Google Drive: {remote}")
        return line[-1]

    def _repeat(self, save: Callable[[], Failures]) -> None:
        """Save again what another process changed while it was being read."""
        with _store_errors():
            for _ in range(ATTEMPTS):
                if not (failures := save()):
                    return
            raise Incomplete(failures)

    def _send(
        self,
        paths: Mapping[str, Path],
        folder: DriveFile,
        stored: Mapping[str, DriveFile],
    ) -> Failures:
        """Send what differs from Drive, and return what could not be sent."""
        failures: dict[str, BaseException] = {}
        different = {}
        for name, path in paths.items():
            try:
                if self._differs(path, stored.get(name)):
                    different[name] = path
            except FileNotFoundError as error:
                failures[name] = error
        try:
            self._client.send(different, folder.id, stored)
        except Incomplete as error:
            failures.update(error.failures)
        return failures

    def _differs(self, path: Path, stored: DriveFile | None) -> bool:
        if stored is None or stored.directory or path.is_dir():
            return stored is None or stored.directory != path.is_dir()
        same_size = path.stat().st_size == stored.size
        return not (same_size and self._hashes(path) == stored.md5)
