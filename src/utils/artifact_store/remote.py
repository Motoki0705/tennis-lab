"""What every store that keeps a run tree on a remote has in common."""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

from .contracts import ArtifactStore, ArtifactStoreError

_REMOTE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class RemoteArtifactStore(ArtifactStore):
    """A local run tree and its folder on one remote of a private rclone login."""

    def __init__(
        self, local_root: Path, *, remote: str, remote_root: str, config_path: Path
    ) -> None:
        super().__init__(local_root)
        if not _REMOTE_RE.fullmatch(remote):
            raise ArtifactStoreError(f"invalid rclone remote name: {remote!r}")
        parts = remote_root.split("/")
        candidate = PurePosixPath(remote_root)
        if (
            not remote_root
            or remote_root != remote_root.strip()
            or candidate.is_absolute()
            or any(part in {"", ".", ".."} for part in parts)
            or ":" in remote_root
            or "\\" in remote_root
        ):
            raise ArtifactStoreError(
                "remote_root must be a normalized non-empty POSIX relative path"
            )
        resolved_config = config_path.expanduser().resolve(strict=False)
        if not resolved_config.is_file() or resolved_config.is_symlink():
            raise ArtifactStoreError(
                f"rclone configuration is not a regular file: {resolved_config}"
            )
        if os.name == "posix" and resolved_config.stat().st_mode & 0o077:
            raise ArtifactStoreError(
                f"rclone configuration must not be accessible by group/other: {resolved_config}"
            )
        self.remote = remote
        self.remote_root = candidate.as_posix()
        self.config_path = resolved_config

    @property
    def enabled(self) -> bool:
        return True

    @property
    def remote_uri(self) -> str:
        return f"{self.remote}:{self.remote_root}"
