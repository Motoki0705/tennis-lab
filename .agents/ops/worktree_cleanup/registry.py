"""Restore interrupted expiry writes under the owner-change fence."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from registry.state import Store


class ExpiryStore(Store):
    _expiry_journal = True

    @property
    def journal(self) -> Path:
        return self.directory / "worktree-expiry-transaction.json"

    @contextmanager
    def locked(self) -> Iterator[Store]:
        # Journal recovery can write owner rows. Serialize it with board sends.
        with self.ownership(), super().locked():
            yield self
