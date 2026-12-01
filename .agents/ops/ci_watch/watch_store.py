"""The watch journal and cache, using the collector's evidence and lineage store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .store import Store, encode


class WatchStore(Store):
    def __init__(self, directory: Path, *, readonly: bool = False) -> None:
        super().__init__(directory, readonly=readonly)
        if not readonly:
            self.db.execute(
                """CREATE TABLE IF NOT EXISTS main_watch (
                    kind TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
                    PRIMARY KEY(kind, key)
                )"""
            )

    def get(self, kind: str, key: str) -> dict[str, Any] | None:
        row = self.db.execute(
            "SELECT value FROM main_watch WHERE kind=? AND key=?", (kind, key)
        ).fetchone()
        return None if row is None else dict(json.loads(row[0]))

    def put(self, kind: str, key: str, value: dict[str, Any]) -> None:
        self.db.execute(
            "INSERT INTO main_watch VALUES (?,?,?) "
            "ON CONFLICT(kind, key) DO UPDATE SET value=excluded.value",
            (kind, key, encode(value)),
        )

    def remove(self, kind: str, key: str) -> None:
        self.db.execute("DELETE FROM main_watch WHERE kind=? AND key=?", (kind, key))

    def rows(self, kind: str) -> dict[str, dict[str, Any]]:
        return {
            key: json.loads(value)
            for key, value in self.db.execute(
                "SELECT key, value FROM main_watch WHERE kind=? ORDER BY rowid", (kind,)
            )
        }
