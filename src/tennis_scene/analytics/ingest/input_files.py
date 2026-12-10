"""Decode the bytes whose identities are recorded by ingest."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any


def sha256_value(value: object, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label}: expected a lowercase SHA-256")
    return value


def decode_json(raw: bytes, label: str) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError(f"{label}: duplicate JSON key")
        return obj

    def invalid_constant(value: str) -> None:
        raise ValueError(f"{label}: invalid JSON number {value}")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)


def json_object(raw: bytes, label: str) -> dict[str, Any]:
    value = decode_json(raw, label)
    if not isinstance(value, dict):
        raise ValueError(f"{label}: expected a JSON object")
    return value


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True, slots=True)
class FileRef:
    path: Path
    sha256: str

    @classmethod
    def from_manifest(
        cls, root: Path, row: dict[str, Any], *, within: Path | None = None
    ) -> FileRef:
        relative = Path(row["path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(within or root):
            raise ValueError(f"Pinned file path escapes its directory: {relative}")
        return cls(path, row["sha256"])

    def verify(self) -> Path:
        if file_sha256(self.path) != self.sha256:
            raise ValueError(f"Pinned file SHA-256 mismatch: {self.path}")
        return self.path

    def read_json(self) -> dict[str, Any]:
        data = self.path.read_bytes()
        if sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"Pinned file SHA-256 mismatch: {self.path}")
        document = json.loads(data)
        if not isinstance(document, dict):
            raise ValueError(f"Expected a pinned JSON object: {self.path}")
        return document
