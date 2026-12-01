"""Versioned registry and local-only payloads."""

from __future__ import annotations

import fcntl
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from src.utils.io import write_json_atomic
from src.utils.paths import PROJECT_ROOT

from .schemas import CleanDocument, KnowledgeItem, SourceCandidate, SourceRecord


def validate_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", value):
        raise ValueError(f"invalid corpus identifier: {value!r}")
    return value


def _directory(path: Path, *, private: bool = False) -> Path:
    path.mkdir(mode=0o700 if private else 0o755, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"corpus path is not a real directory: {path}")
    if private and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise ValueError(f"corpus payload directory must be owner-only: {path}")
    return path


@contextmanager
def exclusive_file(path: Path) -> Iterator[None]:
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


class CorpusStore:
    def __init__(self, version: str, *, root: Path | None = None) -> None:
        version = validate_id(version)
        if root is None:
            root = PROJECT_ROOT / "data" / "tennis_domain_corpus"
        # The shared worktree data/ link is permitted. Everything below it is real.
        root = _directory(root.parent.resolve(strict=True) / root.name)
        self.registry_dir = _directory(_directory(root / version) / "registry")
        private_root = _directory(root / ".private", private=True)
        self._version_dir = _directory(private_root / version, private=True)
        self._raw_dir = _directory(self._version_dir / "raw", private=True)
        self._clean_dir = _directory(self._version_dir / "clean", private=True)
        self._locks = _directory(self._version_dir / "locks", private=True)
        self.request_state_dir = _directory(private_root / ".requests", private=True)

    @property
    def training_dir(self) -> Path:
        return _directory(self._version_dir / "training", private=True)

    def _source_path(self, source_id: str) -> Path:
        return self.registry_dir / f"{validate_id(source_id)}.json"

    def source(self, source_id: str) -> SourceRecord:
        record: SourceRecord = SourceRecord.model_validate_json(
            self._source_path(source_id).read_bytes()
        )
        if record.id != source_id:
            raise ValueError(f"source ID differs from registry filename: {source_id}")
        return record

    def sources(self) -> dict[str, SourceRecord]:
        return {
            path.stem: self.source(path.stem)
            for path in sorted(self.registry_dir.glob("*.json"))
        }

    def _raw_path(self, record: SourceRecord) -> Path:
        if record.status != "acquired" or record.raw is None:
            raise ValueError("raw access requires an acquired registry record")
        suffix = "html" if record.raw.media_type == "text/html" else "pdf"
        return self._raw_dir / f"{record.raw.content_hash}.{suffix}"

    def _checked_raw(self, record: SourceRecord) -> bytes:
        path = self._raw_path(record)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError(f"raw artifact must be an owner-only regular file: {path}")
        payload = path.read_bytes()
        assert record.raw is not None
        if (len(payload), sha256(payload).hexdigest()) != (
            record.raw.size_bytes,
            record.raw.content_hash,
        ):
            raise ValueError(f"raw integrity check failed for {record.id}")
        return payload

    def read_raw(self, source_id: str) -> bytes:
        return self._checked_raw(self.source(source_id))

    def save_source(
        self, record: SourceRecord, *, payload: bytes | None = None
    ) -> SourceRecord:
        # Revalidate at the filesystem boundary, including records copied with updates.
        record = SourceRecord.model_validate(record.model_dump())
        if (record.status == "acquired") != (payload is not None):
            raise ValueError("only an acquired source may save raw bytes")
        path = self._source_path(record.id)
        with exclusive_file(self._locks / f"{record.id}.lock"):
            if path.exists():
                previous = self.source(record.id)
                if previous.status == "acquired":
                    fields = set(SourceCandidate.model_fields)
                    if (
                        previous.model_dump(include=fields)
                        != record.model_dump(include=fields)
                        or previous.raw is None
                        or record.raw is None
                        or previous.raw.content_hash != record.raw.content_hash
                    ):
                        raise ValueError(
                            f"source {record.id} is pinned to this version"
                        )
                    self.read_raw(record.id)
                    return previous
            if payload is not None:
                assert record.raw is not None
                digest = sha256(payload).hexdigest()
                if (len(payload), digest) != (
                    record.raw.size_bytes,
                    record.raw.content_hash,
                ):
                    raise ValueError("raw bytes do not match the registry record")
                # The registry is published last. An interrupted write can leave an
                # unreferenced blob, which the same content hash safely reuses.
                raw = self._raw_path(record)
                if not raw.exists():
                    with tempfile.NamedTemporaryFile(dir=self._raw_dir) as handle:
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
                        try:
                            os.link(handle.name, raw)
                        except FileExistsError:
                            self._checked_raw(record)
                else:
                    self._checked_raw(record)
            write_json_atomic(path, record.model_dump(mode="json"))
            return record

    def save_clean(self, document: CleanDocument) -> None:
        document = CleanDocument.model_validate(document.model_dump())
        source = self.source(document.source_id)
        if (
            source.raw is None
            or source.raw.content_hash != document.raw_hash
            or (source.sport, source.language, source.edition, source.effective_year)
            != (
                document.sport,
                document.language,
                document.edition,
                document.effective_year,
            )
        ):
            raise ValueError(
                "clean document must reference the registered raw artifact"
            )
        write_json_atomic(
            self._clean_dir / f"{document.source_id}.json",
            document.model_dump(mode="json"),
        )

    def load_clean(self, source_id: str) -> CleanDocument:
        path = self._clean_dir / f"{validate_id(source_id)}.json"
        document: CleanDocument = CleanDocument.model_validate_json(path.read_bytes())
        if document.source_id != source_id:
            raise ValueError(f"clean document ID differs from filename: {path}")
        return document

    def save_knowledge(self, item: KnowledgeItem) -> None:
        item = KnowledgeItem.model_validate(item.model_dump())
        for citation in item.citations:
            if self.source(citation.source_id).status != "acquired":
                raise ValueError(
                    f"knowledge must cite acquired sources: {citation.source_id}"
                )
        directory = _directory(self._version_dir / "knowledge", private=True)
        write_json_atomic(
            directory / f"{item.id}.{item.language}.json", item.model_dump(mode="json")
        )
