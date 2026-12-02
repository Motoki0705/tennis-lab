"""Acquire bounded, hash-addressable inputs through the corpus Collector."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from errno import ECONNRESET, EHOSTUNREACH, ENETUNREACH, ETIMEDOUT
from hashlib import sha1, sha256
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request

from src.utils.io import load_json, write_json_atomic

from .collector import Collector, Response, _open
from .evaluation_exclusion import file_hash
from .schemas import Language, RobotsCheck, SourceCandidate, Sport
from .store import exclusive_file

DOWNLOAD_LIMIT = 25_000_000_000
DISK_LIMIT = 40_000_000_000
WIKI_TERMS = "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use"
WIKI_AGENT = (
    "CorpusCollector/1.0 (https://github.com/Motoki0705/tennis-lab/issues/3275)"
)


class SupplyLimit(ValueError):
    pass


@dataclass(frozen=True)
class BlobSpec:
    max_bytes: int
    media_types: tuple[str, ...]
    file_size: int | None = None
    publisher_sha1: str | None = None
    byte_range: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.max_bytes <= 0:
            raise ValueError("download limit must be positive")
        if self.byte_range is not None:
            start, stop = self.byte_range
            if not 0 <= start < stop <= (self.file_size or 0):
                raise ValueError("range must be within the pinned file")
            if stop - start != self.max_bytes or self.publisher_sha1 is not None:
                raise ValueError("range length must match its limit")
        elif self.file_size is not None and not 0 < self.file_size <= self.max_bytes:
            raise ValueError("publisher size exceeds the byte limit")
        if self.publisher_sha1 and not re.fullmatch(
            "[0-9a-f]{40}", self.publisher_sha1
        ):
            raise ValueError("invalid publisher SHA-1")


def licensed_source(
    source_id: str,
    url: str,
    terms: str,
    evidence: str,
    license_name: str,
    *,
    checked_at: datetime,
    language: Language = "en",
    sport: Sport = "tennis",
) -> SourceCandidate:
    return SourceCandidate(
        id=source_id,
        url=url,
        title=source_id,
        sport=sport,
        language=language,
        access="public",
        terms_status="permits",
        terms_url=terms,
        terms_checked_at=checked_at,
        terms_evidence=evidence,
        permission_basis="explicit_license",
        permission_evidence=evidence,
        license=license_name,
    )


@dataclass(frozen=True)
class Blob:
    receipt: dict[str, Any]
    payload: Path | None


Opener = Callable[[Request], Any]


class WideDownloads:
    """Keep refusals, byte budgets and private payloads immutable within a run."""

    def __init__(
        self,
        version_dir: Path,
        collector: Collector,
        *,
        opener: Opener = _open,
        download_limit: int = DOWNLOAD_LIMIT,
        disk_limit: int = DISK_LIMIT,
    ) -> None:
        self.root = version_dir
        if self.root.is_symlink() or self.root.stat().st_mode & 0o077:
            raise ValueError("wide corpus version must be owner-only")
        self.ledger = self.root / "acquisition"
        self.ledger.mkdir(mode=0o700, exist_ok=True)
        if self.ledger.is_symlink() or self.ledger.stat().st_mode & 0o077:
            raise ValueError("acquisitions must be owner-only")
        self.collector = collector
        self.opener = opener
        self.download_limit = download_limit
        self.disk_limit = disk_limit
        self._robots: dict[str, RobotsCheck] = {}

    def download_counts(self) -> tuple[int, int]:
        records = (load_json(path) for path in self.ledger.glob("*.json"))
        accounted = sum(
            max(record["bytes_read"], record.get("charged_bytes", 0))
            for record in records
        )
        stored = sum(
            path.lstat().st_size for path in self.root.rglob("*") if path.is_file()
        )
        return accounted, stored

    def read(
        self,
        candidate: SourceCandidate,
        spec: BlobSpec,
        *,
        validate: Callable[[Path], None] | None = None,
    ) -> Blob:
        receipt_path = self.ledger / f"{candidate.id}.json"
        payload_path = receipt_path.with_suffix(".payload")
        request = {
            "url": candidate.url,
            "spec": dict(
                asdict(spec),
                media_types=list(spec.media_types),
                byte_range=list(spec.byte_range)
                if spec.byte_range is not None
                else None,
            ),
            "terms_url": candidate.terms_url,
            "terms_evidence": candidate.terms_evidence,
            "permission_evidence": candidate.permission_evidence,
            "license": candidate.license,
            "user_agent": self.collector.user_agent,
        }
        with exclusive_file(self.ledger / "acquisition.lock"):
            if receipt_path.exists():
                receipt = load_json(receipt_path)
                if receipt["request"] != request:
                    raise ValueError(
                        f"acquisition parameters changed for {candidate.id}"
                    )
                if receipt["status"] == "acquired":
                    if file_hash(payload_path) != receipt["sha256"]:
                        raise ValueError(
                            f"acquisition SHA-256 mismatch for {candidate.id}"
                        )
                    if validate is not None:
                        validate(payload_path)
                    return Blob(receipt, payload_path)
                if receipt["status"] == "in_progress":
                    raise SupplyLimit(
                        f"interrupted acquisition needs reconciliation: {candidate.id}"
                    )
                return Blob(receipt, None)

            receipt = {
                "request": request,
                "terms_checked_at": (
                    candidate.terms_checked_at.isoformat()
                    if candidate.terms_checked_at
                    else None
                ),
                "bytes_read": 0,
            }
            block = candidate.collection_block()
            if block:
                receipt.update(status=block[0], reason=block[1])
                write_json_atomic(receipt_path, receipt)
                return Blob(receipt, None)

            url = candidate.url
            assert url is not None
            robots = self._robots.get(url)
            if (
                robots is None
                or not 0
                <= self.collector.clock() - robots.checked_at.timestamp()
                <= 120
            ):
                robots = self.collector.check_robots(url)
            if robots.verdict == "allow":
                self._robots[url] = robots
            receipt["robots"] = robots.model_dump(mode="json")
            if robots.verdict != "allow":
                receipt.update(
                    status="excluded" if robots.verdict == "deny" else "held",
                    reason=robots.reason,
                )
                write_json_atomic(receipt_path, receipt)
                return Blob(receipt, None)

            downloaded, stored = self.download_counts()
            if downloaded + spec.max_bytes > self.download_limit:
                raise SupplyLimit(f"download budget reached after {downloaded} bytes")
            if stored + spec.max_bytes > self.disk_limit:
                raise SupplyLimit(f"disk budget reached after {stored} bytes")
            # On interruption the durable receipt charges the full reservation.
            receipt.update(status="in_progress", bytes_read=spec.max_bytes)
            write_json_atomic(receipt_path, receipt)
            receipt["bytes_read"] = 0
            with tempfile.NamedTemporaryFile(dir=self.ledger) as temporary:

                def fetch(url: str, _: int) -> Response:
                    return self._fetch(url, spec, temporary, receipt)

                try:
                    response, _ = self.collector._request(
                        url, robots.min_interval_seconds, fetch=fetch
                    )
                    self._finish(response, spec, receipt)
                    if validate is not None:
                        temporary.flush()
                        validate(Path(temporary.name))
                except (TimeoutError, ConnectionError) as error:
                    receipt.update(
                        status="held",
                        reason=str(error),
                        reason_code="transport",
                        charged_bytes=spec.max_bytes,
                    )
                except (OSError, HTTPException, ValueError) as error:
                    receipt.update(status="held", reason=str(error))
                    if (
                        isinstance(error, URLError)
                        and isinstance(error.reason, OSError)
                        and error.reason.errno
                        in {ECONNRESET, EHOSTUNREACH, ENETUNREACH, ETIMEDOUT}
                    ):
                        receipt.update(
                            reason_code="transport", charged_bytes=spec.max_bytes
                        )
                else:
                    temporary.flush()
                    os.fsync(temporary.fileno())
                    os.link(temporary.name, payload_path)
                    receipt.update(
                        status="acquired",
                        acquired_at=datetime.fromtimestamp(
                            self.collector.clock(), UTC
                        ).isoformat(),
                    )
            write_json_atomic(receipt_path, receipt)
        return Blob(receipt, payload_path if receipt["status"] == "acquired" else None)

    def _fetch(
        self,
        url: str,
        spec: BlobSpec,
        destination: Any,
        receipt: dict[str, Any],
    ) -> Response:
        headers = {
            "User-Agent": self.collector.user_agent,
            "Accept-Encoding": "identity",
        }
        if spec.byte_range is not None:
            start, stop = spec.byte_range
            headers["Range"] = f"bytes={start}-{stop - 1}"
        with self.opener(Request(url, headers=headers)) as stream:
            response = Response(
                stream.getcode(),
                {key.lower(): value for key, value in stream.headers.items()},
                b"",
            )
            receipt["http"] = response.status
            for header in (
                "content-type",
                "content-range",
                "content-length",
                "etag",
                "last-modified",
            ):
                if value := response.header(header):
                    receipt[header] = value
            # Return the status to Collector even when the server asks it to back off.
            if response.status != (206 if spec.byte_range is not None else 200):
                return response
            self._check_headers(response, spec)
            digest = sha256()
            publisher_digest = sha1(usedforsecurity=False)
            while receipt["bytes_read"] < spec.max_bytes:
                block = stream.read(
                    min(1024**2, spec.max_bytes - receipt["bytes_read"])
                )
                if not block:
                    break
                receipt["bytes_read"] += len(block)
                destination.write(block)
                digest.update(block)
                publisher_digest.update(block)
            receipt["sha256"] = digest.hexdigest()
            receipt["sha1"] = publisher_digest.hexdigest()
            return response

    @staticmethod
    def _check_headers(response: Response, spec: BlobSpec) -> None:
        mime = response.header("content-type").split(";", 1)[0].strip().lower()
        if mime not in spec.media_types:
            raise ValueError(f"unexpected response type {mime!r}")
        if response.header("content-encoding") not in {"", "identity"}:
            raise ValueError("unexpected content encoding")
        length = response.header("content-length")
        if length and (not length.isdecimal() or not 0 < int(length) <= spec.max_bytes):
            raise ValueError("response content length exceeds its bound")
        if spec.byte_range is not None:
            start, stop = spec.byte_range
            expected = f"bytes {start}-{stop - 1}/{spec.file_size}"
            if response.header("content-range") != expected or length != str(
                stop - start
            ):
                raise ValueError("server did not return the exact pinned byte range")

    @staticmethod
    def _finish(response: Response, spec: BlobSpec, receipt: dict[str, Any]) -> None:
        expected_status = 206 if spec.byte_range is not None else 200
        if response.status != expected_status:
            reason = f"document HTTP {response.status}, expected {expected_status}"
            if 300 <= response.status < 400:
                reason += ". Review the redirect destination separately"
            raise ValueError(reason)
        length = receipt["bytes_read"]
        expected = spec.max_bytes if spec.byte_range is not None else spec.file_size
        header_length = response.header("content-length")
        if (
            length == 0
            or (expected is not None and length != expected)
            or (header_length and length != int(header_length))
            or (not header_length and length == spec.max_bytes)
        ):
            raise ValueError("response size does not match the acquisition bound")
        if spec.publisher_sha1 is not None and receipt["sha1"] != spec.publisher_sha1:
            raise ValueError("payload does not match publisher SHA-1")
