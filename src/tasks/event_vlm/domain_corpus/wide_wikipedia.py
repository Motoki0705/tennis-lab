"""Select and read articles from versioned Wikimedia multistream dumps."""

from __future__ import annotations

import argparse
import bz2
import gzip
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from hashlib import sha1, sha256
from html import unescape
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote
from xml.etree import ElementTree as ET

from src.utils.io import load_json, write_json_atomic

from .collector import Collector
from .evaluation_exclusion import file_hash
from .schemas import Language, SourceCandidate
from .store import CorpusStore, exclusive_file
from .wide_supply import (
    WIKI_AGENT,
    WIKI_TERMS,
    Blob,
    BlobSpec,
    SupplyLimit,
    WideDownloads,
    licensed_source,
)

HOST = "https://dumps.wikimedia.org"
ARCHIVE_TYPES = (
    "application/octet-stream",
    "application/x-bzip2",
    "application/gzip",
    "application/x-gzip",
)
DUMP_DATES: dict[Language, str] = {"ja": "20261201", "en": "20261101"}
_MAX_STREAM_BYTES = 4 * 1024**2
_MAX_XML_BYTES = 32 * 1024**2
_ARCHIVE_PART_BYTES = 32 * 1024**2
CategorySource = Literal["tables", "articles"]


class WikiUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class DumpFile:
    name: str
    size: int
    sha1: str | None

    def spec(self) -> BlobSpec:
        return BlobSpec(self.size, ARCHIVE_TYPES, self.size, self.sha1)


def wiki_source(
    language: Language, filename: str, key: str, checked_at: datetime
) -> SourceCandidate:
    site = f"{language}wiki"
    release = DUMP_DATES[language]
    return licensed_source(
        f"wiki-{language}-{release}-{key}",
        f"{HOST}/{site}/{release}/{filename}",
        WIKI_TERMS,
        "Wikimedia official database backup dumps; terms section 7, CC BY-SA 4.0 "
        "article text; separate terms apply to media and third-party material. "
        "Client identifies its project as required by Wikimedia's User-Agent policy.",
        "CC BY-SA 4.0",
        checked_at=checked_at,
        language=language,
    )


def _required(blob: Blob) -> Path:
    payload: Path | None = blob.payload
    if payload is None:
        raise WikiUnavailable(
            f"{blob.receipt['request']['url']}: {blob.receipt.get('reason', 'unavailable')}"
        )
    return payload


def dump_files(
    downloads: WideDownloads, language: Language, checked_at: datetime
) -> dict[str, DumpFile]:
    status = downloads.read(
        wiki_source(language, "dumpstatus.json", "release-status", checked_at),
        BlobSpec(2 * 1024**2, ("application/json",)),
    )
    data = load_json(_required(status))
    prefix = f"{language}wiki-{DUMP_DATES[language]}-"
    checksum_name = f"{prefix}sha1sums.txt"
    checksums = downloads.read(
        wiki_source(language, checksum_name, "release-sha1", checked_at),
        BlobSpec(2 * 1024**2, ("text/plain", "application/octet-stream")),
    )
    publisher_sha1 = {}
    for line in _required(checksums).read_text().splitlines():
        digest, name = line.split()
        if not re.fullmatch("[0-9a-f]{40}", digest):
            raise ValueError("invalid dump release checksum")
        publisher_sha1[name.lstrip("*")] = digest
    files = {}
    for job in data["jobs"].values():
        if job["status"] != "done":
            continue
        for name, entry in job["files"].items():
            if name.startswith(prefix) and "size" in entry:
                checksum = entry.get("sha1") or publisher_sha1.get(name)
                if checksum and publisher_sha1.get(name, checksum) != checksum:
                    raise ValueError(f"dump release checksums disagree for {name}")
                files[name.removeprefix(prefix)] = DumpFile(
                    name, entry["size"], checksum
                )
    return files


def _fetch_archive(
    downloads: WideDownloads, source: SourceCandidate, spec: BlobSpec
) -> Blob:
    result = downloads.read(source, spec)
    transport_errors = {
        "The read operation timed out",
        "<urlopen error [Errno 101] Network is unreachable>",
        "[Errno 32] Broken pipe",
    }
    for attempt in (1, 2):
        robots = result.receipt.get("robots", {})
        reason = result.receipt.get("reason", "")
        body_transport_error = robots.get("verdict") == "allow" and (
            result.receipt.get("reason_code") in {"timeout", "transport"}
            or reason in transport_errors
        )
        robots_transport_error = (
            robots.get("verdict") == "unknown"
            and robots.get("status_code") is None
            and reason.startswith("robots.txt request failed: ")
            and reason.removeprefix("robots.txt request failed: ") in transport_errors
        )
        # A retry gets a new receipt and runs the collector's robots check.
        # A robots refusal and HTTP cooldown remain in force.
        if not (
            result.receipt["status"] == "held"
            and (body_transport_error or robots_transport_error)
        ):
            break
        result = downloads.read(
            SourceCandidate.model_validate(
                source.model_dump() | {"id": f"{source.id}-retry-{attempt}"}
            ),
            spec,
        )
    return result


def read_dump_archive(
    downloads: WideDownloads,
    language: Language,
    key: str,
    file: DumpFile,
    checked_at: datetime,
) -> tuple[Path, str]:
    if file.size <= _ARCHIVE_PART_BYTES:
        blob = _fetch_archive(
            downloads, wiki_source(language, file.name, key, checked_at), file.spec()
        )
        return _required(blob), str(blob.receipt["sha256"])

    directory = downloads.root / "archives"
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode & 0o077:
        raise ValueError("assembled archives must be owner-only")
    output = directory / file.name
    metadata = output.with_suffix(".json")
    if metadata.exists():
        saved = load_json(metadata)
        if saved["file"] != asdict(file) or file_hash(output) != saved["sha256"]:
            raise ValueError(f"assembled archive changed: {file.name}")
        return output, str(saved["sha256"])

    parts = []
    archive_tag = None
    for start in range(0, file.size, _ARCHIVE_PART_BYTES):
        end = min(start + _ARCHIVE_PART_BYTES, file.size)
        source = wiki_source(language, file.name, f"{key}-part-{start}", checked_at)
        spec = BlobSpec(end - start, ARCHIVE_TYPES, file.size, byte_range=(start, end))
        blob = _fetch_archive(downloads, source, spec)
        payload = _required(blob)
        tag = blob.receipt.get("etag")
        if not tag or (archive_tag is not None and tag != archive_tag):
            raise WikiUnavailable(f"archive validator changed: {file.name}")
        archive_tag = tag
        parts.append((payload.stem, payload, blob.receipt["sha256"]))

    digest = sha256()
    publisher_digest = sha1(usedforsecurity=False)
    with exclusive_file(downloads.ledger / "acquisition.lock"):
        _, stored = downloads.download_counts()
        if stored + file.size > downloads.disk_limit:
            raise SupplyLimit(f"disk budget reached before assembling {file.name}")
        with tempfile.NamedTemporaryFile(dir=directory) as temporary:
            for _, part, part_hash in parts:
                part_digest = sha256()
                with part.open("rb") as stream:
                    while chunk := stream.read(1024**2):
                        temporary.write(chunk)
                        digest.update(chunk)
                        part_digest.update(chunk)
                        publisher_digest.update(chunk)
                if part_digest.hexdigest() != part_hash:
                    raise ValueError(f"archive part SHA-256 mismatch: {part.name}")
            if temporary.tell() != file.size or (
                file.sha1 is not None and publisher_digest.hexdigest() != file.sha1
            ):
                raise ValueError(f"assembled archive differs from release: {file.name}")
            temporary.flush()
            os.fsync(temporary.fileno())
            try:
                os.link(temporary.name, output)
            except FileExistsError as error:
                if file_hash(output) != digest.hexdigest():
                    raise ValueError(
                        f"assembled archive already exists: {file.name}"
                    ) from error
        write_json_atomic(
            metadata,
            {
                "file": asdict(file),
                "sha256": digest.hexdigest(),
                "etag": archive_tag,
                "parts": {key: value for key, _, value in parts},
            },
        )
    return output, digest.hexdigest()


# Single-quoted MySQL dump fields allow slash escapes and embedded commas.
_FIELD = rb"(?:'(?:[^'\\]|\\.)*'|-?\d+|NULL)"
_LINKTARGET_ROW = re.compile(rb"\((\d+),(-?\d+),('(?:[^'\\]|\\.)*')\)")
_CATEGORY_LINK_ROW = re.compile(
    rb"\((\d+)," + rb",".join([_FIELD] * 3) + rb",('(?:page|subcat|file)'),\d+,(\d+)\)"
)
_LANGLINK_ROW = re.compile(rb"\((\d+),'([a-z0-9-]+)',('(?:[^'\\]|\\.)*')\)")
_ESCAPES = {
    ord(b"0"): b"\0",
    ord(b"n"): b"\n",
    ord(b"r"): b"\r",
    ord(b"t"): b"\t",
    ord(b"Z"): b"\x1a",
}


def _sql_string(value: bytes) -> str:
    return re.sub(
        rb"\\(.)",
        lambda match: _ESCAPES.get(match[1][0], match[1]),
        value[1:-1],
    ).decode()


def _sql_rows(
    path: Path, table: bytes, columns: tuple[bytes, ...], row: re.Pattern[bytes]
) -> Iterator[tuple[bytes, ...]]:
    actual_columns = []
    create = b"CREATE TABLE `" + table + b"`"
    insert = b"INSERT INTO `" + table + b"` VALUES"
    creates_table = False
    seen_rows = False
    inserting = False
    with gzip.open(path, "rb") as stream:
        for line in stream:
            if line.startswith(create):
                creates_table = True
            elif creates_table:
                if line.startswith(b")"):
                    creates_table = False
                elif line.lstrip().startswith(b"`"):
                    actual_columns.append(line.split(b"`", 2)[1])
            elif inserting or line.startswith(insert):
                if not inserting:
                    if tuple(actual_columns) != columns:
                        raise ValueError(
                            f"unexpected schema for {table.decode()}: {actual_columns}"
                        )
                    line = line[len(insert) :].lstrip()
                if not line:
                    inserting = True
                    continue
                position = 0
                while match := row.match(line, position):
                    yield match.groups()
                    position = match.end()
                    seen_rows = True
                    if line[position : position + 1] != b",":
                        break
                    position += 1
                remaining = line[position:].rstrip()
                if remaining not in {b"", b";"} or position == 0:
                    raise ValueError(f"invalid SQL tuple in {table.decode()}")
                inserting = remaining == b""
    if not seen_rows or inserting:
        raise ValueError(f"no rows in {table.decode()}")


_CATEGORIES = {
    "en": re.compile(
        r"^(soft_tennis(?:_.+)?|tennis|tennis_(?:rules|terminology|equipment|"
        r"technique|strokes|tactics|coaching|courts|matches|tournaments|players)(?:_.+)?)$",
        re.IGNORECASE,
    ),
    "ja": re.compile(
        r"^(?:ソフトテニス.*|軟式庭球.*|テニス|テニスの.*|テニス用具|硬式テニス.*)$"
    ),
}


def choose_categories(language: Language, linktarget: Path) -> dict[int, str]:
    result = {}
    for ident, namespace, title in _sql_rows(
        linktarget,
        b"linktarget",
        (b"lt_id", b"lt_namespace", b"lt_title"),
        _LINKTARGET_ROW,
    ):
        if namespace == b"14" and _CATEGORIES[language].fullmatch(
            name := _sql_string(title)
        ):
            result[int(ident)] = name
    if not result:
        raise ValueError(f"no category targets for {language}")
    return result


def page_categories(
    categorylinks: Path, categories: dict[int, str]
) -> dict[int, set[str]]:
    result: dict[int, set[str]] = defaultdict(set)
    for page, kind, target in _sql_rows(
        categorylinks,
        b"categorylinks",
        (
            b"cl_from",
            b"cl_sortkey",
            b"cl_timestamp",
            b"cl_sortkey_prefix",
            b"cl_type",
            b"cl_collation_id",
            b"cl_target_id",
        ),
        _CATEGORY_LINK_ROW,
    ):
        if kind == b"'page'" and (name := categories.get(int(target))):
            result[int(page)].add(name)
    return dict(result)


def english_titles(langlinks: Path, wanted: set[int]) -> dict[int, str]:
    return {
        int(page): _sql_string(title).replace("_", " ")
        for page, lang, title in _sql_rows(
            langlinks,
            b"langlinks",
            (b"ll_from", b"ll_lang", b"ll_title"),
            _LANGLINK_ROW,
        )
        if lang == b"en" and int(page) in wanted
    }


# Named topics supplement category membership. Exact names avoid partially
# matching tables, other racquet sports, video games, or unrelated biographies.
_TOPIC_TITLES = {
    "en": re.compile(
        r"^(?:Tennis|Soft tennis|Tennis (?:[A-Z]\w* )?(?:scoring system|rules|"
        r"ball|court|racket|strategy|shots|technology|glossary)|"
        r"(?:Serve|Volley|Smash|Forehand|Backhand|Groundstroke|Drop shot|Lob|"
        r"Passing shot|Overhead|Backspin|Topspin|Ace|Grip|Racket|Tie-break) \(tennis\)|"
        r"Forehand|Backhand|Groundstroke|Clay court|Hardcourt|Grass court)$",
        re.IGNORECASE,
    ),
    "ja": re.compile(
        r"^(?:テニス|硬式テニス|ソフトテニス|軟式庭球|テニスの(?:得点法|用語一覧|ルール|戦術)|"
        r"テニスボール|テニスコート|テニスラケット|"
        r"(?:サーブ|ボレー|スマッシュ|ストローク|ロブ|ドロップショット|"
        r"フォアハンド|バックハンド|スピン|グリップ) ?[（(]テニス[）)]|"
        r"フォアハンド|バックハンド|タイブレーク)$"
    ),
}
_ARTICLE_TITLE_SEEDS = {
    "en": re.compile(
        r"\bsoft[- ]tennis\b|^tennis\b|\(tennis\)$",
        re.IGNORECASE,
    ),
    "ja": re.compile(r"ソフトテニス|軟式庭球|^(?:硬式)?テニス|[（(]テニス[）)]$"),
}
_ARTICLE_CATEGORIES = re.compile(
    r"\[\[\s*(?:Category|カテゴリ)\s*:\s*([^|\]\r\n]+)", re.IGNORECASE
)


@dataclass(frozen=True)
class IndexPage:
    page_id: int
    title: str
    categories: tuple[str, ...]
    name_match: bool


def article_ranges(
    index: Path,
    length: int,
    categories: dict[int, set[str]],
    language: Language,
    *,
    category_source: CategorySource = "tables",
) -> Iterator[tuple[int, int, tuple[IndexPage, ...]]]:
    offset = -1
    pages: list[IndexPage] = []
    with bz2.open(index, "rt", encoding="utf-8") as stream:
        for line in stream:
            start_str, page_str, title = line.rstrip("\n").split(":", 2)
            start, page_id = int(start_str), int(page_str)
            if start < offset or not 0 <= start < length:
                raise ValueError("multistream index offsets do not match its archive")
            if start != offset:
                if pages:
                    yield offset, start, tuple(pages)
                pages = []
                offset = start
            names = tuple(sorted(categories.get(page_id, ())))
            by_title = _TOPIC_TITLES[language].fullmatch(title) is not None
            if category_source == "articles":
                by_title = (
                    by_title or _ARTICLE_TITLE_SEEDS[language].search(title) is not None
                )
            if names or by_title:
                pages.append(IndexPage(page_id, title, names, by_title))
    if pages:
        yield offset, length, tuple(pages)


@dataclass(frozen=True)
class Article:
    page: IndexPage
    revision_id: int
    timestamp: str
    content: str
    raw: bytes
    attribution_url: str
    redirect: bool


_PAGE = re.compile(rb"<page>.*?</page>", re.DOTALL)
_PAGE_ID = re.compile(rb"<id>(\d+)</id>")


def articles_in_range(
    payload: bytes, wanted: tuple[IndexPage, ...], language: Language
) -> Iterator[Article]:
    decompressor = bz2.BZ2Decompressor()
    xml = decompressor.decompress(payload, max_length=_MAX_XML_BYTES)
    if not decompressor.eof:
        raise ValueError("bounded multistream bzip2 member is incomplete or too large")
    # The final index range may also contain the small XML closing member.
    if decompressor.unused_data:
        tail = bz2.BZ2Decompressor()
        end = tail.decompress(decompressor.unused_data, max_length=256)
        if not tail.eof or tail.unused_data or end.strip() != b"</mediawiki>":
            raise ValueError("unexpected data after the indexed multistream member")
    pending = {page.page_id: page for page in wanted}
    for span in _PAGE.finditer(xml):
        raw = span[0]
        id_match = _PAGE_ID.search(raw)
        if id_match is None:
            raise ValueError("multistream page has no numeric page ID")
        ident = int(id_match[1])
        page = pending.pop(ident, None)
        if page is None:
            continue
        entry = ET.fromstring(raw)
        title = entry.findtext("title")
        if (
            entry.findtext("id") != str(ident)
            or not title
            or title not in {page.title, unescape(page.title)}
        ):
            raise ValueError(f"page {ident} differs from the index")
        page = replace(page, title=title)
        if entry.findtext("ns") != "0":
            continue
        revision = int(entry.findtext("./revision/id", "-1"))
        content = entry.findtext("./revision/text")
        timestamp = entry.findtext("./revision/timestamp")
        if revision <= 0 or content is None or not timestamp:
            raise ValueError(f"page {ident} has no accessible current revision")
        yield Article(
            page,
            revision,
            timestamp,
            content,
            raw,
            f"https://{language}.wikipedia.org/wiki/{quote(page.title.replace(' ', '_'), safe='')}?oldid={revision}",
            entry.find("redirect") is not None,
        )
    if pending:
        raise ValueError(f"indexed pages missing from the range: {sorted(pending)}")


def range_spec(size: int, start: int, end: int) -> BlobSpec:
    if end - start > _MAX_STREAM_BYTES:
        raise ValueError("indexed multistream member exceeds the byte limit")
    return BlobSpec(end - start, ARCHIVE_TYPES, size, byte_range=(start, end))


def collect_wikipedia(
    downloads: WideDownloads,
    language: Language,
    *,
    index_only: bool = False,
    category_source: CategorySource = "tables",
) -> dict[str, Any]:
    checked_at = datetime.now(UTC)
    files = dump_files(downloads, language, checked_at)
    suffixes = {"index": "pages-articles-multistream-index.txt.bz2"}
    if category_source == "tables":
        suffixes |= {
            "linktarget": "linktarget.sql.gz",
            "categorylinks": "categorylinks.sql.gz",
        }
    if language == "ja":
        suffixes["langlinks"] = "langlinks.sql.gz"
    archive = files["pages-articles-multistream.xml.bz2"]
    paths = {}
    input_files = {}
    for key, suffix in suffixes.items():
        file = files[suffix]
        paths[key], digest = read_dump_archive(
            downloads, language, key, file, checked_at
        )
        input_files[key] = {"file": asdict(file), "sha256": digest}
        print(f"{language} {key}: {file.size} bytes", flush=True)

    frame_path = downloads.root / f"wiki-{language}-frame.json"
    if frame_path.exists():
        frame: dict[str, Any] = load_json(frame_path)
        if (
            frame["inputs"] != input_files
            or frame["archive"] != asdict(archive)
            or frame["category_rule"] != _CATEGORIES[language].pattern
            or frame["title_rule"] != _TOPIC_TITLES[language].pattern
            or frame["category_source"] != category_source
        ):
            raise ValueError(f"index inputs changed for {language}")
    else:
        categories = (
            choose_categories(language, paths["linktarget"])
            if category_source == "tables"
            else {}
        )
        links = (
            page_categories(paths["categorylinks"], categories) if categories else {}
        )
        ranges = list(
            article_ranges(
                paths["index"],
                archive.size,
                links,
                language,
                category_source=category_source,
            )
        )
        pages = {page.page_id for _, _, group in ranges for page in group}
        titles = english_titles(paths["langlinks"], pages) if language == "ja" else {}
        frame = {
            "inputs": input_files,
            "archive": asdict(archive),
            "categories": categories,
            "category_rule": _CATEGORIES[language].pattern,
            "title_rule": _TOPIC_TITLES[language].pattern,
            "category_source": category_source,
            "article_title_seeds": _ARTICLE_TITLE_SEEDS[language].pattern
            if category_source == "articles"
            else None,
            "english_titles": {str(page): title for page, title in titles.items()},
            "ranges": [
                {"start": start, "end": end, "pages": [asdict(page) for page in group]}
                for start, end, group in ranges
            ],
        }
        write_json_atomic(frame_path, frame)
    range_count = len(frame["ranges"])
    page_count = sum(len(item["pages"]) for item in frame["ranges"])
    planned_bytes = sum(item["end"] - item["start"] for item in frame["ranges"])
    print(
        f"{language}: {page_count} indexed pages in {range_count} ranges, "
        f"{planned_bytes} article archive bytes, frame SHA-256 {file_hash(frame_path)}",
        flush=True,
    )
    if index_only:
        return frame

    # The acquired ranges remain as provenance. This step writes only an index
    # of citable articles and keeps the text in the private range artifacts.
    articles_path = downloads.root / f"wiki-{language}-articles.json"
    result: dict[str, Any] = {
        "frame_sha256": file_hash(frame_path),
        "articles": {},
        "excluded": {},
        "held": {},
    }
    archive_tag = None
    for number, item in enumerate(frame["ranges"], start=1):
        start, end = item["start"], item["end"]
        source = wiki_source(language, archive.name, f"range-{start}", checked_at)
        blob = _fetch_archive(downloads, source, range_spec(archive.size, start, end))
        if blob.payload is None:
            if (
                blob.receipt.get("http") in {403, 429, 503}
                or blob.receipt.get("robots", {}).get("verdict") != "allow"
            ):
                raise WikiUnavailable(
                    f"Wikimedia {language} range {start}: {blob.receipt.get('reason')}"
                )
            for page in item["pages"]:
                result["held"][page["page_id"]] = blob.receipt["reason"]
            continue
        payload = blob.payload
        current_tag = blob.receipt.get("etag")
        if not current_tag or (archive_tag is not None and archive_tag != current_tag):
            raise WikiUnavailable("Wikimedia archive validator changed across ranges")
        archive_tag = current_tag
        wanted = tuple(
            IndexPage(
                page["page_id"],
                page["title"],
                tuple(page["categories"]),
                page["name_match"],
            )
            for page in item["pages"]
        )
        observed = set()
        for article in articles_in_range(payload.read_bytes(), wanted, language):
            page_id = article.page.page_id
            observed.add(page_id)
            if article.redirect:
                result["excluded"][page_id] = "redirect"
                continue
            article_categories = tuple(
                sorted(
                    set(article.page.categories)
                    | {
                        name.strip().replace(" ", "_")
                        for name in _ARTICLE_CATEGORIES.findall(article.content)
                        if name.strip()
                    }
                )
            )
            result["articles"][page_id] = {
                "revision_id": article.revision_id,
                "timestamp": article.timestamp,
                "attribution_url": article.attribution_url,
                "artifact": payload.stem,
                "artifact_sha256": blob.receipt["sha256"],
                "english_title": frame["english_titles"].get(str(page_id)),
                "categories": article_categories,
            }
        for page in wanted:
            if page.page_id not in observed:
                result["excluded"][page.page_id] = "outside_article_namespace"
        if number % 100 == 0:
            print(f"{language}: checked {number}/{range_count} ranges", flush=True)
    write_json_atomic(articles_path, result)
    print(
        f"{language}: {len(result['articles'])} articles, {file_hash(articles_path)}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--language", required=True, choices=tuple(DUMP_DATES))
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument(
        "--category-source", choices=("tables", "articles"), default="tables"
    )
    args = parser.parse_args()
    store = CorpusStore(args.version)
    root = store.request_state_dir.parent / args.version
    with exclusive_file(root / "locks" / f"wiki-{args.language}.lock"):
        try:
            collect_wikipedia(
                WideDownloads(root, Collector(store, user_agent=WIKI_AGENT)),
                args.language,
                index_only=args.index_only,
                category_source=args.category_source,
            )
        except (WikiUnavailable, SupplyLimit) as error:
            parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
