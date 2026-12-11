"""Storage and integrity checks for the reading library's Markdown records."""
from __future__ import annotations

import re
from collections.abc import Callable, Set
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from kg_citations import CITATION_RE, SEARCH_RE
from kg_identifiers import (
    arxiv_doi,
    external_id_index,
    input_identifiers,
    normalize_external_ids,
    normalize_identifier,
)
from kg_lib import Node, nodes_dir, parse_node
from kg_schema import TASK_RE, http_url, iso_date, nonempty_text

PAPER_ID = re.compile(r"^paper-([1-9][0-9]{3})-[a-z0-9]+(?:-[a-z0-9]+)*$")
RECORD_IDS = {
    "paper": PAPER_ID,
    "note": re.compile(r"^note-[0-9a-f]{32}$"),
    "relation": re.compile(r"^relation-[0-9a-f]{32}$"),
}
BIBLIOGRAPHIC_IDS = {"arxiv", "doi", "openalex"}
WRITERS = ("user", "ai")
REGISTRATION_SOURCES = ("user_request", "ai_registration", "legacy_migration", "citation_search")
READING_STATES = ("unverified", "read")
READING_METHODS = ("skim", "full")
COMMON_FIELDS = {"id", "type", "schema_version"}


def reading_root() -> Path:
    root: Path = nodes_dir()
    return root.parent / "reading_library"


def document_path(kind: str, record_id: str) -> Path:
    if not RECORD_IDS[kind].fullmatch(record_id):
        raise ValueError(f"invalid {kind} id: {record_id}")
    return reading_root() / f"{kind}s" / f"{record_id}.md"


@dataclass
class ReadingLibrary:
    papers: dict[str, Node] = field(default_factory=dict)
    notes: dict[str, Node] = field(default_factory=dict)
    relations: dict[str, Node] = field(default_factory=dict)


def load_reading_library() -> ReadingLibrary:
    root = reading_root()
    library = ReadingLibrary()
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError(f"{root}: expected a regular reading library directory")
    if not root.exists():
        return library
    collections = {"papers": library.papers, "notes": library.notes, "relations": library.relations}
    for directory in sorted(root.iterdir()):
        if directory.name not in collections or directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"{directory}: expected a papers, notes or relations directory")
        kind = directory.name.removesuffix("s")
        for path in sorted(directory.iterdir()):
            if path.is_symlink() or not path.is_file() or path.suffix != ".md":
                raise ValueError(f"{path}: only regular Markdown files are allowed in {directory.name}/")
            if not RECORD_IDS[kind].fullmatch(path.stem):
                raise ValueError(f"{path}: invalid {kind} filename")
            record = parse_node(path)
            if record.id != path.stem or record.type != kind:
                raise ValueError(f"{path}: id and type must match the filename and directory")
            collections[directory.name][record.id] = record
    return library


def fields(value: Any, required: set[str], optional: Set[str] = frozenset()) -> None:
    if not isinstance(value, dict) or not (required <= value.keys() <= required | optional):
        actual = value.keys() if isinstance(value, dict) else set()
        raise ValueError(f"missing fields {sorted(required - actual)}, unexpected fields {sorted(actual - required - optional)}")


def public_paper_url(value: Any) -> str:
    """Accept public paper links without persisting arbitrary access parameters."""
    if not isinstance(value, str) or not http_url(value):
        raise ValueError("paper URLs must be public absolute HTTP(S) links without credentials")
    parts = urlsplit(value)
    # OpenReview uses this fixed query parameter as its public paper identifier.
    openreview_id = (
        parts.netloc.lower() == "openreview.net"
        and parts.path in {"/forum", "/pdf"}
        and re.fullmatch(r"id=[a-zA-Z0-9_-]+", parts.query)
    )
    if "#" in value or ("?" in value and not openreview_id):
        raise ValueError("paper URLs cannot contain query parameters or fragments; supply a public paper link or bibliographic ID")
    return value


def merge_ids(*groups: dict[str, str]) -> dict[str, str]:
    """Merge explicit aliases, refusing contradictions within a namespace."""
    result: dict[str, str] = {}
    for group in groups:
        if "url" in group:
            public_paper_url(group["url"])
        for namespace, value in normalize_external_ids(group).items():
            if namespace in result and result[namespace] != value:
                raise ValueError(f"conflicting external IDs: {namespace}={result[namespace]} versus {value}")
            result[namespace] = value
    arxiv = arxiv_doi(result.get("doi", ""))
    if arxiv and result.get("arxiv", arxiv) != arxiv:
        raise ValueError("conflicting external IDs: arXiv DOI and arXiv ID disagree")
    return result


def locator_ids(locator: str) -> dict[str, str]:
    if locator.strip().lower().startswith(("http://", "https://")):
        public_paper_url(locator.strip())
    ids: dict[str, str] = input_identifiers(locator)
    if arxiv := arxiv_doi(ids.get("doi", "")):
        return {"arxiv": arxiv}
    return ids


def paper_identity(ids: dict[str, str], source: str | None = None) -> dict[str, str]:
    """Include self-identifying source URLs when checking a card's identity."""
    source_ids = locator_ids(source) if source is not None else {}
    merged = merge_ids(ids, {} if "url" in source_ids else source_ids)
    if arxiv := arxiv_doi(merged.get("doi", "")):
        merged.setdefault("arxiv", arxiv)
    return merged


def paper_urls(paper: Node) -> set[str]:
    urls = {normalize_identifier("url", paper.meta["source"])}
    if url := paper.meta["external_ids"].get("url"):
        urls.add(url)
    return urls


def paper_index(papers: dict[str, Node]) -> dict[str, str]:
    index: dict[str, str] = external_id_index(
        (p.id, paper_identity(p.meta["external_ids"], p.meta["source"]))
        for p in papers.values()
    )
    return index


def _texts(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(nonempty_text(item) for item in value)
        and len(value) == len(set(value))
    )


def _writer(value: Any) -> None:
    if value not in WRITERS:
        raise ValueError("author must be user or ai")


def _reading_event(event: Any) -> None:
    fields(event, {"status", "author"}, {"date", "method", "discovered_via"})
    _writer(event["author"])
    if event["status"] not in READING_STATES:
        raise ValueError("reading status must be unverified or read")
    if "date" in event and (event["status"] != "read" or not isinstance(event["date"], str) or not iso_date(event["date"])):
        raise ValueError("reading date must be an ISO date for a read entry")
    if "method" in event and (event["status"] != "read" or event["method"] not in READING_METHODS):
        raise ValueError("reading method must be skim or full for a read entry")
    if "discovered_via" in event and not nonempty_text(event["discovered_via"]):
        raise ValueError("reading discovered_via must be nonempty text")


def _adoptions(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValueError("adoptions must be a mapping keyed by task")
    for task, entries in value.items():
        if not TASK_RE.fullmatch(task) or not isinstance(entries, list) or not entries:
            raise ValueError("adoptions require a task slug and a nonempty list of reasons per task")
        for entry in entries:
            fields(entry, {"author", "reason"})
            _writer(entry["author"])
            if not nonempty_text(entry["reason"]):
                raise ValueError("adoption reason must be nonempty text")


def _registrations(value: Any) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError("registrations must be a nonempty list")
    for registration in value:
        fields(registration, {"source"}, {"search_id", "citation_id"})
        source = registration["source"]
        if source not in REGISTRATION_SOURCES:
            raise ValueError(f"invalid registration source: {source}")
        if source == "citation_search":
            search_id, citation_id = registration.get("search_id"), registration.get("citation_id")
            if not isinstance(search_id, str) or not SEARCH_RE.fullmatch(search_id):
                raise ValueError("citation_search registration needs a search_id")
            if not isinstance(citation_id, str) or not CITATION_RE.fullmatch(citation_id):
                raise ValueError("citation_search registration needs a citation_id")
        elif registration.keys() != {"source"}:
            raise ValueError("search_id and citation_id require a citation_search registration")


def _paper(record: Node) -> None:
    meta = record.meta
    fields(
        meta,
        COMMON_FIELDS | {"title", "year", "authors", "source", "external_ids", "author", "summaries", "registrations", "reading"},
        {"adoptions"},
    )
    if type(meta["year"]) is not int or not record.id.startswith(f"paper-{meta['year']}-"):
        raise ValueError("paper year must match the id")
    if not nonempty_text(meta["title"]) or not _texts(meta["authors"]):
        raise ValueError("a nonempty title and unique authors are required")
    public_paper_url(meta["source"])
    if meta["author"] != "ai" or not _texts(meta["summaries"]):
        raise ValueError("paper summaries and any Markdown body require author: ai and nonempty summaries")
    ids = meta["external_ids"]
    if not isinstance(ids, dict) or not BIBLIOGRAPHIC_IDS.intersection(ids):
        raise ValueError("external_ids requires at least one of doi, arxiv or openalex")
    if "url" in ids:
        public_paper_url(ids["url"])
    if normalize_external_ids(ids) != ids:
        raise ValueError("external_ids must use normalized values")
    if paper_identity(ids, meta["source"]) != paper_identity(ids):
        raise ValueError("external_ids must include the bibliographic ID in the primary source URL")
    _registrations(meta["registrations"])
    events = meta["reading"]
    if not isinstance(events, list) or not events:
        raise ValueError("reading must be a nonempty list")
    for event in events:
        _reading_event(event)
    if "adoptions" in meta:
        _adoptions(meta["adoptions"])


def _note(record: Node, library: ReadingLibrary) -> None:
    meta = record.meta
    fields(meta, COMMON_FIELDS | {"recorded_at", "author", "edited_by_ai", "papers"})
    _writer(meta["author"])
    if meta["edited_by_ai"] is not (meta["author"] == "user"):
        raise ValueError("edited_by_ai must be true for user notes and false for AI notes")
    timestamp = meta["recorded_at"]
    if not isinstance(timestamp, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", timestamp):
        raise ValueError("recorded_at must be a UTC timestamp such as 2026-12-12T09:00:00Z")
    datetime.fromisoformat(timestamp)
    if not nonempty_text(record.body) or not _texts(meta["papers"]):
        raise ValueError("notes need a Markdown body and at least one unique paper ID")
    for paper in meta["papers"]:
        if paper not in library.papers:
            raise ValueError(f"unknown paper {paper}")


def _endpoint(endpoint: Any, library: ReadingLibrary, nodes: set[str], *, source: bool, exists: Callable[[Path], bool]) -> None:
    fields(endpoint, {"type", "id"})
    kind, value = endpoint["type"], endpoint["id"]
    if kind in ("paper", "note"):
        records = library.papers if kind == "paper" else library.notes
        if not isinstance(value, str) or value not in records:
            raise ValueError(f"unknown {kind} {value}")
    elif source:
        raise ValueError("relation source must be a paper or note")
    elif kind == "node":
        if not isinstance(value, str) or value not in nodes:
            raise ValueError(f"unknown knowledge node {value}")
    elif kind in ("issue", "pr"):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{kind} needs a positive number")
    elif kind == "code":
        root = nodes_dir().parent.parent.resolve()
        if not nonempty_text(value) or "\\" in value:
            raise ValueError("code target must be a repository-relative path")
        path = PurePosixPath(value)
        target = (root / path).resolve()
        if path.is_absolute() or path.as_posix() != value or ".." in path.parts or target == root or not target.is_relative_to(root) or not exists(target):
            raise ValueError(f"code target must be an existing repository-relative path: {value}")
    else:
        raise ValueError(f"unknown relation target type: {kind}")


def _relation(record: Node, library: ReadingLibrary, nodes: set[str], exists: Callable[[Path], bool]) -> None:
    meta = record.meta
    fields(meta, COMMON_FIELDS | {"from", "to", "kind", "author", "status", "evidence"})
    _writer(meta["author"])
    _endpoint(meta["from"], library, nodes, source=True, exists=exists)
    _endpoint(meta["to"], library, nodes, source=False, exists=exists)
    if not isinstance(meta["kind"], str) or not TASK_RE.fullmatch(meta["kind"]):
        raise ValueError("relation kind must be lowercase snake_case")
    if meta["status"] not in ("confirmed", "proposed") or not nonempty_text(meta["evidence"]):
        raise ValueError("relations require confirmed/proposed status and nonempty evidence")
    if record.body:
        raise ValueError("relation evidence belongs in frontmatter")


def validate_reading_library(
    library: ReadingLibrary, nodes: list[Node], *, exists: Callable[[Path], bool] = Path.exists,
) -> list[str]:
    errors: list[str] = []
    node_ids = {node.id for node in nodes}
    sources: set[str] = set()
    for record in (*library.papers.values(), *library.notes.values(), *library.relations.values()):
        try:
            version = record.meta.get("schema_version")
            if type(version) is not int or version != 1:
                raise ValueError("expected schema_version: 1")
            if record.type == "paper":
                _paper(record)
                urls = paper_urls(record)
                if urls & sources:
                    raise ValueError("duplicate literature URL across paper cards")
                sources.update(urls)
            elif record.type == "note":
                _note(record, library)
            else:
                _relation(record, library, node_ids, exists)
        except (ValueError, OSError) as exc:
            errors.append(f"{record.path}: {exc}")
    if not errors:
        try:
            paper_index(library.papers)
        except ValueError as exc:
            errors.append(str(exc))
    return errors


def validate_paper_references(nodes: list[Node], papers: dict[str, Node]) -> list[str]:
    return [
        f"{node.path.name}: unknown paper {ref}"
        for node in nodes
        for refs in (node.meta.get("papers"),)
        if isinstance(refs, list)
        for ref in refs
        if not isinstance(ref, str) or ref not in papers
    ]
