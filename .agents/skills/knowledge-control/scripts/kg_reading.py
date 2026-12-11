#!/usr/bin/env python
"""Register papers, notes and confirmed relations, and append reading or adoption records."""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Never
from uuid import uuid4

from kg_citations import CitationLibrary, load_citations, validate_library
from kg_identifiers import (
    citation_id,
    initial_identity_key,
    normalize_identifier,
    resolve_identity,
)
from kg_lib import Node, dump_frontmatter, load_nodes, nodes_dir
from kg_literature import primary_url
from kg_openalex import Fetch, LookupUnavailable, urllib_fetch
from kg_paper_metadata import lookup_metadata
from kg_reading_library import (
    BIBLIOGRAPHIC_IDS,
    READING_METHODS,
    READING_STATES,
    WRITERS,
    ReadingLibrary,
    document_path,
    load_reading_library,
    locator_ids,
    merge_ids,
    paper_identity,
    paper_index,
    paper_urls,
    public_paper_url,
    validate_reading_library,
)
from kg_registry import require_registered_task
from kg_schema import http_url, nonempty_text
from kg_storage import registration_lock

PAPER_SLUG_LENGTH = 30
TITLE_FILLER = {
    "a", "an", "and", "as", "at", "by", "empirical", "evaluation", "for", "from", "in",
    "method", "of", "on", "or", "study", "the", "to", "toward", "towards", "using", "with",
}


class JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        raise ValueError(message)


def _preferred_slug(value: str) -> str:
    if len(value) > PAPER_SLUG_LENGTH or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value):
        raise argparse.ArgumentTypeError("expected a slug of at most 30 lowercase letters, digits and hyphens")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = JsonArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    paper = sub.add_parser("add-paper", help="register by bibliographic ID, paper URL or citation search")
    paper.add_argument("locator", nargs="?", help="arXiv ID, DOI, OpenAlex ID or paper URL")
    naming = paper.add_mutually_exclusive_group()
    naming.add_argument("--id", help="require a specific paper-YYYY-slug for a new card")
    naming.add_argument("--preferred-slug", type=_preferred_slug, help="short name for a new card; a suffix resolves collisions")
    paper.add_argument("--title")
    paper.add_argument("--year", type=int)
    paper.add_argument("--authors", nargs="+")
    paper.add_argument("--source", help="primary HTTP(S) URL")
    paper.add_argument("--external-id", action="append", default=[], metavar="NAMESPACE=VALUE")
    paper.add_argument("--summary", help="AI-written summary for a new paper")
    paper.add_argument("--adopt", action="append", default=[], metavar="TASK=REASON")
    paper.add_argument("--registration-source", choices=("user_request", "ai_registration"), default="user_request")
    paper.add_argument("--from-search", help="saved citation search ID")
    paper.add_argument("--citation-id", help="citation document ID reached by that search")
    note = sub.add_parser("add-note", help="store Markdown with its original writer")
    note.add_argument("--id")
    note.add_argument("--paper", action="append", required=True, dest="papers")
    note.add_argument("--author", choices=WRITERS, required=True)
    note.add_argument("--edited-by-ai", action="store_true")
    note.add_argument("--recorded-at", help="UTC timestamp; defaults to the current UTC time")
    note.add_argument("--body", required=True)
    relation = sub.add_parser("add-relation", help="store a confirmed link with evidence")
    relation.add_argument("--id")
    relation.add_argument("--from", dest="source", required=True, metavar="TYPE:ID")
    relation.add_argument("--to", dest="target", required=True, metavar="TYPE:ID")
    relation.add_argument("--kind", required=True)
    relation.add_argument("--author", choices=WRITERS, required=True)
    relation.add_argument("--evidence", required=True)
    reading = sub.add_parser("record-reading", help="append a paper's reading state")
    reading.add_argument("paper")
    reading.add_argument("--status", choices=READING_STATES, required=True)
    reading.add_argument("--author", choices=WRITERS, required=True)
    reading.add_argument("--date")
    reading.add_argument("--method", choices=READING_METHODS)
    reading.add_argument("--discovered-via")
    adoption = sub.add_parser("record-adoption", help="append reasons for one or more tasks")
    adoption.add_argument("paper")
    adoption.add_argument("--adopt", action="append", required=True, metavar="TASK=REASON")
    adoption.add_argument("--author", choices=WRITERS, required=True)
    return parser


def _append_unique(items: list[Any], value: Any) -> None:
    if value not in items:
        items.append(value)


def _append_adoptions(meta: dict[str, Any], values: list[str], author: str, discovery: str = "") -> None:
    for item in values:
        task, separator, reason = item.partition("=")
        if (separator and not nonempty_text(reason)) or (not separator and not discovery):
            raise ValueError("--adopt requires TASK=REASON (TASK alone is allowed with --from-search)")
        require_registered_task(task)
        text = "\n".join(part for part in (discovery, reason) if part)
        _append_unique(meta.setdefault("adoptions", {}).setdefault(task, []), {"author": author, "reason": text})


def _external_ids(values: list[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for item in values:
        namespace, separator, value = item.partition("=")
        if not separator or namespace in aliases:
            raise ValueError("--external-id requires unique NAMESPACE=VALUE entries")
        aliases[namespace] = value
    return merge_ids(aliases)


def _source_ids(url: str | None) -> dict[str, str]:
    if url is None:
        return {}
    ids = locator_ids(public_paper_url(url))
    return {} if "url" in ids else ids


def _paper_slug(title: str, ids: dict[str, str]) -> str:
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    words = re.findall(r"[a-z0-9]+", ascii_title)
    heading, colon, _ = ascii_title.partition(":")
    name_words = re.findall(r"[a-z0-9]+", heading)
    name = "-".join(name_words)
    if colon and 1 <= len(name_words) <= 4 and len(name) <= PAPER_SLUG_LENGTH:
        slug = name
    else:
        keywords = [word for word in words if word not in TITLE_FILLER] or words
        selected: list[str] = []
        for word in keywords:
            if len("-".join([*selected, word])) <= PAPER_SLUG_LENGTH:
                selected.append(word)
            if len(selected) == 4:
                break
        slug = "-".join(selected) or (keywords[0][:PAPER_SLUG_LENGTH] if keywords else "")
    return slug or citation_id(initial_identity_key(ids)).removeprefix("cite-")


def _paper_id(slug: str, year: int, papers: dict[str, Node]) -> str:
    prefix = f"paper-{year}-"
    identity = prefix + slug
    serial = 2
    while identity in papers:
        suffix = f"-{serial}"
        identity = prefix + slug[:PAPER_SLUG_LENGTH - len(suffix)].rstrip("-") + suffix
        serial += 1
    return identity


def _find_paper(
    papers: dict[str, Node], ids: dict[str, str], urls: list[str | None]
) -> Node | None:
    # A supplied URL can be an alias or the saved primary source. Require the two
    # ways of identifying a card to agree before combining any entries.
    effective = paper_identity(ids)
    index = paper_index(papers)
    by_id = resolve_identity(effective, index)
    normalized = {normalize_identifier("url", url) for url in urls if url is not None}
    if "url" in ids:
        normalized.add(ids["url"])
    matches = {p.id for p in papers.values() if paper_urls(p) & normalized}
    if by_id is not None:
        matches.add(by_id)
    if len(matches) > 1:
        raise ValueError(f"paper locators match different records: {sorted(matches)}")
    if not matches:
        return None
    match = papers[next(iter(matches))]
    # A URL can identify the card even with no explicit external ID in common.
    paper_identity(merge_ids(match.meta["external_ids"], ids), match.meta["source"])
    return match


def discovery_reason(library: CitationLibrary, search_id: str, paper_id: str) -> str:
    if search_id not in library.searches:
        raise ValueError(f"unknown citation search: {search_id}")
    search = library.searches[search_id]
    paths = []
    for generation in search.generations:
        for source_id in generation.expanded_ids:
            source = library.papers[source_id]
            for ref in source.references:
                if ref.target_id == paper_id and ref.identification_status == "resolved":
                    paths.append(f"引用元 {source.title} ({source_id}) / {ref.ref_id}; 役割 {', '.join(ref.roles) or 'なし'}; 判定状態 {ref.decision_status}; 根拠 {'; '.join(ref.evidence) or '記載なし'}; 判断 {ref.reason}")
    if paper_id != search.root_id and not paths:
        raise ValueError(f"{paper_id} is not recorded by {search_id} from expanded papers")
    prefix = f"探索 {search_id}（起点 {search.root_id}、指定役割 {', '.join(search.roles)}、最大深さ {search.max_depth}）から採録。"
    return prefix + ("\n" + "\n".join(paths) if paths else " 起点論文として指定された一次資料を確認。")


def _add_paper(args: argparse.Namespace, library: ReadingLibrary, citations: CitationLibrary, fetch: Fetch) -> Node:
    if bool(args.from_search) != bool(args.citation_id):
        raise ValueError("--from-search and --citation-id must be supplied together")
    ids = _external_ids(args.external_id)
    source = args.source
    title, year, authors, summary = args.title, args.year, args.authors, args.summary
    registration = {"source": args.registration_source}
    discovery = ""
    locator = args.locator
    if args.from_search:
        if locator or not args.adopt:
            raise ValueError("citation registration requires --adopt and uses --citation-id as its locator")
        discovery = discovery_reason(citations, args.from_search, args.citation_id)
        citation = citations.papers[args.citation_id]
        registration = {"source": "citation_search", "search_id": args.from_search, "citation_id": args.citation_id}
        ids = merge_ids(ids, citation.external_ids)
        title = title if title is not None else citation.title
        if year is not None and citation.year is not None and year != citation.year:
            raise ValueError("paper year must match the citation paper year")
        year = citation.year if citation.year is not None else year
        authors = authors if authors is not None else citation.authors
        source = source if source is not None else citation.source
        summary = summary if summary is not None else citation.summary or None

    input_ids = locator_ids(locator) if locator else {}
    ids = merge_ids(ids, _source_ids(source), {} if "url" in input_ids else input_ids)
    urls = [source, input_ids.get("url")]
    existing = _find_paper(library.papers, ids, urls)
    if existing is None:
        if source is None and http_url(locator):
            source = locator if "openalex" not in input_ids else None
        if source is None and ("doi" in ids or "arxiv" in ids):
            source = primary_url(ids)
        ids = merge_ids(ids, _source_ids(source))
        if not (title is not None and year is not None and authors and source and BIBLIOGRAPHIC_IDS.intersection(ids)):
            lookup = locator or (primary_url(ids) if BIBLIOGRAPHIC_IDS.intersection(ids) else source or ids.get("url"))
            if lookup is None:
                raise ValueError("supply a paper URL, an external ID or a saved citation")
            bibliography = lookup_metadata(lookup, fetch)
            source = source if source is not None else bibliography.source
            ids = merge_ids(ids, bibliography.external_ids, _source_ids(source))
            title = title if title is not None else bibliography.title
            year = year if year is not None else bibliography.year
            authors = authors if authors else bibliography.authors
            existing = _find_paper(library.papers, ids, [*urls, source])
    if args.id is not None:
        document_path("paper", args.id)
        if args.id in library.papers and (existing is None or args.id != existing.id):
            raise ValueError(f"paper id {args.id} already names a different record")
    if existing is not None:
        meta = existing.meta
        meta["external_ids"] = merge_ids(meta["external_ids"], ids)
        if summary is not None:
            _append_unique(meta["summaries"], summary)
        body = existing.body
    else:
        if not nonempty_text(summary):
            raise ValueError("new papers require a nonempty AI-written summary (--summary)")
        if not nonempty_text(title) or type(year) is not int or not 1000 <= year <= 9999 or not authors or not http_url(source):
            raise ValueError("paper metadata needs title, publication year, authors and a primary HTTP(S) URL")
        identity = args.id or _paper_id(args.preferred_slug or _paper_slug(title, ids), year, library.papers)
        meta = {
            "id": identity, "type": "paper", "schema_version": 1, "title": title, "year": year,
            "authors": authors, "source": source, "external_ids": ids,
            "author": "ai", "summaries": [summary], "registrations": [],
            "reading": [{"status": "unverified", "author": "ai"}],
        }
        body = ""
    _append_unique(meta["registrations"], registration)
    _append_adoptions(meta, args.adopt, "ai", discovery)
    return Node(meta["id"], "paper", meta, body, document_path("paper", meta["id"]))


def _new_record(kind: str, args: argparse.Namespace, meta: dict[str, Any], body: str = "") -> Node:
    identity = args.id or f"{kind}-{uuid4().hex}"
    path = document_path(kind, identity)
    data = {"id": identity, "type": kind, "schema_version": 1, "author": args.author, **meta}
    return Node(identity, kind, data, body, path)


def _parse_endpoint(text: str) -> dict[str, Any]:
    kind, separator, value = text.partition(":")
    if not separator or not value:
        raise ValueError("relation endpoint must be TYPE:ID")
    if kind in ("issue", "pr"):
        if not re.fullmatch(r"[1-9][0-9]*", value):
            raise ValueError(f"{kind} needs a positive number")
        return {"type": kind, "id": int(value)}
    return {"type": kind, "id": value}


def _run(args: argparse.Namespace, fetch: Fetch) -> dict[str, Any]:
    root = nodes_dir().parent
    with registration_lock(root):
        library = load_reading_library()
        nodes = load_nodes() if library.relations or args.command == "add-relation" else []
        errors = validate_reading_library(library, nodes)
        if errors:
            raise ValueError("\n".join(errors))
        citations = None
        if args.command == "add-paper":
            citations = load_citations()
            errors = validate_library(citations, list(library.papers.values()))
            if errors:
                raise ValueError("\n".join(errors))
            record = _add_paper(args, library, citations, fetch)
        elif args.command == "add-note":
            record = _new_record("note", args, {
                "recorded_at": args.recorded_at if args.recorded_at is not None else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "edited_by_ai": args.edited_by_ai, "papers": args.papers,
            }, args.body)
        elif args.command == "add-relation":
            record = _new_record("relation", args, {
                "from": _parse_endpoint(args.source), "to": _parse_endpoint(args.target),
                "kind": args.kind, "status": "confirmed", "evidence": args.evidence,
            })
        else:
            if args.paper not in library.papers:
                raise ValueError(f"unknown paper {args.paper}")
            record = library.papers[args.paper]
            if args.command == "record-reading":
                event = {
                    key: value for key, value in vars(args).items()
                    if key in {"status", "author", "date", "method", "discovered_via"} and value is not None
                }
                if record.meta["reading"][-1] != event:
                    record.meta["reading"].append(event)
            else:
                _append_adoptions(record.meta, args.adopt, args.author)
        collection: dict[str, Node] = getattr(library, f"{record.type}s")
        if record.type != "paper" and record.id in collection:
            raise ValueError(f"{record.id} already exists")
        collection[record.id] = record
        errors = validate_reading_library(library, nodes)
        if citations is not None and not errors:
            errors = validate_library(citations, list(library.papers.values()))
        if errors:
            raise ValueError("\n".join(errors))
        previous = record.path.read_bytes() if record.path.is_file() else None
        content = f"---\n{dump_frontmatter(record.meta)}---\n"
        if body := record.body.rstrip():
            content += f"\n{body}\n"
        # Stage outside the library subtree so concurrent readers never see a
        # transient file that violates its storage contract.
        with tempfile.TemporaryDirectory(prefix=".reading-", dir=root) as staging:
            temporary = Path(staging) / record.path.name
            data = content.encode("utf-8")
            if previous == data:
                action = "unchanged"
            else:
                temporary.write_bytes(data)
                record.path.parent.mkdir(parents=True, exist_ok=True)
                temporary.replace(record.path)
                action = "created" if previous is None else "updated"
    return {"ok": True, "action": action, "id": record.id, "path": record.path.relative_to(root).as_posix()}


def main(argv: list[str] | None = None, *, fetch: Fetch = urllib_fetch) -> int:
    try:
        args = _parser().parse_args(argv)
        result = _run(args, fetch)
    except (ValueError, OSError, LookupUnavailable) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
