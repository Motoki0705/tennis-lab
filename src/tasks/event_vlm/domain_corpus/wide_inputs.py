"""Verify and join the frozen wide-text source snapshots."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from src.utils.io import load_json

from .curation_input import clean_selection, load_collection
from .evaluation_exclusion import file_hash
from .pmc_sources import PMC_TERMS, read_oai_article
from .schemas import (
    Language,
    RawArtifact,
    RobotsCheck,
    SourceRecord,
    Sport,
)
from .store import CorpusStore, validate_id
from .wide_extract import WideSection, jats_sections, wiki_sections
from .wide_supply import WIKI_TERMS
from .wide_wikipedia import IndexPage, articles_in_range

Route = Literal["existing", "pmc", "wikipedia"]
_DOI = re.compile(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class WideSource:
    record: SourceRecord
    route: Route
    group: str
    aliases: tuple[str, ...]
    sport_hint: Sport | None
    sections: tuple[WideSection, ...]
    detail: dict[str, Any]
    raw: bytes
    known_held: frozenset[str] = frozenset()


def _aliases(title: str, doi_or_url: str | None, *, is_paper: bool) -> tuple[str, ...]:
    if not is_paper:
        return ()
    if doi_or_url and (match := _DOI.search(doi_or_url)):
        doi = match[0].casefold().removesuffix("/full").removesuffix("/abstract")
        values = [f"doi:{doi}"]
    else:
        values = []
    normalized = " ".join(re.findall(r"\w+", title.casefold()))
    if len(normalized.split()) >= 5:
        values.append(f"paper-title:{normalized}")
    return tuple(values)


def existing_sources(
    root: Path, version: str, selection_sha: str, collection_sha: str
) -> tuple[list[WideSource], dict[str, str], dict[str, str]]:
    store = CorpusStore(version, root=root)
    collection = load_collection(store, selection_sha, collection_sha)
    selected = []
    blocked = {}
    for source_id, record in collection.sources.items():
        entry = collection.selection[source_id]
        if record.status != "acquired" or record.collection_block():
            blocked[source_id] = (
                f"{record.status}:{record.reason or 'permission_unconfirmed'}"
            )
            continue
        if not entry["sections"]:
            blocked[source_id] = "collection_has_no_selected_section"
            continue
        doc, evidence = clean_selection(collection, source_id)
        original = {
            section.locator: section.text
            for section in store.load_clean(source_id).sections
        }
        risks = ("ocr",) if " + tesseract " in doc.extractor else ()
        held = frozenset(
            locator
            for cell in entry["evidence"].values()
            if cell.get("rule_qualification") == "edition_unconfirmed"
            for locator in cell["locators"]
        )
        selected.append(
            WideSource(
                record,
                "existing",
                entry["group_id"],
                _aliases(
                    record.title, record.url, is_paper=entry["kind"] == "research"
                ),
                record.sport,
                tuple(
                    WideSection(
                        section.locator,
                        next(iter(section.text.splitlines()), ""),
                        section.text,
                        risks,
                        original[section.locator],
                    )
                    for section in doc.sections
                ),
                evidence | {"kind": entry["kind"]},
                store.read_raw(source_id),
                held,
            )
        )
    return selected, blocked, collection.hashes


def _acquisition(
    root: Path, artifact: str, digest: str
) -> tuple[bytes, dict[str, Any]]:
    directory = root / "acquisition"
    path = directory / f"{validate_id(artifact)}.payload"
    receipt: dict[str, Any] = load_json(path.with_suffix(".json"))
    if receipt["status"] != "acquired" or receipt["sha256"] != digest:
        raise ValueError(f"source does not match the acquisition receipt: {artifact}")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"acquired payload changed: {artifact}")
    return payload, receipt


def _xml_source(
    source_id: str,
    title: str,
    language: Language,
    sport: Sport,
    license_name: str,
    terms_url: str,
    permission: str,
    payload: bytes,
    receipt: dict[str, Any],
    *,
    publisher: str,
    authors: tuple[str, ...] = (),
) -> SourceRecord:
    robots = RobotsCheck.model_validate(receipt["robots"])
    checked_at = datetime.fromisoformat(
        receipt.get("terms_checked_at") or robots.checked_at.isoformat()
    )
    return SourceRecord(
        id=source_id,
        title=title,
        sport=sport,
        language=language,
        url=receipt["request"]["url"],
        authors=authors,
        publisher=publisher,
        license=license_name,
        access="public",
        terms_status="permits",
        terms_url=terms_url,
        terms_evidence=permission,
        terms_checked_at=checked_at,
        permission_basis="explicit_license",
        permission_evidence=permission,
        status="acquired",
        robots=robots,
        raw=RawArtifact(
            content_hash=sha256(payload).hexdigest(),
            size_bytes=len(payload),
            media_type="application/xml",
            acquired_at=datetime.fromisoformat(receipt["acquired_at"]),
        ),
    )


def pmc_sources(root: Path, expected_manifest: str) -> Iterator[WideSource]:
    manifest = root / "pmc-papers.json"
    if file_hash(manifest) != expected_manifest:
        raise ValueError("PMC manifest SHA-256 differs")
    for pmcid, item in load_json(manifest)["papers"].items():
        if item["status"] != "acquired":
            continue
        payload, receipt = _acquisition(root, item["receipt"], item["sha256"])
        language: Language = item["language"]
        sport: Sport = item["sport"]
        article = read_oai_article(payload, pmcid, language)
        license_name = "CC BY " + article.license_urls[0].strip("/").rsplit("/", 1)[-1]
        record = _xml_source(
            pmcid.lower(),
            article.title or pmcid,
            language,
            sport,
            license_name,
            PMC_TERMS,
            f"Article-level JATS permissions at {', '.join(article.license_urls)}",
            payload,
            receipt,
            publisher="PubMed Central",
        )
        sections = tuple(jats_sections(article))
        yield WideSource(
            record,
            "pmc",
            record.id,
            _aliases(article.title, article.doi, is_paper=True),
            sport,
            sections,
            {
                "artifact": item["receipt"],
                "artifact_sha256": item["sha256"],
                "article_type": article.article_type,
                "doi": article.doi,
                "attribution_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
            },
            payload,
        )


def wiki_sources(
    root: Path, language: Language, expected_manifest: str
) -> Iterator[WideSource]:
    manifest = root / f"wiki-{language}-articles.json"
    if file_hash(manifest) != expected_manifest:
        raise ValueError(f"Wikipedia {language} manifest SHA-256 differs")
    saved = load_json(manifest)
    frame_path = root / f"wiki-{language}-frame.json"
    if file_hash(frame_path) != saved["frame_sha256"]:
        raise ValueError(f"Wikipedia {language} selection frame changed")
    ranges = load_json(frame_path)["ranges"]
    entries = saved["articles"]
    seen = set()
    for item in ranges:
        pages = tuple(
            IndexPage(
                page["page_id"],
                page["title"],
                tuple(page["categories"]),
                page["name_match"],
            )
            for page in item["pages"]
            if str(page["page_id"]) in entries
        )
        if not pages:
            continue
        first = entries[str(pages[0].page_id)]
        payload, receipt = _acquisition(
            root, first["artifact"], first["artifact_sha256"]
        )
        for article in articles_in_range(payload, pages, language):
            page = article.page
            key = str(page.page_id)
            info = entries[key]
            if (
                key in seen
                or article.redirect
                or info["artifact"] != first["artifact"]
                or info["artifact_sha256"] != first["artifact_sha256"]
                or info["revision_id"] != article.revision_id
                or info["attribution_url"] != article.attribution_url
            ):
                raise ValueError(
                    f"Wikipedia {language} original or revision changed: {key}"
                )
            seen.add(key)
            categories = tuple(info["categories"])
            contexts = " ".join((page.title, *categories)).replace("_", " ")
            soft = re.search(
                r"soft[-\s]+tennis|ソフトテニス|軟式庭球", contexts, re.IGNORECASE
            )
            hint: Sport = "soft_tennis" if soft else "tennis"
            source_id = f"wiki-{language}-{page.page_id}"
            record = _xml_source(
                source_id,
                page.title,
                language,
                hint,
                "CC BY-SA 4.0",
                WIKI_TERMS,
                f"Wikimedia Terms of Use section 7, contributor history via {article.attribution_url}",
                article.raw,
                receipt,
                publisher=f"{language}.wikipedia.org",
                authors=("Wikipedia contributors",),
            )
            en_title = page.title if language == "en" else info["english_title"]
            aliases = (f"wiki-en-title:{en_title}",) if en_title else ()
            yield WideSource(
                record,
                "wikipedia",
                source_id,
                aliases,
                hint,
                tuple(wiki_sections(article.content, article.revision_id)),
                info | {"title_rule_match": page.name_match},
                article.raw,
            )
    if seen != set(entries):
        raise ValueError(f"Wikipedia {language} manifest references missing articles")
