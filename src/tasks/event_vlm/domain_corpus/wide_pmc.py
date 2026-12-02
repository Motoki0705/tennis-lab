"""Acquire a fixed pilot sample from the Europe PMC CC BY search frame."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from itertools import islice, zip_longest
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from src.utils.io import write_json_atomic

from .collector import Collector
from .evaluation_exclusion import file_hash
from .pmc_sources import (
    EPMC_TERMS,
    PMC_TERMS,
    QUERIES,
    pmc_frame,
    pmc_oai_url,
    pmc_search_url,
    read_oai_article,
)
from .schemas import Language, Sport
from .store import CorpusStore, exclusive_file
from .wide_supply import BlobSpec, WideDownloads, licensed_source

_SEED = "3275-wide-text-pmc-v1"
# Two requests per GetRecord (robots and XML). Keep the pilot run under
# PMC's 100-request threshold during their US Eastern peak hours.
_MAX_ARTICLES = 48
_META = BlobSpec(8 * 1024**2, ("application/json",))
_XML = BlobSpec(8 * 1024**2, ("application/xml", "text/xml"))


class PmcUnavailable(ValueError):
    pass


def _validate_jats(path: Path, *, pmcid: str, language: Language) -> None:
    try:
        read_oai_article(path.read_bytes(), pmcid, language)
    except ET.ParseError as error:
        raise ValueError("malformed JATS XML") from error


def collect_pmc(downloads: WideDownloads) -> dict[str, Any]:
    checked_at = datetime.now(UTC)
    candidates: dict[tuple[Sport, Language], dict[str, Any]] = {}
    searches = {}
    languages: tuple[Language, ...] = ("en", "ja")
    for sport, topic in QUERIES.items():
        query, url = pmc_search_url(topic)
        request = licensed_source(
            f"epmc-{sport}",
            url,
            EPMC_TERMS,
            "Europe PMC offers automated searching via the Articles REST API; "
            "CC BY OA metadata is screened independently from article rights.",
            "CC BY search filter",
            sport=sport,
            checked_at=checked_at,
        )
        blob = downloads.read(request, _META)
        if blob.payload is None:
            raise PmcUnavailable(f"Europe PMC {sport}: {blob.receipt.get('reason')}")
        hits, frame = pmc_frame(blob.payload.read_bytes())
        searches[sport] = {
            "query": query,
            "hits": hits,
            "receipt": request.id,
            "sha256": blob.receipt["sha256"],
            "counts": {language: len(frame[language]) for language in languages},
        }
        for language in languages:
            candidates[sport, language] = frame[language]

    # Take smaller strata in full when their rows run out during round-robin
    # selection. Apply a hash ordering within strata before any JATS inspection.
    ordered = [
        sorted(
            ((pmcid, sport, language) for pmcid in frame),
            key=lambda row: sha256("\0".join((_SEED, *row)).encode()).digest(),
        )
        for (sport, language), frame in sorted(candidates.items())
    ]
    selected: dict[str, tuple[Sport, Language]] = {}
    for row in islice(
        (row for batch in zip_longest(*ordered) for row in batch if row), _MAX_ARTICLES
    ):
        pmcid, sport, language = row
        if selected.setdefault(pmcid, (sport, language)) != (sport, language):
            raise ValueError(f"PMCID is in multiple search strata: {pmcid}")
    manifest: dict[str, Any] = {
        "seed": _SEED,
        "sample_limit": _MAX_ARTICLES,
        "search": searches,
        "unselected": {
            f"{sport}.{language}": sorted(set(frame) - selected.keys())
            for (sport, language), frame in sorted(candidates.items())
        },
        "papers": {},
    }
    manifest_path = downloads.root / "pmc-papers.json"
    for pmcid, (sport, language) in selected.items():
        source = licensed_source(
            pmcid.lower(),
            pmc_oai_url(pmcid),
            PMC_TERMS,
            "PMC OAI-PMH authorizes automated full-text retrieval; "
            "Europe PMC CC BY discovery is checked against the article permissions.",
            "CC BY",
            sport=sport,
            language=language,
            checked_at=checked_at,
        )

        blob = downloads.read(
            source,
            _XML,
            validate=partial(_validate_jats, pmcid=pmcid, language=language),
        )
        paper = {
            "sport": sport,
            "language": language,
            "receipt": source.id,
            "status": blob.receipt["status"],
        }
        if blob.payload is None:
            paper["reason"] = blob.receipt["reason"]
        else:
            article = read_oai_article(blob.payload.read_bytes(), pmcid, language)
            paper.update(
                title=article.title,
                doi=article.doi,
                article_type=article.article_type,
                license_urls=article.license_urls,
                sha256=blob.receipt["sha256"],
            )
        manifest["papers"][pmcid] = paper
        if (
            blob.receipt.get("http") in {403, 429, 503}
            or blob.receipt.get("robots", {}).get("verdict") != "allow"
        ):
            write_json_atomic(manifest_path, manifest)
            raise PmcUnavailable(f"PMC OAI-PMH {pmcid}: {paper.get('reason')}")
        if len(manifest["papers"]) % 10 == 0:
            print(
                f"PMC: examined {len(manifest['papers'])}/{len(selected)} records",
                flush=True,
            )
    write_json_atomic(manifest_path, manifest)
    print(
        f"PMC: downloaded {sum(paper['status'] == 'acquired' for paper in manifest['papers'].values())} "
        f"of {len(selected)} pilot records, manifest SHA-256 {file_hash(manifest_path)}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    store = CorpusStore(args.version)
    root = store.request_state_dir.parent / args.version
    with exclusive_file(root / "locks" / "pmc.lock"):
        try:
            collect_pmc(WideDownloads(root, Collector(store)))
        except PmcUnavailable as error:
            parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
