"""Fill a reading-library card from bibliographic metadata, without saving source text."""
from __future__ import annotations

import json
import re
import time
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import quote

from kg_literature import Bibliography, Literature, PaperHTML, primary_url
from kg_openalex import Fetch, OpenAlexClient
from kg_reading_library import (
    BIBLIOGRAPHIC_IDS,
    locator_ids,
    merge_ids,
    public_paper_url,
)

CROSSREF_PAPERS = {"journal-article", "proceedings-article", "posted-content", "report", "dissertation"}
OPENALEX_PAPERS = {"article", "conference-paper", "preprint", "review", "report", "dissertation"}


def _openalex(identifier: str, fetch: Fetch) -> Bibliography:
    client = OpenAlexClient(fetch, attempts=2, deadline=time.monotonic() + 15)
    work = client.work(identifier)
    if work is None:
        raise ValueError("no OpenAlex record for the requested paper")
    if work.get("type") not in OPENALEX_PAPERS:
        raise ValueError("OpenAlex record does not describe a paper")
    return Literature._bibliography(work)


def _crossref(doi: str, fetch: Fetch) -> Bibliography:
    try:
        raw = fetch(f"https://api.crossref.org/works/{quote(doi, safe='/')}", {"Accept": "application/json"}, 12)
    except HTTPError as exc:
        if exc.code != 404:
            raise
        return _openalex(f"https://doi.org/{doi}", fetch)
    try:
        work = json.loads(raw)["message"]
        if work["type"] == "book-chapter":
            # Proceedings such as ECCV can be deposited as chapters in Crossref.
            return _openalex(f"https://doi.org/{doi}", fetch)
        if work["type"] not in CROSSREF_PAPERS:
            raise ValueError("Crossref record does not describe a paper")
        ids = merge_ids({"doi": doi}, {"doi": work["DOI"]})
        authors = [" ".join(filter(None, (a.get("given"), a.get("family")))) or a["name"] for a in work["author"]]
        return Bibliography(work["title"][0], ids, primary_url(ids), work["published"]["date-parts"][0][0], authors)
    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("Crossref returned incomplete or malformed paper metadata") from exc


def _landing(url: str, expected: dict[str, str], fetch: Fetch) -> Bibliography:
    raw = fetch(public_paper_url(url), {"Accept": "text/html", "User-Agent": "tennis-lab-reading-library/1.0"}, 12)
    metadata = PaperHTML(raw.decode("utf-8"), url).meta
    ids: dict[str, str] = {}
    for field, namespace in (("citation_doi", "doi"), ("citation_arxiv_id", "arxiv"), ("citation_openalex_id", "openalex")):
        for value in metadata.get(field, []):
            ids = merge_ids(ids, {namespace: value})
    if "arxiv" in expected and "arxiv" not in ids:
        raise ValueError("arXiv landing page lacks the requested citation_arxiv_id")
    ids = merge_ids(expected, ids)
    if not BIBLIOGRAPHIC_IDS.intersection(ids):
        raise ValueError("paper URL has no bibliographic ID in its citation metadata")
    if not expected:
        # Publisher metadata describes books and articles alike. Verify the
        # work through the authority for its identifier.
        doi = ids.get("doi")
        verified = lookup_metadata(primary_url({"doi": doi} if doi else ids), fetch)
        return Bibliography(verified.title, merge_ids(ids, verified.external_ids), url, verified.year, verified.authors)
    titles = metadata.get("citation_title", [])
    authors = metadata.get("citation_author", [])
    date = next((values[0] for field in ("citation_publication_date", "citation_date", "citation_online_date")
                 if (values := metadata.get(field))), "")
    year = re.match(r"([1-9][0-9]{3})(?:$|[-/])", date)
    if len(titles) == 1 and authors and year:
        return Bibliography(titles[0], ids, url, int(year[1]), list(dict.fromkeys(authors)))
    raise ValueError("landing page lacks citation title, authors or publication year")


def lookup_metadata(locator: str, fetch: Fetch) -> Bibliography:
    ids = locator_ids(locator)
    try:
        if arxiv := ids.get("arxiv"):
            result = _landing(primary_url(ids), {"arxiv": arxiv}, fetch)
        elif doi := ids.get("doi"):
            result = _crossref(doi, fetch)
        elif openalex := ids.get("openalex"):
            result = _openalex(openalex, fetch)
        else:
            result = _landing(ids["url"], {}, fetch)
        given = {} if "url" in ids else ids
        result.external_ids = merge_ids(given, result.external_ids)
        return result
    except HTTPError as exc:
        raise ValueError(f"bibliographic lookup failed (HTTP {exc.code})") from None
    except (URLError, OSError, HTTPException, UnicodeError) as exc:
        raise ValueError(f"bibliographic lookup failed ({type(exc).__name__})") from None
