"""Europe PMC discovery and article-level rights checks for PMC OAI JATS."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

from .extract import normalize_text
from .schemas import Language, Sport

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
EPMC_TERMS = "https://dev.europepmc.org/Copyright"
PMC_OAI = "https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/"
PMC_TERMS = "https://pmc.ncbi.nlm.nih.gov/tools/developers/"
PAGE_SIZE = 1000
SOFT = '(TITLE_ABS:"soft tennis" OR TITLE_ABS:"soft-tennis" OR TITLE_ABS:ソフトテニス)'
HARD = (
    "TITLE_ABS:tennis AND (TITLE_ABS:stroke* OR TITLE_ABS:serve* OR "
    "TITLE_ABS:forehand OR TITLE_ABS:backhand OR TITLE_ABS:volley OR "
    'TITLE_ABS:biomechanic* OR TITLE_ABS:"match play") '
    'AND NOT (TITLE_ABS:"table tennis" OR TITLE_ABS:"tennis elbow" OR '
    f'TITLE_ABS:"tennis leg" OR {SOFT})'
)
QUERIES: dict[Sport, str] = {"tennis": HARD, "soft_tennis": SOFT}
LICENSE_URL = re.compile(r"https?://creativecommons\.org/licenses/[^\s\"<>]+")
CC_BY = re.compile(r"https?://creativecommons\.org/licenses/by/[1-4]\.0/?")
_LICENSE_REFS = {"license-ref", "license_ref"}
_LICENSE_DECLARATIONS = _LICENSE_REFS | {"license", "license-p"}
_RESTRICTED_USE = re.compile(
    r"\b(?:all rights reserved|non[- ]?commercial|no[- ]derivatives)\b|"
    r"\b(?:automated (?:use|re[- ]?use|processing)|(?:text and )?data mining)\b"
    r"[^.;]*\b(?:prohibited|forbidden|not (?:allowed|permitted))\b",
    re.IGNORECASE,
)
JATS_SKIP = {
    "ack",
    "app-group",
    "disp-quote",
    "fig",
    "fig-group",
    "ref-list",
    "supplementary-material",
    "table-wrap",
    "table-wrap-group",
    "xref",
}


def pmc_search_url(topic: str) -> tuple[str, str]:
    query = (
        f'({topic}) AND OPEN_ACCESS:Y AND HAS_FT:Y AND LICENSE:"cc-by" '
        "AND (LANG:eng OR LANG:jpn)"
    )
    url = f"{EPMC}/search?" + urlencode(
        dict(
            query=query,
            format="json",
            pageSize=PAGE_SIZE,
            resultType="core",
            synonym="false",
        )
    )
    return query, url


def pmc_oai_url(pmcid: str) -> str:
    if not re.fullmatch(r"PMC[0-9]+", pmcid):
        raise ValueError("expected one canonical PMCID")
    return (
        PMC_OAI
        + "?"
        + urlencode(
            dict(
                verb="GetRecord",
                metadataPrefix="pmc",
                identifier=f"oai:pubmedcentral.nih.gov:{pmcid.removeprefix('PMC')}",
            )
        )
    )


def pmc_frame(payload: bytes) -> tuple[int, dict[str, dict[str, dict[str, Any]]]]:
    data = json.loads(payload)
    hits = data["hitCount"]
    rows = data["resultList"]["result"]
    if hits != len(rows):
        raise ValueError(f"incomplete Europe PMC frame: retrieved {len(rows)}/{hits}")
    by_language: dict[str, dict[str, dict[str, Any]]] = {"en": {}, "ja": {}}
    for row in rows:
        pmcid = row.get("pmcid", "")
        language = {"eng": "en", "jpn": "ja"}.get(row.get("language"))
        if (
            language
            and row.get("license") == "cc by"
            and re.fullmatch(r"PMC[0-9]+", pmcid)
        ):
            by_language[language].setdefault(pmcid, row)
    return hits, by_language


@dataclass(frozen=True)
class JatsArticle:
    body: ET.Element
    license_urls: tuple[str, ...]
    title: str
    doi: str | None
    article_type: str | None


class PmcRightsUnconfirmed(ValueError):
    """The article's permissions do not establish an unqualified CC BY license."""


def _article_licenses(meta: ET.Element) -> tuple[str, ...]:
    licenses: set[str] = set()
    declarations = (
        item
        for permissions in meta.findall("permissions")
        for item in permissions
        if item.tag in _LICENSE_DECLARATIONS
    )
    for declaration in declarations:
        terms = " ".join(declaration.itertext())
        values = [terms]
        references: set[str] = set()
        for tag in declaration.iter():
            values.extend(tag.attrib.values())
            if tag is declaration or tag.tag in _LICENSE_REFS:
                references.update(
                    value
                    for key, value in tag.attrib.items()
                    if key.rsplit("}", 1)[-1] == "href"
                )
            if tag.tag in _LICENSE_REFS and (
                reference := "".join(tag.itertext()).strip()
            ):
                references.add(reference)
        declared = {
            url.rstrip(".,);") for value in values for url in LICENSE_URL.findall(value)
        }
        if (
            not declared
            or not all(CC_BY.fullmatch(url) for url in declared | references)
            or _RESTRICTED_USE.search(terms)
        ):
            raise PmcRightsUnconfirmed(
                "article permissions do not confirm unqualified CC BY"
            )
        licenses.update(declared)
    versions = {url.rstrip("/").rsplit("/", 1)[-1] for url in licenses}
    if len(versions) != 1:
        raise PmcRightsUnconfirmed(
            "article permissions do not confirm one CC BY version"
        )
    return tuple(sorted(licenses))


def read_oai_article(payload: bytes, pmcid: str, language: Language) -> JatsArticle:
    response = ET.fromstring(payload)
    for tag in response.iter():
        tag.tag = tag.tag.rsplit("}", 1)[-1]
    article = response.find("./GetRecord/record/metadata/article")
    if response.tag != "OAI-PMH" or article is None:
        raise ValueError("expected one article in the PMC OAI-PMH record")
    meta = article.find("./front/article-meta")
    body = article.find("./body")
    if meta is None or body is None:
        raise ValueError("expected one full JATS article")
    article_ids = {
        (tag.text or "").removeprefix("PMC")
        for tag in meta.findall("article-id")
        if tag.get("pub-id-type") in {"pmc", "pmcid"}
    }
    if pmcid.removeprefix("PMC") not in article_ids:
        raise ValueError("full-text PMC identifier differs")
    xml_language = article.get("{http://www.w3.org/XML/1998/namespace}lang")
    if xml_language and xml_language.split("-")[0].lower() != language:
        raise ValueError("full-text language differs from metadata")
    licenses = _article_licenses(meta)
    title = meta.find("./title-group/article-title")
    return JatsArticle(
        body=body,
        license_urls=licenses,
        title=normalize_text("".join(title.itertext())) if title is not None else "",
        doi=meta.findtext("./article-id[@pub-id-type='doi']"),
        article_type=article.get("article-type"),
    )


def remove_jats_material(body: ET.Element, tags: set[str]) -> None:
    """Preserve the text after removed tags while dropping figures/tables/references."""
    for parent in list(body.iter()):
        previous = None
        for child in list(parent):
            if child.tag in tags:
                if previous is None:
                    parent.text = (parent.text or "") + (child.tail or "")
                else:
                    previous.tail = (previous.tail or "") + (child.tail or "")
                parent.remove(child)
            else:
                previous = child


def pmc_paragraphs(payload: bytes, pmcid: str, language: Language) -> list[str]:
    article = read_oai_article(payload, pmcid, language)
    remove_jats_material(article.body, JATS_SKIP)
    nested = {
        child for p in article.body.iter("p") for child in p.iter("p") if child is not p
    }
    paragraphs = [
        normalize_text("".join(p.itertext()))
        for p in article.body.iter("p")
        if p not in nested
    ]
    if not any(paragraphs):
        raise ValueError("JATS body has no non-empty paragraphs")
    return [text for text in paragraphs if text]
