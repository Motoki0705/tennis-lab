"""Extract citable text sections from pinned raw HTML and PDF files."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from hashlib import sha256
from io import BytesIO

from bs4 import BeautifulSoup, NavigableString, Tag
from pypdf import PdfReader

from .schemas import CleanDocument, CleanSection
from .store import CorpusStore

EXTRACTOR_VERSION = "1"
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCKS = {
    "address",
    "blockquote",
    "br",
    "caption",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "li",
    "p",
    "pre",
    "section",
    "table",
    "tr",
}
_BOILERPLATE = (
    "script, style, template, noscript, iframe, nav, footer, aside, form, "
    "body > header, [role=navigation], [role=banner], [role=contentinfo]"
)


def normalize_text(text: str) -> str:
    """Use NFC and presentation whitespace only. Preserve words and punctuation."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _html_sections(
    payload: bytes, charset: str | None, selector: str | None
) -> Iterator[CleanSection]:
    soup = BeautifulSoup(payload, "html.parser", from_encoding=charset)
    if soup.contains_replacement_characters:
        raise ValueError("HTML has undecodable characters")
    if selector:
        root = soup.select_one(selector)
    else:
        root = (
            soup.select_one("main, [role=main]")
            or soup.select_one("article")
            or soup.body
        )
    if root is None:
        raise ValueError("HTML body or requested selector is missing")
    for tag in root.select(_BOILERPLATE):
        tag.decompose()

    fragments: list[str] = []
    section_number = 0
    anchor: str | None = None

    def visit(tag: Tag) -> Iterator[CleanSection]:
        nonlocal section_number, anchor
        for child in tag.children:
            if isinstance(child, Tag):
                if child.name in _HEADINGS:
                    text = normalize_text("".join(fragments))
                    if text:
                        locator = f"section:{section_number}" + (
                            f"#{anchor}" if anchor else ""
                        )
                        yield CleanSection(locator=locator, text=text)
                    fragments.clear()
                    section_number += 1
                    value = child.get("id") or tag.get("id")
                    anchor = value if isinstance(value, str) else None
                    fragments.append(child.get_text())
                    fragments.append("\n")
                    continue
                if child.name in _BLOCKS:
                    fragments.append("\n")
                yield from visit(child)
                if child.name in _BLOCKS:
                    fragments.append("\n")
                if child.name in {"td", "th"}:
                    fragments.append(" | ")
            elif type(child) is NavigableString:
                # Leave adjacent inline text adjacent (e.g. "Rule <b>19</b>(a)").
                fragments.append(re.sub(r"\s+", " ", str(child)))

    yield from visit(root)
    text = normalize_text("".join(fragments))
    if text:
        locator = f"section:{section_number}" + (f"#{anchor}" if anchor else "")
        yield CleanSection(locator=locator, text=text)


def extract(
    store: CorpusStore,
    source_id: str,
    *,
    html_selector: str | None = None,
    persist: bool = True,
) -> CleanDocument:
    source = store.source(source_id)
    payload = store.read_raw(source_id)
    assert source.raw is not None
    empty_pages = []
    if source.raw.media_type == "application/pdf":
        if html_selector is not None:
            raise ValueError("a CSS selector applies only to HTML")
        reader = PdfReader(BytesIO(payload))
        if reader.is_encrypted:
            raise ValueError("encrypted PDF requires an access review")
        sections = []
        for page, pdf_page in enumerate(reader.pages, 1):
            text = normalize_text(pdf_page.extract_text())
            if text:
                sections.append(CleanSection(locator=f"#page={page}", text=text))
            else:
                empty_pages.append(page)
    elif source.raw.media_type == "text/html":
        sections = list(_html_sections(payload, source.raw.charset, html_selector))
    else:
        raise ValueError("XML requires the source-specific Wikipedia or JATS extractor")

    if not sections:
        raise ValueError(f"{source_id}: no extractable text; review the source")
    body = "\n\n".join(section.text for section in sections)
    extractor = f"{source.raw.media_type}@{EXTRACTOR_VERSION}"
    if html_selector:
        extractor += f" selector={html_selector}"
    document = CleanDocument(
        source_id=source.id,
        raw_hash=source.raw.content_hash,
        content_hash=sha256(body.encode()).hexdigest(),
        language=source.language,
        sport=source.sport,
        edition=source.edition,
        effective_year=source.effective_year,
        extractor=extractor,
        sections=tuple(sections),
        empty_pages=tuple(empty_pages),
    )
    if persist:
        store.save_clean(document)
    return document
