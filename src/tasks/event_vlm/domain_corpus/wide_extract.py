"""Extract citable sections from Wikipedia wikitext and CC BY JATS bodies."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mwparserfromhell
from mwparserfromhell.nodes import ExternalLink, Heading, Tag, Template, Wikilink
from mwparserfromhell.wikicode import Wikicode

from .extract import normalize_text
from .pmc_sources import JATS_SKIP, JatsArticle, remove_jats_material

_SKIP_HEADINGS = re.compile(
    r"^(?:see also|references|notes|further reading|external links|"
    r"bibliography|sources|脚注|注釈|参考文献|出典|関連項目|外部リンク)$",
    re.IGNORECASE,
)
_WIKI_DROP_TAGS = {
    "ref",
    "references",
    "table",
    "gallery",
    "imagemap",
    "timeline",
    "math",
    "blockquote",
    "q",
    "poem",
    "syntaxhighlight",
    "source",
}
_WIKI_NAMESPACES = re.compile(
    r"^:?(?:File|Image|Category|Template|Help|Wikipedia|ファイル|画像)\s*:",
    re.IGNORECASE,
)
_WIKI_DIRECTIVES = re.compile(r"__[A-Z]+__")
_JATS_DROP = JATS_SKIP | {
    "bio",
    "email",
    "fn",
    "fn-group",
    "media",
    "permissions",
    "statement",
}


@dataclass(frozen=True)
class WideSection:
    locator: str
    heading: str
    text: str
    extraction_risks: tuple[str, ...] = ()
    original: str | None = None


def _plain_wikitext(code: Wikicode) -> tuple[str, tuple[str, ...]]:
    risks = set()
    for node in code.ifilter(recursive=True):
        # Work on a snapshot below. Removing an ancestor also removes its children.
        if isinstance(node, Template) and re.search(
            r"^(?:convert|cvt|frac|sfrac|math|efn|lang|nowrap|ill|仮リンク)$",
            str(node.name).strip(),
            re.IGNORECASE,
        ):
            risks.add("unrendered_inline_wiki_template")
    for node in list(code.ifilter(recursive=True)):
        remove = (
            isinstance(node, (Template, ExternalLink))
            or isinstance(node, Tag)
            and str(node.tag).strip().casefold() in _WIKI_DROP_TAGS
            or isinstance(node, Wikilink)
            and _WIKI_NAMESPACES.match(str(node.title).strip()) is not None
        )
        if remove:
            try:
                code.remove(node, recursive=True)
            except ValueError:
                # The node was inside a citation, template or table already removed.
                continue
    text = normalize_text(_WIKI_DIRECTIVES.sub("", code.strip_code()))
    return text, tuple(sorted(risks))


def wiki_sections(wikitext: str, revision_id: int) -> Iterator[WideSection]:
    code = mwparserfromhell.parse(wikitext)
    chapters: list[tuple[int, str]] = []
    pending = []
    ordinal = 0
    for node in [*code.nodes, None]:
        if node is not None and not isinstance(node, Heading):
            pending.append(node)
            continue
        if pending and not any(
            _SKIP_HEADINGS.fullmatch(title) for _, title in chapters
        ):
            original = "".join(map(str, pending))
            text, risks = _plain_wikitext(mwparserfromhell.parse(pending))
            if text:
                yield WideSection(
                    f"wiki:{revision_id}:section:{ordinal}",
                    " / ".join(title for _, title in chapters),
                    text,
                    risks,
                    original,
                )
        pending = []
        if isinstance(node, Heading):
            ordinal += 1
            chapters = [
                (level, title) for level, title in chapters if level < node.level
            ]
            chapters.append((node.level, normalize_text(node.title.strip_code())))


def jats_sections(article: JatsArticle) -> Iterator[WideSection]:
    originals = {
        paragraph: ET.tostring(paragraph, encoding="unicode")
        for paragraph in article.body.iter("p")
    }
    remove_jats_material(article.body, _JATS_DROP)

    def visit(
        node: ET.Element, path: str, parents: tuple[str, ...]
    ) -> Iterator[WideSection]:
        heading = node.find("title")
        title = (
            normalize_text("".join(heading.itertext())) if heading is not None else ""
        )
        here = (*parents, title) if title else parents
        pending: list[tuple[str, str]] = []
        part = 1
        for child in [*node, None]:
            if child is not None and child.tag == "p":
                body = normalize_text("".join(child.itertext()))
                if body:
                    pending.append((body, originals[child]))
            elif child is None or child.tag == "sec":
                if pending:
                    yield WideSection(
                        f"jats:{path}:part{part}",
                        " / ".join(here),
                        "\n\n".join(text for text, _ in pending),
                        original="\n\n".join(original for _, original in pending),
                    )
                pending = []
                if child is not None:
                    yield from visit(child, f"{path}.{part}", here)
                    part += 1

    yield from visit(article.body, "body", ())
