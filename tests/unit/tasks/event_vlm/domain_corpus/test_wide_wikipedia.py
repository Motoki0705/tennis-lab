from __future__ import annotations

import bz2
import gzip
from pathlib import Path

import pytest

from src.tasks.event_vlm.domain_corpus.wide_wikipedia import (
    IndexPage,
    article_ranges,
    articles_in_range,
    choose_categories,
    page_categories,
)


def _sql(path: Path, table: str, columns: str, inserts: str) -> Path:
    declarations = "\n".join(f"  `{column}` int," for column in columns.split())
    script = f"CREATE TABLE `{table}` (\n{declarations}\n);\n{inserts}"
    path.write_bytes(gzip.compress(script.encode()))
    return path


def test_categories_and_title_rules_select_indexed_pages(tmp_path: Path) -> None:
    targets = _sql(
        tmp_path / "linktarget",
        "linktarget",
        "lt_id lt_namespace lt_title",
        "INSERT INTO `linktarget` VALUES\n"
        "(1,0,'Soft_tennis'),\n"
        "(2,14,'Soft_tennis'),\n"
        "(3,14,'Table_tennis');\n",
    )
    links = _sql(
        tmp_path / "categorylinks",
        "categorylinks",
        "cl_from cl_sortkey cl_timestamp cl_sortkey_prefix cl_type cl_collation_id cl_target_id",
        "INSERT INTO `categorylinks` VALUES "
        "(42,'a,\\'b','now','','page',1,2),"
        "(47,'x','now','','file',1,2),(48,'x','now','','page',1,3);\n",
    )
    index = tmp_path / "index"
    index.write_bytes(
        bz2.compress(
            b"100:41:Table tennis\n100:42:Japan Cup\n160:47:File:picture\n"
            b"220:48:Table tennis drills\n280:49:Serve (tennis)\n"
        )
    )
    categories = choose_categories("en", targets)
    assert categories == {2: "Soft_tennis"}
    chosen = page_categories(links, categories)
    assert list(article_ranges(index, 350, chosen, "en")) == [
        (100, 160, (IndexPage(42, "Japan Cup", ("Soft_tennis",), False),)),
        (280, 350, (IndexPage(49, "Serve (tennis)", (), True),)),
    ]


def test_bzip_member_binds_page_revision_and_index() -> None:
    page = (
        b"<page><title>Tennis: grip &amp; wrist</title><ns>0</ns><id>42</id>"
        b"<revision><id>77</id><timestamp>2026-11-01T03:04:05Z</timestamp>"
        b"<text>A grip is held.</text></revision></page>"
    )
    payload = bz2.compress(page) + bz2.compress(b"</mediawiki>\n")
    wanted = IndexPage(42, "Tennis: grip &amp; wrist", (), True)
    (article,) = articles_in_range(payload, (wanted,), "en")
    assert (article.revision_id, article.content, article.raw) == (
        77,
        "A grip is held.",
        page,
    )
    assert article.page.title == "Tennis: grip & wrist"
    assert article.attribution_url.endswith("Tennis%3A_grip_%26_wrist?oldid=77")
    with pytest.raises(ValueError, match="differs from the index"):
        list(articles_in_range(payload, (IndexPage(42, "Grip", (), True),), "en"))
    with pytest.raises(ValueError, match="missing from the range"):
        list(articles_in_range(payload, (IndexPage(43, "Grip", (), True),), "en"))
