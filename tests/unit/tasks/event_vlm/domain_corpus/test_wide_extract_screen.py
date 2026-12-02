from __future__ import annotations

from xml.etree import ElementTree as ET

from src.tasks.event_vlm.domain_corpus.pmc_sources import JatsArticle
from src.tasks.event_vlm.domain_corpus.wide_extract import jats_sections, wiki_sections
from src.tasks.event_vlm.domain_corpus.wide_screen import (
    detect_language,
    screen_section,
)


def test_wikipedia_sections_keep_order_and_remove_non_prose() -> None:
    source = (
        "{{Infobox tennis biography|ranking=200}}\n"
        "The [[tennis ball|ball]] is hit after it bounces.<ref>source</ref>\n"
        "[[Category:Tennis]] [[File:diagram.png|thumb|Third-party caption]]\n"
        "== Equipment ==\nA player chooses a racket {{convert|27|in}} long.\n"
        "{| class=wikitable\n|not prose\n|}\n"
        "== References ==\nReference details.\n=== Books ===\nMore citations.\n"
        "== Tactics ==\nThe player approaches the net.\n"
    )
    lead, equipment, tactics = wiki_sections(source, 81)
    assert lead.text == "The ball is hit after it bounces."
    assert lead.original == source.split("== Equipment ==", 1)[0]
    assert equipment.heading == "Equipment"
    assert "not prose" not in equipment.text
    assert equipment.extraction_risks == ("unrendered_inline_wiki_template",)
    assert tactics.locator == "wiki:81:section:4"
    assert tactics.text == "The player approaches the net."


def test_jats_sections_preserve_heading_and_body_parts() -> None:
    root = ET.fromstring(
        "<body><sec><title>Methods</title><p>Before <xref>1</xref> impact.</p>"
        "<sec><title>Forehand</title><p>The player turns first.</p>"
        "<table-wrap><p>Third-party cells</p></table-wrap></sec>"
        "<p>Then the player follows through.</p></sec></body>"
    )
    sections = list(
        jats_sections(JatsArticle(root, ("CC BY 4.0",), "Trial", None, None))
    )
    assert [section.locator for section in sections] == [
        "jats:body.1:part1",
        "jats:body.1.1:part1",
        "jats:body.1:part2",
    ]
    assert [section.heading for section in sections] == [
        "Methods",
        "Methods / Forehand",
        "Methods",
    ]
    assert [section.text for section in sections] == [
        "Before impact.",
        "The player turns first.",
        "Then the player follows through.",
    ]
    assert sections[0].original == "<p>Before <xref>1</xref> impact.</p>"
    assert sections[1].original == "<p>The player turns first.</p>"


def test_screen_retains_soft_tennis_instruction_and_holds_unknown_rules() -> None:
    soft = screen_section(
        "後衛がラリー中に打球の高さを変え、前衛が動く時間をつくる。ボレーの位置も確認する。",
        declared_language="ja",
        declared_sport="soft_tennis",
        title="ソフトテニスの指導",
        heading="雁行陣",
        version=None,
    )
    assert (soft.sport, soft.topic, soft.disposition, soft.risks) == (
        "soft_tennis",
        "tactics",
        "candidate",
        ("sparse_soft_tennis_topic",),
    )
    rule = screen_section(
        "A serve that touches the barrier and lands outside the service box is a fault.",
        declared_language="en",
        declared_sport="tennis",
        title="Tennis serve",
        heading="The serve",
        version=None,
    )
    assert (rule.disposition, rule.reason) == (
        "held",
        "rule_application_version_unknown",
    )
    assert detect_language("El tenis se juega entre dos jugadores.") is None


def test_screen_keeps_non_play_biography_outside_the_target() -> None:
    result = screen_section(
        "The player was born in Spain and later moved to France with two family members.",
        declared_language="en",
        declared_sport="tennis",
        title="Tennis player",
        heading="Early life",
        version=None,
    )
    assert (result.topic, result.disposition, result.reason) == (
        "player",
        "archive_only",
        "no_play_description",
    )
