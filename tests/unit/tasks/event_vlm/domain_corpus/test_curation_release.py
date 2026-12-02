"""Exercise the admission and exact body-token composition contracts."""

from __future__ import annotations

from collections import Counter

import pytest

from src.tasks.event_vlm.domain_corpus.curation_records import (
    Draft,
    ItemCheck,
    Lesson,
    Review,
    SectionCheck,
    Sentence,
    SentenceCheck,
)
from src.tasks.event_vlm.domain_corpus.curation_release import (
    apply_review,
    choose_mixture,
    reconcile_review,
)
from src.tasks.event_vlm.domain_corpus.curation_scope import claim_scope_failure
from src.tasks.event_vlm.domain_corpus.schemas import (
    Citation,
    KnowledgeItem,
    RuleVersion,
)

_CITE = Citation(source_id="guide", locator="section:2")


def test_no_unreviewed_or_uncited_sentence_reaches_an_approved_lesson() -> None:
    original = "Coaching note\nA ball taken out of the air has yet to land."
    packet = {
        "train_sources": {
            "guide": {
                "sport": "tennis",
                "language": "en",
                "evidence": {},
                "sections": {"section:2": {"text": original}},
                "held_rule_locators": [],
            }
        }
    }
    item = KnowledgeItem(
        id="technique-volley",
        sport="tennis",
        language="en",
        definition="A volley strikes the ball before it lands.",
        conditions=("There is no bounce before the strike.",),
        rule_version=None,
        topic_path=("technique", "volleys", "before the bounce"),
        citations=(_CITE,),
    )
    fact = "technique-volley.en.conditions.0"
    lesson = Lesson(
        id="volleys",
        kind="faq",
        language="en",
        anchor_id=item.id,
        sentences=(
            Sentence(
                text="A volley intercepts the ball while it is still airborne.",
                cue="When does contact happen?",
                citations=(_CITE,),
                knowledge_ids=(item.id,),
            ),
            Sentence(
                text="The wrist never moves.",
                knowledge_ids=(item.id,),
            ),
            Sentence(
                text="Any shot near the net is a volley.",
                citations=(_CITE,),
                knowledge_ids=(item.id,),
            ),
            Sentence(
                text="A volley is always hit on the forehand.",
                citations=(_CITE,),
                knowledge_ids=(item.id,),
            ),
        ),
    )
    review = Review(
        items=(
            ItemCheck(
                key=f"{item.id}.en", status="pass", reason="definition and prerequisite"
            ),
        ),
        sections=(
            SectionCheck(
                source_id="guide",
                locator="section:2",
                status="pass",
                reason="continuous passage retains the prerequisite",
                lines=(2, 2),
                topic_path=item.topic_path,
                knowledge_ids=(item.id,),
                retained=(fact, "unverified"),
            ),
        ),
        sentences=(
            SentenceCheck(
                lesson_id=lesson.id,
                number=1,
                status="pass",
                reason="direct support",
                retained=(fact,),
            ),
            SentenceCheck(
                lesson_id=lesson.id, number=2, status="pass", reason="review error"
            ),
            SentenceCheck(
                lesson_id=lesson.id,
                number=3,
                status="exclude",
                reason="position insufficient",
            ),
        ),
    )

    result = apply_review(
        "technique",
        packet,
        Draft(items=(item,), lessons=(lesson,)),
        review,
        evidence={},
    )

    (natural,) = result.natural
    (synthetic,) = result.synthetic
    assert natural.text == original.splitlines()[1]
    assert synthetic.text == (
        "When does contact happen?\nA volley intercepts the ball while it is still airborne."
    )
    assert natural.retained == synthetic.retained == (fact,)
    assert synthetic.source_ids == ("guide",)
    assert (result.approved_sentences, result.draft_sentences) == (1, 4)
    assert {e["sentence"]: e["reason"] for e in result.exclusions} == {
        2: "missing_or_held_source_locator",
        3: "position insufficient",
        4: "unreviewed",
    }


def test_mixture_uses_whole_rows_and_retains_every_source_group() -> None:
    # The largest exact solution retains all 23 synthetic tokens and 92 out
    # of 98 natural tokens. Dropping either group is disallowed.
    natural = [("g1", 29), ("g1", 7), ("g1", 6), ("g2", 13), ("g2", 43)]
    natural_indices, synthetic_indices = choose_mixture(
        natural, [("chapter", 14), ("faq", 9)]
    )
    assert natural_indices == [0, 1, 3, 4]
    assert synthetic_indices == [0, 1]
    assert Counter(natural[idx][0] for idx in natural_indices) == {"g1": 2, "g2": 2}

    with pytest.raises(ValueError, match="no exact"):
        choose_mixture([("g1", 13), ("g2", 8)], [("chapter", 5)])


def test_collection_revision_drops_references_to_removed_or_changed_sections() -> None:
    old_sections = {
        "section:1": {"text": "A review later removed this section."},
        "section:2": {"text": "A passage about taking a tennis ball in the air."},
        "section:3": {"text": "An original account of the drill."},
    }
    source = {
        "sport": "tennis",
        "language": "en",
        "evidence": {},
        "sections": old_sections,
        "held_rule_locators": [],
    }
    old = {"train_sources": {"guide": source}}
    new_sections = {
        "section:2": old_sections["section:2"],
        "section:3": {"text": "A revised account of the drill."},
        "section:4": {"text": "This addition needs independent review."},
    }
    current = {"train_sources": {"guide": source | {"sections": new_sections}}}
    items = tuple(
        KnowledgeItem(
            id=f"item-{number}",
            sport="tennis",
            language="en",
            rule_version=None,
            topic_path=("technique", "volleys", f"drill-{number}"),
            definition=f"The draft description for drill {number}.",
            citations=(Citation(source_id="guide", locator=f"section:{number}"),),
        )
        for number in (1, 2, 3)
    )
    lesson = Lesson(
        id="l",
        kind="chapter",
        language="en",
        anchor_id="item-2",
        sentences=tuple(
            Sentence(
                text=item.definition, citations=item.citations, knowledge_ids=(item.id,)
            )
            for item in items
        ),
    )
    review = Review(
        items=tuple(
            ItemCheck(key=f"{item.id}.en", status="pass", reason="supported")
            for item in items
        ),
        sections=tuple(
            SectionCheck(
                source_id="guide",
                locator=item.citations[0].locator,
                status="pass",
                reason="standalone passage",
                topic_path=item.topic_path,
            )
            for item in items
        ),
        sentences=tuple(
            SentenceCheck(
                lesson_id=lesson.id, number=i, status="pass", reason="supported"
            )
            for i in (1, 2, 3)
        ),
    )
    result, receipt = reconcile_review(
        "technique",
        old,
        current,
        Draft(items=items, lessons=(lesson,)),
        review,
        {"guide"},
        evidence={},
    )
    assert set(result.items) == {"item-2.en"}
    assert result.natural[0].natural_locator == "section:2"
    assert result.synthetic[0].reviewed_citations == ((2, items[1].citations),)
    assert receipt["retained_admissions"] == {"items": 1, "natural": 1, "sentences": 1}
    assert {
        entry["locator"]: entry["reason"]
        for entry in receipt["removed_or_changed_sections"]
    } == {
        "section:1": "section_removed_by_collection_review",
        "section:3": "section_or_source_record_changed",
        "section:4": "section_added_without_independent_review",
    }


@pytest.mark.parametrize(
    ("qualification", "labels", "expected_reason"),
    [
        ("target_rules", ("service_let",), "insufficient_general_rule_evidence"),
        ("competition_limited", ("service_let",), None),
        ("partial", ("service_let",), "no_qualified_rule_source"),
        (None, ("unknown",), "label_beyond_collection_source_scope"),
    ],
)
def test_revised_collection_scope_gates_apply_even_to_passed_review(
    qualification: str | None,
    labels: tuple[str, ...],
    expected_reason: str | None,
) -> None:
    packet = {
        "unqualified_rule_cells": {"tennis": ["service_let"]},
        "train_sources": {
            "guide": {
                "sport": "tennis",
                "language": "en",
                "evidence": {
                    "service_let": {
                        "locators": ["section:2"],
                        "rule_qualification": qualification,
                    }
                },
                "scope_limit": {"excluded_label_links": ["unknown"]}
                if qualification is None
                else None,
                "sections": {"section:2": {"text": "This is the source text."}},
                "held_rule_locators": [],
            },
        },
    }
    item = KnowledgeItem(
        id="item",
        sport="tennis",
        language="en",
        rule_version=(
            RuleVersion(organization="LSU UREC", edition="2025")
            if qualification is not None
            else None
        ),
        scope="LSU UREC intramural competition in 2025",
        topic_path=(
            "rules" if qualification is not None else "boundaries",
            "service",
            "scope",
        ),
        definition="A held observation requires adequate evidence.",
        label_links=labels,
        citations=(_CITE,),
    )
    review = Review(
        items=(ItemCheck(key="item.en", status="pass", reason="supported"),),
        sections=(),
        sentences=(),
    )
    result = apply_review(
        "rules", packet, Draft(items=(item,), lessons=()), review, evidence={}
    )
    assert bool(result.items) == (expected_reason is None)
    assert [e["reason"] for e in result.exclusions if e["layer"] == "knowledge"] == (
        [] if expected_reason is None else [expected_reason]
    )


def test_wrong_pass_cannot_admit_partial_rule_or_jalali_unknown() -> None:
    partial = Citation(source_id="partial", locator="section:2")
    jalali = Citation(source_id="jalali", locator="section:2")
    texts = (
        "All net-touching tennis serves are replayed.",
        "In tennis you cannot tell contact if the forehand direction is hidden.",
    )
    source = {
        "sport": "tennis",
        "language": "en",
        "held_rule_locators": [],
        "evidence": {},
    }
    packet = {
        "unqualified_rule_cells": {"tennis": ["service_let"]},
        "train_sources": {
            "guide": source
            | {"sections": {"section:2": {"text": "Reference on contact timing."}}},
            "partial": source
            | {
                "sections": {"section:2": {"text": texts[0]}},
                "evidence": {
                    "service_let": {
                        "locators": ["section:2"],
                        "rule_qualification": "partial",
                    }
                },
            },
            "jalali": source
            | {
                "sections": {"section:2": {"text": texts[1]}},
                "scope_limit": {"excluded_label_links": ["unknown"]},
            },
        },
    }
    item = KnowledgeItem(
        id="boundary",
        sport="tennis",
        language="en",
        rule_version=None,
        topic_path=("boundaries", "contact", "visibility"),
        label_links=("unknown",),
        definition="The visual evidence may be incomplete.",
        citations=(_CITE,),
    )
    lesson = Lesson(
        id="chapter-1",
        kind="chapter",
        language="en",
        anchor_id=item.id,
        sentences=tuple(
            Sentence(text=text, citations=(citation, _CITE), knowledge_ids=(item.id,))
            for text, citation in zip(texts, (partial, jalali), strict=True)
        ),
    )
    review = Review(
        items=(
            ItemCheck(key="boundary.en", status="pass", reason="supported by guide"),
        ),
        sections=tuple(
            SectionCheck(
                source_id=c.source_id,
                locator=c.locator,
                status="pass",
                reason="mistaken pass",
                topic_path=item.topic_path,
            )
            for c in (partial, jalali)
        ),
        sentences=tuple(
            SentenceCheck(
                lesson_id=lesson.id,
                number=number,
                status="pass",
                reason="mistaken pass",
            )
            for number in (1, 2)
        ),
    )
    result = apply_review(
        "rules", packet, Draft(items=(item,), lessons=(lesson,)), review, evidence={}
    )
    assert not result.natural
    assert not result.synthetic
    for layer in ("natural", "synthetic"):
        assert {
            record["reason"]
            for record in result.exclusions
            if record["layer"] == layer and record["reason"] != "unreviewed"
        } == {
            "claim_lacks_qualified_rule_evidence",
            "label_beyond_collection_source_scope",
        }


def test_rule_claim_requires_the_cited_edition() -> None:
    statement = "The service let is replayed."
    item = KnowledgeItem(
        id="let",
        sport="tennis",
        language="en",
        rule_version=RuleVersion(organization="Example Federation", edition="2025"),
        scope="Example Federation standard competition",
        topic_path=("rules", "serve", "let"),
        label_links=("service_let",),
        definition=statement,
        citations=(_CITE,),
    )
    guide = {
        "sport": "tennis",
        "publisher": "Example Federation",
        "edition": "2026",
        "evidence": {
            "service_let": {
                "locators": [_CITE.locator],
                "rule_qualification": "target_rules",
            },
        },
    }
    for edition, expected in (
        ("2026", "rule_version_or_scope_mismatch"),
        ("2025", None),
    ):
        assert (
            claim_scope_failure(
                statement,
                (_CITE,),
                (item,),
                rule_topic=True,
                sport="tennis",
                sources={_CITE.source_id: guide | {"edition": edition}},
                unqualified_cells={},
            )
            == expected
        )
