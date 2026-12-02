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
)
from src.tasks.event_vlm.domain_corpus.schemas import Citation, KnowledgeItem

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
