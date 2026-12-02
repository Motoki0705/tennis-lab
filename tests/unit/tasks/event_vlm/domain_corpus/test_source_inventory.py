"""Check source-first denominator completeness and scoped corpus admission."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import Any

import pytest

from src.tasks.event_vlm.domain_corpus.curation_coverage import (
    eligible_cell_locators,
    source_floor_report,
)
from src.tasks.event_vlm.domain_corpus.curation_records import (
    ClaimScope,
    Draft,
    ItemCheck,
    Lesson,
    Review,
    SectionCheck,
    Sentence,
    SentenceCheck,
)
from src.tasks.event_vlm.domain_corpus.curation_release import (
    ApprovedMaterial,
    ReviewedSentence,
    apply_review,
    select_initial_lessons,
)
from src.tasks.event_vlm.domain_corpus.curation_scope import inventory_scope_failure
from src.tasks.event_vlm.domain_corpus.retention import retention_counts
from src.tasks.event_vlm.domain_corpus.schemas import (
    Citation,
    KnowledgeItem,
    SourceRecord,
)
from src.tasks.event_vlm.domain_corpus.source_inventory import (
    INVENTORY_SCHEMA,
    FactField,
    SectionInventory,
    SourceFact,
    SourceInventory,
    excerpt_options,
    inventory_entries,
)

_CITE = Citation(source_id="guide", locator="section:2")


def _reviewed_lesson(
    family: str, count: int, *, contrast: int | None = None
) -> ApprovedMaterial:
    lesson = Lesson(
        id=f"lesson-{family}",
        kind="chapter",
        language="en",
        anchor_id=family,
        sentences=tuple(
            Sentence(text=f"{family} example {number}.")
            for number in range(1, count + 1)
        ),
    )
    item = KnowledgeItem(
        id=family,
        sport="tennis",
        language="en",
        rule_version=None,
        topic_path=("technique", "contact", "observation"),
        definition="Contact observations.",
        citations=(_CITE,),
    )
    return ApprovedMaterial(
        lesson.id,
        "Original draft render.",
        item,
        ("guide",),
        item.topic_path,
        (family,),
        (),
        lesson_format="chapter",
        draft_lesson=lesson,
        reviewed_sentences=tuple(
            ReviewedSentence(
                number,
                sha256(sentence.text.encode()).hexdigest(),
                (_CITE,),
                (family,),
                (),
                changed_fact="fact-difference" if number == contrast else None,
                parent_source_ids=("guide",),
            )
            for number, sentence in enumerate(lesson.sentences, 1)
        ),
    )


def test_initial_synthetic_prefers_a_contrast_and_caps_each_parent_family() -> None:
    exclusions: list[dict[str, Any]] = []
    (chosen,) = select_initial_lessons(
        (_reviewed_lesson("volley", 5, contrast=5),), exclusions
    )
    assert [example.number for example in chosen.reviewed_sentences] == [1, 2, 5]
    assert chosen.text == "volley example 1.\n\nvolley example 2.\n\nvolley example 5."
    assert {(e["sentence"], e["reason"]) for e in exclusions} == {
        (3, "synthetic_parent_example_limit"),
        (4, "synthetic_parent_example_limit"),
    }


def test_initial_synthetic_stops_at_thirty_verified_parent_families() -> None:
    exclusions: list[dict[str, Any]] = []
    candidates = [_reviewed_lesson(f"family-{key:02d}", 1) for key in range(31)]
    chosen = select_initial_lessons(candidates, exclusions)
    assert [entry.id for entry in chosen] == [entry.id for entry in candidates[:30]]
    assert exclusions == [
        {
            "layer": "synthetic",
            "lesson_id": "lesson-family-30",
            "sentence": 1,
            "reason": "synthetic_parent_family_limit",
        }
    ]


def _section(
    text: str, *, facts: Mapping[str, Any] | None = None, roles: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "text": text,
        "inventory": {"facts": dict(facts or {}), "blocked": (), "study_roles": roles},
    }


def _guide(sections: dict[str, Any]) -> dict[str, Any]:
    return {
        "sport": "tennis",
        "language": "en",
        "source_kind": "coaching_manual",
        "evidence": {},
        "held_rule_locators": [],
        "sections": sections,
    }


def _packet(guide: dict[str, Any]) -> dict[str, Any]:
    return {"retention_ledger_sha256": "f" * 64, "train_sources": {"guide": guide}}


def test_excerpt_options_keep_longest_ranges_with_their_required_facts() -> None:
    part = _section(
        "Introduction\nFirst passage\nUnsupported ruling\n"
        "Right-handed demonstrator\nForehand contact before landing\nAfter contact\n"
        "Claim with a missing prerequisite",
        facts={
            "fact-hand": {"trigger": [5, 5], "explicit": [4, 4]},
            "fact-missing": {"trigger": [7, 7], "explicit": None},
        },
    )
    part["inventory"]["blocked"] = [{"lines": [3, 3]}]
    assert excerpt_options(_packet(_guide({_CITE.locator: part}))) == {
        "guide": {
            _CITE.locator: [
                {"lines": [1, 2], "required_facts": []},
                {"lines": [4, 6], "required_facts": ["fact-hand"]},
            ]
        },
    }


def test_inventory_requires_every_section_and_known_fact_before_drafting() -> None:
    statement = "Contact with a serve precedes landing."
    known = {
        "known-001": {
            "source_id": "guide",
            "locator": "section:2",
            "field": "conditions",
            "statement": statement,
        }
    }
    source = _guide(
        {"section:2": {"text": statement}, "section:3": {"text": "Unclear figure."}}
    )
    packet = _packet(source) | {"known_source_facts": known}
    item = SectionInventory(
        source_id="guide",
        locator="section:2",
        facts=(
            SourceFact(
                field="conditions",
                statement=statement,
                trigger=(1, 1),
                explicit=(1, 1),
                known=("known-001",),
            ),
        ),
    )
    held = SectionInventory(
        source_id="guide",
        locator="section:3",
        unchecked=("Figure obscures the contact side.",),
        facts=(
            SourceFact(
                field="exceptions",
                statement="Obscured contacts cannot be classified.",
                trigger=(1, 1),
                explicit=None,
            ),
        ),
    )
    with pytest.raises(ValueError, match="inventory section mismatch"):
        inventory_entries(packet, SourceInventory(sections=(item,)))
    unlinked = item.model_copy(
        update={"facts": (item.facts[0].model_copy(update={"known": ()}),)}
    )
    with pytest.raises(ValueError, match="omitted 1 known facts"):
        inventory_entries(packet, SourceInventory(sections=(unlinked, held)))
    fixed, facts = inventory_entries(packet, SourceInventory(sections=(item, held)))
    assert fixed["guide"]["section:3"]["unchecked"] == [
        "Figure obscures the contact side."
    ]
    ledger = {
        "schema_version": INVENTORY_SCHEMA,
        "coverage": "all train locators",
        "unverified_source_locator_count": 1,
        "facts": facts,
    }
    # Removing every candidate leaves both source facts in the denominator.
    metrics = retention_counts(ledger, (), {})
    assert (
        metrics["conditions"]["numerator"],
        metrics["conditions"]["denominator"],
    ) == (0, 1)
    assert (
        metrics["exceptions"]["numerator"],
        metrics["exceptions"]["denominator"],
    ) == (0, 1)


@pytest.mark.parametrize(
    ("qualifier", "field", "scope"),
    [
        (
            "The player released the ball to start the point and it has not landed.",
            "conditions",
            "serve or opponent's ball",
        ),
        (
            "The demonstrator is right-handed.",
            "conditions",
            "forehand or backhand volley",
        ),
        (
            "For a left-hander the same shoulder cue is reversed.",
            "exceptions",
            "forehand or backhand volley",
        ),
        (
            "The front player of this doubles formation stands at the net.",
            "conditions",
            "position and tactical role",
        ),
    ],
)
def test_excerpts_cannot_drop_conditions_established_before_a_claim(
    qualifier: str, field: FactField, scope: str
) -> None:
    text = f"{qualifier}\nObserve the contact to distinguish {scope}."
    facts = {"fact-guard": {"field": field, "trigger": (2, 2), "explicit": (1, 1)}}
    packet = _packet(_guide({_CITE.locator: _section(text, facts=facts)}))
    check = SectionCheck(
        source_id="guide",
        locator=_CITE.locator,
        status="pass",
        reason="the review passed the local span",
        topic_path=("technique", "motion", "observation"),
        scope_kind="domain",
        positive_labels=(),
        lines=(2, 2),
        retained=("fact-guard",),
    )
    draft = Draft(items=(), lessons=())
    outcome = apply_review(
        "test",
        packet,
        draft,
        Review(items=(), sections=(check,), sentences=()),
        evidence={},
    )
    assert not outcome.natural
    assert (
        outcome.exclusions[0]["reason"] == "excerpt_omits_source_condition_or_exception"
    )
    wide = check.model_copy(update={"lines": (1, 2)})
    outcome = apply_review(
        "test",
        packet,
        draft,
        Review(items=(), sections=(wide,), sentences=()),
        evidence={},
    )
    assert [(row.text, row.retained) for row in outcome.natural] == [
        (text, ("fact-guard",))
    ]


@pytest.mark.parametrize(
    ("positive", "opposite", "text"),
    [
        (
            "volley_forehand",
            "volley_backhand",
            "A right-handed player volleys on the racket-hand side before a bounce.",
        ),
        (
            "volley_backhand",
            "volley_forehand",
            "The volley is on the backhand side while the ball is airborne.",
        ),
        (
            "groundstroke_backhand",
            "groundstroke_forehand",
            "Two hands guide the Korean-style backhand after the bounce.",
        ),
        (
            "groundstroke_backhand",
            "groundstroke_forehand",
            "The free hand assists preparation of the one-handed backhand after the bounce.",
        ),
    ],
)
def test_sentence_positives_are_checked_instead_of_inheriting_both_item_labels(
    positive: str, opposite: str, text: str
) -> None:
    packet = _packet(_guide({_CITE.locator: _section(text, facts={"fact-timing": {}})}))
    item = KnowledgeItem(
        id="contact-sides",
        sport="tennis",
        language="en",
        rule_version=None,
        topic_path=("technique", "contact", "side"),
        definition="The contact side depends on the player and stroke.",
        label_links=(positive, opposite),
        citations=(_CITE,),
    )
    sentence = Sentence(
        text=text,
        citations=(_CITE,),
        knowledge_ids=(item.id,),
        positive_labels=(positive, opposite),
    )
    lesson = Lesson(
        id="contact",
        kind="chapter",
        language="en",
        anchor_id=item.id,
        sentences=(sentence,),
    )
    review = Review(
        items=(
            ItemCheck(
                key=f"{item.id}.en",
                status="pass",
                reason="source supports both sides",
                scope_kind="domain",
            ),
        ),
        sections=(),
        sentences=(
            SentenceCheck(
                lesson_id=lesson.id,
                number=1,
                status="pass",
                reason="source distinguishes the contact side",
                scope_kind="domain",
                positive_labels=(positive,),
                required_facts=("fact-timing",),
                retained=("fact-timing",),
            ),
        ),
    )
    result = apply_review(
        "test", packet, Draft(items=(item,), lessons=(lesson,)), review, evidence={}
    )
    assert not result.synthetic
    assert (
        result.exclusions[-1]["reason"]
        == "sentence_positive_or_contrast_label_not_supported"
    )
    fixed = lesson.model_copy(
        update={
            "sentences": (sentence.model_copy(update={"positive_labels": (positive,)}),)
        }
    )
    result = apply_review(
        "test", packet, Draft(items=(item,), lessons=(fixed,)), review, evidence={}
    )
    assert result.synthetic[0].positive_labels == (positive,)
    assert result.synthetic[0].reviewed_sentences[0].retained == ("fact-timing",)
    missing_timing = review.model_copy(
        update={"sentences": (review.sentences[0].model_copy(update={"retained": ()}),)}
    )
    result = apply_review(
        "test",
        packet,
        Draft(items=(item,), lessons=(fixed,)),
        missing_timing,
        evidence={},
    )
    assert not result.synthetic
    assert result.exclusions[-1]["reason"] == "required_condition_or_exception_missing"


def test_study_claim_requires_methods_and_results_and_respects_positive_scope() -> None:
    methods, results = _CITE, Citation(source_id="guide", locator="section:3")
    source = _guide(
        {
            methods.locator: _section("Questionnaire design.", roles=("methods",)),
            results.locator: _section(
                "The expert questionnaire content validity results.", roles=("results",)
            ),
        }
    ) | {"source_kind": "research"}

    def reason(
        text: str, citations: tuple[Citation, ...], scope: ClaimScope, policy: str
    ) -> str | None:
        failure: str | None = inventory_scope_failure(
            text,
            citations,
            scope,
            {"guide": source | {"study_boundary": {"result_policy": policy}}},
            topic="biomechanics",
            sport="tennis",
            labels=set(),
            has_rule_version=False,
        )
        return failure

    valid = "The study estimated content validity with an expert questionnaire."
    assert (
        reason(valid, (methods, results), "study_result", "content_validity_only")
        is None
    )
    assert (
        reason(valid, (methods,), "study_result", "content_validity_only")
        == "study_claim_lacks_method_or_result_evidence"
    )
    assert (
        reason(
            valid + " The device can be used in official matches.",
            (methods, results),
            "study_result",
            "content_validity_only",
        )
        == "study_claim_exceeds_content_validity"
    )
    assert (
        reason(
            "Jump shots showed higher accuracy.",
            (methods, results),
            "study_result",
            "methods_only",
        )
        == "study_result_direction_unresolved"
    )
    assert (
        reason(
            "Players performed both jump and normal shots.",
            (methods,),
            "study_methods",
            "methods_only",
        )
        is None
    )


def test_attributed_intro_keeps_original_context_without_admitting_a_rule() -> None:
    body = (
        "The wheelchair tennis introduction describes two bounces allowed for a return."
    )
    source = _guide({_CITE.locator: _section(body)}) | {
        "source_kind": "official_explainer",
        "title": "Wheelchair tennis introduction",
        "publisher": "City Sports Office",
        "edition": None,
        "attributed_scope": {
            "locators": [_CITE.locator],
            "required_terms": [["City Sports Office"], ["wheelchair tennis"]],
            "topics": ["equipment"],
        },
    }
    item = KnowledgeItem(
        id="intro",
        sport="tennis",
        language="en",
        rule_version=None,
        topic_path=("equipment", "wheelchair tennis", "introduction"),
        definition=body,
        scope="City Sports Office wheelchair tennis introduction.",
        citations=(_CITE,),
    )
    unchecked_rule = item.model_copy(
        update={"id": "ruling", "topic_path": ("rules", "bounce", "ruling")}
    )
    review = Review(
        items=tuple(
            ItemCheck(
                key=f"{candidate.id}.en",
                status="pass",
                reason="source mentions two bounces",
                scope_kind="attributed",
            )
            for candidate in (item, unchecked_rule)
        ),
        sections=(
            SectionCheck(
                source_id="guide",
                locator=_CITE.locator,
                status="pass",
                reason="scoped introduction",
                topic_path=item.topic_path,
                knowledge_ids=(item.id,),
                scope_kind="attributed",
                positive_labels=(),
            ),
        ),
        sentences=(),
    )
    result = apply_review(
        "test",
        _packet(source),
        Draft(items=(item, unchecked_rule), lessons=()),
        review,
        evidence={},
    )
    assert set(result.items) == {"intro.en"}
    assert result.exclusions[0]["reason"] == "ineligible_attributed_description"
    assert (
        result.natural[0].text
        == f"City Sports Office · Wheelchair tennis introduction\n\n{body}"
    )


def test_coverage_regression_uses_eligible_exact_locators_and_unchanged_floors() -> (
    None
):
    sources = {
        key: SourceRecord(
            id=key,
            url=f"https://example.org/{key}",
            title=key,
            sport="tennis",
            language="en",
            status="candidate",
        )
        for key in ("canada", "manual", "wheelchair")
    }
    collection = [
        {
            "sport": "tennis",
            "cell": "bounce",
            "source_groups": ["canada", "manual"],
            "official_scope_required": True,
            "official_scope_source_ids": ["canada"],
            "minimum_independent_sources": 2,
            "status": "met",
        },
        {
            "sport": "tennis",
            "cell": "equipment_court",
            "source_groups": ["canada", "wheelchair"],
            "official_scope_required": False,
            "official_scope_source_ids": [],
            "minimum_independent_sources": 2,
            "status": "met",
        },
    ]
    selection = {
        "canada": {
            "group_id": "canada",
            "evidence": {
                "bounce": {
                    "locators": ["section:20", "section:22"],
                    "official_scope": "ordinary play",
                    "rule_qualification": "target_rules",
                },
                "equipment_court": {"locators": ["section:22"]},
            },
        },
        "manual": {
            "group_id": "manual",
            "evidence": {
                "bounce": {
                    "locators": ["#page=7"],
                    "official_scope": "ordinary play",
                    "rule_qualification": "supporting",
                },
            },
        },
        "wheelchair": {
            "group_id": "wheelchair",
            "evidence": {
                "bounce": {"locators": ["section:0"], "rule_qualification": "partial"},
                "equipment_court": {"locators": ["section:0"]},
            },
        },
    }
    eligible = eligible_cell_locators(collection, selection, sources)
    manual = Citation(source_id="manual", locator="#page=7")
    wheelchair = Citation(source_id="wheelchair", locator="section:0")
    old = source_floor_report(collection, selection, eligible, (manual, wheelchair))
    assert old["collection_to_training_regressions"] == 2
    assert old["cells"][0]["training_linked_groups"] == ["manual"]
    assert old["cells"][0]["unrepresented_eligible_locators"] == [
        {"source_id": "canada", "locator": "section:20"},
        {"source_id": "canada", "locator": "section:22"},
    ]
    now = source_floor_report(
        collection,
        selection,
        eligible,
        (manual, wheelchair, Citation(source_id="canada", locator="section:22")),
    )
    assert now["training_linked_source_floor_met"] == 2
    assert now["collection_to_training_regressions"] == 0
