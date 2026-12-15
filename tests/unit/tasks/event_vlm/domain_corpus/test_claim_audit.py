"""Regression cases for point context, research scope, graphics and abstention."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from src.tasks.event_vlm.domain_corpus.claim_audit import (
    AmbiguityEvidence,
    ClaimProof,
    StudyScope,
    V4Observation,
    claim_proof_failure,
)
from src.tasks.event_vlm.domain_corpus.curation_records import (
    Draft,
    Review,
    SectionCheck,
)
from src.tasks.event_vlm.domain_corpus.curation_release import (
    ApprovedMaterial,
    ReviewedBatch,
    ReviewedSentence,
    _paired_examples,
    apply_review,
)
from src.tasks.event_vlm.domain_corpus.curation_revision import extend_source_inventory
from src.tasks.event_vlm.domain_corpus.schemas import Citation

_CITE = Citation(source_id="study", locator="section:4")


def test_coach_fed_trial_cannot_create_an_in_point_v4_positive() -> None:
    text = "Players hit a forehand after a bounce in coach-fed tests."
    shot = V4Observation(
        point_context="point",
        contact="after_bounce",
        citation=_CITE,
        words=("forehand", "after a bounce"),
        source_words=("after a bounce", "coach-fed tests"),
    )
    proof = ClaimProof(
        grounding="text_only",
        study_scopes={
            "study": StudyScope(
                context="practice", words=("coach-fed tests", "after a bounce")
            )
        },
        v4={"groundstroke_forehand": shot},
    )
    sources = {
        "study": {
            "source_kind": "research",
            "study_constraints": [{"context": "practice"}],
            "sections": {_CITE.locator: {"text": text}},
        }
    }
    assert claim_proof_failure(
        text, proof, (_CITE,), {"groundstroke_forehand"}, sources
    ) == ("v4_positive_outside_point_or_contact_conditions")
    assert (
        claim_proof_failure(
            text, proof.model_copy(update={"v4": {}}), (_CITE,), set(), sources
        )
        is None
    )


def test_direction_measurement_retains_its_groundstroke_denominator() -> None:
    proof = ClaimProof(
        grounding="text_only",
        study_scopes={
            "study": StudyScope(context="match", words=("singles matches", "direction"))
        },
    )
    sources = {
        "study": {
            "source_kind": "research",
            "study_constraints": [
                {
                    "when_terms": ["direction", "方向"],
                    "required_terms": [["groundstroke", "グラウンドストローク"]],
                },
            ],
        }
    }
    assert (
        claim_proof_failure(
            "In singles matches, the direction of flat and topspin shots was counted.",
            proof,
            (_CITE,),
            set(),
            sources,
        )
        == "study_measurement_population_extended"
    )
    assert (
        claim_proof_failure(
            "In singles matches, the direction of flat and topspin groundstrokes was counted.",
            proof,
            (_CITE,),
            set(),
            sources,
        )
        is None
    )


def test_graphic_dependency_requires_selected_locator_hash_and_rights() -> None:
    graphic = Citation(source_id="study", locator="section:4#figure-1")
    proof = ClaimProof(grounding="graphic_dependent", graphics=(graphic,))
    source: dict[str, Any] = {"source_kind": "coaching_manual", "raw_sha256": "b" * 64}
    body = "Figure 1 establishes the upper contact angle."
    assert claim_proof_failure(body, proof, (_CITE,), set(), {"study": source}) == (
        "graphic_selection_or_rights_unverified"
    )
    assert (
        claim_proof_failure(
            body, ClaimProof(grounding="text_only"), (_CITE,), set(), {"study": source}
        )
        == "graphic_selection_or_rights_unverified"
    )
    source["approved_graphics"] = {
        graphic.locator: {
            "raw_sha256": source["raw_sha256"],
            "permission_evidence": "identified licensed item",
            "selected_locator": _CITE.locator,
        }
    }
    assert claim_proof_failure(body, proof, (_CITE,), set(), {"study": source}) is None


def test_abstention_needs_visible_cues_and_both_outcomes_of_a_pair() -> None:
    proof = ClaimProof(
        grounding="text_only",
        ambiguity=AmbiguityEvidence(
            pair="net-contact",
            question="equipment",
            remaining=("post", "stick"),
            cues=("contact is hidden",),
        ),
    )
    source = {"study": {"source_kind": "official_explainer"}}
    assert (
        claim_proof_failure(
            "When contact is hidden, we cannot identify the object.",
            proof,
            (_CITE,),
            set(),
            source,
        )
        == "invalid_remaining_observable_cues"
    )
    unresolved = proof.model_copy(
        update={
            "ambiguity": AmbiguityEvidence(
                pair="net-contact",
                question="equipment",
                remaining=("post", "stick"),
                cues=("trajectory crosses both possible positions",),
            )
        }
    )
    resolved = proof.model_copy(
        update={
            "ambiguity": AmbiguityEvidence(
                pair="net-contact",
                question="equipment",
                remaining=("post",),
                cues=("trajectory clears the visible stick",),
            )
        }
    )
    example = ReviewedSentence(1, "x", (_CITE,), ("item",), (), proof=unresolved)
    row = ApprovedMaterial(
        "case",
        "",
        None,
        ("study",),
        ("boundaries", "net", "equipment"),
        ("item",),
        (),
        reviewed_sentences=(example,),
    )
    exclusions: list[dict[str, Any]] = []
    assert _paired_examples(row, exclusions) == []
    assert exclusions[0]["reason"] == "missing_supported_observation_contrast"
    partner = replace(example, number=2, proof=resolved)
    assert _paired_examples(
        replace(row, reviewed_sentences=(example, partner)), []
    ) == [(example, partner)]


def test_missing_inventory_fact_is_reregistered_at_the_right_field_and_locator() -> (
    None
):
    cite = _CITE.model_dump()
    existing = {
        "schema_version": "domain_corpus.retention.v2",
        "sections": {"study": {"section:4": {"facts": ["old"]}}},
        "facts": {"old": {"field": "conditions", "citations": [cite]}},
    }
    fact = {
        "kind": "exceptions",
        "statement": "Contact after the point is excluded.",
        "citation": cite,
    }
    adjudication = {
        "decisions": [
            {
                "vote": {"source_facts": [fact]},
                "ledger_checks": [{"status": "absent", "ids": []}],
            }
        ]
        * 2
    }
    result = extend_source_inventory(existing, adjudication)
    assert len(existing["facts"]) == 1
    assert result["reregistered_review_occurrences"] == {"exceptions": 2}
    assert result["additional_facts"] == 1
    (key,) = set(result["sections"]["study"]["section:4"]["facts"]) - {"old"}
    assert result["facts"][key]["field"] == "exceptions"
    assert result["facts"][key]["citations"] == [cite]
    assert result["facts"][key]["requires_span_check"]


def test_groundstroke_positive_requires_source_point_and_bounce_evidence() -> None:
    text = "During a point, she struck a forehand after the ball bounced."
    tag = V4Observation(
        point_context="point",
        contact="after_bounce",
        citation=_CITE,
        words=("during a point", "after the ball bounced"),
        source_words=("during a point", "after the ball bounced"),
    )
    proof = ClaimProof(grounding="text_only", v4={"groundstroke_forehand": tag})
    source = {
        "source_kind": "coaching_manual",
        "sections": {_CITE.locator: {"text": text}},
    }
    assert (
        claim_proof_failure(
            text, proof, (_CITE,), {"groundstroke_forehand"}, {"study": source}
        )
        is None
    )
    earlier = source | {
        "sections": {_CITE.locator: {"text": "She performed a forehand drill."}}
    }
    assert claim_proof_failure(
        text, proof, (_CITE,), {"groundstroke_forehand"}, {"study": earlier}
    ) == ("v4_positive_outside_point_or_contact_conditions")


def test_natural_pass_needs_audited_body_and_spans_for_supplemented_facts() -> None:
    text = "During competitive returns, the ball bounced before the forehand."
    section = {
        "text": text,
        "inventory": {
            "facts": {
                "fact-context": {
                    "trigger": None,
                    "explicit": None,
                    "requires_span_check": True,
                }
            },
            "blocked": (),
        },
    }
    packet = {
        "retention_ledger_sha256": "a" * 64,
        "revision_sha256": "b" * 64,
        "train_sources": {
            "study": {
                "sport": "tennis",
                "language": "en",
                "source_kind": "coaching_manual",
                "held_rule_locators": (),
                "sections": {_CITE.locator: section},
                "evidence": {},
            }
        },
    }
    check = SectionCheck(
        status="pass",
        reason="source supports the scoped return",
        source_id=_CITE.source_id,
        locator=_CITE.locator,
        scope_kind="domain",
        positive_labels=(),
        topic_path=("technique", "forehand", "timing"),
        retained=("fact-context",),
        lines=(1, 1),
    )
    draft = Draft(items=(), lessons=())

    def run(candidate: SectionCheck) -> ReviewedBatch:
        reviewed: ReviewedBatch = apply_review(
            "timing",
            packet,
            draft,
            Review(items=(), sections=(candidate,), sentences=()),
            evidence={},
        )
        return reviewed

    assert (
        run(check).exclusions[0]["reason"]
        == "supplemented_source_fact_not_accounted_for"
    )
    located = check.model_copy(update={"verified_fact_lines": {"fact-context": (1, 1)}})
    assert run(located).exclusions[0]["reason"] == "missing_claim_audit"
    reviewed = located.model_copy(update={"proof": ClaimProof(grounding="text_only")})
    (accepted,) = run(reviewed).natural
    assert accepted.text == text
    assert accepted.retained == ("fact-context",)
