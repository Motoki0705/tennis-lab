"""Check source evidence for an individually audited training claim."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import Field

from .schemas import Citation, CorpusRecord, Identifier, NonEmpty

StudyContext = Literal["match", "practice", "method_only"]
PointContext = Literal[
    "point", "opening_serve", "point_end", "first_after_let", "practice", "unknown"
]
Contact = Literal["after_bounce", "before_bounce", "ground", "net", "unknown"]


class StudyScope(CorpusRecord):
    context: StudyContext
    words: Annotated[tuple[NonEmpty, ...], Field(min_length=2)]


class V4Observation(CorpusRecord):
    point_context: PointContext
    contact: Contact
    citation: Citation
    words: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]
    source_words: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]


class AmbiguityEvidence(CorpusRecord):
    pair: Identifier
    question: Identifier
    remaining: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]
    cues: Annotated[tuple[NonEmpty, ...], Field(min_length=1)]


class ClaimProof(CorpusRecord):
    grounding: Literal["text_only", "graphic_dependent"]
    graphics: tuple[Citation, ...] = ()
    study_scopes: dict[Identifier, StudyScope] = Field(default_factory=dict)
    v4: dict[Identifier, V4Observation] = Field(default_factory=dict)
    ambiguity: AmbiguityEvidence | None = None


_ABSTENTION = re.compile(
    r"\b(?:cannot|can't|unable to)\s+(?:tell|distinguish|determine|identify|classify)\b"
    r"|\b(?:indeterminate|unidentifiable|withhold classification)\b"
    r"|判(?:別|定)不能|(?:判別|特定|識別)(?:できない|できなければ)|判(?:定|断)を保留",
    re.IGNORECASE,
)
_GRAPHIC_REFERENCE = re.compile(
    r"\b(?:figure|fig\.?|table)\s*\d|\b(?:the |this )(?:figure|diagram|illustration)\b"
    r"|挿絵|図[０-９0-9]|表[０-９0-9]|図が示",
    re.IGNORECASE,
)
_HIDDEN_CONTACT = re.compile(
    r"\b(?:hidden|occluded|not visible|cannot see|can't see)\b|遮蔽|映らな|見えな",
    re.IGNORECASE,
)
_POINT_SHOT = {"point", "point_end"}
_EVENT_KINDS = {"shot", "net", "bounce"}
_V4: dict[str, tuple[set[str], str | None]] = {
    "serve_overhead": ({"opening_serve"}, "before_bounce"),
    "serve_underhand": ({"opening_serve"}, "before_bounce"),
    "groundstroke_forehand": (_POINT_SHOT, "after_bounce"),
    "groundstroke_backhand": (_POINT_SHOT, "after_bounce"),
    "volley_forehand": (_POINT_SHOT, "before_bounce"),
    "volley_backhand": (_POINT_SHOT, "before_bounce"),
    "volley_center": (_POINT_SHOT, "before_bounce"),
    "smash": (_POINT_SHOT, None),
    "service_let": ({"opening_serve"}, "net"),
    "net_in": ({"point"}, "net"),
    "net_fault": ({"point_end"}, "net"),
    "bounce": ({"point", "first_after_let"}, "ground"),
    "unknown": ({"point"}, None),
}


def _words(text: str) -> str:
    return " ".join(text.casefold().split())


def _graphics_failure(
    proof: ClaimProof, citations: set[Citation], sources: Mapping[str, Any]
) -> bool:
    if proof.grounding == "text_only":
        return bool(proof.graphics)
    if not proof.graphics:
        return True
    for graphic in proof.graphics:
        source = sources.get(graphic.source_id, {})
        rights = source.get("approved_graphics", {}).get(graphic.locator)
        if (
            not rights
            or not source.get("raw_sha256")
            or rights["raw_sha256"] != source.get("raw_sha256")
            or not rights["permission_evidence"]
            or Citation(source_id=graphic.source_id, locator=rights["selected_locator"])
            not in citations
        ):
            return True
    return False


def claim_proof_failure(
    text: str,
    proof: ClaimProof | None,
    citations: tuple[Citation, ...],
    positive_labels: set[str],
    sources: Mapping[str, Any],
) -> str | None:
    if proof is None:
        return "missing_claim_audit"
    cited = set(citations)
    if _graphics_failure(proof, cited, sources) or (
        proof.grounding == "text_only" and _GRAPHIC_REFERENCE.search(text)
    ):
        return "graphic_selection_or_rights_unverified"
    body = _words(text)
    studies = {
        cite.source_id
        for cite in citations
        if sources[cite.source_id]["source_kind"] == "research"
    }
    if set(proof.study_scopes) != studies:
        return "missing_study_measurement_scope"
    for source_id, scope in proof.study_scopes.items():
        if not all(_words(word) in body for word in scope.words):
            return "study_measurement_scope_absent_from_body"
        for restriction in sources[source_id].get("study_constraints", ()):
            if any(
                _words(term) in body for term in restriction.get("when_terms", ())
            ) and not all(
                any(_words(term) in body for term in alternatives)
                for alternatives in restriction.get("required_terms", ())
            ):
                return "study_measurement_population_extended"
            if restriction.get("context", scope.context) != scope.context:
                return "study_point_context_mismatch"
    if set(proof.v4) != positive_labels or not positive_labels <= _V4.keys():
        return "missing_v4_positive_observation"
    for label, observation in proof.v4.items():
        point_contexts, contact = _V4[label]
        study = proof.study_scopes.get(observation.citation.source_id)
        cited_section = (
            sources.get(observation.citation.source_id, {})
            .get("sections", {})
            .get(observation.citation.locator, {})
        )
        cited_text = _words(cited_section.get("text", ""))
        if (
            observation.citation not in cited
            or not all(_words(word) in body for word in observation.words)
            or not all(_words(word) in cited_text for word in observation.source_words)
            or observation.point_context not in point_contexts
            or (contact is not None and observation.contact != contact)
            or (study is not None and study.context != "match")
        ):
            return "v4_positive_outside_point_or_contact_conditions"
    ambiguity = proof.ambiguity
    if ambiguity is None:
        if "unknown" in positive_labels or _ABSTENTION.search(text):
            return "missing_remaining_observable_cues"
        return None
    remaining = {_words(value) for value in ambiguity.remaining}
    if (
        len(remaining) != len(ambiguity.remaining)
        or not all(_words(cue) in body for cue in ambiguity.cues)
        or all(_HIDDEN_CONTACT.search(cue) for cue in ambiguity.cues)
    ):
        return "invalid_remaining_observable_cues"
    if "unknown" in positive_labels and (
        len(remaining) < 2 or not remaining <= _EVENT_KINDS
    ):
        return "v4_unknown_requires_unresolved_event_kind"
    return None
