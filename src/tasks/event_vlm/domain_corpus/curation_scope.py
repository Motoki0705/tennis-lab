"""Check claim scope against the cited section and the fixed collection audit."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from .curation_records import ClaimScope
from .schemas import Citation, KnowledgeItem

_RULE_PHRASES = {
    "service_let": re.compile(
        r"\bservice let\b|\bserve.{0,100}(?:replay|retak)|net[- ]touching.{0,60}serve"
        r"|サ[ー]?ビスレット|(?:サ[ー]?ビス|サーブ).{0,45}(?:レット|打ち直|やり直)",
        re.IGNORECASE | re.DOTALL,
    ),
    "net_in": re.compile(
        r"\bnet[- ]in\b|(?:hits?|touches?) the net.{0,70}(?:remains in play|still in)"
        r"|ネットイン",
        re.IGNORECASE | re.DOTALL,
    ),
    "net_fault": re.compile(r"\bnet[- ]fault\b|ネットフォルト", re.IGNORECASE),
    "bounce": re.compile(
        r"(?:(?:two|second) bounces?).{0,45}(?:allowed|permitted|legal)"
        r"|(?:二|２|2|ツー)バウンド.{0,30}(?:認め|有効|許)",
        re.IGNORECASE | re.DOTALL,
    ),
}
_UNKNOWN = re.compile(
    r"\bunknown\b|判別不能|(?:cannot|can't|unable to).{0,40}(?:tell|confirm|detect).{0,25}contact",
    re.IGNORECASE,
)
_LSU_SCOPE = ("lsu", "2025", "intramural")
_FORMAL_RULE_LABELS = {"service_let", "net_in", "net_fault"}
_CONFLICT_DIRECTION = re.compile(
    r"accurac[yie][^.\n]{0,85}(?:higher|lower|superior|inferior)"
    r"|(?:higher|lower|superior|inferior)[^.\n]{0,85}accuracy"
    r"|正確[性さ][^。\n]{0,30}(?:高|低|優|劣)",
    re.IGNORECASE,
)
_MATCH_EXTENSION = re.compile(
    r"(?:ready for|can be (?:used|applied)|(?:is|was|were) (?:valid|effective|accurate|suitable))"
    r"[^.\n]{0,80}\b(?:matches|match play|competition)\b"
    r"|\b(?:proven|demonstrated|showed)\b[^.\n]{0,85}\b(?:match (?:performance|readiness|effectiveness))",
    re.IGNORECASE,
)


def _has_terms(text: str, groups: Iterable[Iterable[str]]) -> bool:
    folded = text.casefold()
    return all(any(term.casefold() in folded for term in group) for group in groups)


def attributed_heading(source: Mapping[str, Any]) -> str:
    """Use source names and edition terms as original context for a scoped excerpt."""
    heading = " · ".join(filter(None, (source["publisher"], source["title"])))
    edition = (source["edition"] or "").casefold()
    for group in source["attributed_scope"]["required_terms"]:
        if not _has_terms(heading, (group,)):
            term = next((value for value in group if value.casefold() in edition), "")
            if term:
                heading += f" · {term}"
    return heading


def inventory_scope_failure(
    text: str,
    citations: tuple[Citation, ...],
    scope: ClaimScope | None,
    sources: Mapping[str, Any],
    *,
    topic: str,
    sport: str,
    labels: set[str],
    has_rule_version: bool,
    natural: bool = False,
) -> str | None:
    """Apply evidence contracts to the adopted body and to knowledge records."""
    if scope is None:
        return "missing_claim_scope_classification"
    research: dict[str, list[str]] = {}
    for cite in citations:
        source = sources[cite.source_id]
        if source["sport"] != sport:
            return "claim_crosses_cited_sport"
        if source["source_kind"] == "research":
            research.setdefault(cite.source_id, []).append(cite.locator)
        if scope == "attributed":
            bounds = source.get("attributed_scope")
            if (
                not bounds
                or topic not in bounds["topics"]
                or cite.locator not in bounds["locators"]
                or not _has_terms(text, bounds["required_terms"])
                or has_rule_version
                or labels & _FORMAL_RULE_LABELS
            ):
                return "ineligible_attributed_description"
    if bool(research) != (scope in {"study_methods", "study_result"}):
        return "study_claim_requires_explicit_scope"
    for source_id, locators in research.items():
        source = sources[source_id]
        roles = {
            role
            for locator in locators
            for role in source["sections"][locator]["inventory"]["study_roles"]
        }
        boundary = source.get("study_boundary") or {}
        if natural and set(locators).intersection(
            boundary.get("blocked_natural_locators", ())
        ):
            return "excerpt_contains_out_of_scope_or_conflicting_study_result"
        if boundary.get("result_policy") == "methods_only" and (
            scope == "study_result" or _CONFLICT_DIRECTION.search(text)
        ):
            return "study_result_direction_unresolved"
        if boundary.get("result_policy") == "content_validity_only" and (
            _MATCH_EXTENSION.search(text)
            or (
                scope == "study_result"
                and not _has_terms(
                    text, (("content validity",), ("questionnaire",), ("expert",))
                )
            )
        ):
            return "study_claim_exceeds_content_validity"
        if "methods" not in roles or (
            scope == "study_result" and "results" not in roles
        ):
            return "study_claim_lacks_method_or_result_evidence"
    return None


def study_scope_failure(
    text: str, labels: set[str], limit: Mapping[str, Any]
) -> str | None:
    if labels.intersection(limit["excluded_label_links"]) or (
        "unknown" in limit["excluded_label_links"] and _UNKNOWN.search(text)
    ):
        return "label_beyond_collection_source_scope"
    folded = text.casefold()
    if not all(
        any(term in folded for term in alternatives)
        for alternatives in limit.get("required_terms", ())
    ):
        return "claim_missing_study_scope"
    return None


def _matches_rule_version(
    item: KnowledgeItem, source: Mapping[str, Any], qualification: str
) -> bool:
    rule = item.rule_version
    publisher, edition = source.get("publisher"), source.get("edition")
    if not rule or not item.scope or not isinstance(publisher, str) or not publisher:
        return False
    organization: str = rule.organization
    rule_edition: str = rule.edition
    if publisher.casefold() not in organization.casefold():
        return False
    if isinstance(edition, str):
        return edition.casefold() == rule_edition.casefold()
    return (
        edition is None
        and qualification == "competition_limited"
        and all(term in rule_edition.casefold() for term in ("2025", "intramural"))
    )


def claim_scope_failure(
    text: str,
    citations: tuple[Citation, ...],
    items: Iterable[KnowledgeItem],
    *,
    rule_topic: bool,
    sport: str,
    sources: Mapping[str, Any],
    unqualified_cells: Mapping[str, list[str]],
) -> str | None:
    """Check scoped metadata and rule wording independently of a review pass."""
    linked = tuple(items)
    labels = {label for item in linked for label in item.label_links}
    rule_cells = {
        cell for cell, expression in _RULE_PHRASES.items() if expression.search(text)
    }
    rule_claim = bool(
        rule_topic or rule_cells or any(item.rule_version for item in linked)
    )
    for citation in citations:
        source = sources[citation.source_id]
        if source["sport"] != sport:
            return "claim_crosses_cited_sport"
        limit = source.get("scope_limit")
        if limit:
            context = " ".join(
                (item.scope or "") + " " + item.definition
                for item in linked
                if citation in item.citations
            )
            failure = study_scope_failure(f"{text} {context}", labels, limit)
            if failure:
                return failure
        if not rule_claim:
            continue
        cited_rules = {
            cell: row["rule_qualification"]
            for cell, row in source["evidence"].items()
            if citation.locator in row["locators"] and row.get("rule_qualification")
        }
        cells = rule_cells or labels.intersection(cited_rules) or set(cited_rules)
        if not cells or any(
            cited_rules.get(cell) not in {"competition_limited", "target_rules"}
            for cell in cells
        ):
            return "claim_lacks_qualified_rule_evidence"
        for cell in cells:
            qualification = cited_rules[cell]
            if qualification == "competition_limited":
                if not all(term in text.casefold() for term in _LSU_SCOPE):
                    return "competition_scope_missing_from_body"
            elif cell in unqualified_cells.get(sport, ()):
                return "insufficient_general_rule_evidence"
            if not any(
                citation in item.citations
                and _matches_rule_version(item, source, qualification)
                for item in linked
            ):
                return "rule_version_or_scope_mismatch"
    return None
