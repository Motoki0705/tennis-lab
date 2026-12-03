"""Check claim scope against the cited section and the fixed collection audit."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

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
