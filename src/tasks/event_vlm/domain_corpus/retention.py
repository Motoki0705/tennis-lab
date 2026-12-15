"""Freeze evidence for, and recompute, training condition/exception retention."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.utils.io import load_json, read_jsonl

from .evaluation_exclusion import file_hash
from .schemas import KnowledgeItem, TrainingRow, TrainingRowV1
from .source_inventory import INVENTORY_SCHEMA

FACT_FIELDS = ("conditions", "exceptions")


def _validate_source_fact_citations(
    fact_ids: Iterable[str],
    facts: Mapping[str, Any],
    citations: Iterable[Mapping[str, str]],
) -> None:
    locations = {(cite["source_id"], cite["locator"]) for cite in citations}
    if any(
        key not in facts
        or not any(
            (cite["source_id"], cite["locator"]) in locations
            for cite in facts[key]["citations"]
        )
        for key in fact_ids
    ):
        raise ValueError("retained source fact is not anchored to its cited passage")


def retention_ledger(items: Iterable[KnowledgeItem]) -> dict[str, Any]:
    facts = {}
    for item in items:
        for field in FACT_FIELDS:
            for index, text in enumerate(getattr(item, field)):
                key = f"{item.id}.{item.language}.{field}.{index}"
                if key in facts:
                    raise ValueError(f"duplicate retention fact: {key}")
                facts[key] = {
                    "field": field,
                    "statement_sha256": sha256(text.encode()).hexdigest(),
                    "citations": [
                        cite.model_dump(mode="json") for cite in item.citations
                    ],
                }
    return {
        "schema_version": "domain_corpus.retention.v1",
        "coverage": "admitted knowledge facts with their reviewed item-level locator sets",
        "source_facts_not_systematically_inventoried": True,
        "unverified_source_fact_count": None,
        "facts": facts,
    }


def retention_counts(
    ledger: Mapping[str, Any],
    rows: Iterable[TrainingRowV1],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    retained: set[str] = set()
    seen = set()
    facts = ledger["facts"]
    for row in rows:
        if row.id in seen or row.quality_status != "approved":
            raise ValueError(f"unexpected row when computing retention: {row.id}")
        seen.add(row.id)
        claim = provenance[row.id]
        if row.content_hash != claim["content_hash"]:
            raise ValueError(f"retention record describes different text: {row.id}")
        fact_ids = set(claim["retained_fact_ids"])
        if row.data_type == "synthetic":
            sentence_facts = {
                fact
                for sentence in claim["reviewed_sentence_citations"]
                for fact in sentence["retained_fact_ids"]
            }
            if fact_ids != sentence_facts:
                raise ValueError(
                    f"sentence retention differs from row retention: {row.id}"
                )
            if ledger["schema_version"] == INVENTORY_SCHEMA:
                for sentence in claim["reviewed_sentence_citations"]:
                    _validate_source_fact_citations(
                        sentence["retained_fact_ids"], facts, sentence["citations"]
                    )
        elif ledger["schema_version"] == INVENTORY_SCHEMA:
            _validate_source_fact_citations(
                fact_ids,
                facts,
                ({"source_id": claim["source_ids"][0], "locator": claim["locator"]},),
            )
        if not fact_ids <= facts.keys():
            raise ValueError(f"retention refers to a fact outside the ledger: {row.id}")
        retained.update(fact_ids)
    if seen != provenance.keys():
        raise ValueError("retention records and shard rows differ")
    result = {}
    for field in FACT_FIELDS:
        expected = {key for key, entry in facts.items() if entry["field"] == field}
        kept = expected & retained
        result[field] = {
            "numerator": len(kept),
            "denominator": len(expected),
            "fraction": len(kept) / len(expected) if expected else None,
            "retained": sorted(kept),
            "missing": sorted(expected - kept),
        }
    return {
        "unit": (
            "inventoried source-locator condition or exception"
            if ledger["schema_version"] == INVENTORY_SCHEMA
            else "independently reviewed item-language condition or exception"
        ),
        "scope": ledger["coverage"],
        "unverified_source_fact_count": ledger.get("unverified_source_fact_count"),
        **(
            {
                "unverified_source_locator_count": ledger[
                    "unverified_source_locator_count"
                ]
            }
            if ledger["schema_version"] == INVENTORY_SCHEMA
            else {}
        ),
        **result,
    }


def recompute_retention(
    ledger: Path, shard: Path | Sequence[Path], manifest: Path
) -> dict[str, Any]:
    bundle = load_json(manifest)
    paths = (shard,) if isinstance(shard, Path) else tuple(shard)
    version = bundle.get("schema_version")
    row_schema: type[TrainingRowV1]
    if version == "domain_corpus.mixture.v1":
        row_schema = TrainingRowV1
        shards_match = (
            len(paths) == 1 and file_hash(paths[0]) == bundle["shard"]["sha256"]
        )
    elif version == "domain_corpus.mixture.v2":
        row_schema = TrainingRow
        actual = {path.name: file_hash(path) for path in paths}
        shards_match = len(actual) == len(paths) and actual == bundle["shards"]
    else:
        raise ValueError("unsupported retention manifest schema")
    if not shards_match or file_hash(ledger) != bundle["retention_ledger_sha256"]:
        raise ValueError("retention inputs differ from the manifest")
    return retention_counts(
        load_json(ledger),
        (
            row_schema.model_validate(value)
            for path in paths
            for value in read_jsonl(path)
        ),
        bundle["row_provenance"],
    )
