"""Read a pinned corpus release and measure the saved training inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.tennis_scene.ball_event_labels import EVENT_SUBTYPES_V4
from src.utils.io import load_json, read_jsonl

from .curation_release import BodyTokenizer, item_key
from .dedup import scan_duplicates
from .evaluation_exclusion import file_hash
from .retention import retention_counts
from .schemas import (
    Citation,
    CleanDocument,
    CleanSection,
    KnowledgeItem,
    SourceAssignment,
    SourceRecord,
    TrainingRow,
)
from .store import CorpusStore, validate_id

MIXTURES = ("N", "M")
MANIFESTS = tuple(
    f"{name}-manifest.json" for name in ("clean", "knowledge", "training", "n", "m")
)
SPORTS = ("tennis", "soft_tennis")
LANGUAGES = ("en", "ja")
REQUIRED_CELLS = frozenset(
    (sport, cell)
    for sport in SPORTS
    for cell in (
        *EVENT_SUBTYPES_V4,
        "rules_progress",
        "terminology",
        "equipment_court",
        "tactics_context",
    )
)


def checked_json(path: Path, expected: str) -> Any:
    if file_hash(path) != expected:
        raise ValueError(f"saved evidence does not match SHA-256: {path}")
    return load_json(path)


@dataclass(frozen=True)
class Mixture:
    manifest: dict[str, Any]
    rows: tuple[TrainingRow, ...]

    @property
    def provenance(self) -> dict[str, Any]:
        records: dict[str, Any] = self.manifest["row_provenance"]
        return records

    def row_citations(self, row: TrainingRow) -> set[Citation]:
        trace = self.provenance[row.id]
        if row.data_type == "natural":
            return {
                Citation(source_id=trace["source_ids"][0], locator=trace["locator"])
            }
        return {
            Citation.model_validate(cite)
            for sentence in trace["reviewed_sentence_citations"]
            for cite in sentence["citations"]
        }


@dataclass(frozen=True)
class Release:
    version: str
    store: CorpusStore
    visible: Path
    private: Path
    pins: dict[str, str]
    clean: dict[str, Any]
    knowledge: dict[str, Any]
    training: dict[str, Any]
    assignments: dict[str, SourceAssignment]
    sources: dict[str, SourceRecord]
    clean_documents: dict[str, CleanDocument]
    knowledge_items: dict[str, KnowledgeItem]
    ledger: dict[str, Any]
    exclusions: list[dict[str, Any]]
    collection: dict[str, Any]
    selection: dict[str, Any]
    mixtures: dict[str, Mixture]


def _load_mixture(private: Path, name: str, manifest: dict[str, Any]) -> Mixture:
    shard = manifest["shard"]
    path = private / "training" / validate_id(shard["name"])
    if file_hash(path) != shard["sha256"] or manifest["mixture"] != name:
        raise ValueError(f"unexpected {name} training shard")
    rows = tuple(TrainingRow.model_validate(row) for row in read_jsonl(path))
    provenance = manifest["row_provenance"]
    if len(rows) != len(provenance) or {row.id for row in rows} != provenance.keys():
        raise ValueError(f"{name} training row IDs differ from their provenance")
    for row in rows:
        trace = provenance[row.id]
        if (
            row.split != "train"
            or row.quality_status != "approved"
            or row.content_hash != trace["content_hash"]
            or not set(trace["source_ids"]) <= set(row.source_ids)
            or (name == "N" and row.data_type != "natural")
        ):
            raise ValueError(f"invalid {name} training row provenance: {row.id}")
    return Mixture(manifest=manifest, rows=rows)


def load_release(root: Path, version: str, pins: Mapping[str, str]) -> Release:
    """Check the supplied manifest hashes before accessing any corpus payload."""
    visible = root / validate_id(version)
    if pins.keys() != set(MANIFESTS):
        raise ValueError("five pinned release manifest hashes are required")
    clean, knowledge, training, n, m = (
        checked_json(visible / name, pins[name]) for name in MANIFESTS
    )
    if any(body["version"] != version for body in (clean, knowledge, training, n, m)):
        raise ValueError("release manifest version mismatch")
    if training["manifest_sha256"] != {
        name: pins[name] for name in MANIFESTS if name != "training-manifest.json"
    }:
        raise ValueError("training manifest refers to different release manifests")

    store = CorpusStore(version, root=root)
    private = root / ".private" / version
    work = private / "curation"
    collection_path = root / validate_id(training["input_version"])
    inputs = training["input_hashes"]
    upstream = checked_json(
        collection_path / "collection-manifest.json", inputs["collection-manifest.json"]
    )
    collection = checked_json(
        collection_path / "collection-audit.json", inputs["collection-audit.json"]
    )
    selection = checked_json(
        collection_path / "collection-selection.json",
        inputs["collection-selection.json"],
    )
    assignments = {
        key: SourceAssignment.model_validate(value)
        for key, value in clean["assignments"].items()
    }
    sources = {
        key: SourceRecord.model_validate(
            checked_json(
                visible / "registry" / f"{validate_id(key)}.json",
                upstream["registry_sha256"][key],
            )
        )
        for key in assignments
    }
    documents = {
        key: store.load_clean(key, expected_sha256=digest)
        for key, digest in training["reference_clean_files_sha256"].items()
    }
    if documents.keys() != clean["clean_sources"].keys() or any(
        doc.content_hash != clean["clean_sources"][key]["content_sha256"]
        or doc.raw_hash != clean["clean_sources"][key]["raw_sha256"]
        for key, doc in documents.items()
    ):
        raise ValueError("clean files and clean manifest describe different documents")
    items = {}
    for filename, digest in knowledge["item_files_sha256"].items():
        item = KnowledgeItem.model_validate(
            checked_json(private / "knowledge" / validate_id(filename), digest)
        )
        key = item_key(item)
        if filename != f"{key}.json" or key in items:
            raise ValueError(f"invalid knowledge file identity: {filename}")
        items[key] = item
    if {item.id for item in items.values()} != set(knowledge["verified_knowledge_ids"]):
        raise ValueError("knowledge manifest does not match saved knowledge IDs")

    ledger_hash = knowledge["retention_ledger_sha256"]
    ledger = checked_json(work / "retention-ledger.json", ledger_hash)
    exclusions = checked_json(
        work / "exclusions.json", knowledge["private_exclusions_sha256"]
    )
    mixtures = {
        name: _load_mixture(private, name, manifest)
        for name, manifest in zip(MIXTURES, (n, m), strict=True)
    }
    if any(
        m.manifest["retention_ledger_sha256"] != ledger_hash for m in mixtures.values()
    ):
        raise ValueError("mixture refers to a different retention ledger")
    return Release(
        version=version,
        store=store,
        visible=visible,
        private=private,
        pins=dict(pins),
        clean=clean,
        knowledge=knowledge,
        training=training,
        assignments=assignments,
        sources=sources,
        clean_documents=documents,
        knowledge_items=items,
        ledger=ledger,
        exclusions=exclusions,
        collection=collection,
        selection=selection,
        mixtures=mixtures,
    )


def ratio(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "fraction": numerator / denominator if denominator else None,
    }


def _coverage_cells(release: Release, citations: set[Citation]) -> dict[str, Any]:
    cells = release.collection["coverage"]
    keys = {(row["sport"], row["cell"]) for row in cells}
    if keys != REQUIRED_CELLS or len(cells) != len(REQUIRED_CELLS):
        raise ValueError(
            f"unexpected required coverage cells: {sorted(keys ^ REQUIRED_CELLS)}"
        )
    cells_by_key = {(row["sport"], row["cell"]): row for row in cells}
    admitted: dict[tuple[str, str], set[str]] = defaultdict(set)
    admitted_sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    for cite in citations:
        source = release.sources[cite.source_id]
        for cell, evidence in release.selection[cite.source_id]["evidence"].items():
            if cite.locator not in evidence["locators"]:
                continue
            key = (source.sport, cell)
            policy = cells_by_key[key]
            if policy["official_scope_required"] and (
                not evidence.get("official_scope")
                or evidence.get("rule_qualification")
                not in {"target_rules", "supporting"}
            ):
                continue
            source_group = release.selection[cite.source_id]["group_id"]
            admitted[key].add(source_group)
            admitted_sources[key].add(source.id)
    rows = []
    for row in cells:
        key = (row["sport"], row["cell"])
        training_groups = sorted(admitted[key].intersection(row["source_groups"]))
        official = admitted_sources[key].intersection(row["official_scope_source_ids"])
        floor = len(training_groups) >= row["minimum_independent_sources"] and (
            not row["official_scope_required"] or bool(official)
        )
        rows.append(
            {
                "sport": key[0],
                "cell": key[1],
                "collection_status": row["status"],
                "required_sources": row["minimum_independent_sources"],
                "training_linked_groups": training_groups,
                "training_linked_official_sources": sorted(official),
                "training_linked_source_floor": floor,
            }
        )
    return {
        "cells": rows,
        "collection_status_counts": dict(
            Counter(row["collection_status"] for row in rows)
        ),
        "training_linked_source_floor": ratio(
            sum(row["training_linked_source_floor"] for row in rows), len(rows)
        ),
    }


def _totals(
    release: Release,
    mixture: Mixture,
    rows: Iterable[TrainingRow],
    tokens: Mapping[str, int],
) -> dict[str, Any]:
    scoped = tuple(rows)
    groups = {
        release.assignments[key].group_id for row in scoped for key in row.source_ids
    }
    ids = {key for row in scoped for key in mixture.provenance[row.id]["knowledge_ids"]}
    denominator = sum(tokens[row.id] for row in scoped)
    return {
        "rows": len(scoped),
        "independent_originals": len(groups),
        "knowledge_ids": len(ids),
        "D_m": {
            "numerator": len(ids),
            "denominator": denominator,
            "per_1000_tokens": 1000 * len(ids) / denominator if denominator else None,
        },
    }


def _redundancy(mixture: Mixture) -> dict[str, Any]:
    rows = mixture.rows
    report = scan_duplicates(
        CleanDocument(
            source_id=row.id,
            raw_hash=row.content_hash,
            content_hash=row.content_hash,
            sport=row.sport,
            language=row.language,
            edition=None,
            effective_year=None,
            extractor="training excerpt",
            sections=(CleanSection(locator="body", text=row.text),),
        )
        for row in rows
    )
    occurrences = Counter(
        key for row in rows for key in set(mixture.provenance[row.id]["knowledge_ids"])
    )
    exact = {match.right.source_id for match in report.exact}
    return {
        "normalized_exact_excess_rows": ratio(len(exact), len(rows)),
        "near_or_long_overlap_pair_candidates": [
            [pair.left.source_id, pair.right.source_id, pair.method]
            for pair in report.review
        ],
        "repeated_knowledge_id_links": ratio(
            occurrences.total() - len(occurrences), occurrences.total()
        ),
    }


def measure_release(release: Release, tokenizer: BodyTokenizer) -> dict[str, Any]:
    result = {}
    for name, mixture in release.mixtures.items():
        if mixture.manifest["tokenizers"]["M2"] != tokenizer.evidence:
            raise ValueError(f"{name} used a different Qwen body tokenizer")
        rows = mixture.rows
        tokens = {row.id: tokenizer(row.text) for row in rows}
        citations = set()
        for row in rows:
            for key in mixture.provenance[row.id]["knowledge_ids"]:
                item = release.knowledge_items.get(f"{key}.{row.language}")
                if item is None or item.sport != row.sport:
                    raise ValueError(
                        f"knowledge ID has no verified item for {row.id}: {key}"
                    )
            citations.update(mixture.row_citations(row))
        total = _totals(release, mixture, rows, tokens)
        recorded = mixture.manifest["totals"]
        if (
            total["D_m"]["denominator"] != recorded["body_tokens"]["M2"]
            or total["knowledge_ids"] != recorded["verified_knowledge_ids"]
        ):
            raise ValueError(f"{name} saved totals do not match the release contents")
        result[name] = {
            "total": total,
            "synthetic_token_share": ratio(
                sum(tokens[row.id] for row in rows if row.data_type == "synthetic"),
                sum(tokens.values()),
            ),
            "by_data_type": {
                kind: _totals(
                    release, mixture, (r for r in rows if r.data_type == kind), tokens
                )
                for kind in ("natural", "synthetic")
            },
            "by_sport_language": {
                f"{sport}:{lang}": _totals(
                    release,
                    mixture,
                    (r for r in rows if (r.sport, r.language) == (sport, lang)),
                    tokens,
                )
                for sport in SPORTS
                for lang in LANGUAGES
            },
            "by_sport_subtype": {
                f"{sport}:{subtype}": _totals(
                    release,
                    mixture,
                    (r for r in rows if r.sport == sport and subtype in r.label_links),
                    tokens,
                )
                for sport in SPORTS
                for subtype in EVENT_SUBTYPES_V4
            },
            "required_cells": _coverage_cells(release, citations),
            "redundancy": _redundancy(mixture),
            "recorded_retention": retention_counts(
                release.ledger, rows, mixture.provenance
            ),
        }
    return {
        "release": release.version,
        "manifest_sha256": release.pins,
        "tokenizer": tokenizer.evidence,
        "clean_sections": sum(
            len(doc.sections) for doc in release.clean_documents.values()
        ),
        "knowledge_ids": len(release.knowledge["verified_knowledge_ids"]),
        "exclusion_counts": dict(Counter(row["layer"] for row in release.exclusions)),
        "mixtures": result,
    }


def digest_text(value: str) -> str:
    return sha256(value.encode()).hexdigest()
