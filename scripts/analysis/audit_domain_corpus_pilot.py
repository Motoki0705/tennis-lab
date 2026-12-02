"""Audit acquired tennis corpus sources and a reviewed section selection."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Literal

import tokenizers
from pydantic import BaseModel, Field

from src.tasks.event_vlm.domain_corpus.schemas import (
    CorpusRecord,
    Digest,
    Identifier,
    NonEmpty,
    Sport,
)
from src.tasks.event_vlm.domain_corpus.store import CorpusStore
from src.tennis_scene.ball_event_labels import EVENT_SUBTYPES_V4
from src.utils.io import write_json_atomic

TOKENIZER_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
CollectionStage = Literal["pilot", "expansion"]
LIMITS: dict[CollectionStage, tuple[int, int | None, int]] = {
    "pilot": (24, 160, 100_000),
    "expansion": (96, None, 400_000),
}
SPORTS: tuple[Sport, ...] = ("soft_tennis", "tennis")
SINGLE_SOURCE_CELLS = {"serve_underhand", "volley_center", "service_let", "unknown"}
RULE_CELLS = {"service_let", "net_in", "net_fault", "bounce", "rules_progress"}
RULE_EXCLUSION_KEYS = {
    "competition_limited": "competition_limited_sources",
    "edition_unconfirmed": "edition_unconfirmed_sources",
    "partial": "partial_rule_sources",
}
CELL_MINIMUM = {
    cell: 1 if cell in SINGLE_SOURCE_CELLS else 2
    for cell in (
        *EVENT_SUBTYPES_V4,
        "rules_progress",
        "terminology",
        "equipment_court",
        "tactics_context",
    )
}
Domain = Literal[
    "rules",
    "technique",
    "biomechanics",
    "physics",
    "boundaries",
    "tactics",
    "terminology",
    "equipment",
]
SourceKind = Literal[
    "official_rules",
    "official_explainer",
    "coaching_manual",
    "research",
    "technical_explainer",
    "glossary",
    "dataset_paper",
    "encyclopedia",
]


class SectionEvidence(CorpusRecord):
    locators: tuple[NonEmpty, ...] = Field(min_length=1)
    # This scope also applies to supplementary evidence in a rule cell.
    official_scope: NonEmpty | None = None
    rule_qualification: (
        Literal[
            "target_rules",
            "supporting",
            "competition_limited",
            "edition_unconfirmed",
            "partial",
        ]
        | None
    ) = None


class SourceSelection(CorpusRecord):
    group_id: Identifier
    kind: SourceKind
    sections: dict[NonEmpty, tuple[Domain, ...]] = Field(default_factory=dict)
    evidence: dict[str, SectionEvidence] = Field(default_factory=dict)
    note: NonEmpty | None = None


class CollectionManifest(BaseModel):
    """Fields read from the metadata-only collection manifest during an audit."""

    schema_version: Literal["domain_corpus.collection_manifest.v1"]
    version: Identifier
    clean_sha256: dict[Identifier, Digest]


def _rule_scope_exclusion(evidence: SectionEvidence) -> tuple[str, str] | None:
    missing = [
        name
        for name in ("official_scope", "rule_qualification")
        if getattr(evidence, name) is None
    ]
    if missing:
        return "unclassified_rule_sources", f"missing {', '.join(missing)}"
    assert evidence.official_scope is not None
    assert evidence.rule_qualification is not None
    bucket = RULE_EXCLUSION_KEYS.get(evidence.rule_qualification)
    if bucket:
        return bucket, evidence.official_scope
    return None


def audit_pilot(
    store: CorpusStore,
    selections: dict[str, SourceSelection],
    count_tokens: Callable[[str], int],
    *,
    stage: CollectionStage = "pilot",
) -> dict[str, object]:
    registry = store.sources()
    if set(registry) != set(selections):
        raise ValueError("selection and registry IDs differ")

    visible_version = store.registry_dir.parent
    private_version = visible_version.parent / ".private" / visible_version.name
    for name in ("raw", "clean", "knowledge", "training"):
        path = visible_version / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"visible version contains a payload path: {path.name}")

    training = private_version / "training"
    if training.is_symlink() or (training.exists() and any(training.iterdir())):
        raise ValueError("training layer must be empty during collection")

    manifest_path = visible_version / "collection-manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("collection manifest must be a regular file")
    manifest = CollectionManifest.model_validate_json(manifest_path.read_bytes())
    if manifest.version != visible_version.name:
        raise ValueError("collection manifest version differs from the store")

    raw_files: set[str] = set()
    acquired_groups: set[str] = set()
    group_by_hash: dict[str, str] = {}
    section_hashes: set[str] = set()
    selected_groups: set[str] = set()
    selected_sections = selected_tokens = 0
    sections_by_source: dict[str, dict[str, int]] = {}
    groups_by_axis: dict[tuple[str, ...], set[str]] = defaultdict(set)
    tokens_by_axis: Counter[tuple[str, ...]] = Counter()
    groups_by_cell: dict[tuple[Sport, str], set[str]] = defaultdict(set)
    official_by_cell: dict[tuple[Sport, str], set[str]] = defaultdict(set)
    rule_exclusions: dict[tuple[Sport, str], dict[str, dict[str, str]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    clean_ids = set()
    for path in (private_version / "clean").iterdir():
        if (
            path.is_symlink()
            or not path.is_file()
            or path.suffix != ".json"
            or path.stem not in registry
        ):
            raise ValueError(f"unexpected private clean artifact: {path.name}")
        clean_ids.add(path.stem)
    if clean_ids != manifest.clean_sha256.keys():
        missing = sorted(manifest.clean_sha256.keys() - clean_ids)
        extra = sorted(clean_ids - manifest.clean_sha256.keys())
        raise ValueError(
            f"private clean layer and manifest differ: missing={missing}, extra={extra}"
        )

    for source_id, source in registry.items():
        selection = selections[source_id]
        if source.status in {"held", "excluded"}:
            if source_id in clean_ids or selection.sections or selection.evidence:
                raise ValueError(
                    f"blocked source entered clean or selection: {source_id}"
                )
            continue

        if source.status != "acquired" or source.raw is None:
            raise ValueError(f"unresolved collection registry entry: {source_id}")
        store.read_raw(source_id)
        suffix = "pdf" if source.raw.media_type == "application/pdf" else "html"
        raw_files.add(f"{source.raw.content_hash}.{suffix}")
        acquired_groups.add(selection.group_id)
        if (
            group_by_hash.setdefault(source.raw.content_hash, selection.group_id)
            != selection.group_id
        ):
            raise ValueError(
                f"identical raw sources have different groups: {source_id}"
            )
        document = None
        if source_id in clean_ids:
            document = store.load_clean(
                source_id, expected_sha256=manifest.clean_sha256[source_id]
            )
            if (
                document.raw_hash != source.raw.content_hash
                or document.sport != source.sport
                or document.language != source.language
                or document.edition != source.edition
                or document.effective_year != source.effective_year
            ):
                raise ValueError(f"clean provenance differs from registry: {source_id}")
            if (
                group_by_hash.setdefault(document.content_hash, selection.group_id)
                != selection.group_id
            ):
                raise ValueError(
                    f"identical documents have different groups: {source_id}"
                )
        if not selection.sections:
            if not selection.note or selection.evidence:
                raise ValueError(
                    f"acquired source needs a reason for zero selected sections: {source_id}"
                )
            continue
        if document is None:
            raise ValueError(f"selected source has no clean document: {source_id}")

        sections = {section.locator: section.text for section in document.sections}
        sections_by_source[source_id] = {}
        selected_groups.add(selection.group_id)
        for locator, domains in selection.sections.items():
            if (
                locator not in sections
                or not domains
                or len(set(domains)) != len(domains)
            ):
                raise ValueError(f"invalid section selection: {source_id} {locator}")
            value = sections[locator]
            digest = sha256(value.encode()).hexdigest()
            if digest in section_hashes:
                raise ValueError(f"duplicate selected section: {source_id} {locator}")
            section_hashes.add(digest)
            tokens = count_tokens(value)
            sections_by_source[source_id][locator] = tokens
            selected_sections += 1
            selected_tokens += tokens
            for domain in domains:
                axis = (domain, source.language, selection.kind)
                groups_by_axis[axis].add(selection.group_id)
                tokens_by_axis[axis] += tokens

        for cell, evidence in selection.evidence.items():
            if (
                cell not in CELL_MINIMUM
                or not set(evidence.locators) <= selection.sections.keys()
            ):
                raise ValueError(f"invalid cell evidence: {source_id} {cell}")
            key = (source.sport, cell)
            if cell in RULE_CELLS:
                exclusion = _rule_scope_exclusion(evidence)
                if exclusion is not None:
                    bucket, reason = exclusion
                    rule_exclusions[key][bucket][source_id] = reason
                    continue
                if evidence.rule_qualification == "target_rules":
                    if selection.kind not in {"official_rules", "official_explainer"}:
                        raise ValueError(
                            f"non-official source classified as target rules: {source_id}"
                        )
                    official_by_cell[key].add(source_id)
            elif evidence.official_scope or evidence.rule_qualification:
                raise ValueError(
                    f"rule scope used in non-rule cell: {source_id} {cell}"
                )
            groups_by_cell[key].add(selection.group_id)

    if {path.name for path in (private_version / "raw").iterdir()} != raw_files:
        raise ValueError("private raw layer and acquired registry artifacts differ")
    source_limit, section_limit, token_limit = LIMITS[stage]
    if (
        len(acquired_groups) > source_limit
        or (section_limit is not None and selected_sections > section_limit)
        or selected_tokens > token_limit
    ):
        raise ValueError(f"{stage} budget exceeded")

    coverage = []
    for sport in SPORTS:
        for cell, minimum in CELL_MINIMUM.items():
            key = (sport, cell)
            groups = sorted(groups_by_cell[key])
            official = sorted(official_by_cell[key])
            has_required_basis = cell not in RULE_CELLS or bool(official)
            met = len(groups) >= minimum and has_required_basis
            excluded = rule_exclusions[key]
            unconfirmed = excluded.get("edition_unconfirmed_sources", {})
            status = "insufficient"
            if met:
                status = "met"
            elif unconfirmed and not has_required_basis:
                status = "edition_unconfirmed"
            coverage.append(
                {
                    "sport": sport,
                    "cell": cell,
                    "minimum_independent_sources": minimum,
                    "source_groups": groups,
                    "official_scope_required": cell in RULE_CELLS,
                    "official_scope_source_ids": official,
                    "source_floor_met": met,
                    "status": status,
                    "competition_limited_sources": excluded.get(
                        "competition_limited_sources", {}
                    ),
                    "edition_unconfirmed_sources": unconfirmed,
                    "partial_rule_sources": excluded.get("partial_rule_sources", {}),
                    "unclassified_rule_sources": excluded.get(
                        "unclassified_rule_sources", {}
                    ),
                }
            )

    return {
        "acquired_independent_sources": len(acquired_groups),
        "verified_clean_documents": len(clean_ids),
        "selected_independent_sources": len(selected_groups),
        "selected_sections": selected_sections,
        "selected_tokens": selected_tokens,
        "tokens_by_source_and_section": sections_by_source,
        "status_counts": dict(Counter(record.status for record in registry.values())),
        "non_acquired": {
            source_id: {"status": record.status, "reason": record.reason}
            for source_id, record in registry.items()
            if record.status != "acquired"
        },
        "training_files": 0,
        "coverage": coverage,
        "domain_language_kind": [
            {
                "domain": axis[0],
                "language": axis[1],
                "kind": axis[2],
                "independent_sources": len(groups),
                "selected_tokens": tokens_by_axis[axis],
            }
            for axis, groups in sorted(groups_by_axis.items())
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--stage", choices=tuple(LIMITS), default="pilot")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tokenizer_bytes = args.tokenizer.read_bytes()
    if sha256(tokenizer_bytes).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("the tokenizer must match the pinned Qwen3.5-4B revision")
    tokenizer = tokenizers.Tokenizer.from_str(tokenizer_bytes.decode())
    selection_bytes = args.selection.read_bytes()
    selections = {
        key: SourceSelection.model_validate(value)
        for key, value in json.loads(selection_bytes).items()
    }
    report = audit_pilot(
        CorpusStore(args.version),
        selections,
        lambda value: len(tokenizer.encode(value, add_special_tokens=False).ids),
        stage=args.stage,
    )
    write_json_atomic(
        args.output,
        {
            "version": args.version,
            "selection_sha256": sha256(selection_bytes).hexdigest(),
            "tokenizer_revision": TOKENIZER_REVISION,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "tokenizers_version": tokenizers.__version__,
            **report,
        },
    )


if __name__ == "__main__":
    main()
