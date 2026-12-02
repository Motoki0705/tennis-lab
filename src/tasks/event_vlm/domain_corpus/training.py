"""Validate release provenance and write matching JSONL and Parquet shards."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from .schemas import SourceAssignment, SourceRecord, Split, TrainingRow
from .store import CorpusStore, validate_id

_LIST_OF_STRINGS = pa.list_(pa.field("element", pa.string(), nullable=False))
PARQUET_SCHEMA = pa.schema(
    [
        pa.field(
            field,
            _LIST_OF_STRINGS
            if field in {"source_ids", "topic_path", "label_links"}
            else pa.string(),
            nullable=False,
        )
        for field in TrainingRow.model_fields
    ]
)


def validate_training_rows(
    rows: Iterable[TrainingRow],
    sources: Mapping[str, SourceRecord],
    assignments: Mapping[str, SourceAssignment],
) -> tuple[TrainingRow, ...]:
    """Check the complete release before chunking it into shards."""
    group_splits: dict[str, Split] = {}
    raw_groups: dict[str, str] = {}
    for source_id, assignment in assignments.items():
        if source_id not in sources:
            raise ValueError(
                f"split assignment refers to a missing source: {source_id}"
            )
        if (
            group_splits.setdefault(assignment.group_id, assignment.split)
            != assignment.split
        ):
            raise ValueError(f"source group split conflict: {assignment.group_id}")
        source = sources[source_id]
        if source.raw:
            digest = source.raw.content_hash
            if (
                raw_groups.setdefault(digest, assignment.group_id)
                != assignment.group_id
            ):
                raise ValueError(
                    f"exact raw duplicates must share a source group: {source_id}"
                )

    verified: set[str] = set()
    visiting: set[str] = set()

    def check_source(source_id: str, split: Split) -> None:
        if source_id not in assignments or source_id not in sources:
            raise ValueError(f"source or split assignment is missing: {source_id}")
        if assignments[source_id].split != split:
            raise ValueError(f"source {source_id} crosses splits")
        if source_id in verified:
            return
        if source_id in visiting:
            raise ValueError(f"cycle in source provenance: {source_id}")
        source = sources[source_id]
        if (
            source.status not in {"acquired", "derived"}
            or source.exclusion_reason
            or source.terms_status in {"prohibits", "personal_use_only"}
            or (source.dataset_origin and source.dataset_origin.is_meiji_evaluation)
        ):
            raise ValueError(f"source {source_id} is ineligible for a training shard")
        visiting.add(source_id)
        for parent_id in source.parent_source_ids:
            check_source(parent_id, split)
            if source.origin == "original" and (
                assignments[parent_id].group_id != assignments[source_id].group_id
            ):
                raise ValueError(
                    f"original derivative {source_id} must share its parent's source group"
                )
        visiting.remove(source_id)
        verified.add(source_id)

    result = []
    ids: set[str] = set()
    text_splits: dict[str, Split] = {}
    for row in rows:
        row = TrainingRow.model_validate(row.model_dump())
        if row.id in ids or row.quality_status != "approved":
            raise ValueError(f"unapproved quality or repeated row ID: {row.id}")
        ids.add(row.id)
        if text_splits.setdefault(row.content_hash, row.split) != row.split:
            raise ValueError(f"exact training text crosses splits: {row.id}")
        for source_id in row.source_ids:
            check_source(source_id, row.split)
            if row.data_type == "natural" and sources[source_id].origin != "original":
                raise ValueError(f"natural text requires original sources: {row.id}")
        result.append(row)
    if not result:
        raise ValueError("no approved training rows")
    return tuple(result)


def write_shard(
    store: CorpusStore,
    filename: str,
    rows: Iterable[TrainingRow],
    assignments: Mapping[str, SourceAssignment],
) -> Path:
    """Write an immutable shard in the private area of this corpus version."""
    destination = store.training_dir / validate_id(filename)
    if destination.suffix not in {".jsonl", ".parquet"}:
        raise ValueError("unsupported shard suffix")
    validated = validate_training_rows(rows, store.sources(), assignments)
    if len({row.split for row in validated}) != 1:
        raise ValueError("each shard contains exactly one split")

    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
        if destination.suffix == ".parquet":
            table = pa.Table.from_pylist(
                [row.model_dump(mode="json") for row in validated],
                schema=PARQUET_SCHEMA,
            )
            pq.write_table(table, temporary)
        else:
            for row in validated:
                temporary.write(row.model_dump_json().encode() + b"\n")
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, destination)
    return destination
