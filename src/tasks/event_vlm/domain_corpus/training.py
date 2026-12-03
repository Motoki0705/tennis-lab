"""Validate release provenance and write matching JSONL and Parquet shards."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from hashlib import file_digest
from pathlib import Path
from typing import TypeVar

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from src.utils.io import write_json_atomic

from .schemas import (
    SourceAssignment,
    SourceRecord,
    Split,
    TrainingAdmission,
    TrainingManifest,
    TrainingRow,
    TrainingRowV1,
    TrainingShardManifest,
)
from .store import CorpusStore, exclusive_file, validate_id

_LIST_OF_STRINGS = pa.list_(pa.field("element", pa.string(), nullable=False))
Row = TypeVar("Row", bound=TrainingRowV1)


def _parquet_schema(row_schema: type[TrainingRowV1]) -> pa.Schema:
    return pa.schema(
        [
            pa.field(
                field,
                _LIST_OF_STRINGS
                if field in {"source_ids", "topic_path", "label_links"}
                else pa.string(),
                nullable=False,
            )
            for field in row_schema.model_fields
        ]
    )


PARQUET_SCHEMA = _parquet_schema(TrainingRow)
_PARQUET_SCHEMA_V1 = _parquet_schema(TrainingRowV1)


def validate_training_rows(
    rows: Iterable[Row],
    sources: Mapping[str, SourceRecord],
    assignments: Mapping[str, SourceAssignment],
    *,
    row_schema: type[TrainingRowV1] = TrainingRow,
) -> tuple[Row, ...]:
    """Check the complete release before chunking it into shards."""
    if row_schema not in (TrainingRow, TrainingRowV1):
        raise ValueError("unsupported training row schema")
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
        if type(row) is not row_schema:
            raise ValueError(f"training row schema differs from {row_schema.__name__}")
        row = type(row).model_validate(row.model_dump())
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
    rows: Iterable[TrainingRowV1],
    assignments: Mapping[str, SourceAssignment],
    *,
    row_schema: type[TrainingRowV1] = TrainingRow,
) -> Path:
    """Write an immutable shard in the private area of this corpus version."""
    destination: Path = store.training_dir / validate_id(filename)
    if destination.suffix not in {".jsonl", ".parquet"}:
        raise ValueError("unsupported shard suffix")
    validated = validate_training_rows(
        rows, store.sources(), assignments, row_schema=row_schema
    )
    if len({row.split for row in validated}) != 1:
        raise ValueError("each shard contains exactly one split")

    with tempfile.NamedTemporaryFile(dir=destination.parent) as temporary:
        if destination.suffix == ".parquet":
            table = pa.Table.from_pylist(
                [row.model_dump(mode="json") for row in validated],
                schema=PARQUET_SCHEMA
                if row_schema is TrainingRow
                else _PARQUET_SCHEMA_V1,
            )
            pq.write_table(table, temporary)
        else:
            for row in validated:
                temporary.write(row.model_dump_json().encode() + b"\n")
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, destination)
    return destination


def write_training_manifest(
    store: CorpusStore,
    shard_names: Iterable[str],
    assignments: Mapping[str, SourceAssignment],
    audit_artifacts_sha256: Mapping[str, str],
) -> Path:
    """Record the admission policy and hash of each immutable v2 shard."""
    shards: dict[str, TrainingShardManifest] = {}
    release_rows = []
    for name in sorted(shard_names):
        shard = store.training_dir / validate_id(name)
        if shard.suffix not in {".jsonl", ".parquet"}:
            raise ValueError(f"unsupported shard suffix: {name}")
        if name in shards:
            raise ValueError(f"repeated training shard: {name}")
        with shard.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            values = (
                pq.read_table(handle).to_pylist()
                if shard.suffix == ".parquet"
                else [json.loads(line) for line in handle if line.strip()]
            )
        rows = [TrainingRow.model_validate(value) for value in values]
        splits = {row.split for row in rows}
        if len(splits) != 1:
            raise ValueError(f"each training shard requires one split: {name}")
        release_rows.extend(rows)
        shards[name] = TrainingShardManifest(
            split=splits.pop(),
            sha256=digest,
            row_admissions={
                row.id: TrainingAdmission(
                    admission_layer=row.admission_layer, audit_level=row.audit_level
                )
                for row in rows
            },
        )

    validate_training_rows(release_rows, store.sources(), assignments)
    version_dir: Path = store.registry_dir.parent
    manifest = TrainingManifest(
        schema_version="domain_corpus.training.v2",
        version=version_dir.name,
        shards=shards,
        audit_artifacts_sha256=dict(audit_artifacts_sha256),
    )
    destination = version_dir / "training-manifest.json"
    lock = store.training_dir.parent / "locks" / "training-manifest.lock"
    with exclusive_file(lock):
        if destination.exists():
            saved = TrainingManifest.model_validate_json(destination.read_bytes())
            if saved != manifest:
                raise ValueError(
                    "existing training manifest differs from the supplied release"
                )
        else:
            write_json_atomic(destination, manifest.model_dump(mode="json"))
    return destination
