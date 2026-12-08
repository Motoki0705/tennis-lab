"""Rename the persisted annotation vocabulary on existing analytics databases."""

import json
import re
from hashlib import sha256
from typing import Any

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

revision = "0017_annotation_names"
down_revision = "0016_outcome_gt_generations"
branch_labels = None
depends_on = None

_NAMES = {
    "v4_manifest_sha256": "match_manifest_sha256",
    "v4_sha256sums_sha256": "match_sha256sums_sha256",
    "adopted_in_v4": "adopted",
    "excluded_in_v4": "excluded_by_annotation",
    "v4_not_adopted": "unadopted_annotation",
    "v4_point_eligibility": "annotation_in_point",
    "v4_subtype": "annotation_subtype",
    "v4_detailed_annotation": "detailed_annotation",
    "derived_v4_score": "derived_annotation_score",
    "terminal_v4_evidence": "terminal_annotation_evidence",
    "conflicting_v4_terminal_labels": "conflicting_annotated_terminal_labels",
    "oracle_v4": "annotation_oracle",
    "v4_contact": "annotated_contact",
    "outcome_gt_v2": "reviewed_outcome_gt",
}
_COLUMNS = (
    ("ingest_runs", "v4_manifest_sha256", "ck_ingest_runs_v4_manifest_sha256", "ck_ingest_runs_match_manifest_sha256"),
    ("ball_events", "adopted_in_v4", "ck_ball_events_v4_adoption_source", "ck_ball_events_adoption_source"),
)
_VALUES = (
    ("event_streams", "producer", "v4_detailed_annotation"),
    ("points", "terminal_cause_source", "derived_v4_score"),
    ("serve_attempts", "source_kind", "derived_v4_score"),
    ("point_outcome_predictions", "input_mode", "oracle_v4"),
)
_CHECKS = (
    ("points", "ck_points_terminal_cause_provenance", "derived_v4_score"),
    ("point_outcome_predictions", "ck_point_outcome_predictions_input_mode", "oracle_v4"),
)
_HISTORICAL_CHECKS = (
    (
        "ball_events",
        "ck_ball_events_stream_eligibility",
        "event_stream_id IS NOT NULL AND statistical_eligible IS NOT NULL",
    ),
    (
        "shot_hitter_estimates",
        "ck_shot_hitter_estimates_source",
        "coalesce(evidence_json->>'source' IN ('rule', 'model'), false)",
    ),
    ("metric_snapshots", "ck_metric_snapshots_new_snapshots_active", "NOT archived"),
)
_SNAPSHOTS = sa.table("metric_snapshots", sa.column("id"), sa.column("filters", JSONB))
_POLICY_HISTORY = "annotation_policy_history"
_VERSION_TABLE = sa.table(
    "alembic_version", sa.column("version_num"), sa.column(_POLICY_HISTORY, JSONB)
)
_PAYLOADS = (
    ("ingest_runs", ("id",), ("summary_json",)),
    ("clips", ("id",), ("metadata_json",)),
    ("ball_events", ("id",), ("provenance_json",)),
    ("event_streams", ("id",), ("provenance_json",)),
    ("points", ("id",), ("evidence_json",)),
    ("serve_attempts", ("id",), ("evidence_json",)),
    ("shot_hitter_estimates", ("id",), ("evidence_json",)),
    ("player_identity_maps", ("id",), ("evidence_json",)),
    ("team_pair_assignments", ("id",), ("evidence_json",)),
    ("point_outcome_predictions", ("id",), ("provenance_json", "evidence_json")),
    ("point_score_predictions", ("id",), ("provenance_json", "evidence_json")),
    ("metric_snapshots", ("id",), ("filters", "excluded_by_reason")),
    ("published_match_summaries", ("match_context_id",), ("summary",)),
    ("fact_test_score_receipts", ("benchmark_sha256", "input_mode"), ("receipt",)),
)


def _identifier(value: str, names: dict[str, str], subtype_prefix: str) -> str:
    if value.startswith(subtype_prefix + "."):
        return names[subtype_prefix] + value[len(subtype_prefix):]
    return names.get(value, value)


def _rename_json(value: Any, names: dict[str, str], subtype_prefix: str) -> Any:
    if isinstance(value, dict):
        fields = {
            _identifier(key, names, subtype_prefix): _rename_json(item, names, subtype_prefix)
            for key, item in value.items()
        }
        if len(fields) != len(value):
            raise CommandError("Annotation names collide in a saved JSON object")
        return fields
    if isinstance(value, list):
        return [_rename_json(item, names, subtype_prefix) for item in value]
    if isinstance(value, str):
        return _identifier(value, names, subtype_prefix)
    return value


def _rename_payloads(bind: sa.Connection, names: dict[str, str], subtype_prefix: str) -> None:
    pattern = '"(' + "|".join(re.escape(name) for name in names) + r')("|\.)'
    for table_name, keys, payloads in _PAYLOADS:
        table = sa.table(
            table_name, *(sa.column(key) for key in keys),
            *(sa.column(field, JSONB) for field in payloads),
        )
        fields = [table.c[field] for field in payloads]
        rows = bind.execute(
            sa.select(*(table.c[key] for key in keys), *fields)
            .where(sa.or_(*(field.cast(sa.Text).op("~")(pattern) for field in fields)))
        ).mappings()
        for row in rows:
            changes = {
                field: value for field in payloads
                if (value := _rename_json(row[field], names, subtype_prefix)) != row[field]
            }
            if changes:
                bind.execute(
                    table.update().where(*(table.c[key] == row[key] for key in keys))
                    .values(**changes)
                )


def _rename_fact_policies(
    bind: sa.Connection, names: dict[str, str], subtype_prefix: str,
) -> dict[str, Any]:
    filters = _SNAPSHOTS.c.filters
    payload = filters["fact_policy"].astext
    history = {}
    for original in bind.scalars(sa.select(payload).where(payload.is_not(None)).distinct()):
        original_bytes = original.encode("utf-8")
        previous = json.loads(original_bytes)
        renamed = _rename_json(previous, names, subtype_prefix)
        if renamed == previous:
            continue
        old_sha = sha256(original_bytes).hexdigest()
        encoded = json.dumps(renamed, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        new_sha = sha256(encoded.encode()).hexdigest()
        digest_rows = bind.scalars(
            _SNAPSHOTS.update()
            .where(filters["fact_policy_sha256"].astext == old_sha)
            .values(filters=filters.op("||")(
                sa.cast({"fact_policy_sha256": new_sha}, JSONB)
            )).returning(_SNAPSHOTS.c.id)
        ).all()
        document_rows = bind.scalars(
            _SNAPSHOTS.update().where(payload == original)
            .values(filters=filters.op("||")(sa.cast({"fact_policy": encoded}, JSONB)))
            .returning(_SNAPSHOTS.c.id)
        ).all()
        history[old_sha] = {
            "document": original, "digest_rows": digest_rows, "document_rows": document_rows,
        }
    return history


def _restore_fact_policies(bind: sa.Connection, history: dict[str, Any]) -> None:
    filters = _SNAPSHOTS.c.filters
    for original_digest, entry in history.items():
        for ids, values in (
            (entry["digest_rows"], {"fact_policy_sha256": original_digest}),
            (entry["document_rows"], {"fact_policy": entry["document"]}),
        ):
            bind.execute(
                _SNAPSHOTS.update().where(
                    _SNAPSHOTS.c.id == sa.any_(sa.literal(ids, ARRAY(sa.BigInteger())))
                )
                .values(filters=filters.op("||")(sa.cast(values, JSONB)))
            )


def _rename(*, upgrade: bool) -> None:
    bind = op.get_bind()
    names = _NAMES if upgrade else {new: old for old, new in _NAMES.items()}
    for table_name, old, check, renamed_check in _COLUMNS:
        new = _NAMES[old]
        column, target = (old, new) if upgrade else (new, old)
        source_check, target_check = (check, renamed_check) if upgrade else (renamed_check, check)
        op.alter_column(table_name, column, new_column_name=target)
        op.execute(f"ALTER TABLE {table_name} RENAME CONSTRAINT {source_check} TO {target_check}")

    checks = []
    for table_name, name, token in _CHECKS:
        source = token if upgrade else _NAMES[token]
        constraints = sa.inspect(bind).get_check_constraints(table_name)
        condition = next(check["sqltext"] for check in constraints if check["name"] == name)
        if repr(source) not in condition:
            raise CommandError(f"Expected annotation vocabulary in {name}")
        checks.append((table_name, name, condition.replace(repr(source), repr(names[source]))))
        op.drop_constraint(op.f(name), table_name, type_="check")

    for table_name, column, token in _VALUES:
        source = token if upgrade else _NAMES[token]
        table = sa.table(table_name, sa.column(column))
        bind.execute(table.update().where(table.c[column] == source).values({column: names[source]}))
    for table_name, name, condition in checks:
        op.create_check_constraint(op.f(name), table_name, condition)

    # These checks also reject updates to historical rows. Keep the rows and
    # restore the checks for subsequent writes in the same transaction.
    for table_name, check, _ in _HISTORICAL_CHECKS:
        op.drop_constraint(op.f(check), table_name, type_="check")
    subtype_prefix = "v4_subtype" if upgrade else _NAMES["v4_subtype"]
    _rename_payloads(bind, names, subtype_prefix)
    history = _rename_fact_policies(bind, names, subtype_prefix)
    if upgrade:
        # Migration metadata keeps the exact prior strings and row associations
        # even when different original documents produce the same renamed digest.
        op.add_column("alembic_version", sa.Column(_POLICY_HISTORY, JSONB))
        bind.execute(
            _VERSION_TABLE.update().where(_VERSION_TABLE.c.version_num == down_revision)
            .values({_POLICY_HISTORY: history})
        )
    else:
        previous = bind.execute(
            sa.select(_VERSION_TABLE.c[_POLICY_HISTORY])
            .where(_VERSION_TABLE.c.version_num == revision)
        ).scalar_one()
        _restore_fact_policies(bind, previous)
        op.drop_column("alembic_version", _POLICY_HISTORY)
    for table_name, check, condition in _HISTORICAL_CHECKS:
        op.create_check_constraint(op.f(check), table_name, condition, postgresql_not_valid=True)


def upgrade() -> None:
    _rename(upgrade=True)


def downgrade() -> None:
    _rename(upgrade=False)
