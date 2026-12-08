"""Reserve the benchmark's test comparison in PostgreSQL before scoring."""

from __future__ import annotations

from dataclasses import dataclass, replace

from sqlalchemy import Engine, update
from sqlalchemy.dialects.postgresql import insert

from src.tennis_scene.analytics.db.models import FactTestScoreReceipt
from src.tennis_scene.analytics.export import Record, json_export_sha256
from src.tennis_scene.analytics.facts.contracts import FactKind, FactLedger
from src.tennis_scene.analytics.facts.policy import FactPolicy

_TABLE = FactTestScoreReceipt.__table__
_QA_EXTENSION = frozenset(
    (
        FactKind.CONTACT_COURT_SIDE,
        FactKind.FIRST_BOUNCE,
        FactKind.NET_CROSSING_TIME,
        FactKind.PLAYER_POSITION_ZONE,
    )
)


def ledger_for_test_policy(
    ledger: FactLedger, pinned_sha256: str | None
) -> tuple[FactLedger, str]:
    """Keep the scoring population of policies frozen before the QA extension."""
    digest = json_export_sha256(ledger.to_record())
    if pinned_sha256 is None or digest == pinned_sha256:
        return ledger, digest
    # An origin is additional evidence for the same facts and decisions.
    if json_export_sha256(ledger.to_record(include_hold_origin=False)) == pinned_sha256:
        return ledger, pinned_sha256
    before_qa = replace(
        ledger,
        records=tuple(row for row in ledger.records if row.kind not in _QA_EXTENSION),
    )
    for include_origin in (True, False):
        before_qa_digest = json_export_sha256(
            before_qa.to_record(include_hold_origin=include_origin)
        )
        if before_qa_digest == pinned_sha256:
            return before_qa, before_qa_digest
    return ledger, digest


@dataclass(frozen=True)
class TestScoringReceipt:
    engine: Engine
    benchmark: str
    input_mode: str
    reservation: Record

    @classmethod
    def reserve(
        cls,
        engine: Engine,
        policy: FactPolicy,
        requested_sha256: str,
        scope: Record,
        inputs: Record,
    ) -> TestScoringReceipt:
        if requested_sha256 != policy.sha256:
            raise ValueError(
                "--score-test SHA-256 differs from the supplied policy file"
            )
        if (scope, inputs) != (policy.training_scope, policy.training_inputs):
            raise ValueError(
                "Test scoring requires the scope and inputs pinned by the policy"
            )
        benchmark = inputs["ingest"]["benchmark_sha256"]
        mode = policy.input_mode
        record = {
            "schema_version": "analytics_fact_test_scoring.v2",
            "status": "reserved",
            "policy_sha256": policy.sha256,
            "scope": scope,
            "inputs": inputs,
        }
        with engine.begin() as connection:
            reserved = connection.execute(
                insert(_TABLE)
                .values(benchmark_sha256=benchmark, input_mode=mode, receipt=record)
                .on_conflict_do_nothing(
                    index_elements=[_TABLE.c.benchmark_sha256, _TABLE.c.input_mode]
                )
                .returning(_TABLE.c.benchmark_sha256)
            ).scalar_one_or_none()
        if reserved is None:
            raise ValueError(
                f"Test scoring has already been reserved or completed for {benchmark}/{mode}"
            )
        return cls(engine, benchmark, mode, record)

    def complete(self, audit: Record, comparison: Record, audit_sha256: str) -> None:
        result = {
            **self.reservation,
            "status": "completed",
            "results": {
                "audit_sha256": audit_sha256,
                "audit_groups": [
                    row for row in audit["groups"] if row["split"] == "test"
                ],
                "held_prediction_groups": [
                    row
                    for row in audit["held_prediction_groups"]
                    if row["split"] == "test"
                ],
                "readings": [
                    row for row in comparison["groups"] if row["split"] == "test"
                ],
            },
        }
        with self.engine.begin() as connection:
            completed = connection.execute(
                update(_TABLE)
                .where(
                    _TABLE.c.benchmark_sha256 == self.benchmark,
                    _TABLE.c.input_mode == self.input_mode,
                    _TABLE.c.receipt == self.reservation,
                )
                .values(receipt=result)
                .returning(_TABLE.c.benchmark_sha256)
            ).scalar_one_or_none()
            if completed is None:
                raise ValueError(
                    "The test scoring reservation changed before completion"
                )
