"""Read one ledger using the strict, teacher or practical admission rules."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from src.tennis_scene.analytics.facts.contracts import (
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
    Scope,
)
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    PolicyDecision,
    group_fields,
    group_key,
)
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_CONFIRMATION,
)

if TYPE_CHECKING:
    from src.tennis_scene.analytics.export import Record

READING_VERSION = "analytics_fact_reading.v2"


class ReadingMode(StrEnum):
    STRICT = "strict"
    TEACHER = "teacher"
    PRACTICAL = "practical"


class AdoptionBasis(StrEnum):
    CONFIRMED = "confirmed"
    POLICY_RELAX = "policy_relax"
    ESTIMATE = "estimate"
    UNVERIFIED_ESTIMATE = "unverified_estimate"


TeacherAdoptionBasis = Literal[AdoptionBasis.CONFIRMED, AdoptionBasis.POLICY_RELAX]


@dataclass(frozen=True)
class Admission:
    policy_sha256: str | None
    policy_decision: PolicyDecision | None = None
    adoption_basis: AdoptionBasis | None = None
    reason: str | None = None

    def admits(self, mode: ReadingMode) -> bool:
        return (
            self.adoption_basis == AdoptionBasis.CONFIRMED
            or (
                self.adoption_basis == AdoptionBasis.POLICY_RELAX
                and mode != ReadingMode.STRICT
            )
            or (
                self.adoption_basis in (
                    AdoptionBasis.ESTIMATE, AdoptionBasis.UNVERIFIED_ESTIMATE
                )
                and mode == ReadingMode.PRACTICAL
            )
        )

    def to_record(self) -> Record:
        return {
            **asdict(self),
            "readings": [mode for mode in ReadingMode if self.admits(mode)],
        }


def admissions(ledger: FactLedger, policy: FactPolicy | None) -> dict[str, Admission]:
    if policy is not None and policy.training_inputs["ingest"] != ledger.input_configuration:
        raise ValueError("Policy input configuration differs from the ledger's ingest provenance")
    if policy is not None and policy.statistics_mode is not None and policy.statistics_mode != ledger.statistics_mode:
        raise ValueError("Fact policy statistics mode differs from the ledger's statistics mode")
    digest = policy.sha256 if policy is not None else None
    result = {}
    for record in ledger.records:
        if record.decision == Decision.CONFIRMED:
            admission = Admission(digest, adoption_basis=AdoptionBasis.CONFIRMED)
        elif record.decision == Decision.NOT_APPLICABLE:
            admission = Admission(digest, reason="not_applicable")
        elif policy is None:
            admission = Admission(digest, reason="policy_not_supplied")
        elif (key := group_key(record)) not in policy.decisions:
            admission = Admission(digest, reason="unknown_group")
        else:
            decision = policy.decisions[key]
            basis = None
            reason = None
            if record.prediction is None:
                reason = "missing_prediction"
            elif decision == PolicyDecision.RELAX:
                basis = AdoptionBasis.POLICY_RELAX
            elif decision == PolicyDecision.ESTIMATE:
                basis = AdoptionBasis.ESTIMATE
            elif decision is None:
                basis = AdoptionBasis.UNVERIFIED_ESTIMATE
                reason = "unmeasured_group"
            admission = Admission(digest, decision, basis, reason)
        result[record.id] = admission
    return result


def with_one_sided_outcomes(reading: FactReading, ledger: FactLedger) -> FactReading:
    """Admit the known shot results that strict rates leave out as outcome dependent.

    How often each of these routes finds a result depends on the result itself: the next
    contact shows only legal shots, a net stop only misses, and the reviewed ending only
    the last shot. A ball in the net never lands, so the line calls that remain without
    these routes contain no net error at all. A next contact does not show a legal shot
    if the review names the shot before it as the one that lost the point.
    """
    admission = Admission(
        reading.policy_sha256, adoption_basis=AdoptionBasis.UNVERIFIED_ESTIMATE,
        reason=OUTCOME_DEPENDENT_CONFIRMATION,
    )
    added = (
        AdoptedFact(row, admission) for row in ledger.records
        if row.kind == FactKind.SHOT_OUTCOME and row.prediction is not None
        and row.hold_reason == OUTCOME_DEPENDENT_CONFIRMATION
        and "disputed_by_label_ids" not in (row.metadata or {})
    )
    records = sorted((*reading.records, *added), key=lambda entry: entry.original.id)
    return replace(reading, records=tuple(records))


def unknown_groups(
    records: Iterable[FactRecord], assessed: dict[str, Admission]
) -> list[Record]:
    counts = Counter(
        (record.subject.split, group_key(record))
        for record in records
        if assessed[record.id].reason == "unknown_group"
    )
    return [
        {"split": split, **group_fields(key), "count": count}
        for (split, key), count in sorted(
            counts.items(),
            key=lambda item: (item[0][0], *item[0][1][:2], item[0][1][2] or ""),
        )
    ]


@dataclass(frozen=True)
class AdoptedFact:
    original: FactRecord
    admission: Admission

    @property
    def value(self) -> Any:
        if self.original.prediction is not None:
            return self.original.prediction.value
        return self.original.value

    def to_record(self) -> Record:
        return {
            **self.original.to_record(),
            "adopted_value": self.value,
            "policy": self.admission.to_record(),
        }


def confirmed_facts(records: Iterable[FactRecord]) -> tuple[AdoptedFact, ...]:
    """Read confirmed observations independently of the available scope metadata."""
    confirmed = Admission(None, adoption_basis=AdoptionBasis.CONFIRMED)
    return tuple(
        AdoptedFact(row, confirmed)
        for row in sorted(records, key=lambda row: row.id)
        if row.decision == Decision.CONFIRMED
    )


@dataclass(frozen=True)
class FactReading:
    scope: Scope
    mode: ReadingMode
    policy_sha256: str | None
    records: tuple[AdoptedFact, ...]
    unknown_groups: list[Record]

    def to_record(self) -> Record:
        return {
            "schema_version": READING_VERSION,
            "scope": asdict(self.scope),
            "mode": self.mode,
            "policy_sha256": self.policy_sha256,
            "diagnostics": {"unknown_groups": self.unknown_groups},
            "records": [row.to_record() for row in self.records],
        }


def read_view(
    ledger: FactLedger, mode: ReadingMode, policy: FactPolicy | None = None
) -> FactReading:
    mode = ReadingMode(mode)
    if mode == ReadingMode.STRICT and policy is None:
        return FactReading(ledger.scope, mode, None, confirmed_facts(ledger.records), [])
    if mode != ReadingMode.STRICT and policy is None:
        raise ValueError(f"The {mode} reading requires a fact policy")
    assessed = admissions(ledger, policy)
    return FactReading(
        ledger.scope,
        mode,
        policy.sha256 if policy is not None else None,
        tuple(
            AdoptedFact(row, assessed[row.id])
            for row in sorted(ledger.records, key=lambda row: row.id)
            if assessed[row.id].admits(mode)
        ),
        unknown_groups(ledger.records, assessed),
    )
