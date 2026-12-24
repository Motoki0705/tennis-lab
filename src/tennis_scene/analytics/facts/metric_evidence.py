"""Versioned point estimates stored beside the strict metric evidence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isclose, isfinite
from typing import Any, Literal, Self, get_args

PracticalVersion = Literal["ledger_practical.v2", "practical.v1"]
PRACTICAL_VERSION: PracticalVersion = "ledger_practical.v2"
PracticalSource = Literal[
    "outcome_dependent",
    "inferred_winner",
    "most_likely_path",
    "observed_landing",
    "estimated_landing",
    "nominal_line_call",
    "nearest_bin",
    "estimated_measurement",
    "policy_relax",
    "measured_estimate",
    "unverified_estimate",
]
_PRACTICAL_VERSIONS = get_args(PracticalVersion)
_PRACTICAL_SOURCES = get_args(PracticalSource)
_LEGACY_ONLY_SOURCES = frozenset(("outcome_dependent", "most_likely_path"))


@dataclass(frozen=True)
class PracticalEstimate:
    version: PracticalVersion
    value: float | None
    numerator: int
    denominator: int
    candidate_count: int
    unknown_count: int
    estimated_count: int
    by_source: dict[PracticalSource, int]
    measurement_sum: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    unresolved_point_count: int | None = None

    def to_record(self) -> dict[str, Any]:
        # Reports hold one estimate per cell, so avoid the deep copy of ``asdict``.
        record = {**vars(self), "by_source": dict(self.by_source)}
        for field in ("lower_bound", "upper_bound", "unresolved_point_count"):
            if record[field] is None:
                del record[field]
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Self:
        try:
            return cls(**record)
        except TypeError as error:
            raise ValueError("Invalid practical estimate fields") from error

    def validate(self, value_kind: str) -> None:
        counts = (
            self.numerator, self.denominator, self.candidate_count,
            self.unknown_count, self.estimated_count,
        )
        if (
            self.version not in _PRACTICAL_VERSIONS
            or any(type(count) is not int or count < 0 for count in counts)
            or not 0 <= self.estimated_count <= self.denominator
            or self.denominator + self.unknown_count > self.candidate_count
            or (value_kind in ("rate", "mean") and self.numerator > self.denominator)
            or (value_kind == "mean" and self.numerator != self.denominator)
            or not isinstance(self.by_source, dict)
            or any(
                source not in _PRACTICAL_SOURCES
                or (self.version == PRACTICAL_VERSION and source in _LEGACY_ONLY_SOURCES)
                or type(count) is not int or not 0 < count <= self.estimated_count
                for source, count in self.by_source.items()
            )
            or sum(self.by_source.values()) < self.estimated_count
        ):
            raise ValueError("Invalid practical estimate population or sources")
        total = self.measurement_sum
        if value_kind == "mean" and self.denominator:
            if total is None or type(total) not in (float, int) or not isfinite(total):
                raise ValueError("Practical means require a finite sum")
        elif total is not None:
            raise ValueError("Unexpected practical measurement sum")
        expected = practical_value(value_kind, self.numerator, self.denominator, total)
        if expected is None:
            if self.value is not None or self.numerator:
                raise ValueError("An empty practical population requires a null value")
        elif self.value is None or type(self.value) not in (float, int) or not isclose(
            self.value, expected, rel_tol=1e-12
        ):
            raise ValueError("Practical value disagrees with its counts")


def practical_value(
    value_kind: str, numerator: int, denominator: int, total: float | None
) -> float | None:
    if denominator == 0:
        return None
    if total is not None:
        return total / denominator
    return numerator / denominator if value_kind == "rate" else float(numerator)
