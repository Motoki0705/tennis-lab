"""Versioned records for the read-only analytics fact ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from graphlib import TopologicalSorter
from math import isfinite
from typing import Any

SCHEMA_VERSION = "analytics_facts.v1"
_SHOT_OUTCOMES = ("legal", "net_error", "out_long", "out_wide", "out_both", "other")


class FactKind(StrEnum):
    CONTACT_KIND = "contact_kind"
    CONTACT_SUBTYPE = "contact_subtype"
    CONTACT_COURT_SIDE = "contact_court_side"
    SHOT_HITTER = "shot_hitter"
    PLAYER_IDENTITY = "player_identity"
    COURT_PAIR = "court_pair"
    SCORING_TEAM = "scoring_team"
    LANDING_RESULT = "landing_result"
    LANDING_LANE = "landing_lane"
    LANDING_DEPTH = "landing_depth"
    LANDING_COURSE = "landing_course"
    FIRST_BOUNCE = "first_bounce"
    NET_CROSSING_TIME = "net_crossing_time"
    PLAYER_POSITION_ZONE = "player_position_zone"
    CONTACT_ZONE = "contact_zone"
    CONTACT_HEIGHT = "contact_height"
    OUTGOING_SPEED = "outgoing_speed"
    SHOT_OUTCOME = "shot_outcome"
    SERVE_NUMBER = "serve_number"
    SERVE_RESULT = "serve_result"
    SERVE_REPLAY_INDEX = "serve_replay_index"
    POINT_CORRESPONDENCE = "point_correspondence"
    POINT_SERVER_TEAM = "point_server_team"
    POINT_SERVER_PAIR = "point_server_pair"
    POINT_SERVER_PLAYER = "point_server_player"
    POINT_WINNER = "point_winner"
    POINT_WINNER_PAIR = "point_winner_pair"
    TERMINAL_CAUSE = "terminal_cause"
    SCORE_BEFORE = "score_before"
    SCORE_AFTER = "score_after"


class SourceKind(StrEnum):
    ANNOTATION = "annotation"
    RULE = "rule"
    MODEL = "model"
    ANNOTATION_IDENTITY = "annotation_identity"
    AUTO_LINK = "auto_link"
    COURT_PAIR = "court_pair"
    GEOMETRY = "geometry"
    GEOMETRY_OBSERVED = "geometry_observed"
    GEOMETRY_ESTIMATED = "geometry_estimated"
    PROJECTS_JSON = "projects_json"
    MANUAL_CONFIRMED = "manual_confirmed"
    DERIVED_ANNOTATION_SCORE = "derived_annotation_score"
    POINT_RULE = "point_rule"
    AUTO_SCORE = "auto_score"
    MATCH_SEQUENCE = "match_sequence"
    REVIEWED_OPENING_SERVE = "reviewed_opening_serve"
    CONTINUED_PLAY = "continued_play"
    OUTCOME_GT = "outcome_gt"
    UNKNOWN = "unknown"
    VLM = "vlm"


class Decision(StrEnum):
    CONFIRMED = "confirmed"
    HELD = "held"
    NOT_APPLICABLE = "not_applicable"


class Chain(StrEnum):
    ROOT = "root"
    INHERITED = "inherited"


class MissingPrediction(StrEnum):
    NO_CANDIDATE = "no_candidate"
    STATISTICS_RUNTIME = "prediction_requires_statistics_runtime"
    AMBIGUOUS_SAVED_CANDIDATES = "ambiguous_saved_candidates"
    AMBIGUOUS_SEQUENCE_LINK = "ambiguous_sequence_link"
    SEQUENCE_LINK_MISSING = "sequence_link_missing"
    LANDING_INPUTS_MISSING = "landing_inputs_missing"


@dataclass(frozen=True, slots=True)
class FactSource:
    table: str
    row_id: int
    kind: SourceKind
    field: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.kind, SourceKind)
            or self.row_id <= 0
            or not self.table
            or not self.field
        ):
            raise ValueError(
                "A fact source requires a table, row ID, source kind and field"
            )

    def fact_id(self, kind: FactKind) -> str:
        return f"{self.table}/{self.row_id}/{self.field}/{kind}"


@dataclass(frozen=True, slots=True)
class FactSubject:
    match_context_id: int
    clip_db_id: int
    clip_id: str
    split: str
    identity_key: str
    frame: int | None = None
    end_frame: int | None = None
    point_id: int | None = None
    match_point_key: str | None = None
    event_id: int | None = None
    source_event_id: str | None = None
    serve_attempt_id: int | None = None
    local_player_id: int | None = None


@dataclass(frozen=True, slots=True)
class Candidate:
    value: Any
    source: FactSource
    score: float | None = None
    margin: float | None = None

    def __post_init__(self) -> None:
        if self.value is None or any(
            number is not None and not isfinite(number)
            for number in (self.score, self.margin)
        ):
            raise ValueError("A candidate requires a value and finite scores")


@dataclass(frozen=True, slots=True)
class PredictionSelection:
    method: str
    tied: bool | None


@dataclass(frozen=True, slots=True)
class HoldOrigin:
    stage: str
    rule: str
    thresholds: dict[str, Any]
    observations: dict[str, Any]
    upstream_reason_codes: tuple[str, ...]
    prediction_selection: PredictionSelection | None = None

    def __post_init__(self) -> None:
        if not (self.stage and self.rule and self.observations and self.upstream_reason_codes):
            raise ValueError("A hold origin requires a stage, rule, observations and reason codes")


@dataclass(frozen=True, slots=True)
class FactRecord:
    kind: FactKind
    subject: FactSubject
    source: FactSource
    decision: Decision
    value: Any = None
    prediction: Candidate | None = None
    candidates: tuple[Candidate, ...] = ()
    hold_reason: str | None = None
    prediction_missing_reason: MissingPrediction | None = None
    exclusion_reason: str | None = None
    dependencies: tuple[str, ...] = ()
    blocking_dependencies: tuple[str, ...] = ()
    chain: Chain | None = None
    metadata: dict[str, Any] | None = None
    hold_origin: HoldOrigin | None = None
    hold_origin_missing_reason: str | None = None

    @property
    def id(self) -> str:
        return self.source.fact_id(self.kind)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, FactKind):
            raise ValueError(f"{self.id}: unknown fact kind")
        if not isinstance(self.decision, Decision):
            raise ValueError(f"{self.id}: unknown decision")
        if self.kind == FactKind.SHOT_OUTCOME and any(
            value is not None and value not in _SHOT_OUTCOMES
            for value in (
                self.value,
                self.prediction.value if self.prediction is not None else None,
                *(candidate.value for candidate in self.candidates),
            )
        ):
            raise ValueError(f"{self.id}: unsupported shot outcome")
        if self.chain is not None and not isinstance(self.chain, Chain):
            raise ValueError(f"{self.id}: unknown hold chain")
        if self.prediction_missing_reason is not None and not isinstance(
            self.prediction_missing_reason, MissingPrediction
        ):
            raise ValueError(f"{self.id}: unknown prediction missing reason")
        has_origin = self.hold_origin is not None
        missing_origin = self.hold_origin_missing_reason is not None
        if self.hold_origin_missing_reason == "":
            raise ValueError(f"{self.id}: empty missing-origin reason")
        if self.decision == Decision.HELD:
            if has_origin == missing_origin:
                raise ValueError(f"{self.id}: a hold needs an origin or a missing-origin reason")
            if self.hold_origin is not None and self.prediction is not None and self.hold_origin.prediction_selection is None:
                raise ValueError(f"{self.id}: a hold origin must explain its prediction")
        elif has_origin or missing_origin:
            raise ValueError(f"{self.id}: only a held fact can have a hold origin")
        if self.decision == Decision.CONFIRMED:
            if self.value is None or any(
                (
                    self.hold_reason,
                    self.prediction,
                    self.prediction_missing_reason,
                    self.exclusion_reason,
                    self.chain,
                    self.blocking_dependencies,
                )
            ):
                raise ValueError(f"{self.id}: invalid confirmed fact")
        elif self.decision == Decision.HELD:
            if self.value is not None or not self.hold_reason or self.exclusion_reason:
                raise ValueError(f"{self.id}: a held fact requires a hold reason")
            if (self.prediction is None) == (self.prediction_missing_reason is None):
                raise ValueError(
                    f"{self.id}: a hold needs a prediction or a missing prediction reason"
                )
            if self.prediction is not None and self.prediction not in self.candidates:
                raise ValueError(f"{self.id}: prediction is absent from candidates")
            if self.chain != (
                Chain.INHERITED if self.blocking_dependencies else Chain.ROOT
            ):
                raise ValueError(f"{self.id}: invalid hold chain")
        else:
            if (
                not self.exclusion_reason
                or self.value is not None
                or any(
                    (
                        self.hold_reason,
                        self.prediction,
                        self.prediction_missing_reason,
                        self.candidates,
                        self.chain,
                        self.blocking_dependencies,
                    )
                )
            ):
                raise ValueError(
                    f"{self.id}: an out-of-scope fact requires an exclusion reason"
                )
        if not set(self.blocking_dependencies) <= set(self.dependencies):
            raise ValueError(f"{self.id}: blockers must be listed among dependencies")

    def to_record(self, *, include_hold_origin: bool = True) -> dict[str, Any]:
        result = {"id": self.id, **asdict(self)}
        for key in ("hold_origin", "hold_origin_missing_reason"):
            if result[key] is None or not include_hold_origin:
                result.pop(key)
        return result


@dataclass(frozen=True, slots=True)
class Scope:
    owner_team_id: int
    ingest_run_id: int
    match_context_id: int | None


@dataclass(frozen=True, slots=True)
class FactLedger:
    scope: Scope
    records: tuple[FactRecord, ...]
    input_configuration: dict[str, Any] | None = None
    statistics_mode: str | None = None

    def __post_init__(self) -> None:
        by_id = {record.id: record for record in self.records}
        if len(by_id) != len(self.records):
            raise ValueError("Fact records must have unique IDs")
        for record in self.records:
            if not set(record.dependencies) <= by_id.keys():
                raise ValueError(f"{record.id}: dependency is outside the ledger")
            if any(
                by_id[key].decision != Decision.HELD
                for key in record.blocking_dependencies
            ):
                raise ValueError(f"{record.id}: every blocker must be a held record")
        # An inherited hold has at least one held dependency. Acyclic edges
        # therefore guarantee that every chain reaches a root in this ledger.
        tuple(
            TopologicalSorter(
                {record.id: record.dependencies for record in self.records}
            ).static_order()
        )

    def to_record(self, *, include_hold_origin: bool = True) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "scope": asdict(self.scope),
            "records": [
                record.to_record(include_hold_origin=include_hold_origin)
                for record in sorted(self.records, key=lambda item: item.id)
            ],
        }
