"""Source permissions recorded with each analytics generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from src.tennis_scene.analytics.metrics import (
    POINT_RULE_SOURCE,
    TERMINAL_CAUSES_BY_SOURCE,
)

MODES = ("gt", "hybrid", "auto")
_UNKNOWN_SOURCE = "unknown"
_GT_TERMINAL = tuple(
    source
    for source in TERMINAL_CAUSES_BY_SOURCE
    if source not in (_UNKNOWN_SOURCE, POINT_RULE_SOURCE)
)
_GT = {
    "events": ("annotation",),
    "hitter": ("rule",),
    "player_id": ("annotation",),
    "score": ("projects_json",),
    "point_winner": ("projects_json",),
    "terminal_cause": _GT_TERMINAL,
    "line_call": ("geometry", *_GT_TERMINAL),
    "serve_attempt": ("manual_confirmed", "derived_v4_score"),
}
# The point state machine decides the winner, terminal cause and serve
# attempts. Score reconstruction is a separate estimator.
_AUTO: dict[str, tuple[str, ...]] = {
    "events": ("rule", "model"),
    "hitter": ("rule", "model"),
    "player_id": ("auto_link",),
    "score": (),
    "point_winner": (POINT_RULE_SOURCE,),
    "terminal_cause": (POINT_RULE_SOURCE,),
    "line_call": ("geometry",),
    "serve_attempt": (POINT_RULE_SOURCE,),
}


@dataclass(frozen=True, slots=True)
class InputPolicy:
    mode: str
    sources: Mapping[str, tuple[str, ...]]
    oracle_clip_boundaries: bool

    def __post_init__(self) -> None:
        if self.mode not in MODES or type(self.oracle_clip_boundaries) is not bool:
            raise ValueError("Invalid analytics mode or clip boundary provenance")
        if self.sources.keys() != _GT.keys():
            raise ValueError(f"Input policy must specify every fact: {', '.join(_GT)}")
        sources = {}
        for fact, values in self.sources.items():
            allowed = (
                _GT[fact]
                if self.mode == "gt"
                else _AUTO[fact]
                if self.mode == "auto"
                else (*_GT[fact], *_AUTO[fact])
            )
            if (
                not isinstance(values, (list, tuple))
                or any(
                    not isinstance(value, str) or value not in allowed
                    for value in values
                )
                or len(set(values)) != len(values)
            ):
                raise ValueError(
                    f"{self.mode} input policy has forbidden {fact} sources"
                )
            sources[fact] = tuple(sorted(values))
        if len(sources["events"]) != 1:
            raise ValueError("Select one contact stream source for each generation")
        object.__setattr__(self, "sources", MappingProxyType(sources))

    @classmethod
    def for_mode(
        cls,
        mode: str,
        *,
        event_source: str = "annotation",
        oracle: bool = True,
        sources: Mapping[str, tuple[str, ...]] | None = None,
    ) -> InputPolicy:
        if sources is None:
            if mode == "hybrid":
                raise ValueError("Hybrid requires an explicit input policy")
            sources = _GT if mode == "gt" else {**_AUTO, "events": (event_source,)}
        return cls(mode, sources, oracle)

    def require(self, fact: str, source: object) -> None:
        if source not in self.sources[fact]:
            raise ValueError(
                f"{self.mode} input policy rejects {fact} source {source!r}"
            )

    def to_record(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "sources": {fact: list(sources) for fact, sources in self.sources.items()},
            "oracle_clip_boundaries": self.oracle_clip_boundaries,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> InputPolicy:
        return cls(record["mode"], record["sources"], record["oracle_clip_boundaries"])


def validate_input_scope(ingest: Mapping[str, Any], mode: str) -> None:
    ingest_mode = ingest["summary_json"].get("input_mode")
    if ingest_mode == "hybrid" and mode != "hybrid":
        raise ValueError("This ingest selected detached identities for Hybrid mode")
    if mode == "auto" and (
        ingest_mode != "auto"
        or ingest["derived_inputs_sha256"] is None
        or ingest["projects_json_sha256"] is not None
        or ingest["manual_supplement_sha256"] is not None
    ):
        raise ValueError("Auto requires a GT-free ingest scope")


def validate_inputs(
    tables: Mapping[str, Sequence[dict[str, Any]]], policy: InputPolicy
) -> None:
    """Reject a mismatched source before any derivation can use it."""
    run = tables["ingest_runs"][0]
    validate_input_scope(run, policy.mode)
    if run["projects_json_sha256"] is not None:
        policy.require("score", "projects_json")
    if run["manual_supplement_sha256"] is not None:
        # The explicit supplement can supply point bounds, assessments and attempts.
        policy.require("terminal_cause", "manual_confirmed")
        policy.require("serve_attempt", "manual_confirmed")

    for clip in tables["clips"]:
        metadata = clip["metadata_json"]
        if clip["annotation_sha256"] is not None or "annotation_provenance" in metadata:
            policy.require("events", "annotation")
        if metadata.get("clip_studio_score") is not None:
            policy.require("score", "projects_json")
        if metadata.get("manual_point_supplement") is not None:
            policy.require("terminal_cause", "manual_confirmed")
    streams = {stream["id"]: stream for stream in tables["event_streams"]}
    if run["summary_json"].get("input_mode") == "auto" and {
        stream["clip_id"] for stream in streams.values()
    } != {clip["id"] for clip in tables["clips"]}:
        raise ValueError("Auto clips must have complete stream provenance")
    for stream in streams.values():
        policy.require("events", stream["source_kind"])
    for event in tables["ball_events"]:
        source = (
            "model" if event["event_source"] == "refiner" else event["event_source"]
        )
        policy.require("events", source)
        key = event["event_stream_id"]
        if key is not None:
            stream = streams[key]
            if (stream["clip_id"], stream["source_kind"]) != (event["clip_id"], source):
                raise ValueError("Event provenance disagrees with its stream")
        elif source != "annotation":
            raise ValueError("Predicted event has no versioned stream provenance")
    predictions = {row["id"]: row for row in tables["point_outcome_predictions"]}
    for point in tables["points"]:
        if point["outcome_prediction_id"] is None:
            policy.require("score", point["score_source"])
            if point["winner_team"] is not None:
                policy.require("point_winner", point["score_source"])
        else:
            prediction = predictions.get(point["outcome_prediction_id"])
            cited = (
                streams.get(prediction["event_stream_id"])
                if prediction is not None
                else None
            )
            if (
                prediction is None
                or cited is None
                or point["clip_id"] != prediction["clip_id"]
                or cited["clip_id"] != point["clip_id"]
            ):
                raise ValueError(
                    "A state-machine point must cite its prediction and the clip's event stream"
                )
            policy.require("point_winner", POINT_RULE_SOURCE)
        if point["terminal_cause_source"] != _UNKNOWN_SOURCE:
            policy.require("terminal_cause", point["terminal_cause_source"])
        if point["error_assessment_source"] is not None:
            policy.require("terminal_cause", point["error_assessment_source"])
    for estimate in tables["shot_hitter_estimates"]:
        source = estimate["evidence_json"].get("source")
        if source is None and policy.mode != "auto":
            source = "rule"
        policy.require("hitter", source)
    identity_pin = run["summary_json"].get("identity_links_sha256")
    for table in ("player_identity_maps", "team_pair_assignments"):
        if identity_pin is not None and not tables[table]:
            raise ValueError(
                "The selected auto_link identities have not been persisted"
            )
        for row in tables[table]:
            evidence = row["evidence_json"]
            policy.require("player_id", evidence.get("source"))
            if (
                identity_pin is not None
                and evidence.get("links_sha256") != identity_pin
            ):
                raise ValueError(
                    "Persisted player identities disagree with the selected auto_link digest"
                )
            for anchor in evidence.get("anchors", ()):
                if anchor.get("projects_json_sha256") is not None:
                    policy.require("score", "projects_json")
    for attempt in tables["serve_attempts"]:
        policy.require("serve_attempt", attempt["source_kind"])
    if any(
        tables[name]
        for name in ("flight_arcs", "shot_geometry_features", "net_plane_crossings")
    ):
        policy.require("line_call", "geometry")
