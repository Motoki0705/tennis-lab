"""Source permissions recorded with each analytics generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from src.tennis_scene.analytics.events import (
    coverage_status,
    frame_in_coverage,
    statistically_eligible,
    validate_coverage,
)
from src.tennis_scene.analytics.metrics import TERMINAL_CAUSES_BY_SOURCE
from src.tennis_scene.analytics.outcome_gt.vocabulary import GT_SOURCE_KINDS
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy

MODES = ("gt", "hybrid", "auto")
_OUTCOME_GT_FACTS = ("terminal_cause", "serve_attempt")
_UNKNOWN_SOURCE = "unknown"
_GT_TERMINAL = tuple(
    source for source in TERMINAL_CAUSES_BY_SOURCE if source != _UNKNOWN_SOURCE
)
_GT = {
    "events": ("annotation",),
    "hitter": ("rule",),
    "player_id": ("annotation",),
    "score": ("projects_json",),
    "terminal_cause": (*_GT_TERMINAL, *GT_SOURCE_KINDS),
    "line_call": ("geometry", *_GT_TERMINAL, *GT_SOURCE_KINDS),
    "serve_attempt": ("manual_confirmed", "derived_v4_score", *GT_SOURCE_KINDS),
}
_AUTO: dict[str, tuple[str, ...]] = {
    "events": ("rule", "model"),
    "hitter": ("rule", "model"),
    "player_id": ("auto_link",),
    "score": (),
    "terminal_cause": (),
    "line_call": ("geometry",),
    "serve_attempt": (),
}


@dataclass(frozen=True, slots=True)
class InputPolicy:
    mode: str
    sources: Mapping[str, tuple[str, ...]]
    oracle_clip_boundaries: bool
    outcome_gt: OutcomeGtPolicy | None = None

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
        if self.outcome_gt is not None:
            if self.mode == "auto":
                raise ValueError("Auto input policy rejects outcome GT")
            for source in self.outcome_gt.sources:
                if not any(source in sources[fact] for fact in _OUTCOME_GT_FACTS):
                    raise ValueError(
                        f"{self.mode} input policy rejects outcome GT source {source!r}"
                    )
        object.__setattr__(self, "sources", MappingProxyType(sources))

    @classmethod
    def for_mode(
        cls,
        mode: str,
        *,
        event_source: str = "annotation",
        oracle: bool = True,
        sources: Mapping[str, tuple[str, ...]] | None = None,
        outcome_gt: OutcomeGtPolicy | None = None,
    ) -> InputPolicy:
        if sources is None:
            if mode == "hybrid":
                raise ValueError("Hybrid requires an explicit input policy")
            if mode == "gt":
                selected = outcome_gt.sources if outcome_gt is not None else ()
                sources = {
                    fact: tuple(
                        source for source in allowed
                        if source not in GT_SOURCE_KINDS or source in selected
                    )
                    for fact, allowed in _GT.items()
                }
            else:
                sources = {**_AUTO, "events": (event_source,)}
        return cls(mode, sources, oracle, outcome_gt)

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
            "outcome_gt": self.outcome_gt.to_json() if self.outcome_gt else None,
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> InputPolicy:
        return cls(
            record["mode"], record["sources"], record["oracle_clip_boundaries"],
            OutcomeGtPolicy.from_json(record["outcome_gt"]),
        )


def snapshot_policy(filters: Mapping[str, Any]) -> InputPolicy:
    record = filters.get("input_policy")
    if not isinstance(record, dict):
        raise ValueError("Metric snapshot requires a recorded input policy")
    policy = InputPolicy.from_record(record)
    if filters.get("mode") != policy.mode:
        raise ValueError("Metric snapshot mode disagrees with its input policy")
    return policy


def validate_input_scope(ingest: Mapping[str, Any], mode: str) -> None:
    ingest_mode = ingest["summary_json"].get("input_mode", "gt")
    if ingest_mode == "hybrid" and mode != "hybrid":
        raise ValueError("This ingest selected detached identities for Hybrid mode")
    if mode == "auto" and (
        ingest_mode != "auto"
        or ingest["derived_inputs_sha256"] is None
        or ingest["projects_json_sha256"] is not None
        or ingest["manual_supplement_sha256"] is not None
    ):
        raise ValueError("Auto requires a GT-free ingest scope")
    if mode != "auto" and (
        ingest_mode == "auto" or ingest["projects_json_sha256"] is None
    ):
        raise ValueError(f"{mode} requires an ingest with a pinned projects.json")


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
        if (metadata.get("input_mode") == "auto") != (policy.mode == "auto"):
            raise ValueError("Clip input mode disagrees with its ingest")
        if policy.mode != "auto" and (
            clip["annotation_sha256"] is None or clip["scene_npz_sha256"] is None
        ):
            raise ValueError(
                f"{policy.mode} requires pinned clip annotation and scene NPZ digests"
            )
        if clip["annotation_sha256"] is not None or "annotation_provenance" in metadata:
            policy.require("events", "annotation")
        if metadata.get("clip_studio_score") is not None:
            policy.require("score", "projects_json")
        if metadata.get("manual_point_supplement") is not None:
            policy.require("terminal_cause", "manual_confirmed")
    clip_frames = {clip["id"]: clip["num_frames"] for clip in tables["clips"]}
    streams = {stream["id"]: stream for stream in tables["event_streams"]}
    if {stream["clip_id"] for stream in streams.values()} != clip_frames.keys():
        raise ValueError("Clips lack versioned stream provenance. Reingest the pinned release.")
    for stream in streams.values():
        policy.require("events", stream["source_kind"])
        frames = clip_frames[stream["clip_id"]]
        validate_coverage(stream["coverage"], frames)
        if stream["status"] != coverage_status(stream["coverage"], frames):
            raise ValueError("Event stream status disagrees with its coverage")
    for event in tables["ball_events"]:
        source = (
            "model" if event["event_source"] == "refiner" else event["event_source"]
        )
        policy.require("events", source)
        event_stream = streams.get(event["event_stream_id"])
        if event_stream is None:
            raise ValueError(
                "Event has no versioned stream provenance. Reingest the pinned release."
            )
        if (event_stream["clip_id"], event_stream["source_kind"]) != (event["clip_id"], source):
            raise ValueError("Event provenance disagrees with its stream")
        eligible = statistically_eligible(event)
        if (
            source != "annotation"
            and eligible
            and not frame_in_coverage(event["frame"], event_stream["coverage"])
        ):
            raise ValueError("Eligible event is outside stream coverage. Reingest the pinned release.")
    if policy.mode == "auto" and tables["points"]:
        raise ValueError(
            "Auto point ledger inputs require the state-machine integration"
        )
    for point in tables["points"]:
        policy.require("score", point["score_source"])
        if point["terminal_cause_source"] != _UNKNOWN_SOURCE:
            policy.require("terminal_cause", point["terminal_cause_source"])
        if point["error_assessment_source"] is not None:
            policy.require("terminal_cause", point["error_assessment_source"])
    for estimate in tables["shot_hitter_estimates"]:
        source = estimate["evidence_json"].get("source")
        if source is None:
            raise ValueError(
                f"{policy.mode} input policy rejects hitter source None. "
                "Reingest the pinned release and rerun analytics hitter."
            )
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
