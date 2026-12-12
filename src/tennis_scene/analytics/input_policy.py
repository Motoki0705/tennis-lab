"""Source permissions recorded with each analytics generation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from src.tennis_scene.analytics.events import (
    REFINED_SOURCE,
    coverage_status,
    frame_in_coverage,
    statistically_eligible,
    validate_contact_refinement_scope,
    validate_coverage,
)
from src.tennis_scene.analytics.metrics import (
    ANNOTATED_SEQUENCE,
    MATCH_SEQUENCE_SOURCE,
    POINT_RULE_SOURCE,
    REVIEWED_SEQUENCE,
    TERMINAL_CAUSES_BY_SOURCE,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import GT_SOURCE_KINDS
from src.tennis_scene.analytics.point_outcome.auto_point import (
    POINT_RULE_PRODUCERS,
    stored_outcome,
    stored_rule_contact_sha256,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    AUTO_ANCHOR_POLICY,
    AUTO_SCORE_SOURCE,
    AUTO_SCORE_VERSION,
    SCORE_EVIDENCE,
    reconstruct_auto_ledger,
    score_columns,
    score_configuration,
    score_evidence,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.rule_evidence import (
    resolve_rule_teams,
    serve_attempt_evidence,
    serve_number_reasons,
)
from src.tennis_scene.analytics.point_outcome.rules import ServeAttempt
from src.tennis_scene.analytics.point_outcome.scoring import POLICIES, AnchorPolicy
from src.tennis_scene.analytics.statistics_outcome_gt import OutcomeGtPolicy
from src.tennis_scene.human_annotation.project import score_rules_from_dict
from src.utils.tennis_rules import ScoringRules

INGEST_MODES = ("gt", "hybrid", "auto", ANNOTATED_SEQUENCE)
MODES = (*INGEST_MODES, REVIEWED_SEQUENCE)
SEQUENCE_MODES = (ANNOTATED_SEQUENCE, REVIEWED_SEQUENCE)
_OUTCOME_GT_FACTS = ("terminal_cause", "serve_attempt")
_UNKNOWN_SOURCE = "unknown"
_GT_TERMINAL = tuple(
    source
    for source in TERMINAL_CAUSES_BY_SOURCE
    if source not in (_UNKNOWN_SOURCE, POINT_RULE_SOURCE, MATCH_SEQUENCE_SOURCE)
)
_GT = {
    "events": ("annotation",),
    "hitter": ("rule",),
    "player_id": ("annotation",),
    "score": ("projects_json",),
    "point_winner": ("projects_json",),
    "terminal_cause": (*_GT_TERMINAL, *GT_SOURCE_KINDS),
    "line_call": ("geometry", *_GT_TERMINAL, *GT_SOURCE_KINDS),
    "serve_attempt": ("manual_confirmed", "derived_annotation_score", *GT_SOURCE_KINDS),
}
# The point state machine decides the winner, terminal cause and serve
# attempts. Score reconstruction is a separate estimator.
_AUTO: dict[str, tuple[str, ...]] = {
    "events": ("rule", "model"),
    "hitter": ("rule", "model"),
    "player_id": ("auto_link",),
    "score": (AUTO_SCORE_SOURCE,),
    "point_winner": (POINT_RULE_SOURCE,),
    "terminal_cause": (POINT_RULE_SOURCE,),
    "line_call": ("geometry",),
    "serve_attempt": (POINT_RULE_SOURCE,),
}
_SEQUENCE: dict[str, tuple[str, ...]] = {
    "events": ("annotation",),
    "hitter": ("rule",),
    "player_id": ("auto_link", "annotation"),
    "score": (MATCH_SEQUENCE_SOURCE,),
    "point_winner": (MATCH_SEQUENCE_SOURCE,),
    "terminal_cause": (MATCH_SEQUENCE_SOURCE,),
    "line_call": ("geometry",),
    "serve_attempt": (MATCH_SEQUENCE_SOURCE,),
}
SEQUENCE_ID_SOURCES = MappingProxyType({"match_default": "auto_link", "gt_id": "annotation"})


def _sequence_sources(mode: str, outcome_gt: OutcomeGtPolicy | None) -> dict[str, tuple[str, ...]]:
    if mode == ANNOTATED_SEQUENCE:
        return _SEQUENCE
    if outcome_gt is None:
        raise ValueError("Reviewed sequences require a selected outcome GT release")
    if "ai_draft" in outcome_gt.sources:
        raise ValueError("Reviewed sequences require human-reviewed outcome GT sources")
    return {
        **_SEQUENCE,
        "score": ("projects_json",),
        "point_winner": ("projects_json",),
        "terminal_cause": outcome_gt.sources,
        "serve_attempt": (MATCH_SEQUENCE_SOURCE, *outcome_gt.sources),
    }


@dataclass(frozen=True, slots=True)
class InputPolicy:
    mode: str
    sources: Mapping[str, tuple[str, ...]]
    oracle_clip_boundaries: bool
    outcome_gt: OutcomeGtPolicy | None = None
    score_anchor_policy: AnchorPolicy | None = None
    geometry_line_call_reference: bool = False
    best_estimate: bool = False

    @property
    def estimation_mode(self) -> str:
        return "best_estimate" if self.best_estimate else "strict"

    def __post_init__(self) -> None:
        if self.mode not in MODES or type(self.oracle_clip_boundaries) is not bool:
            raise ValueError("Invalid analytics mode or clip boundary provenance")
        if self.sources.keys() != _GT.keys():
            raise ValueError(f"Input policy must specify every fact: {', '.join(_GT)}")
        sequence = _sequence_sources(self.mode, self.outcome_gt) if self.mode in SEQUENCE_MODES else None
        sources = {}
        for fact, values in self.sources.items():
            if (
                self.mode == "hybrid"
                and isinstance(values, (list, tuple))
                and POINT_RULE_SOURCE in values
            ):
                raise ValueError(
                    f"Hybrid cannot select point_rule for {fact}: "
                    "each Hybrid clip uses one annotation stream"
                )
            if self.mode == "hybrid" and isinstance(values, (list, tuple)) and AUTO_SCORE_SOURCE in values:
                raise ValueError("Hybrid cannot select auto_score: score restoration requires an Auto ingest")
            allowed = (
                _GT[fact]
                if self.mode == "gt"
                else _AUTO[fact]
                if self.mode == "auto"
                else sequence[fact]
                if sequence is not None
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
        if sequence is not None and (
            self.oracle_clip_boundaries
            or self.score_anchor_policy is not None
            or len(sources["player_id"]) != 1
            or any(
                sources[fact] != tuple(sorted(expected))
                for fact, expected in sequence.items()
                if fact != "player_id"
            )
        ):
            raise ValueError("Annotated sequences require observed boundaries and one pinned identity source")
        if type(self.geometry_line_call_reference) is not bool:
            raise ValueError("geometry_line_call_reference must be a boolean")
        if type(self.best_estimate) is not bool:
            raise ValueError("best_estimate must be a boolean")
        if self.geometry_line_call_reference or self.best_estimate:
            if self.geometry_line_call_reference and self.mode != "gt":
                raise ValueError("Geometry line-call references require GT mode")
            if "geometry" not in sources["line_call"]:
                raise ValueError("Geometry line-call references require geometry in line_call sources")
        if self.score_anchor_policy not in (*POLICIES, None):
            raise ValueError("Unknown score anchor policy")
        if self.mode == "auto" and self.score_anchor_policy in ("P1", "P2"):
            raise ValueError("Auto input policy rejects confirmed score anchors (P1/P2)")
        if AUTO_SCORE_SOURCE in sources["score"] and self.score_anchor_policy != AUTO_ANCHOR_POLICY:
            raise ValueError("The auto_score source requires an explicit P0 policy")
        if self.outcome_gt is not None:
            if self.mode in ("auto", ANNOTATED_SEQUENCE):
                mode_name = "Auto" if self.mode == "auto" else self.mode
                raise ValueError(f"{mode_name} input policy rejects outcome GT")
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
        score_anchor_policy: AnchorPolicy | None = None,
        geometry_line_call_reference: bool = False,
        sequence_identity: str | None = None,
        best_estimate: bool = False,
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
            elif mode in SEQUENCE_MODES:
                if sequence_identity is None or sequence_identity not in SEQUENCE_ID_SOURCES:
                    raise ValueError("Specify the pinned annotated sequence identity condition")
                sources = {
                    **_sequence_sources(mode, outcome_gt),
                    "events": (event_source,),
                    "player_id": (SEQUENCE_ID_SOURCES[sequence_identity],),
                }
            else:
                sources = {**_AUTO, "events": (event_source,)}
        if mode == "auto" and score_anchor_policy is None and AUTO_SCORE_SOURCE in sources.get("score", ()):
            score_anchor_policy = AUTO_ANCHOR_POLICY
        return cls(mode, sources, oracle, outcome_gt, score_anchor_policy, geometry_line_call_reference, best_estimate)

    def require(self, fact: str, source: object) -> None:
        if source not in self.sources[fact]:
            raise ValueError(
                f"{self.mode} input policy rejects {fact} source {source!r}"
            )

    def to_record(self) -> dict[str, Any]:
        record = {
            "mode": self.mode,
            "sources": {fact: list(sources) for fact, sources in self.sources.items()},
            "oracle_clip_boundaries": self.oracle_clip_boundaries,
            "outcome_gt": self.outcome_gt.to_json() if self.outcome_gt else None,
        }
        if self.score_anchor_policy is not None:
            record["score_anchor_policy"] = self.score_anchor_policy
        if self.geometry_line_call_reference:
            record["geometry_line_call_reference"] = True
        if self.best_estimate:
            record["best_estimate"] = True
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> InputPolicy:
        return cls(
            record["mode"], record["sources"], record["oracle_clip_boundaries"],
            OutcomeGtPolicy.from_json(record["outcome_gt"]),
            record.get("score_anchor_policy"),
            record.get("geometry_line_call_reference", False),
            record.get("best_estimate", False),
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
    if mode in SEQUENCE_MODES or ingest_mode == ANNOTATED_SEQUENCE:
        if (
            mode not in SEQUENCE_MODES or ingest_mode != ANNOTATED_SEQUENCE
            or ingest["derived_inputs_sha256"] is None
            or ingest["projects_json_sha256"] is not None
            or ingest["manual_supplement_sha256"] is not None
        ):
            raise ValueError("Annotated sequences require their own score-reference-free ingest scope")
        if mode == REVIEWED_SEQUENCE and ingest["summary_json"].get("sequence_rules") != "bounded_single_point":
            raise ValueError("Reviewed sequences require a bounded_single_point ingest")
        return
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
        raise ValueError(f"{mode} requires an ingest with a pinned match annotation")


def _validate_rule_point(
    point: Mapping[str, Any],
    clip: Mapping[str, Any],
    prediction: Mapping[str, Any],
    stream: Mapping[str, Any],
    events: Mapping[str, Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    policy: InputPolicy,
) -> None:
    """Check that ledger facts are backed by the same covered detector output."""
    policy.require("point_winner", POINT_RULE_SOURCE)
    provenance = prediction["provenance_json"]
    evidence = point["evidence_json"]
    segment = evidence.get("segment")
    boundaries = "oracle_clip" if policy.oracle_clip_boundaries else "observed"
    inference = clip["metadata_json"].get("point_inference", {})
    if (
        stream["source_kind"] != "rule"
        or prediction["clip_id"] != point["clip_id"]
        or stream["clip_id"] != point["clip_id"]
        or prediction["point_key"] != point["point_key"]
        or prediction["match_point_key"] != point["match_point_key"]
        or prediction["estimator_version"] != provenance.get("estimator_version")
        or prediction["input_sha256"] != digest_json(provenance)
        or evidence.get("source") != POINT_RULE_SOURCE
        or inference.get("source") != POINT_RULE_SOURCE
        or inference.get("boundaries") != boundaries
        or provenance.get("boundaries") != boundaries
        or provenance.get("segment") != segment
        or any(
            provenance.get(f"stream_{key}") != stream[key]
            for key in ("producer", "producer_version", "input_sha256")
        )
        or provenance.get("coverage") != stream["coverage"]
        or (
            "unconfirmed_refinement" in provenance
            and provenance["unconfirmed_refinement"] != stream["provenance_json"].get("unconfirmed_refinement")
        )
    ):
        raise ValueError("State-machine point provenance disagrees with its rule stream")

    outcome = stored_outcome(prediction)
    terminal = outcome.terminal_frame
    if (
        not isinstance(segment, dict)
        or not 0 <= segment["start"] <= point["end_frame"] < segment["end"] <= clip["num_frames"]
        or point["start_frame"] != segment["start"]
        or point["end_frame"] != (terminal if terminal is not None else segment["end"] - 1)
        or point["terminal_cause"] != outcome.terminal_cause
        or evidence.get("server_side") != outcome.server_side
        or evidence.get("winner_side") != outcome.winner_side
        or any(
            field not in evidence or evidence[field] != getattr(outcome, field)
            for field in ("cause_detail", "confidence", "hold_reason", "cause_hold_reason")
        )
    ):
        raise ValueError("State-machine point facts disagree with the cited prediction")

    def contact(
        source_id: str, *, covered: bool = False, member: bool = False,
    ) -> Mapping[str, Any]:
        event = events.get(source_id)
        if (
            event is None
            or event["event_stream_id"] != stream["id"]
            or not segment["start"] <= event["frame"] < segment["end"]
            or (covered and not statistically_eligible(event))
            or (member and (event["point_id"] != point["id"] or event["in_point"] is not True))
        ):
            raise ValueError("State-machine evidence cites a contact outside its eligible rule stream")
        return event

    decided = outcome.winner_side is not None or outcome.terminal_cause != _UNKNOWN_SOURCE
    # A contact that corroborates a stop can lie after the stored terminal frame.
    if [
        contact(source, covered=decided)["id"] for source in outcome.evidence_event_ids
    ] != evidence.get("evidence_ball_event_ids"):
        raise ValueError("State-machine point evidence disagrees with the cited contacts")
    for role, source_id in (
        ("terminal", outcome.terminal_event_id),
        ("deciding_contact", outcome.deciding_contact_event_id),
    ):
        event_id = (
            contact(source_id, covered=True, member=True)["id"]
            if source_id is not None else None
        )
        if (
            evidence.get(f"{role}_source_event_id") != source_id
            or evidence.get(f"{role}_ball_event_id") != event_id
        ):
            raise ValueError("State-machine terminal evidence disagrees with the cited contacts")

    _validate_rule_attempts(
        point, prediction["id"], attempts, outcome.serve_attempts, segment["opening"], contact,
    )
    first_serve = (
        contact(outcome.serve_attempts[0].source_event_id)["frame"]
        if outcome.serve_attempts else None
    )
    source = outcome.winner_attribution_event_id
    winner_attribution = contact(source, covered=True, member=True)["frame"] if source else None
    if evidence.get("winner_attribution_frame") != winner_attribution:
        raise ValueError("Winner attribution frame disagrees with the rule evidence")
    teams, team_evidence = resolve_rule_teams(
        pairs, outcome.server_side, first_serve, outcome.winner_side,
        terminal if terminal is not None else winner_attribution,
    )
    if (
        any(point[field] != value for field, value in teams.items())
        or any(field not in evidence or evidence[field] != value for field, value in team_evidence.items())
    ):
        raise ValueError("State-machine scoring team disagrees with the court pair")


def _validate_rule_attempts(
    point: Mapping[str, Any],
    prediction_id: int,
    rows: Sequence[Mapping[str, Any]],
    attempts: Sequence[ServeAttempt],
    opening: str,
    contact: Callable[..., Mapping[str, Any]],
) -> None:
    message = f"Point {point['id']}: serve attempts differ from the cited prediction"
    if len(rows) != len(attempts):
        raise ValueError(message)
    for index, (row, attempt, reason) in enumerate(
        zip(
            sorted(rows, key=lambda row: row["attempt_index"]), attempts,
            serve_number_reasons(attempts, opening), strict=True,
        )
    ):
        serve = contact(attempt.source_event_id, covered=True, member=True)
        outcome = (
            contact(attempt.outcome_event_id, covered=attempt.result != "unknown")
            if attempt.outcome_event_id is not None else None
        )
        expected = serve_attempt_evidence(
            attempt, prediction_id, reason, serve["id"],
            outcome["id"] if outcome is not None else None,
        )
        if (
            row["source_kind"] != POINT_RULE_SOURCE
            or row["clip_id"] != point["clip_id"]
            or row["attempt_index"] != index
            or row["ball_event_id"] != serve["id"] or serve["kind"] != "shot"
            or row["serve_number"] != attempt.serve_number
            or row["replay_index"] != attempt.replay_index
            or row["result"] != attempt.result
            or row["fault_cause"] != attempt.fault_cause
            or row["evidence_json"] != expected
        ):
            raise ValueError(message)


def match_scoring_rules(match: Mapping[str, Any]) -> ScoringRules | None:
    """Validate an analytics match context. An empty record declares no scoring."""
    raw = match["rules_json"]
    if raw == {}:
        return None
    rules = score_rules_from_dict(raw)
    if rules.sport != match["sport_type"]:
        raise ValueError("Stored match rules disagree with the match context sport")
    return rules


def _validate_auto_scores(
    tables: Mapping[str, Sequence[dict[str, Any]]], policy: InputPolicy
) -> None:
    run = tables["ingest_runs"][0]
    summary = run["summary_json"]
    config = summary.get(SCORE_EVIDENCE)
    if config is None:
        if policy.mode == "auto" or any(
            point["score_source"] == AUTO_SCORE_SOURCE or SCORE_EVIDENCE in point["evidence_json"]
            for point in tables["points"]
        ) or any(SCORE_EVIDENCE in clip["metadata_json"] for clip in tables["clips"]):
            raise ValueError(
                "Automatic scores require a versioned reconstruction. Reingest the pinned observations."
            )
        return
    policy.require("score", AUTO_SCORE_SOURCE)
    [match] = tables["match_contexts"]
    estimator = config.get("estimator_version")
    if estimator != AUTO_SCORE_VERSION:
        raise ValueError(f"Unsupported Auto score estimator {estimator!r}. Reingest the pinned observations.")
    score_rules_from_dict(config.get("rules"))
    if (
        policy.mode != "auto"
        or config != score_configuration(match["rules_json"], match["first_server"])
        or policy.score_anchor_policy != config["anchor_policy"]
        or run["derived_inputs_sha256"] != digest_json(summary)
    ):
        raise ValueError("Score reconstruction policy or match settings disagree with the ingest")
    ledger = reconstruct_auto_ledger(
        summary, tables["clips"], tables["points"], tables["team_pair_assignments"],
    )
    for point in tables["points"]:
        state = ledger.points[point["id"]]
        if (
            any(point[key] != value for key, value in score_columns(state).items())
            or point["evidence_json"].get(SCORE_EVIDENCE) != score_evidence(state)
        ):
            raise ValueError("Automatic score disagrees with the stored rule point sequence")
    for clip in tables["clips"]:
        missing = ledger.empty_clips.get(clip["id"])
        if clip["metadata_json"].get(SCORE_EVIDENCE) != (
            score_evidence(missing) if missing is not None else None
        ):
            raise ValueError("Missing point score evidence disagrees with the Auto timeline")


def validate_inputs(
    tables: Mapping[str, Sequence[dict[str, Any]]], policy: InputPolicy
) -> None:
    """Reject a mismatched source before any derivation can use it."""
    run = tables["ingest_runs"][0]
    validate_input_scope(run, policy.mode)
    if policy.mode == REVIEWED_SEQUENCE:
        # Validate the persisted observations under their original policy before
        # projecting the selected human evidence for metrics.
        policy = InputPolicy.for_mode(
            ANNOTATED_SEQUENCE, oracle=policy.oracle_clip_boundaries,
            sources={**_SEQUENCE, "player_id": policy.sources["player_id"]},
        )
    for match in tables.get("match_contexts", ()):
        match_scoring_rules(match)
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
        if (metadata.get("input_mode") == ANNOTATED_SEQUENCE) != (policy.mode == ANNOTATED_SEQUENCE):
            raise ValueError("Clip input mode disagrees with its annotated sequence ingest")
        if policy.mode != "auto" and (
            clip["annotation_sha256"] is None or clip["scene_npz_sha256"] is None
        ):
            raise ValueError(
                f"{policy.mode} requires pinned clip annotation and scene NPZ digests"
            )
        if clip["annotation_sha256"] is not None or "annotation_provenance" in metadata:
            policy.require("events", "annotation")
        if metadata.get("human_annotation_score") is not None:
            policy.require("score", "projects_json")
        if metadata.get("manual_point_supplement") is not None:
            policy.require("terminal_cause", "manual_confirmed")
    clips = {clip["id"]: clip for clip in tables["clips"]}
    streams = {stream["id"]: stream for stream in tables["event_streams"]}
    if {stream["clip_id"] for stream in streams.values()} != clips.keys():
        raise ValueError("Clips lack versioned stream provenance. Reingest the pinned release.")
    validate_contact_refinement_scope(
        (stream.get("producer"), stream.get("producer_version"))
        for stream in streams.values()
    )
    for stream in streams.values():
        source_kind = stream["source_kind"]
        policy.require("events", source_kind)
        clip = clips[stream["clip_id"]]
        if source_kind == "rule" and stream["producer"] not in POINT_RULE_PRODUCERS:
            raise ValueError(
                f"{clip['clip_id']}: Unsupported rule stream producer {stream['producer']!r}. "
                "Reingest the pinned observations."
            )
        if stream.get("producer") == REFINED_SOURCE:
            configuration = stream.get("provenance_json", {}).get("configuration")
            if not isinstance(configuration, dict) or stream.get("producer_version") != digest_json(configuration):
                raise ValueError("Contact refinement configuration disagrees with its saved producer version")
        frames = clip["num_frames"]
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
    predictions = {row["id"]: row for row in tables["point_outcome_predictions"]}
    attempts_by_point = defaultdict(list)
    for attempt in tables["serve_attempts"]:
        policy.require("serve_attempt", attempt["source_kind"])
        attempts_by_point[attempt["point_id"]].append(attempt)
    events_by_clip: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for event in tables["ball_events"]:
        events_by_clip[event["clip_id"]][event["source_event_id"]] = event
    pairs_by_clip: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in tables["team_pair_assignments"]:
        pairs_by_clip[row["clip_id"]].append(row)
    stream_digests: dict[int, str] = {}
    for point in tables["points"]:
        attempts = attempts_by_point[point["id"]]
        if point["outcome_prediction_id"] is None:
            policy.require("score", point["score_source"])
            if point["score_source"] == AUTO_SCORE_SOURCE:
                raise ValueError("An automatic score must belong to a state-machine point")
            if point["winner_team"] is not None:
                policy.require("point_winner", point["score_source"])
            if any(attempt["source_kind"] == POINT_RULE_SOURCE for attempt in attempts):
                raise ValueError("A rule serve attempt must belong to a state-machine point")
        else:
            if point["score_source"] is not None:
                policy.require("score", point["score_source"])
            prediction = predictions.get(point["outcome_prediction_id"])
            cited = (
                streams.get(prediction["event_stream_id"])
                if prediction is not None
                else None
            )
            if prediction is None or cited is None:
                raise ValueError(
                    "A state-machine point must cite its prediction and the clip's event stream"
                )
            clip, events = clips[point["clip_id"]], events_by_clip[point["clip_id"]]
            _validate_rule_point(point, clip, prediction, cited, events, attempts,
                                 pairs_by_clip[point["clip_id"]], policy)
            stream_id = cited["id"]
            if stream_id not in stream_digests:
                stream_digests[stream_id] = stored_rule_contact_sha256(
                    cited, [row for row in events.values() if row["event_stream_id"] == stream_id],
                    clip["num_frames"], clip["fps"],
                )
            if prediction["provenance_json"].get("contacts_sha256") != stream_digests[stream_id]:
                raise ValueError("State-machine prediction disagrees with the rule stream contact digest")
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
    if policy.mode == ANNOTATED_SEQUENCE:
        condition = run["summary_json"].get("identity_condition")
        if condition not in SEQUENCE_ID_SOURCES or policy.sources["player_id"] != (
            SEQUENCE_ID_SOURCES[condition],
        ):
            raise ValueError("Annotated sequence policy disagrees with its pinned identity condition")
        if identity_pin is None:
            raise ValueError("Annotated sequences require a stored identity digest")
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
    if policy.mode != ANNOTATED_SEQUENCE:
        _validate_auto_scores(tables, policy)
