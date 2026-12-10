"""Build non-persisted evaluation scopes from one selected contact stream."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.comparison.inputs import (
    FrozenRelease,
    clip_ids,
    clip_translation,
    rekey_clip_rows,
)
from src.tennis_scene.analytics.facts.contracts import Scope
from src.tennis_scene.analytics.facts.reader import project_facts
from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.identity.attribution import derive_shot_attributions
from src.tennis_scene.analytics.ingest.auto import AutoSettings
from src.tennis_scene.analytics.input_policy import InputPolicy
from src.tennis_scene.analytics.metrics import POINT_RULE_SOURCE
from src.tennis_scene.analytics.point_outcome.auto_point import (
    PointSegment,
    stored_outcome,
)
from src.tennis_scene.analytics.point_outcome.auto_score import (
    AUTO_SCORE_VERSION,
    SCORE_EVIDENCE,
    CandidateScoreState,
    reconstruct_auto_ledger,
    score_columns,
    score_configuration,
    score_evidence,
)
from src.tennis_scene.analytics.point_outcome.inputs import (
    digest_json,
    read_observations,
)
from src.tennis_scene.analytics.point_outcome.rule_evidence import (
    resolve_rule_teams,
    serve_attempt_evidence,
    serve_number_reasons,
)
from src.tennis_scene.analytics.point_outcome.rules import PointOutcome, predict_point
from src.tennis_scene.analytics.point_outcome.score_candidates import (
    reconstruct_score_candidates,
)
from src.tennis_scene.analytics.point_outcome.scoring import ScoreInput
from src.tennis_scene.analytics.profiles import resolve_profile
from src.tennis_scene.analytics.statistics_attribution import Row, Tables, group_rows
from src.tennis_scene.analytics.statistics_inputs import (
    StatisticsInput,
    statistics_input,
)
from src.tennis_scene.human_annotation.project import count_from_dict


@dataclass(frozen=True)
class SubstitutionPolicy:
    events: Literal["annotation", "rule"]
    player_id: Literal["annotation", "auto_link"]
    line_call: Literal["reference", "geometry"]
    point_result: Literal["reference", "point_rule"]
    score: Literal["projects_json", "auto_score"]

    def __post_init__(self) -> None:
        if (
            self.events not in ("annotation", "rule")
            or self.player_id not in ("annotation", "auto_link")
            or self.line_call not in ("reference", "geometry")
            or self.point_result not in ("reference", "point_rule")
            or self.score not in ("projects_json", "auto_score")
        ):
            raise ValueError("Unknown component source in the substitution policy")
        if self.score == "projects_json" and self.point_result != "reference":
            raise ValueError(
                "Confirmed scores require the matching confirmed point results"
            )

    def to_record(self, gt_policy: InputPolicy) -> Row:
        return {
            "events": self.events,
            "hitter": {"source": "rule", "events": self.events},
            "player_id": self.player_id,
            "team_anchor": "match_settings"
            if self.player_id == "auto_link"
            else "projects_json",
            "line_call": {
                "sources": list(gt_policy.sources["line_call"])
                if self.line_call == "reference"
                else ["geometry"],
                "reference_contacts_matched_to": self.events
                if self.line_call == "reference"
                else None,
            },
            "point_result": (
                {
                    fact: list(gt_policy.sources[fact])
                    for fact in ("point_winner", "terminal_cause", "serve_attempt")
                }
                if self.point_result == "reference"
                else {
                    "source": POINT_RULE_SOURCE,
                    "events": self.events,
                    "side_mapping": self.player_id,
                }
            ),
            "score": {
                "source": self.score,
                "anchor_policy": "P0" if self.score == "auto_score" else None,
                "estimator_version": AUTO_SCORE_VERSION
                if self.score == "auto_score"
                else None,
            },
            "outcome_gt": gt_policy.to_record()["outcome_gt"]
            if "reference" in (self.line_call, self.point_result)
            else None,
            "oracle_clip_boundaries": True,
        }


REFERENCE = SubstitutionPolicy(
    "annotation", "annotation", "reference", "reference", "projects_json"
)
AUTOMATIC = SubstitutionPolicy(
    "rule", "auto_link", "geometry", "point_rule", "auto_score"
)


def substitution_paths() -> dict[str, list[tuple[str, SubstitutionPolicy]]]:
    # Replay P0 with confirmed winners before using state-machine winners in the
    # forward path. Restore the confirmed ledger after restoring its outcomes.
    def path(
        start: SubstitutionPolicy, target: SubstitutionPolicy, order: Sequence[str]
    ) -> list[tuple[str, SubstitutionPolicy]]:
        steps = [("baseline", start)]
        for part in order:
            start = replace(start, **{part: getattr(target, part)})
            steps.append((part, start))
        return steps

    return {
        "gt_to_auto": path(
            REFERENCE,
            AUTOMATIC,
            ("score", "events", "player_id", "line_call", "point_result"),
        ),
        "auto_to_gt": path(
            AUTOMATIC,
            REFERENCE,
            ("events", "player_id", "line_call", "point_result", "score"),
        ),
    }


@dataclass(frozen=True)
class AnnotatedReplay:
    outcome: PointOutcome
    provenance: Row


def replay_annotation(
    release: FrozenRelease, gt: Tables, auto: Tables, settings: AutoSettings
) -> dict[str, AnnotatedReplay]:
    """Run the existing annotation_oracle state machine with the exact selected annotation rows."""
    auto_clips = {clip["clip_id"]: clip for clip in auto["clips"]}
    events = group_rows(gt["ball_events"], "clip_id")
    streams = {row["clip_id"]: row for row in gt["event_streams"]}
    [match] = gt["match_contexts"]
    profile = resolve_profile(
        dataset_id=match["dataset_id"], sport_type=match["sport_type"]
    )
    result = {}
    for clip in gt["clips"]:
        name = clip["clip_id"]
        stream = streams[clip["id"]]
        observed = read_observations(
            release.root, release.rows[name], with_players=True
        )
        if (
            observed.assembly_sha256
            != auto_clips[name]["metadata_json"]["scene_assembly"]["sha256"]
        ):
            raise ValueError(
                f"{name}: annotation and rule inputs do not share the pinned observations"
            )
        if (
            stream["input_sha256"]
            != release.rows[name]["ball_events"]["component"]["sha256"]
        ):
            raise ValueError(
                f"{name}: annotation stream differs from the pinned event component"
            )
        contacts = tuple(
            GeometryEvent(
                event["source_event_id"],
                event["frame"],
                event["kind"],
                event["subtype"],
                event["frame_uncertainty"],
                event["court_side"] or 0,
                event["status"],
                in_point=event["in_point"],
                excluded_reason=event["excluded_reason"],
            )
            for event in events[clip["id"]]
        )
        dead_ball = frozenset(
            row["source_event_id"]
            for row in events[clip["id"]]
            if not row["adopted"]
            and row["kind"] != "unknown"
            and row["provenance_json"]["event_evidence"]["old_in_point"] is False
        )
        coverage: NDArray[np.bool_] = np.zeros(clip["num_frames"], dtype=np.bool_)
        for start, end in stream["coverage"]:
            coverage[start:end] = True
        outcome = predict_point(
            observed.trajectory(coverage),
            contacts,
            mode="annotation_oracle",
            profile=profile,
            match_format=settings.match_format,
            dead_ball_ids=dead_ball,
        )
        result[name] = AnnotatedReplay(
            outcome,
            {
                "event_source": stream["source_kind"],
                "event_component_sha256": stream["input_sha256"],
                "scene_assembly_sha256": observed.assembly_sha256,
                "contacts_sha256": digest_json([asdict(event) for event in contacts]),
                "coverage": stream["coverage"],
                "dead_ball_ids": sorted(dead_ball),
            },
        )
    return result


def _identity_lineage(gt_clip: Row, replay: AnnotatedReplay) -> list[Row]:
    return [
        {"scene_assembly_sha256": replay.provenance["scene_assembly_sha256"]},
        {
            "scene_npz_sha256": gt_clip["scene_npz_sha256"],
            "event_component_sha256": replay.provenance["event_component_sha256"],
        },
    ]


def _select_identities(
    tables: Tables,
    source: Tables,
    gt: Tables,
    replays: Mapping[str, AnnotatedReplay],
) -> dict[str, list[Row]]:
    translation = clip_translation(source, tables)
    names = clip_ids(source)
    gt_clips = {row["clip_id"]: row for row in gt["clips"]}
    return {
        table: [
            {
                **row,
                "clip_id": translation[row["clip_id"]],
                "evidence_json": {
                    **row["evidence_json"],
                    "compatible_hitter_sources": _identity_lineage(
                        gt_clips[name], replays[name]
                    ),
                },
            }
            for row in source[table]
            for name in (names[row["clip_id"]],)
        ]
        for table in ("player_identity_maps", "team_pair_assignments")
    }


def _point_membership(event: Row, point: Row, *, annotation: bool) -> Row:
    start, end = point["start_frame"], point["end_frame"]
    in_bounds = (start is None or start <= event["frame"]) and (
        end is None or event["frame"] <= end
    )
    eligible = event["statistical_eligible"] and (not annotation or event["in_point"])
    return {
        **event,
        "point_id": point["id"] if in_bounds and (not annotation or eligible) else None,
        "in_point": eligible and in_bounds,
    }


def _mapped_result_attempt(
    row: Row, mappings: dict[int, int], holds: Counter[str]
) -> Row:
    event_id = mappings.get(row["ball_event_id"])
    evidence = row["evidence_json"]
    support = evidence.get("evidence_ball_event_ids", ())
    bound = event_id is not None and all(item in mappings for item in support)
    reason = (
        "reference_serve_unmatched"
        if event_id is None
        else "reference_serve_support_unmatched"
    )
    if not bound:
        holds[reason] += 1
    return {
        **row,
        "ball_event_id": event_id,
        **(
            {}
            if bound
            else {
                "result": "unknown",
                "fault_cause": None,
                "serve_number": None,
                "replay_index": None,
            }
        ),
        "evidence_json": {
            **evidence,
            "evidence_ball_event_ids": [
                mappings[item] for item in support if item in mappings
            ],
            **({} if bound else {"result_reason": reason, "number_reason": reason}),
        },
    }


def _reference_results(
    tables: Tables,
    gt: Tables,
    matches: dict[int, int],
    holds: Counter[str],
    *,
    annotation: bool,
) -> dict[str, list[Row]]:
    translation = clip_translation(gt, tables)
    target_points = {row["clip_id"]: row for row in tables["points"]}
    points = [
        {
            **row,
            "clip_id": clip,
            "id": target_points[clip]["id"],
            "match_context_id": target_points[clip]["match_context_id"],
        }
        for row, clip in zip(
            gt["points"],
            (translation[row["clip_id"]] for row in gt["points"]),
            strict=True,
        )
    ]
    point_ids = {
        row["id"]: point["id"] for row, point in zip(gt["points"], points, strict=True)
    }
    point_by_clip = {row["clip_id"]: row for row in points}
    if annotation:
        return {
            key: gt[key]
            for key in (
                "points",
                "serve_attempts",
                "point_outcome_gt_releases",
                "point_outcome_gt_labels",
                "point_outcome_gt_serve_attempts",
            )
        }
    attempts = [
        _mapped_result_attempt(
            {**row, "point_id": point_ids[row["point_id"]]}, matches, holds
        )
        for row in rekey_clip_rows(gt["serve_attempts"], translation)
    ]
    labels = []
    for row in gt["point_outcome_gt_labels"]:
        terminal = matches.get(row["terminal_event_id"])
        deciding = matches.get(row["deciding_contact_event_id"])
        if row["terminal_event_id"] is not None and terminal is None:
            holds["reference_terminal_event_unmatched"] += 1
            deciding = None
        if row["deciding_contact_event_id"] is not None and deciding is None:
            holds["reference_deciding_contact_unmatched"] += 1
        labels.append(
            {
                **row,
                "point_id": point_ids[row["point_id"]],
                "terminal_event_id": terminal,
                "deciding_contact_event_id": deciding,
            }
        )
    event_by_id = {row["id"]: row for row in tables["ball_events"]}
    for label in labels:
        if label["terminal_event_id"] is not None:
            label["terminal_frame"] = event_by_id[label["terminal_event_id"]]["frame"]
    gt_attempts = []
    for row in gt["point_outcome_gt_serve_attempts"]:
        event_id = matches.get(row["ball_event_id"])
        if row["ball_event_id"] is not None and event_id is None:
            holds["outcome_gt_serve_attempt_unmatched"] += 1
        gt_attempts.append({**row, "ball_event_id": event_id})
    return {
        "points": points,
        "ball_events": [
            _point_membership(row, point_by_clip[row["clip_id"]], annotation=False)
            for row in tables["ball_events"]
        ],
        "serve_attempts": attempts,
        "point_outcome_gt_releases": gt["point_outcome_gt_releases"],
        "point_outcome_gt_labels": labels,
        "point_outcome_gt_serve_attempts": gt_attempts,
    }


def _rule_results(
    tables: Tables, replays: Mapping[str, AnnotatedReplay] | None
) -> dict[str, list[Row]]:
    clips = {row["id"]: row for row in tables["clips"]}
    by_clip = group_rows(tables["ball_events"], "clip_id")
    pairs = group_rows(tables["team_pair_assignments"], "clip_id")
    predictions = {row["id"]: row for row in tables["point_outcome_predictions"]}
    points: list[Row] = []
    attempts: list[Row] = []
    projected: list[Row] = []
    for point in tables["points"]:
        clip_id = point["clip_id"]
        clip = clips[clip_id]
        events = by_clip.get(clip_id, ())
        contacts = {row["source_event_id"]: row for row in events}
        if len(contacts) != len(events):
            raise ValueError(
                f"{clip['clip_id']}: duplicate event IDs within the selected stream"
            )
        if replays is None:
            prediction = predictions[point["outcome_prediction_id"]]
            proof, outcome = prediction["provenance_json"], stored_outcome(prediction)
            prediction_id = prediction["id"]
        else:
            replay = replays[clip["clip_id"]]
            proof, outcome = replay.provenance, replay.outcome
            prediction_id = point["id"]
        first_serve = (
            contacts[outcome.serve_attempts[0].source_event_id]["frame"]
            if outcome.serve_attempts
            else None
        )
        teams, binding = resolve_rule_teams(
            pairs.get(clip_id, ()),
            outcome.server_side,
            first_serve,
            outcome.winner_side,
            outcome.terminal_frame,
        )
        segment = PointSegment(0, clip["num_frames"], "oracle_clip")
        local = {
            **point,
            **teams,
            "outcome_prediction_id": prediction_id,
            "start_frame": segment.start,
            "end_frame": outcome.terminal_frame
            if outcome.terminal_frame is not None
            else segment.end - 1,
            "score_status": "unknown",
            "score_source": None,
            "score_before_json": None,
            "score_after_json": None,
            "terminal_cause": outcome.terminal_cause,
            "terminal_cause_source": POINT_RULE_SOURCE
            if outcome.terminal_cause != "unknown"
            else "unknown",
            "error_assessment": "undetermined",
            "error_assessment_source": None,
            "evidence_json": {
                **binding,
                "source": POINT_RULE_SOURCE,
                "segment": segment.to_record(),
                "server_side": outcome.server_side,
                "winner_side": outcome.winner_side,
                "hold_reason": outcome.hold_reason,
                "cause_hold_reason": outcome.cause_hold_reason,
                "input_sha256": digest_json(proof),
                "deciding_contact_ball_event_id": contacts[
                    outcome.deciding_contact_event_id
                ]["id"]
                if outcome.deciding_contact_event_id is not None
                else None,
                "match_point_key_missing_reason": point["evidence_json"].get(
                    "match_point_key_missing_reason"
                ),
            },
        }
        points.append(local)
        selected = [
            _point_membership(row, local, annotation=replays is not None)
            for row in events
        ]
        projected.extend(selected)
        eligible_shots = {
            row["id"] for row in selected if row["kind"] == "shot" and row["in_point"]
        }
        for index, (attempt, reason) in enumerate(
            zip(
                outcome.serve_attempts,
                serve_number_reasons(outcome.serve_attempts, segment.opening),
                strict=True,
            )
        ):
            serve_id = contacts[attempt.source_event_id]["id"]
            if serve_id not in eligible_shots:
                raise ValueError(
                    f"{clip['clip_id']}: state-machine attempt is outside its selected contacts"
                )
            outcome_id = (
                contacts[attempt.outcome_event_id]["id"]
                if attempt.outcome_event_id is not None
                else None
            )
            attempts.append(
                {
                    "id": len(attempts) + 1,
                    "clip_id": clip_id,
                    "point_id": point["id"],
                    "attempt_index": index,
                    "ball_event_id": serve_id,
                    "source_kind": POINT_RULE_SOURCE,
                    "serve_number": attempt.serve_number,
                    "replay_index": attempt.replay_index,
                    "result": attempt.result,
                    "fault_cause": attempt.fault_cause,
                    "evidence_json": serve_attempt_evidence(
                        attempt, prediction_id, reason, serve_id, outcome_id
                    ),
                }
            )
    return {"points": points, "serve_attempts": attempts, "ball_events": projected}


def _replay_scores(
    tables: dict[str, list[Row]], settings: AutoSettings, *, reference_results: bool
) -> None:
    [run] = tables["ingest_runs"]
    [match] = tables["match_contexts"]
    config = score_configuration(match["rules_json"], settings.match.first_server)
    # These are projections of the fixed oracle cohort. Annotation ingests
    # have no C3 inference metadata, so declare the shared boundary here.
    boundaries = "oracle_clip"
    summary = {
        **run["summary_json"],
        SCORE_EVIDENCE: config,
        "team_a_court_side": settings.team_a_court_side,
        "initial_score": settings.initial_score,
        "oracle_clip_boundaries": True,
        "point_inference": {
            **run["summary_json"].get("point_inference", {}),
            "boundaries": boundaries,
        },
    }
    tables["ingest_runs"] = [{**run, "summary_json": summary}]
    tables["clips"] = [
        {
            **row,
            "metadata_json": {
                **{
                    key: value
                    for key, value in row["metadata_json"].items()
                    if key not in ("human_annotation_score", SCORE_EVIDENCE)
                },
                "point_inference": {
                    **row["metadata_json"].get("point_inference", {}),
                    "boundaries": boundaries,
                    "points": 1,
                    "missing_reason": None,
                },
            },
        }
        for row in tables["clips"]
    ]
    if reference_results:
        timeline = {
            row["id"]: (row["global_start_sec"], row["clip_id"])
            for row in tables["clips"]
        }
        ordered = sorted(tables["points"], key=lambda point: timeline[point["clip_id"]])
        observations = [
            ScoreInput(
                timeline[point["clip_id"]][1],
                winner_team=point["winner_team"],
                observed_server_team=point["server_team"],
            )
            for point in ordered
        ]
        steps = reconstruct_score_candidates(
            settings.match,
            observations,
            initial_score=count_from_dict(settings.initial_score),
            team_a_court_side=settings.team_a_court_side,
            observation_policy=config["observation_policy"],
            limit=config["candidate_limit"],
        )
        states = {
            point["id"]: CandidateScoreState(step, {"point_source": "projects_json"})
            for point, step in zip(ordered, steps, strict=True)
        }
    else:
        states = reconstruct_auto_ledger(
            summary, tables["clips"], tables["points"], tables["team_pair_assignments"]
        ).points
    tables["points"] = [
        {
            **row,
            **score_columns(states[row["id"]]),
            "evidence_json": {
                **row["evidence_json"],
                SCORE_EVIDENCE: score_evidence(states[row["id"]]),
            },
        }
        for row in tables["points"]
    ]


@dataclass(frozen=True)
class Substitutions:
    gt: Tables
    auto: Tables
    gt_policy: InputPolicy
    settings: AutoSettings
    matches: dict[int, int]
    replays: dict[str, AnnotatedReplay]
    gt_data: StatisticsInput

    def build(self, policy: SubstitutionPolicy) -> tuple[Tables, StatisticsInput, Row]:
        annotation = policy.events == "annotation"
        reference_results = policy.point_result == "reference"
        event_scope = self.gt if annotation else self.auto
        tables = dict(event_scope)
        holds: Counter[str] = Counter()
        identities = self.gt if policy.player_id == "annotation" else self.auto
        tables.update(
            _select_identities(event_scope, identities, self.gt, self.replays)
        )
        if reference_results:
            tables.update(
                _reference_results(
                    tables, self.gt, self.matches, holds, annotation=annotation
                )
            )
        else:
            tables.update(_rule_results(tables, self.replays if annotation else None))
            tables["clips"] = [
                {
                    **row,
                    "metadata_json": {
                        key: value
                        for key, value in row["metadata_json"].items()
                        if key != "terminal_annotation_evidence"
                    },
                }
                for row in tables["clips"]
            ]
        if policy.score == "auto_score":
            _replay_scores(tables, self.settings, reference_results=reference_results)
        tables["shot_attributions"] = derive_shot_attributions(tables)
        [match] = tables["match_contexts"]
        input_policy = self.gt_policy if reference_results else None
        ledger = project_facts(
            tables, Scope(match["owner_team_id"], match["ingest_run_id"], match["id"]),
            reviewed=False, statistics_policy=input_policy,
        )
        data = statistics_input(
            tables,
            input_policy=input_policy, ledger=ledger,
            confirmed_outcomes=frozenset(row["id"] for row in tables["points"])
            if reference_results
            else frozenset(),
            line_sources=("geometry",),
        )
        if policy.line_call == "reference":
            data = _use_reference_lines(
                data, self.gt_data, self.matches if not annotation else None, holds
            )
        metadata = {
            "projection_holds": dict(sorted(holds.items())),
            "point_rule_inputs_sha256": digest_json(
                [
                    (
                        clip_ids(tables)[point["clip_id"]],
                        point["evidence_json"]["input_sha256"],
                    )
                    for point in tables["points"]
                ]
            )
            if not reference_results
            else None,
            "known_winners": sum(point.winner is not None for point in data.points),
            "known_causes": sum(
                point.cause is not None for point in data.local_points.values()
            ),
            "scores_with_unique_transition": sum(
                row["score_before_json"] is not None
                and row["score_after_json"] is not None
                for row in tables["points"]
            ),
        }
        return tables, data, metadata


def _use_reference_lines(
    data: StatisticsInput,
    gt: StatisticsInput,
    matches: dict[int, int] | None,
    holds: Counter[str],
) -> StatisticsInput:
    calls = {}
    for contact in gt.contacts:
        if contact.landing_call is None:
            continue
        target = contact.id if matches is None else matches.get(contact.id)
        if target is None:
            holds["reference_line_contact_unmatched"] += 1
        else:
            calls[target] = (
                contact.landing_call,
                contact.landing_route,
                contact.outcome_gt,
            )
    replaced = tuple(
        replace(
            contact, landing_call=call, landing_route=route, landing_outcome_gt=refs
        )
        for contact in data.contacts
        for call, route, refs in (calls.get(contact.id, (None, None, ())),)
    )
    return replace(data, contacts=replaced)
