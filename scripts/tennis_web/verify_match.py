"""Check Web API metrics and saved observations for a reconstructed match."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any, get_args

from fastapi.testclient import TestClient
from pydantic.alias_generators import to_camel
from sqlalchemy import Connection, select

from scripts.tennis_web.verify_match_positions import (
    compare_position_pages,
    stored_positions,
)
from src.tennis_scene.analytics.db.models import Clip, ServeAttempt
from src.tennis_scene.analytics.db.statistics import (
    _contact_result,
    read_statistics_tables,
)
from src.tennis_scene.analytics.facts.reader import statistics_ledger
from src.tennis_scene.analytics.geometry import (
    contact_zone_version,
    geometry_bin_version,
)
from src.tennis_scene.analytics.metrics import (
    MATCH_SEQUENCE_SOURCE,
    METRIC_DEFINITIONS,
    REVIEWED_SEQUENCE,
)
from src.tennis_scene.analytics.point_outcome.sequence.evaluation import (
    ReferencePoint,
    References,
    SourceWindow,
    check_source_windows,
)
from src.tennis_scene.analytics.point_outcome.sequence.match import (
    read_match_observations,
    read_match_references,
)
from src.tennis_scene.analytics.positioning_contract import (
    POSITION_METRIC,
    PositionOutcome,
    PositionPhase,
    PositionZone,
)
from src.tennis_scene.analytics.serve_conditions import SERVE_METRIC_AXES
from src.tennis_scene.analytics.shot_analysis import (
    ANALYSIS_STROKES,
    CONTACT_ZONES,
    SHOT_ANALYSIS_METRICS,
    SHOT_MISS_RESULTS,
)
from src.tennis_scene.analytics.shot_outcomes import (
    practical_shot_outcome,
    practical_zone,
)
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_confirmation import (
    OUTCOME_DEPENDENT_EXCLUSIONS,
)
from src.tennis_scene.analytics.statistics_estimates import (
    EstimatedInput,
    estimate_records,
)
from src.tennis_scene.analytics.statistics_inputs import (
    StatisticsInput,
    align_practical_contacts,
    practical_input,
    statistics_input,
)
from src.tennis_scene.analytics.statistics_outcomes import SHOT_FAILURES
from src.tennis_scene.human_annotation.project import count_to_dict
from src.tennis_scene.match_manifest import read_match_inventory
from src.tennis_web.backend.app import app
from src.tennis_web.backend.schemas import EstimationMode
from src.tennis_web.backend.snapshots import read_generation
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.paths import PROJECT_ROOT
from src.utils.tennis_scoring import other_side

_KINDS = {
    ("complete", "exact"): "confirmed",
    ("complete", "reference"): "reference",
    ("partial", "exact"): "reference",
    ("partial", "reference"): "reference",
    ("complete", "bounds"): "interval",
    ("partial", "bounds"): "interval",
    ("unavailable", "bounds"): "interval",
    ("unavailable", "unavailable"): "unavailable",
}

_EVIDENCE_FIELDS = {
    "subjectType": "subject_type",
    "subjectId": "subject_id",
    "binVersion": "bin_version",
    "status": "status",
    "estimateKind": "estimate_kind",
    "numerator": "numerator",
    "denominator": "denominator",
    "candidateCount": "candidate_count",
    "unknownCount": "unknown_count",
    "unknownByReason": "unknown_by_reason",
    "excludedByReason": "excluded_by_reason",
}
_HUMAN_CAUSES = ("human_reviewed", "human_corrected")



def _compare(cell: dict[str, Any], raw: dict[str, Any]) -> None:
    key = raw["id"]
    evidence = cell["evidence"]
    for api, source in _EVIDENCE_FIELDS.items():
        if evidence[api] != raw[source]:
            raise ValueError(f"Snapshot {key} disagrees on {api}")
    confirmation = raw["filters"].get("confirmation_evidence", {})
    if evidence["estimatedInputCount"] != confirmation.get("estimated_input_count", 0):
        raise ValueError(f"Snapshot {key} disagrees on its estimated inputs")
    if confirmation.get("estimation_mode") == "best_estimate":
        expected_groups = Counter(
            (item["rule"], item["reason"], item["table"]) for item in confirmation["estimated_inputs"]
        )
        groups = evidence["estimatedInputBreakdown"]
        if (
            len(groups) != len(expected_groups)
            or sum(group["count"] for group in groups) != evidence["estimatedInputCount"]
            or {(g["rule"], g["reason"], g["table"]): g["count"] for g in groups} != expected_groups
        ):
            raise ValueError(f"Snapshot {key} disagrees on its estimated input breakdown")
    elif "estimatedInputBreakdown" in evidence:
        raise ValueError(f"Strict snapshot {key} contains an estimated input breakdown")
    if evidence["winnerSource"] != confirmation.get("winner_source"):
        raise ValueError(f"Snapshot {key} disagrees on its winner evidence")
    filters = raw["filters"].copy()
    for provenance in (
        "confirmation_evidence",
        "generation",
        "input_policy",
        "mode",
        "comparison_estimator",
        "fact_policy_sha256",
        "fact_policy",
    ):
        filters.pop(provenance, None)
    if evidence["filters"] != filters:
        raise ValueError(f"Snapshot {key} disagrees on filters")
    team = raw["subject_type"] == "team"
    player = raw["subject_type"] == "player"
    expected_condition = {}
    if filters:
        expected_condition["filters"] = filters
    if raw["bin_version"] is not None:
        expected_condition["binVersion"] = raw["bin_version"]
    if not team and not player:
        expected_condition["subject"] = [raw["subject_type"], raw["subject_id"]]
    condition = cell["condition"]
    if raw["metric_id"] == POSITION_METRIC:
        condition_matches = condition == "&".join(
            f"{key}={filters[key]}" for key in ("phase", "outcome", "zone")
        )
    elif raw["metric_id"] in SERVE_METRIC_AXES:
        filters_by_axis = filters["bins"]
        expected_key = "&".join(
            f"{axis}={filters_by_axis[axis]}" for axis in SERVE_METRIC_AXES[raw["metric_id"]]
        )
        condition_matches = condition == expected_key
    elif raw["metric_id"] in SHOT_ANALYSIS_METRICS:
        filters_by_axis = filters["bins"]
        expected_key = "&".join(
            f"{axis}={filters_by_axis[axis]}" for axis in ("stroke", "zone")
            if axis in filters_by_axis
        )
        condition_matches = condition == expected_key
    else:
        condition_matches = (json.loads(condition) if condition is not None else None) == (expected_condition or None)
    if (
        cell["side"] != (raw["subject_id"] if team else None)
        or cell["playerId"] != (raw["subject_id"] if player else None)
        or not condition_matches
    ):
        raise ValueError(f"Snapshot {key} disagrees on its subject or condition")
    kind = _KINDS[raw["status"], raw["estimate_kind"]]
    unresolved = raw["unknown_count"] + sum(
        raw["excluded_by_reason"].get(reason, 0)
        for reason in OUTCOME_DEPENDENT_EXCLUSIONS
    )
    if kind == "confirmed" and unresolved:
        kind = "reference"
    match kind:
        case "confirmed" | "reference":
            fields = {name: raw[name] for name in ("value", "numerator", "denominator")}
            if kind == "reference":
                fields["unresolved"] = unresolved
        case "interval":
            fields = {
                "low": raw["lower_bound"],
                "high": raw["upper_bound"],
                "reference": raw["value"],
                "denominator": raw["denominator"],
                "unresolved": unresolved,
            }
        case "unavailable":
            reasons = raw["unknown_by_reason"].keys() | raw["excluded_by_reason"].keys()
            fields = {
                "reason": ", ".join(sorted(reasons))
                if reasons
                else "no_resolved_observations"
            }
    strict = {"kind": kind, **fields}
    if evidence["strictValue"] != strict:
        raise ValueError(f"Snapshot {key} disagrees on the mapped {kind} value")
    practical = raw["filters"]["confirmation_evidence"]["practical_estimate"]
    if evidence["practical"] != {to_camel(field): value for field, value in practical.items()}:
        raise ValueError(f"Snapshot {key} disagrees on its practical evidence")
    shown = cell["value"]
    if practical["value"] is None:
        if shown["kind"] != "unavailable":
            raise ValueError(f"Snapshot {key} lacks observations for its displayed scalar")
    elif (
        shown["kind"] not in ("confirmed", "reference")
        or any(shown[field] != practical[field] for field in ("value", "numerator", "denominator"))
        or (shown["kind"] == "confirmed" and (shown != strict or practical["estimated_count"] or practical["unknown_count"]))
        or (shown["kind"] == "reference" and shown["unresolved"] != practical["unknown_count"])
    ):
        raise ValueError(f"Snapshot {key} disagrees on its displayed scalar")


def _compare_outcomes(
    detail: dict[str, Any], report: dict[str, Any], match_directory: Path,
    data: StatisticsInput,
) -> dict[str, Any]:
    observed = read_match_observations(
        match_directory, boundaries="observed", opening="unknown",
        manifest_sha256=report["manifest_sha256"],
    )
    resolver = PathResolver(RuntimePathRoots(
        project_root=PROJECT_ROOT, data_root=match_directory.parent, checkpoint_root=PROJECT_ROOT,
        artifact_root=PROJECT_ROOT, output_root=PROJECT_ROOT, cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    ))
    reference = read_match_references(
        match_directory, observed, resolver=resolver, first_server_is_a=True,
    )
    if report["outcome_gt_policy"] != {
        "gt_sha256": reference.audit["terminal_gt_sha256"],
        "sources": list(_HUMAN_CAUSES),
        "min_confidence": "high",
    }:
        raise ValueError("The match requires the composed human-reviewed/high selection")
    check_source_windows(observed.match, reference, tuple(
        SourceWindow(clip.clip_id, index, 0, len(clip.track.valid))
        for index, clip in enumerate(observed.match.clips)
    ))
    return _compare_point_outcomes(detail, report, reference, _sequence_cause_estimates(data, report))


def _reference_cause_hold(point: ReferencePoint, reference: References) -> str | None:
    if point.clip_id in reference.audit["terminal_cause_review_conflicts"]:
        return "human_review_conflict"
    if point.provenance not in _HUMAN_CAUSES:
        return "terminal_gt_source_not_selected"
    if point.confidence != "high":
        return "terminal_gt_below_min_confidence"
    return "terminal_gt_cause_unknown" if point.terminal_cause is None else None


def _sequence_cause_estimates(data: StatisticsInput, report: Row) -> dict[str, EstimatedInput]:
    """Check the saved substitutions against the bound points rebuilt from the pinned inputs."""
    if not data.best_estimate or report["mode"] != REVIEWED_SEQUENCE:
        return {}
    results = {row["point_id"]: row for row in report["point_results"]}
    if len(results) != len(report["point_results"]) or results.keys() != data.local_points.keys():
        raise ValueError("Stored points differ from the statistics receipt")
    estimates: dict[str, EstimatedInput] = {}
    for point in data.local_points.values():
        expected = point.play_inputs.get("terminal_cause", ())
        saved = [
            item for item in results[point.id].get("estimated_inputs", ())
            if item["field"] == "terminal_cause"
        ]
        if saved != estimate_records(expected):
            raise ValueError(f"Terminal cause evidence differs for point {point.id}")
        if expected:
            [estimate] = expected
            estimates[point.clip["clip_id"]] = estimate
    return estimates


def _check_sequence_cause(ref: ReferencePoint, hold: str | None, estimate: EstimatedInput) -> None:
    """Require independent agreement with any human review, including low confidence labels."""
    draft = ref.provenance == "ai_draft" and hold == "terminal_gt_source_not_selected"
    agreement = (
        ref.provenance in _HUMAN_CAUSES and ref.confidence == "low"
        and hold == "terminal_gt_below_min_confidence" and ref.terminal_cause == estimate.value
    )
    if estimate.reason != hold or not (draft or agreement):
        raise ValueError(f"{ref.clip_id}: sequence estimate conflicts with the review")


def _compare_point_outcomes(
    detail: dict[str, Any], report: dict[str, Any], reference: References,
    sequence_causes: dict[str, EstimatedInput],
) -> dict[str, Any]:
    rows = {row["clip_id"]: row for row in report["point_outcomes"]}
    points = {row["media"]["clipId"]: row for row in detail["points"]}
    if None in points:
        raise ValueError("Point verification requires clip IDs from a media-consented account")
    if len(rows) != len(report["point_outcomes"]) or rows.keys() != {p.clip_id for p in reference.points}:
        raise ValueError("Analytics and evaluation have different point inventories")
    if len(points) != len(detail["points"]) or points.keys() != rows.keys():
        raise ValueError("The API and analytics have different projected points")

    winner_sources: Counter[str] = Counter()
    cause_sources: Counter[str] = Counter()
    estimated_causes: Counter[str] = Counter()
    cause_holds: Counter[str] = Counter()
    causes: Counter[str] = Counter()
    losses: Counter[tuple[str, str]] = Counter()
    names = {player["id"]: player["displayName"] for player in detail["players"]}
    for ref in reference.points:
        clip = ref.clip_id
        row = rows[clip]
        winner, cause = row["winner_team"], row["terminal_cause"]
        if ref.after is None or ref.winner is None or (
            winner, row["score_after"], row["winner_hold"], row["winner_source"], row["server_team"],
        ) != (ref.winner, count_to_dict(ref.after), None, "projects_json", ref.server):
            raise ValueError(f"{clip}: winner or score disagrees with evaluation")
        winner_sources[row["winner_source"]] += 1
        cause_hold = _reference_cause_hold(ref, reference)
        expected_cause = ref.terminal_cause if cause_hold is None else None
        source = "outcome_gt" if expected_cause is not None else None
        estimate = sequence_causes.get(clip)
        if estimate is not None:
            _check_sequence_cause(ref, cause_hold, estimate)
            expected_cause, source, cause_hold = estimate.value, MATCH_SEQUENCE_SOURCE, None
        if (
            cause != expected_cause
            or row["terminal_cause_hold"] != cause_hold
            or (row["label_source_kind"], row["confidence"]) != (ref.provenance, ref.confidence)
            or row["gt_version"] != 2 or row["gt_sha256"] != reference.audit["terminal_gt_sha256"]
            or row["terminal_cause_source"] != source
        ):
            raise ValueError(f"{clip}: terminal cause or hold disagrees with evaluation")
        if estimate is not None:
            estimated_causes[estimate.rule] += 1
            cause_evidence = {"source": source, "gtVersion": None, "reviewKind": None, "confidence": None}
        elif cause is not None:
            causes[cause] += 1
            cause_sources[f"v{row['gt_version']}/{ref.provenance}/{ref.confidence}"] += 1
            losses[cause, other_side(winner)] += 1
            cause_evidence = {
                "source": source, "gtVersion": row["gt_version"],
                "reviewKind": row["label_source_kind"], "confidence": row["confidence"],
            }
        else:
            cause_holds[row["terminal_cause_hold"]] += 1
            cause_evidence = None
        point = points[clip]
        expected_winner = {
            "side": winner, "status": "confirmed", "source": row["winner_source"],
        }
        after = row["score_after"]
        score_after = {key: dict(zip(("A", "B"), counts, strict=True)) for key, counts in after.items()} if after else None
        if (
            point["winner"] != expected_winner or point["winnerHoldReason"] != row["winner_hold"]
            or point["server"] != {
                "side": row["server_team"], "playerId": row["server_player"],
                "displayName": names.get(row["server_player"], row["server_player"]),
                "playerHoldReason": row["server_player_hold"],
            }
            or point["scoreAfter"] != score_after or point["terminalCause"] != (cause or "unknown")
            or point["terminalCauseEvidence"] != cause_evidence
            or point["terminalCauseHoldReason"] != row["terminal_cause_hold"]
        ):
            raise ValueError(f"{clip}: API outcome disagrees with the generation receipt")
    endings = detail["pointEndings"]
    by_cause = {row["cause"]: row["confirmedLost"] for row in endings["causes"]}
    if (
        endings["excludedPoints"] != len(rows) - losses.total()
        or any(cause not in by_cause for cause, _ in losses)
        or any(lost != {side: losses[cause, side] if losses else None for side in ("A", "B")}
               for cause, lost in by_cause.items())
    ):
        raise ValueError("API confirmed loss breakdown differs from the reviewed outcomes")
    practical = {
        (cell["evidence"]["filters"]["terminal_cause"], cell["side"]): cell["evidence"]["practical"]
        for cell in detail["metrics"] if cell["metricId"] == "point.terminal_cause_count" and cell["side"] is not None
    }
    for row in endings["causes"]:
        for side in ("A", "B"):
            estimate = practical[row["cause"], side]
            if row["lost"][side] != estimate["value"] or row["practical"][side] != estimate:
                raise ValueError("API loss chart differs from the saved practical counts")
    coverage = detail["coverage"]
    if coverage["pointsWithWinner"] != winner_sources.total() or coverage["pointsWithConfirmedWinner"] != winner_sources.total():
        raise ValueError("API winner coverage differs from the reviewed outcomes")
    return {
        "winners_matching_evaluation": winner_sources.total(),
        "winner_sources": winner_sources,
        "server_players": Counter(row["server_player"] for row in rows.values() if row["server_player"] is not None),
        "server_player_holds": Counter(row["server_player_hold"] for row in rows.values() if row["server_player_hold"] is not None),
        "terminal_causes_matching_evaluation": causes.total(),
        "terminal_causes": causes,
        "terminal_cause_sources": cause_sources,
        "terminal_cause_estimates": estimated_causes,
        "terminal_cause_holds": cause_holds,
        "losses_counted_points": losses.total(),
        "confirmed_losses_by_cause": by_cause,
        "practical_losses_by_cause": {row["cause"]: row["lost"] for row in endings["causes"]},
    }


def _compare_shot_trajectory(shot: dict[str, Any], raw: dict[str, Any]) -> None:
    evidence, trajectory = raw["trajectory_evidence"], shot["trajectory"]
    shot_id = shot["id"]
    if evidence is None:
        if (
            trajectory is not None or raw["trajectory_missing_reason"] is None
            or shot["trajectoryMissingReason"] != raw["trajectory_missing_reason"]
        ):
            raise ValueError(f"Trajectory hold differs for {shot_id}")
        return
    if trajectory is None or shot["trajectoryMissingReason"] is not None:
        raise ValueError(f"Saved trajectory is missing for {shot_id}")
    if (
        trajectory["coordinateSystem"] != "court_pair_a_negative_y"
        or trajectory["version"] != evidence["version"]
        or trajectory["sourceKind"] != evidence["source_kind"]
        or trajectory["input"] != {to_camel(key): value for key, value in evidence["input"].items()}
    ):
        raise ValueError(f"Trajectory input or version differs for {shot_id}")
    if [len(run) for run in trajectory["segments"]] != evidence["segment_sample_counts"]:
        raise ValueError(f"Trajectory samples differ for {shot_id}")


def _compare_miss_numerators(
    shots: list[dict[str, Any]], snapshots: list[dict[str, Any]],
) -> dict[str, Any]:
    by_id = {int(shot["id"].removeprefix("s-")): shot for shot in shots}
    adopted: set[int] = set()
    for snapshot in snapshots:
        metric_id = snapshot["metric_id"]
        if metric_id not in SHOT_MISS_RESULTS:
            continue
        target = SHOT_MISS_RESULTS[metric_id]
        hitter_field = "side" if snapshot["subject_type"] == "team" else "playerId"
        sources = snapshot["source_ids"]
        denominator = sources.get("denominator_ball_event_ids", ())
        numerator = set()
        for event_id in denominator:
            shot = by_id.get(event_id)
            if (
                shot is None or shot.get("strictCandidate") is False
                or shot["hitter"][hitter_field] != snapshot["subject_id"]
            ):
                raise ValueError(f"Miss rate subject or shot row differs for s-{event_id}")
            outcome = shot["outcome"]
            result = outcome["result"]
            if result not in ("legal", *SHOT_FAILURES) or outcome["holdReason"] is not None:
                raise ValueError(f"Miss rate adopted an unavailable result for s-{event_id}")
            if (result in SHOT_FAILURES if target is None else result == target):
                numerator.add(event_id)
            adopted.add(event_id)
        if numerator != set(sources.get("numerator_ball_event_ids", ())):
            raise ValueError(f"Shot page decisions differ from miss numerator for snapshot {snapshot['id']}")
        if (len(numerator), len(set(denominator))) != (snapshot["numerator"], snapshot["denominator"]):
            raise ValueError(f"Shot page decisions differ from miss counts for snapshot {snapshot['id']}")
    return {
        "adopted_outcomes_by_source": Counter(by_id[event_id]["outcome"]["source"] for event_id in adopted),
        "adopted_outcomes_by_kind": Counter(by_id[event_id]["outcome"]["kind"] for event_id in adopted),
    }


def _compare_practical_miss_rates(
    shots: list[dict[str, Any]], snapshots: list[dict[str, Any]],
) -> None:
    for snapshot in snapshots:
        metric_id = snapshot["metric_id"]
        if metric_id not in SHOT_MISS_RESULTS:
            continue
        filters = snapshot["filters"]
        bins = filters["bins"]
        hitter_field = "side" if snapshot["subject_type"] == "team" else "playerId"
        adopted = [
            shot
            for shot in shots
            if (population := shot.get("practicalPopulation")) is not None
            and population[hitter_field] == snapshot["subject_id"]
            and all((shot["practicalZone"] if axis == "zone" else population[axis]) == member for axis, member in bins.items())
            and shot["practicalOutcome"] is not None
        ]
        target = SHOT_MISS_RESULTS[metric_id]
        hits = sum(
            shot["practicalOutcome"]["result"] in SHOT_FAILURES if target is None
            else shot["practicalOutcome"]["result"] == target for shot in adopted
        )
        practical = filters["confirmation_evidence"]["practical_estimate"]
        if (hits, len(adopted)) != (practical["numerator"], practical["denominator"]):
            raise ValueError(f"Shot page decisions differ from practical miss counts for snapshot {snapshot['id']}")


def _page_expectations(
    connection: Connection, report: Row, estimation_mode: EstimationMode,
) -> tuple[str, dict[str, Row], StatisticsInput]:
    match_id, owner = report["match_context_id"], report["owner_team_id"]
    saved = read_generation(connection, {"id": match_id, "owner_team_id": owner}, estimation_mode)
    policy = saved.policy
    if (
        policy.estimation_mode != estimation_mode
        or saved.id != report["generation"]
        or policy.to_record() != report["input_policy"]
    ):
        raise ValueError("Stored shot generation differs from the statistics receipt")
    tables, actual_policy = read_statistics_tables(
        connection, match_id, owner, policy.mode, dict(policy.sources), policy.outcome_gt,
        report["manifest_sha256"], geometry_line_call_reference=policy.geometry_line_call_reference,
        best_estimate=policy.best_estimate, comparison_estimator=saved.comparison_estimator,
    )
    if actual_policy != policy:
        raise ValueError("Shot input policy differs from the stored generation")
    ledger = statistics_ledger(tables, policy)
    strict = statistics_input(tables, input_policy=policy, ledger=ledger)
    practical = practical_input(tables, ledger, policy, saved.fact_policy)
    aligned = align_practical_contacts(strict.contacts, practical.contacts)
    receipted = {
        row["ball_event_id"]: row for row in report["shot_results"]
        if row["shot_analysis_exclusion"] is None
    }
    candidates = {row.id: row for row in strict.contacts if row.analysis_exclusion is None}
    if candidates.keys() != receipted.keys():
        raise ValueError("Stored strict shot inventory differs from the statistics receipt")
    candidates.update(
        (row.id, row) for key, row in aligned.items()
        if key not in receipted and row.analysis_exclusion is None
    )
    clips = {row["id"]: row for row in tables["clips"]}
    expected = {}
    for event_id, contact in sorted(candidates.items()):
        adopted = aligned.get(event_id)
        population, result, zone, sources = None, None, None, ()
        if adopted is not None and adopted.analysis_exclusion is None:
            population = {"side": adopted.team, "playerId": adopted.player, "stroke": adopted.stroke}
            result = practical_shot_outcome(adopted, practical.reading)
            zone, sources = practical_zone(adopted, practical.reading)
        raw = receipted.get(event_id)
        if raw is None:
            raw = _contact_result(contact, clips, practical_contact=None, reading=None)
        expected[f"s-{event_id}"] = {
            **raw,
            "strict_candidate": None if event_id in receipted else False,
            "practical_population": population,
            "practical_contact_zone": zone,
            "practical_zone_sources": list(sources),
            "practical_shot_analysis_outcome": (
                {"result": result.result, "sources": list(result.sources)} if result else None
            ),
        }
    return contact_zone_version(geometry_bin_version(tables["shot_geometry_features"])), expected, strict


def _compare_shot_analysis(
    client: TestClient, route: str, report: Row, detail: Row,
    zone_version: str, expected: dict[str, Row], estimation_mode: EstimationMode,
) -> dict[str, Any]:
    def read_page(params: dict[str, str | int]) -> Row:
        page: Row = client.get(route, params={**params, "estimationMode": estimation_mode}).raise_for_status().json()
        if (
            page["generation"] != report["generation"]
            or page["source"] != {"estimationMode": estimation_mode, "fallbackReason": None}
        ):
            raise ValueError("Shot page generation differs from the statistics receipt")
        return page

    coverage = {to_camel(key): value for key, value in report["shot_analysis"].items()}
    point_ids = {
        shot["id"]: point["id"] for point in detail["points"] for shot in point["shots"]
    }
    shots = []
    for offset in range(0, max(len(expected), 1), 100):
        page = read_page({"offset": offset})
        if (
            page["total"] != len(expected) or page["coverage"] != coverage
            or page["zoneVersion"] != zone_version
        ):
            raise ValueError("Shot page coverage or provenance differs from the statistics receipt")
        shots.extend(page["shots"])
    if [shot["id"] for shot in shots] != list(expected):
        raise ValueError("Shot page membership or order differs from the statistics receipt")
    for shot in shots:
        raw = expected[shot["id"]]
        if (
            shot["stroke"] != raw["stroke"] or shot["zone"] != raw["contact_zone"]
            or shot["zoneMissingReason"] != raw["contact_zone_missing_reason"]
            or shot["practicalZone"] != raw["practical_contact_zone"]
            or shot["pointId"] != point_ids.get(shot["id"])
            or shot.get("strictCandidate") is not raw["strict_candidate"]
            or shot["hitter"]["side"] != raw["shot_analysis_team"]
            or shot["outcome"] != {to_camel(key): value for key, value in raw["shot_analysis_outcome"].items()}
            or shot["practicalOutcome"] != raw["practical_shot_analysis_outcome"]
            or shot.get("practicalPopulation") != raw["practical_population"]
            or shot["practicalZoneSources"] != raw["practical_zone_sources"]
        ):
            raise ValueError(f"Shot page evidence differs for {shot['id']}")
        _compare_shot_trajectory(shot, raw)

    trajectories_served = sum(shot["trajectory"] is not None for shot in shots)
    trajectory_holds = Counter(
        shot["trajectoryMissingReason"] for shot in shots if shot["trajectory"] is None
    )
    overlap = next(
        (shot for shot in shots if (population := shot.get("practicalPopulation"))
         and population["stroke"] in ANALYSIS_STROKES and shot["practicalZone"] is not None),
        None,
    )
    filters_to_check = [{"side": "A"}, {"side": "B"}]
    if overlap is not None:
        stroke, zone = overlap["practicalPopulation"]["stroke"], overlap["practicalZone"]
        filters_to_check.extend((
            {"stroke": stroke}, {"zone": zone}, {"stroke": stroke, "zone": zone},
        ))
    for filters in filters_to_check:
        page = read_page({**filters, "limit": 2})
        cohort = [
            shot for shot in shots
            if (population := shot.get("practicalPopulation")) is not None and all(
                (shot["practicalZone"] if key == "zone" else population[key]) == value
                for key, value in filters.items()
            )
        ]
        if page["total"] != len(cohort) or page["shots"] != cohort[:2]:
            raise ValueError(f"Shot filter differs from the unfiltered observations for {filters!r}")

    cells = [cell for cell in detail["metrics"] if cell["metricId"] in SHOT_ANALYSIS_METRICS]
    conditions = {
        *(f"stroke={stroke}" for stroke in ANALYSIS_STROKES),
        *(f"zone={zone}" for zone in CONTACT_ZONES),
        *(f"stroke={stroke}&zone={zone}" for stroke in ANALYSIS_STROKES for zone in CONTACT_ZONES),
    }
    subjects = [("A", None), ("B", None), *((None, player["id"]) for player in detail["players"])]
    if {(cell["metricId"], cell["side"], cell["playerId"], cell["condition"]) for cell in cells} != {
        (metric, side, player_id, condition)
        for metric in SHOT_ANALYSIS_METRICS for side, player_id in subjects for condition in conditions
    }:
        raise ValueError("Some stroke and contact-zone metric cells are missing")
    _compare_practical_miss_rates(shots, report["metric_snapshots"])
    return {
        **report["shot_analysis"],
        **_compare_miss_numerators(shots, report["metric_snapshots"]),
        "matching_cells": len(cells),
        "value_kinds": Counter(cell["value"]["kind"] for cell in cells),
        "practical_only_shots": sum(shot.get("strictCandidate") is False for shot in shots),
        "trajectories_saved": sum(row["trajectory_saved"] for row in expected.values()),
        "trajectories_served": trajectories_served,
        "trajectory_missing_by_reason": trajectory_holds,
    }


def _stored_serve_attempts(
    connection: Connection, *, owner_team_id: int, match_id: int,
) -> dict[int, int]:
    rows = connection.execute(
        select(ServeAttempt.id, ServeAttempt.ball_event_id)
        .join(Clip, Clip.id == ServeAttempt.clip_id)
        .where(
            ServeAttempt.owner_team_id == owner_team_id,
            Clip.owner_team_id == owner_team_id,
            Clip.match_context_id == match_id,
        )
    ).tuples().all()
    attempts = {event_id: attempt_id for attempt_id, event_id in rows if event_id is not None}
    if len(attempts) != len(rows):
        raise ValueError("Stored serve attempts require distinct ball events")
    return attempts


def _require_serve_inventory(rows: list[dict[str, Any]], stored: dict[int, int]) -> None:
    observed = {}
    for row in rows:
        events = row["evidence"]["ballEventIds"]
        attempts = row["evidence"]["serveAttemptIds"]
        if len(events) != 1 or len(attempts) != 1 or row["shotId"] != f"s-{events[0]}":
            raise ValueError(f"{row['id']}: invalid serve contact or attempt evidence")
        observed[events[0]] = attempts[0]
    if len(rows) != len(stored) or observed != stored:
        raise ValueError("Serve API inventory differs from the stored attempts")
    if any((row["trajectory"] is None) != (row["trajectoryMissingReason"] is not None) for row in rows):
        raise ValueError("Serve trajectories and their missing reasons disagree")



def _compare_serve_analysis(
    analysis: dict[str, Any], report: dict[str, Any], detail: dict[str, Any],
    match_directory: Path, stored_attempts: dict[int, int],
) -> dict[str, Any]:
    cells = [cell for cell in detail["metrics"] if cell["metricId"] in SERVE_METRIC_AXES]
    if (
        analysis["matchId"] != detail["id"] or analysis["generation"] != report["generation"]
        or analysis["metrics"] != cells or len(cells) != 24 * (2 + len(detail["players"]))
    ):
        raise ValueError("Serve analysis metrics differ from the published match generation")
    rows = analysis["serves"]
    _require_serve_inventory(rows, stored_attempts)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The serve API repeated a physical serve")
    points = {point["id"]: point for point in detail["points"]}
    inventory = read_match_inventory(match_directory, manifest_sha256=report["manifest_sha256"])
    scene_by_clip = {
        clip_id: inventory.scene_index(clip_id)[1]["exports"]["scene"]["files"]["scene"]["sha256"]
        for clip_id in inventory.clips
    }
    reasons = {
        "playerId": "playerMissingReason",
        "serveSide": "serveSideMissingReason",
        "serveNumber": "serveNumberMissingReason",
        "serveType": "serveTypeMissingReason",
        "result": "resultMissingReason",
        "pointOutcome": "pointOutcomeMissingReason",
        "course": "courseMissingReason",
        "speedKmh": "speedMissingReason",
        "trajectory": "trajectoryMissingReason",
    }
    for row in rows:
        if any((row[field] is None) != (row[reason] is not None) for field, reason in reasons.items()):
            raise ValueError(f"{row['id']}: serve facts and their missing reasons disagree")
        outcome = row["outcome"]
        if outcome["result"] != row["result"] or (
            row["result"] is None and outcome["holdReason"] != row["resultMissingReason"]
        ):
            raise ValueError(f"{row['id']}: serve outcome and result disagree")
        point = points.get(row["pointId"])
        if point is not None and point["server"] is not None:
            hold = point["server"]["playerHoldReason"]
            if hold is not None and (row["playerId"] is not None or row["playerMissingReason"] != hold):
                raise ValueError(f"{row['id']}: serve does not preserve the scored point's server hold")
        if row["pointOutcome"] is not None:
            if point is None or point["winner"] is None or point["server"] is None:
                raise ValueError(f"{row['id']}: serve has no matching scored point")
            winner, server = point["winner"], point["server"]["side"]
            if (
                winner["source"] != "projects_json" or winner["side"] != row["pointWinnerTeam"]
                or server != row["serverTeam"]
                or row["pointOutcome"] != ("won" if server == winner["side"] else "lost")
            ):
                raise ValueError(f"{row['id']}: serve disagrees with the human score ledger")
        trajectory = row["trajectory"]
        if trajectory is not None and (
            point is None or trajectory["coordinateSystem"] != "court_pair_a_negative_y"
            or trajectory["version"] != "shot_trajectory.v1"
            or trajectory["input"]["geometryVersion"] != row["evidence"]["geometryVersion"]
            or trajectory["input"]["sceneSha256"] != scene_by_clip[point["media"]["clipId"]]
        ):
            raise ValueError(f"{row['id']}: serve trajectory disagrees with its pinned input")

    for snapshot in report["metric_snapshots"]:
        metric = snapshot["metric_id"]
        if metric not in SERVE_METRIC_AXES:
            continue
        bins = snapshot["filters"]["bins"]
        server_field = "serverTeam" if snapshot["subject_type"] == "team" else "playerId"
        field, axis = {
            "serve.type_share": ("serveType", "serve_type"),
            "serve.course_share": ("course", "serve_course"),
            "serve.mean_speed": ("speedKmh", None),
        }[metric]
        observed = {
            row["evidence"]["serveAttemptIds"][0]: row[field]
            for row in rows
            if len(row["evidence"]["serveAttemptIds"]) == 1 and row["result"] in ("in", "fault")
            and row[server_field] == snapshot["subject_id"] and row["serveSide"] == bins["serve_side"]
            and row["pointOutcome"] == bins["point_outcome"] and row[field] is not None
        }
        sources = snapshot["source_ids"]
        if (
            set(sources["denominator_serve_attempt_ids"]) != observed.keys()
            or set(sources["numerator_serve_attempt_ids"]) != {
                attempt for attempt, value in observed.items() if axis is None or value == bins[axis]
            }
        ):
            raise ValueError(f"Serve cell {snapshot['id']} has different attempt evidence")
        if metric == "serve.course_share":
            adopted = [
                row for row in rows if row["practicalCourse"] is not None
                and (population := row.get("practicalPopulation", row))[server_field] == snapshot["subject_id"]
                and population["serveSide"] == bins["serve_side"]
                and population["pointOutcome"] == bins["point_outcome"]
            ]
            estimate = snapshot["filters"]["confirmation_evidence"]["practical_estimate"]
            if (estimate["numerator"], estimate["denominator"], estimate["by_source"]) != (
                sum(row["practicalCourse"] == bins["serve_course"] for row in adopted),
                len(adopted), Counter(
                    source for row in adopted for source in set(
                        row["practicalCourseSources"] + row.get("practicalPopulation", {}).get("resultSources", [])
                    )
                ),
            ):
                raise ValueError(f"Serve cell {snapshot['id']} differs from the practical course inventory")
    return {
        "attempts": len(rows),
        "matching_cells": len(cells),
        "value_kinds": Counter(cell["value"]["kind"] for cell in cells),
        "observations": {
            field: Counter(str(row[field]) if row[field] is not None else "unavailable" for row in rows)
            for field in ("serveSide", "serveType", "serveNumber", "result", "pointOutcome", "course", "practicalCourse")
        },
        "by_side_and_outcome": Counter(
            f"{row['serveSide'] or 'unavailable'}/{row['pointOutcome'] or 'unavailable'}"
            for row in rows
        ),
        "missing_by_reason": {
            field: Counter(row[reason] for row in rows if row[reason] is not None)
            for field, reason in reasons.items()
        },
        "trajectories_served": sum(row["trajectory"] is not None for row in rows),
    }


def _compare_position_point_ends(detail: dict[str, Any]) -> dict[str, Any]:
    position_cells = [cell for cell in detail["metrics"] if cell["metricId"] == POSITION_METRIC and cell["side"] is not None]
    expected = set(product(("A", "B"), get_args(PositionPhase), get_args(PositionOutcome), get_args(PositionZone)))
    observed = {
        (cell["side"], filters["phase"], filters["outcome"], filters["zone"])
        for cell in position_cells
        for filters in (cell["evidence"]["filters"],)
    }
    if len(position_cells) != len(expected) or observed != expected:
        raise ValueError("Expected all position zone cells by phase, side, outcome and zone")
    expected_players = set(product(
        (player["id"] for player in detail["players"]), get_args(PositionPhase),
        get_args(PositionOutcome), get_args(PositionZone),
    ))
    player_cells = [
        cell for cell in detail["metrics"] if cell["metricId"] == POSITION_METRIC and cell["playerId"] is not None
    ]
    observed_players = {
        (cell["playerId"], filters["phase"], filters["outcome"], filters["zone"])
        for cell in player_cells for filters in (cell["evidence"]["filters"],)
    }
    if len(player_cells) != len(expected_players) or observed_players != expected_players:
        raise ValueError("Missing position zone cells for an individual player")
    wins = Counter(
        point["winner"]["side"]
        for point in detail["points"]
        if point["winner"] is not None and point["winner"]["source"] == "projects_json"
    )
    counts = {}
    for side in ("A", "B"):
        for outcome, winner in (("won", side), ("lost", other_side(side))):
            candidates = 2 * wins[winner]
            evidence = [
                cell["evidence"] for cell in position_cells
                if cell["side"] == side and cell["evidence"]["filters"]["phase"] == "point_end"
                and cell["evidence"]["filters"]["outcome"] == outcome
            ]
            denominator = evidence[0]["denominator"]
            unknown = candidates - denominator
            if (
                unknown < 0
                or any(
                    (row["candidateCount"], row["denominator"], row["unknownCount"])
                    != (candidates, denominator, unknown) for row in evidence
                )
                or sum(row["numerator"] for row in evidence) != denominator
            ):
                raise ValueError(f"Positioning point-end coverage disagrees with the ledger for {side}/{outcome}")
            counts[f"{side}/{outcome}"] = {
                "candidates": candidates, "denominator": denominator, "unknown": unknown,
            }
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("--match-directory", required=True, type=Path)
    args = parser.parse_args()
    token = os.environ.get("TENNIS_WEB_VERIFY_TOKEN")
    if not token:
        parser.error(
            "Set TENNIS_WEB_VERIFY_TOKEN to a fresh token for an account with access to the match"
        )
    report = json.loads(args.statistics.read_text(encoding="utf-8"))
    # v19 receipts were strict-only and did not record the selection.
    estimation_mode = EstimationMode(
        report.get("estimation_mode", "strict")
        if report.get("statistics_version") == "analytics_statistics.v19"
        else report["estimation_mode"]
    )
    params = {"estimationMode": estimation_mode}
    positioning = json.loads(args.statistics.with_name("positioning.json").read_text(encoding="utf-8"))
    match_id = f"m-{report['match_context_id']}"
    with TestClient(app) as client:
        client.get("/healthz").raise_for_status()
        client.headers["Authorization"] = f"Bearer {token}"
        listed = client.get("/v0/matches").raise_for_status().json()
        detail = client.get(f"/v0/matches/{match_id}", params=params).raise_for_status().json()
        if detail["source"]["estimationMode"] != estimation_mode or detail["source"]["fallbackReason"] is not None:
            raise ValueError("The requested statistics reading is unavailable")
        position_point_end_slots = _compare_position_point_ends(detail)
        with app.state.engine.connect() as connection:
            zone_version, expected_shots, data = _page_expectations(connection, report, estimation_mode)
            stored_attempts = _stored_serve_attempts(
                connection, owner_team_id=report["owner_team_id"], match_id=report["match_context_id"],
            )
            saved_positions = stored_positions(
                connection, owner_team_id=report["owner_team_id"], match_id=report["match_context_id"],
                input_sha256=positioning["input_sha256"], data=data,
            )
        shot_analysis = _compare_shot_analysis(
            client, f"/v0/matches/{match_id}/shots", report, detail, zone_version, expected_shots, estimation_mode,
        )
        position_analysis = compare_position_pages(
            client, f"/v0/matches/{match_id}/positions", generation=report["generation"], estimation_mode=estimation_mode,
            saved=saved_positions, receipt=positioning,
            names={player["id"]: player["displayName"] for player in detail["players"]},
        )
        position_analysis["matching_cells"] = sum(cell["metricId"] == POSITION_METRIC for cell in detail["metrics"])
        serves = client.get(f"/v0/matches/{match_id}/serves", params=params).raise_for_status().json()
        if serves["source"] != {"estimationMode": estimation_mode, "fallbackReason": None}:
            raise ValueError("Serve analysis reading differs from the statistics receipt")
        serve_analysis = _compare_serve_analysis(serves, report, detail, args.match_directory.resolve(), stored_attempts)
    if sum(row["id"] == match_id for row in listed) != 1:
        raise ValueError("The match is missing or duplicated in the API list")
    if (
        detail["source"]["generation"] != report["generation"]
        or detail["source"]["manifestSha256"] != report["manifest_sha256"]
        or detail["source"]["inputPolicy"] != report["mode"]
        or detail["metricsStatus"] != "current"
    ):
        raise ValueError("API match provenance differs from the statistics receipt")

    snapshots = report["metric_snapshots"]
    cells = {cell["evidence"]["snapshotId"]: cell for cell in detail["metrics"]}
    if len(cells) != len(detail["metrics"]) or cells.keys() != {
        str(row["id"]) for row in snapshots
    }:
        raise ValueError("API snapshot IDs are duplicated or differ from the receipt")
    definitions = {
        (item["id"], item["scope"]): item["definitionVersion"]
        for item in detail["metricDefinitions"]
    }
    keys = {
        (cell["metricId"], cell["side"], cell["playerId"], cell["condition"]) for cell in cells.values()
    }
    if len(keys) != len(cells):
        raise ValueError("API metric cell keys are duplicated")
    for row in snapshots:
        cell = cells[str(row["id"])]
        metric_id = row["metric_id"]
        scope = {"team": "side", "player": "player"}.get(row["subject_type"], "match")
        if scope == "match" and "team" in METRIC_DEFINITIONS[metric_id].subject_types:
            metric_id += ":match"
        if cell["metricId"] != metric_id or definitions.get((metric_id, scope)) != row["definition_version"]:
            raise ValueError(f"Unexpected metric definition for snapshot {row['id']}")
        _compare(cell, row)
    if any(
        (metric, "A", None, None) not in keys or (metric, "B", None, None) not in keys
        for metric, side, _, condition in keys
        if side is not None and condition is None
    ):
        raise ValueError("A comparison metric is missing an unconditioned side")
    shots = [shot for point in detail["points"] for shot in point["shots"]]
    outcomes = (
        _compare_outcomes(detail, report, args.match_directory.resolve(), data)
        if report["mode"] == REVIEWED_SEQUENCE else {}
    )
    print(
        json.dumps(
            {
                **outcomes,
                "match_id": match_id,
                "estimation_mode": estimation_mode,
                "generation": report["generation"],
                "clips": report["clip_count"],
                "metric_definitions": len(definitions),
                "metric_cells": len(snapshots),
                "matching_cells": len(cells),
                "value_kinds": Counter(
                    cell["value"]["kind"] for cell in cells.values()
                ),
                "losses_excluded_points": detail["pointEndings"]["excludedPoints"],
                "shot_analysis": shot_analysis,
                "serve_analysis": serve_analysis,
                "position_analysis": position_analysis,
                "position_point_end_slots": position_point_end_slots,
                "shots_with_court_end": sum(
                    shot["courtEndSource"] is not None for shot in shots
                ),
                "court_end_sources": Counter(
                    shot["courtEndSource"]
                    for shot in shots
                    if shot["courtEndSource"] is not None
                ),
                "shots_with_contact": sum(
                    shot["contact"] is not None for shot in shots
                ),
                "contact_missing_reasons": Counter(
                    shot["contactMissingReason"] or "available" for shot in shots
                ),
                "shots_with_landing": sum(
                    shot["landing"] is not None for shot in shots
                ),
                "landing_missing_reasons": Counter(
                    shot["landingMissingReason"] or "available" for shot in shots
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
