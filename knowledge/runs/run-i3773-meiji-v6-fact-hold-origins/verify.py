"""Verify same-input fact, audit, scene, policy and statistics compatibility."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

Record = dict[str, Any]

MODES = ("reviewed_sequence", "auto")
ADDITIONS = ("hold_origin", "hold_origin_missing_reason")
SCORE_KINDS = ("point_winner", "point_winner_pair", "score_before", "score_after")
INFEASIBLE = "one_point_per_clip_infeasible"
TIMING_CONDITIONS = (
    "zero_precision",
    "time_sigma_above_limit",
    "velocity_change_below_limit",
    "both_limits",
)
REFINEMENT_REASONS = (
    "trajectory_residual_too_large", "trajectory_direct_observation_gap",
)


def load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def legacy(row: Record) -> Record:
    return {key: value for key, value in row.items() if key not in ADDITIONS}


def readme_codes(path: Path) -> set[str]:
    lines = path.read_text().split("#### Hold reasons and upstream causes", 1)[1]
    table = lines.split("#### Audit the fact ledger", 1)[0]
    return {
        code
        for line in table.splitlines()
        if line.startswith("| `")
        for code in re.findall(r"`([a-z][a-z0-9_]+)`", line.split("|")[1])
    }


def timing_checks(origin: Record, field: str) -> list[str]:
    timing = origin["observations"][field]["timing_comparison"]
    limits = origin["thresholds"]
    assert set(timing) == {
        "precision_per_s", "time_sigma_s", "normalized_velocity_change",
    }
    assert limits["min_timing_precision_per_s_exclusive"] == 0.0
    assert limits["max_time_sigma_s"] == 0.070
    assert limits["min_normalized_velocity_change"] == 3.0
    if timing["precision_per_s"] == 0:
        assert timing["time_sigma_s"] is None and timing["normalized_velocity_change"] is None
        return ["zero_precision"]
    assert timing["precision_per_s"] > 0
    checks = []
    if timing["time_sigma_s"] > limits["max_time_sigma_s"]:
        checks.append("time_sigma_above_limit")
    if timing["normalized_velocity_change"] < limits["min_normalized_velocity_change"]:
        checks.append("velocity_change_below_limit")
    assert checks
    return checks


def validate_origins(
    records: list[Record], scenes: Record, documented: set[str]
) -> tuple[list[str], Record]:
    reasons = set()
    timing = Counter(dict.fromkeys(TIMING_CONDITIONS, 0))
    refinement = Counter(dict.fromkeys(REFINEMENT_REASONS, 0))
    refinement_causes = Counter(dict.fromkeys(REFINEMENT_REASONS, 0))
    for row in records:
        if row["decision"] != "held":
            assert not set(ADDITIONS).intersection(row), row["id"]
            continue
        origin = row.get("hold_origin")
        missing = row.get("hold_origin_missing_reason")
        assert (origin is None) != (missing is None), row["id"]
        reasons.add(row["hold_reason"])
        scene = scenes["records"][row["id"]]
        assert [row.get(k) for k in ADDITIONS] == [scene.get(k) for k in ADDITIONS], (
            row["id"]
        )
        if missing is not None:
            reasons.add(missing)
            continue
        assert isinstance(origin, dict), row["id"]
        assert origin["stage"] and origin["rule"] == row["hold_reason"]
        assert isinstance(origin["thresholds"], dict) and origin["observations"]
        assert origin["upstream_reason_codes"]
        if row["hold_reason"] == "trajectory_time_unresolved":
            field = (
                "contact" if row["kind"] == "contact_zone" else "first_bounce_evidence"
            )
            checks = timing_checks(origin, field)
            assert origin["observations"]["timing_failed_checks"] == checks
            timing[checks[0] if len(checks) == 1 else "both_limits"] += 1
        observations = origin["observations"]
        contact = observations.get("unconfirmed_contact_refinement")
        refinement_context = observations.get("contact_refinement")
        windows = refinement_context["unconfirmed_windows"] if refinement_context else []
        observed_codes = {row["reason"] for row in windows}
        if contact:
            observed_codes.add(contact["reason"])
        reasons.update(observed_codes.intersection(REFINEMENT_REASONS))
        for reason in REFINEMENT_REASONS:
            refinement[reason] += reason in observed_codes
            if (
                refinement_context
                and reason in observed_codes
                and reason in origin["upstream_reason_codes"]
            ):
                refinement_causes[reason] += 1
        if row["kind"] == "point_server_team" and (
            role_reason := origin["observations"]
            .get("role_evidence", {})
            .get("team_missing_reason")
        ):
            assert role_reason in origin["upstream_reason_codes"]
        if row["prediction"] is not None:
            assert origin["prediction_selection"]["method"]
            assert isinstance(origin["prediction_selection"]["tied"], bool)
        reasons.update(origin["upstream_reason_codes"])
    assert not reasons - documented, sorted(reasons - documented)
    return sorted(reasons), {
        "timing_hold_conditions": dict(timing),
        "holds_with_refinement_window": dict(refinement),
        "holds_with_refinement_point_cause": dict(refinement_causes),
    }


def validate_sequence_scenes(scenes: Record) -> Record:
    assert scenes["schema_version"] == "analytics_fact_audit_scenes.v1"
    points = scenes["score_sequence_points"]
    assert points
    interrupted: set[str] = set()
    stops: dict[str, str] = {}
    propagated = 0
    score_holds = 0
    example = None
    for key, point in points.items():
        alternatives = point["alternative_point_ids"]
        for direction, opposite in (("previous", "next"), ("next", "previous")):
            neighbors = point[f"{direction}_point_ids"]
            assert point[f"{direction}_point_id"] == (
                neighbors[0] if len(neighbors) == 1 else None
            )
            assert not set(neighbors).intersection(alternatives)
            for neighbor in neighbors:
                assert key in points[neighbor][f"{opposite}_point_ids"]
                assert points[neighbor]["sequence_run_id"] == point["sequence_run_id"]
                assert points[neighbor]["match_context_id"] == point["match_context_id"]
        for alternative in alternatives:
            assert points[alternative]["clip_id"] == point["clip_id"]
            assert points[alternative]["sequence_run_id"] == point["sequence_run_id"]
            assert key in points[alternative]["alternative_point_ids"]
            assert (
                points[alternative]["previous_point_ids"] == point["previous_point_ids"]
            )
            assert points[alternative]["next_point_ids"] == point["next_point_ids"]
        for field in ("score_before", "score_after", "winner_team"):
            assert set(point[field]) == {"confirmed", "candidates", "hold_reason"}
    for row in scenes["records"].values():
        point = row.get("score_sequence_point_id")
        origin = row.get("hold_origin") or {}
        if origin_point := origin.get("observations", {}).get("point_ref"):
            assert origin_point == point
        if point is not None:
            assert points[point]["clip_id"] == row["clip_id"]
        if stop := origin.get("observations", {}).get("score_stop"):
            assert point is not None
            blocked = points[stop["point_ref"]]
            assert blocked["score_after"]["hold_reason"] == stop["hold_reason"]
            assert stop["hold_reason"] in origin["upstream_reason_codes"]
            if blocked.get("entry_kind") == "missing_point":
                assert blocked["point_inference"]["points"] == 0
                interrupted.add(point)
                stops[stop["point_ref"]] = stop["hold_reason"]
                score_holds += 1
                propagated += origin["observations"]["sequence_propagated_only"]
                if (
                    example is None
                    and row["split"] in ("train", "val")
                    and origin["observations"]["sequence_propagated_only"]
                ):
                    example = {
                        "clip_id": row["clip_id"], "point_frame": points[point]["frame"],
                        "hold_kind": row["kind"],
                        "local_winner_resolved": origin["observations"]["local_winner_resolved"],
                        "stop": {"hold_reason": stop["hold_reason"], "clip_id": blocked["clip_id"]},
                    }
        if row["split"] == "test":
            assert "reference" not in row and "correct" not in row
    exclusive = {
        (point["sequence_run_id"], point["clip_id"])
        for point in points.values() if point["alternative_point_ids"]
    }
    return {
        "entries": len(points),
        "empty_clips": sum(row.get("entry_kind") == "missing_point" for row in points.values()),
        "empty_score_stops": dict(Counter(stops.values())),
        "points_referencing_empty_stop": len(interrupted),
        "holds_referencing_empty_stop": score_holds,
        "holds_only_propagated_from_empty_stop": propagated,
        "empty_stop_trace": example,
        "clips_with_exclusive_openings": len(exclusive),
        "exclusive_opening_candidates": sum(bool(row["alternative_point_ids"]) for row in points.values()),
    }


def mode_report(directory: Path, mode: str, documented: set[str]) -> Record:
    before = directory / "before" / mode
    after = directory / "after" / mode

    def artifact(prefix: Path, suffix: str) -> Path:
        return prefix.with_name(prefix.name + "-" + suffix + ".json")

    def output(prefix: Path, suffix: str) -> Any:
        return load(artifact(prefix, suffix))

    old_facts = output(before, "facts")
    new_facts = output(after, "facts")
    records = new_facts["records"]
    assert {**new_facts, "records": [legacy(row) for row in records]} == old_facts, mode
    for reading in ("strict", "teacher", "practical"):
        old_view = output(before, reading)
        new_view = output(after, reading)
        assert {
            **new_view,
            "records": [legacy(row) for row in new_view["records"]],
        } == old_view, (mode, reading)

    old_policy = output(before, "policy")
    new_policy = output(after, "policy")
    # The receipts bind different audit and ledger digests. The policy groups,
    # evaluations and thresholds must be identical.
    for key in ("groups", "thresholds"):
        assert old_policy[key] == new_policy[key], (mode, key)
    old_audit = output(before, "audit")
    new_audit = output(after, "audit")
    assert new_audit["scored_splits"] == ["train", "val"]
    assert all(
        old_audit[key] == new_audit[key]
        for key in ("groups", "held_prediction_groups", "roots", "qa_exclusions")
    ), mode

    report = {
        name: digest(artifact(after, name)) for name in ("audit", "facts", "scenes")
    }
    for name in ("audit", "scenes"):
        assert report[name] == digest(artifact(after, name + "-replay")), (mode, name)
    scenes = output(after, "scenes")
    codes, localization = validate_origins(records, scenes, documented)
    sequence = validate_sequence_scenes(scenes)
    for group in new_audit["held_origin_groups"]:
        if group["split"] == "test":
            assert set(group) == {
                "split",
                "kind",
                "upstream_reason_code",
                "count",
                "root",
                "inherited",
                "duplicate_clip_records",
            }, group

    statistics = artifact(after, "statistics")
    assert digest(statistics) == digest(artifact(before, "statistics")), mode
    cells = load(statistics)
    confirmed = Counter(
        row["subject"]["split"] for row in records if row["decision"] == "confirmed"
    )
    coverage = new_audit["hold_origin_coverage"]
    for row in coverage:
        assert row["held"] == row["available"] + sum(row["missing_by_reason"].values())
        assert row["held"] == sum(
            fact["subject"]["split"] == row["split"] and fact["decision"] == "held"
            for fact in records
        )
    return {
        "strict_cells_byte_equal": len(cells),
        "policy_groups_equal": len(new_policy["groups"]),
        "qa_exclusion_groups_equal": len(new_audit["qa_exclusions"]),
        "confirmed": dict(sorted(confirmed.items())),
        "hold_origin_coverage": coverage,
        "documented_codes_verified": codes,
        "sha256": {**report, "statistics": digest(statistics)},
        "scored_splits": new_audit["scored_splits"],
        "review_checks": {
            **localization,
            "score_sequence": sequence,
            "infeasible_series_facts": sum(row["hold_reason"] == INFEASIBLE for row in records),
            "server_cause_groups": [
                {key: row[key] for key in ("split", "count", "upstream_reason_code")}
                for row in new_audit["held_origin_groups"]
                if row["kind"] == "point_server_team"
            ],
        },
        "winner_and_score_causes": [
            {
                key: row[key]
                for key in (
                    "split",
                    "kind",
                    "upstream_reason_code",
                    "count",
                    "held_prediction_correct",
                    "held_prediction_evaluated",
                    "held_prediction_accuracy",
                )
                if key in row
            }
            for row in new_audit["held_origin_groups"]
            if row["kind"] in SCORE_KINDS
        ],
    }


def observed_report(directory: Path) -> Record:
    results = {}
    for case in ("observed", "controlled"):
        receipt = load(directory / f"{case}-ingest.json")
        assert receipt["point_inference"]["boundaries"] == "observed"
        path = directory / f"{case}-scenes.json"
        scenes = load(path)
        assert scenes["scope"]["match_context_id"] == receipt["match_context_id"]
        assert len(scenes["clips"]) == 69
        measured = validate_sequence_scenes(scenes)
        results[case] = {
            "clips": len(scenes["clips"]),
            **measured,
        }
        if case == "controlled":
            assert measured["empty_clips"] == results["observed"]["empty_clips"] + 1
            assert measured["empty_score_stops"] == {"no_point_segment_detected": 1}
            assert measured["points_referencing_empty_stop"] > 0
            assert measured["holds_only_propagated_from_empty_stop"] > 0
            assert measured["empty_stop_trace"]["stop"]["clip_id"] == receipt["omitted_event_feed"]
            results[case]["omitted_event_feed"] = receipt["omitted_event_feed"]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("readme", type=Path, nargs="?")
    parser.add_argument("--observed", action="store_true")
    args = parser.parse_args()
    if args.observed:
        results = observed_report(args.directory)
    else:
        if args.readme is None:
            parser.error("Pass the implementation README to verify reason codes")
        documented_codes = readme_codes(args.readme)
        results = {
            mode: mode_report(args.directory, mode, documented_codes) for mode in MODES
        }
    print(json.dumps(results, ensure_ascii=False, sort_keys=True, indent=2))
