"""Summarize the two CLI reports without database IDs or host paths."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

_COLUMNS = (
    "shots.player",
    "shots.pair",
    "shots.team",
    "points.winner_team",
    "points.terminal_cause",
    "serve_attempts.result",
)


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    if report["clip_count"] != 69 or report["clips_by_split"] != {
        "train": 47,
        "val": 11,
        "test": 11,
    }:
        raise ValueError("Expected the frozen Meiji v5 split")
    return {
        key: report[key]
        for key in (
            "manifest_sha256",
            "input_policy",
            "clip_count",
            "clips_by_split",
            "cell_status_counts",
            "estimate_kind_counts",
            "net_crossing_status_counts",
        )
    } | {
        "availability": {
            name: {
                field: report["availability"][name][field]
                for field in ("available", "total", "clips_available")
            }
            for name in _COLUMNS
        },
    }


def shot_team_counts(report: dict[str, Any], scope: dict[str, Any]) -> dict[str, int]:
    events = {row["id"]: row for row in scope["ball_events"]}
    teams: Counter[str | None] = Counter()
    for shot in report["shot_results"]:
        for view in shot["views"]:
            event = events[view["ball_event_id"]]
            if event["statistical_eligible"] and (
                event["event_source"] != "annotation" or event["in_point"]
            ):
                teams[view["attribution"]["team"]] += 1
    availability = report["availability"]["shots.team"]
    if sum(teams.values()) != availability["total"] or (
        teams["A"] + teams["B"] != availability["available"]
    ):
        raise ValueError("A/B counts disagree with shot-attribution availability")
    return {"A": teams["A"], "B": teams["B"], "unresolved": teams[None]}


def annotation_gap_events(scope: dict[str, Any]) -> dict[str, int]:
    gaps = {
        row["id"]: row["metadata_json"]["unlabelable_intervals"]
        for row in scope["clips"]
    }
    events = [
        event
        for event in scope["ball_events"]
        if event["adopted_in_v4"] and any(
            span["start"] <= event["frame"] <= span["end"]
            for span in gaps[event["clip_id"]]
        )
    ]
    if any(not event["statistical_eligible"] for event in events):
        raise ValueError("A V4 contact was lost inside a completeness gap")
    return dict(Counter(event["status"] for event in events))


def predicted_shot_coverage(report: dict[str, Any]) -> dict[str, Any]:
    row = next(
        snapshot for snapshot in report["metric_snapshots"]
        if (snapshot["metric_id"], snapshot["subject_type"], snapshot["subject_id"])
        == ("shot.count", "team", "A")
    )
    evidence = row["filters"]["confirmation_evidence"]
    return {
        "population": evidence["population"],
        **{
            key: value for key, value in evidence["stream_coverage"].items()
            if key != "event_stream_ids"
        },
    }


def court_team_labels(scope: dict[str, Any]) -> dict[tuple[str, int, int], str]:
    clips = {row["id"]: row["clip_id"] for row in scope["clips"]}
    labels: dict[tuple[str, int, int], str] = {}
    for row in scope["team_pair_assignments"]:
        team, side = row["scoring_team"], row["court_side"]
        if team is None:
            continue
        if team not in ("A", "B") or side not in (-1, 1):
            raise ValueError("Invalid team/court-side assignment")
        clip = clips[row["clip_id"]]
        for frame in range(row["start_frame"], row["end_frame"]):
            if labels.setdefault((clip, frame, side), team) != team:
                raise ValueError("Conflicting team assignments on one court side")
    return labels


def opening_serve_evidence(auto_scope: dict[str, Any]) -> dict[str, Any]:
    clip = next(
        row for row in auto_scope["clips"] if row["clip_id"] == "video_000/clip_000"
    )
    first_shot = min(
        (
            row
            for row in auto_scope["ball_events"]
            if row["clip_id"] == clip["id"] and row["kind"] == "shot"
        ),
        key=lambda row: row["frame"],
    )
    setup = auto_scope["ingest_runs"][0]["summary_json"]
    first_server = auto_scope["match_contexts"][0]["first_server"]
    y = first_shot["provenance_json"]["event_evidence"]["features"]["ball_position_m"][
        1
    ]
    if first_server != "A" or setup["team_a_court_side"] != 1 or y <= 0:
        raise ValueError(
            "The initial A side disagrees with the opening serve observation"
        )
    return {
        "clip_id": clip["clip_id"],
        "frame": first_shot["frame"],
        "ball_y_m": round(y, 3),
        "first_server": first_server,
        "team_a_court_side": setup["team_a_court_side"],
        "match_settings_sha256": setup["match_settings_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    release = args.output / "auto-link"
    links_path = release / "player_identity_links.json"
    links = json.loads(links_path.read_bytes())
    tracking = release / "tracking-inputs.json"
    reports = {
        mode: json.loads((args.output / mode / "metrics.json").read_bytes())
        for mode in ("gt", "auto")
    }
    scopes = {
        mode: json.loads((args.output / mode / "scope.json").read_bytes())
        for mode in reports
    }
    results = {mode: summarize(report) for mode, report in reports.items()}
    control = json.loads((args.output / "gt/metrics-without-outcome-gt.json").read_bytes())
    outcome = json.loads((args.output / "gt/outcome-gt.json").read_bytes())
    results["gt_without_outcome_gt"] = {
        key: control[key]
        for key in ("input_policy", "cell_status_counts", "estimate_kind_counts")
    }
    results["outcome_gt"] = {
        key: outcome[key]
        for key in (
            "gt_sha256", "serve_observations_sha256", "points", "serve_attempts",
            "label_source_kinds", "confidence",
        )
    }
    results["outcome_gt"]["terminal_causes_used_by_source"] = dict(Counter(
        row["outcome_gt_label_source_kind"] for row in reports["gt"]["point_results"]
        if row["terminal_cause_source"] == "outcome_gt"
    ))
    if (
        results["gt"]["input_policy"]["outcome_gt"]["gt_sha256"] != outcome["gt_sha256"]
        or control["input_policy"]["outcome_gt"] is not None
        or results["auto"]["input_policy"]["outcome_gt"] is not None
    ):
        raise ValueError("The outcome GT selection disagrees with the run modes or pinned release")
    for mode, report in reports.items():
        results[mode]["shot_attribution_by_team"] = shot_team_counts(
            report, scopes[mode]
        )
    results["gt"]["adopted_annotations_in_coverage_gaps"] = annotation_gap_events(scopes["gt"])
    results["auto"]["predicted_shot_coverage"] = predicted_shot_coverage(reports["auto"])
    gt_labels = court_team_labels(scopes["gt"])
    auto_labels = court_team_labels(scopes["auto"])
    shared = gt_labels.keys() & auto_labels.keys()
    results["team_mapping_comparison"] = {
        "unit": "clip_frame_court_side_with_both_labels",
        "clips": len({clip_id for clip_id, _, _ in shared}),
        "agreement": sum(gt_labels[key] == auto_labels[key] for key in shared),
        "compared": len(shared),
    }
    results["opening_serve"] = opening_serve_evidence(scopes["auto"])
    results["auto_link"] = {
        "anchor_clip_id": links["anchor_clip_id"],
        "method": links["method"],
        "counts_by_status": dict(Counter(row["status"] for row in links["links"])),
        "links_sha256": hashlib.sha256(links_path.read_bytes()).hexdigest(),
        "tracking_inputs_sha256": hashlib.sha256(tracking.read_bytes()).hexdigest(),
    }
    if results["auto"]["input_policy"]["oracle_clip_boundaries"] is not True:
        raise ValueError("The fixed clips require oracle boundary provenance")
    if results["auto"]["availability"]["points.winner_team"]["total"] != 0:
        raise ValueError("The Auto run contains point results")
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
