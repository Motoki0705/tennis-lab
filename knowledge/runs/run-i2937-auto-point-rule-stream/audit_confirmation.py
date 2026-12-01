"""Measure route coverage by reference outcome on the frozen Meiji oracle clips."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from src.tennis_scene.analytics.ingest.v4_reader import read_v4
from src.tennis_scene.analytics.point_outcome.ground_truth import load_ground_truth
from src.utils.configuration import PathResolver, RuntimePathRoots
from src.utils.io import load_json, write_json_atomic

RULE_WINNER = "point_rule_winner"
RULE_TERMINAL = "point_rule_terminal_cause"
RULE_SERVE = "point_rule_serve_outcome"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meiji", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluation = load_json(args.evaluation)
    metrics = load_json(args.metrics)
    scope = load_json(args.scope)
    if (
        evaluation["boundaries"] != "oracle_clip"
        or not metrics["input_policy"]["oracle_clip_boundaries"]
        or metrics["ingest_run_id"] != evaluation["ingest_run_id"]
        or [row["id"] for row in scope["ingest_runs"]] != [evaluation["ingest_run_id"]]
    ):
        raise ValueError("Use the stored evaluation, statistics and export of one oracle Auto run")
    meiji = args.meiji.resolve()
    data = meiji.parents[2]
    root = Path.cwd()
    release = read_v4(
        meiji / "benchmarks/multiview-v4", manifest_sha256=evaluation["v4_manifest_sha256"],
        verify_scene_exports=False,
    )
    resolver = PathResolver(RuntimePathRoots(root, data, root, root, root, root, root))
    video = read_scores(
        release, meiji / "projects.json", resolver, projects_sha256=evaluation["projects_sha256"],
    )
    gt = load_ground_truth(
        meiji / "point_outcome_gt/terminal_cause_gt.v1.json", video,
        expected_sha256=evaluation["terminal_gt_sha256"],
    )
    clip_ids = {row["id"]: row["clip_id"] for row in scope["clips"]}
    points = {clip_ids[row["clip_id"]]: row for row in scope["points"]}
    predictions = {row["id"]: row for row in scope["point_outcome_predictions"]}
    results = {row["point_id"]: row for row in metrics["point_results"]}
    rows = {row["clip_id"]: row for row in evaluation["rows"]}
    if points.keys() != gt.points.keys() or rows.keys() != points.keys() or len(points) != len(scope["points"]):
        raise ValueError("The audit needs one oracle point per reference clip")

    counts: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for scored_clip in video.clips:
        clip_id = scored_clip.v4.clip_id
        score = scored_clip.confirmed
        if score is None:
            raise ValueError(f"No confirmed score for {clip_id}")
        label, point = gt.points[clip_id], points[clip_id]
        prediction, stats = predictions[point["outcome_prediction_id"]], results[point["id"]]
        cause = label.terminal_cause
        winner_role = "server" if score.server == score.winner else "receiver"
        known_cause = cause != "unknown"
        service_ace = "ace" if label.cause_detail == "serve_ace" else "non_ace" if known_cause else "unknown"
        double_fault = "double_fault" if cause == "double_fault" else "non_double_fault" if known_cause else "unknown"
        counts["winner_side_by_terminal_cause"][cause].append(prediction["winner_side"] is not None)
        counts["winner_team_by_winner_role"][winner_role].append(point["winner_team"] is not None)
        counts["terminal_by_terminal_cause"][cause].append(prediction["terminal_cause"] != "unknown")
        counts["ace_by_terminal_route"][service_ace].append(
            stats["ace"] is not None and stats["ace_confirmation"] == RULE_TERMINAL
        )
        for route, dataset in ((RULE_TERMINAL, "double_fault_by_terminal_route"),
                               (RULE_SERVE, "double_fault_by_serve_route")):
            counts[dataset][double_fault].append(
                stats["double_fault"] is not None and stats["double_fault_confirmation"] == route
            )
        for attempt in rows[clip_id]["attempts"]:
            ref_result, predicted = attempt["reference"][2], attempt["predicted"]
            counts["serve_by_reference_result"][ref_result].append(
                predicted is not None and predicted[2] != "unknown"
            )

    def record(values: list[bool]) -> dict[str, Any]:
        return {"decided": sum(values), "reference": len(values), "rate": sum(values) / len(values)}

    write_json_atomic(args.output, {
        "implementation_head": evaluation["code_commit"],
        "reference_clips": len(points),
        "v4_manifest_sha256": evaluation["v4_manifest_sha256"],
        "projects_sha256": evaluation["projects_sha256"],
        "terminal_gt_sha256": evaluation["terminal_gt_sha256"],
        "routes": {
            RULE_WINNER: ["winner_side_by_terminal_cause", "winner_team_by_winner_role"],
            RULE_TERMINAL: ["terminal_by_terminal_cause", "ace_by_terminal_route", "double_fault_by_terminal_route"],
            RULE_SERVE: ["serve_by_reference_result", "double_fault_by_serve_route"],
        },
        "result": {name: {key: record(values) for key, values in sorted(group.items())}
                   for name, group in sorted(counts.items())},
    })


if __name__ == "__main__":
    main()
