"""Rebuild the observed sequence and summarize the supported winner hypotheses."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from src.tennis_scene.analytics.player_observations.inputs import FrozenInputs
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.match import observe_match
from src.tennis_scene.analytics.point_outcome.sequence.opening import first_server_as_a
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    project_player_evidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import project_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path)
    parser.add_argument("annotated_receipts", type=Path)
    args = parser.parse_args()
    inputs = FrozenInputs.read(args.match, None)
    condition = "match_default"
    observed = observe_match(
        inputs, inputs.identity(condition), boundaries="observed", opening="unknown"
    )
    players = (args.annotated_receipts / "player-observations.json").read_bytes()
    source_sha = sha256(players).hexdigest()
    observed = replace(observed, pins={**observed.pins, "c16": source_sha})
    evidence = project_player_evidence(
        json.loads(players),
        observed.match,
        dataset=inputs.release.dataset_id,
        video=inputs.release.video_id,
        manifest=inputs.release.manifest_sha256,
        sums=inputs.release.sha256sums_sha256,
        condition=condition,
    )
    rules = "bounded_single_point"
    match, _ = first_server_as_a(observed.match, sequence_rules=rules)
    projection = project_sequence(
        match, evidence, terminal_mode="unconstrained", sequence_rules=rules
    )
    payload = asdict(projection)
    for field in ("terminal_mode", "sequence_rules", "hold_reason"):
        del payload[field]
    receipt = json.loads((args.annotated_receipts / "ingest.json").read_bytes())
    result_sha = digest_json(payload)
    if result_sha != receipt["result_sha256"]:
        raise ValueError("The diagnostic differs from the stored sequence")
    fields = ("winner_team", "winner_side", "terminal_cause", "terminal_event_id")
    points = [
        {
            "clip_id": point["clip_id"],
            "anchor_frame": point["anchor_frame"],
            "anchor_source_event_id": point["anchor_source_event_id"],
            "same_point": point["evidence"]["same_point"],
            "facts": {field: point["facts"][field] for field in fields},
        }
        for point in projection.points
    ]
    target = next(
        point for point in projection.points if point["clip_id"].endswith("/clip_033")
    )
    candidates = []
    for option in projection.options:
        if option["option_index"] not in target["evidence"]["option_indices"]:
            continue
        local = option["evidence"]["local_outcome"]
        transitions = [
            row["facts"]
            for row in projection.transitions
            if row["option_index"] == option["option_index"]
        ]
        candidates.append(
            {
                "option": option["option_index"],
                "status": option["status"],
                "window_frames": [option["start_frame"], option["stop_frame"]],
                "local_outcome": local,
                "winner_teams": sorted({row["winner_team"] for row in transitions}),
                "server_teams": sorted({row["server_team"] for row in transitions}),
            }
        )
    print(json.dumps({
        "sequence_result_sha256": result_sha,
        "player_observations_sha256": source_sha,
        "points": points,
        "clip_033_options": candidates,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
